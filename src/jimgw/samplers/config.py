"""Pydantic configuration models for Jim's samplers.

Integer counts require Python integers; booleans, floats and strings are rejected.
Each sampler has its own ``*Config`` class discriminated by a ``type`` literal;
`SamplerConfig` is the discriminated-union annotation a caller passes to
``Jim(..., sampler_config=...)``.
"""

import logging
import pickle
import time
import warnings
from pathlib import Path
from typing import Annotated, Literal, Optional, Self, Union

import jax
import numpy as np
from jax.experimental.compilation_cache import compilation_cache
from pydantic import BaseModel, Discriminator, Field, field_validator, model_validator

logger = logging.getLogger(__name__)


class BaseSamplerConfig[SamplerType: str](BaseModel):
    """Fields shared by all sampler configs."""

    model_config = {
        "extra": "forbid",
        "arbitrary_types_allowed": True,
        "allow_inf_nan": False,
    }
    type: SamplerType


# ----------------------------------------------------------------------
# Checkpoint mixin — included by the three BlackJAX configs that support it
# ----------------------------------------------------------------------


class _CheckpointMixin(BaseModel):
    """Checkpoint/resume fields for samplers that support them.

    Args:
        checkpoint_dir: Directory where ``checkpoint.pkl`` is written.
            ``None`` (default) disables checkpointing.  The directory is
            created automatically if it does not exist.  The checkpoint
            filename is always ``checkpoint.pkl``.
        checkpoint_interval: Minimum wall-clock seconds between checkpoint
            writes.  Default ``0`` (checkpointing disabled).  Set to a
            positive value to enable; ``checkpoint_dir`` must also be set.
    """

    # model_config is inherited from BaseSamplerConfig; not redeclared here.

    checkpoint_dir: Optional[Path] = None
    checkpoint_interval: float = Field(default=0.0, ge=0.0)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("checkpoint_dir", mode="before")
    @classmethod
    def _resolve_checkpoint_dir(cls, v: object) -> Optional[Path]:
        if v is None:
            return None
        return Path(str(v))

    @model_validator(mode="after")
    def _check_checkpoint_consistency(self) -> Self:
        if self.checkpoint_interval > 0 and self.checkpoint_dir is None:
            raise ValueError(
                "checkpoint_dir must be set when checkpoint_interval > 0. "
                "Provide a directory path or set checkpoint_interval=0 to disable checkpointing."
            )
        return self

    def write_checkpoint(self, data: dict, label: str) -> float:
        """Atomically write *data* to ``checkpoint_dir/checkpoint.pkl``.

        The write is done via a temporary ``.pkl.tmp`` file that is renamed
        into place so a crash mid-write never leaves a corrupt checkpoint.

        Args:
            data: Serialisable dict to pickle.
            label: Human-readable label included in the debug log message.

        Returns:
            Wall-clock time of the write (``time.perf_counter()``), suitable
            for resetting the caller's ``last_checkpoint_write_time`` timer.
        """
        # --------------------------------------------------------------
        # Checkpoint validation
        # --------------------------------------------------------------

        if self.checkpoint_dir is None:
            raise ValueError("checkpoint_dir must be set to write a checkpoint.")
        checkpoint_path = self.checkpoint_dir / "checkpoint.pkl"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = checkpoint_path.with_suffix(".pkl.tmp")
        with open(temporary_path, "wb") as checkpoint_file:
            pickle.dump(data, checkpoint_file)
        temporary_path.replace(checkpoint_path)
        checkpoint_write_time = time.perf_counter()
        logger.debug(
            "%s: checkpoint saved at n_iter=%s",
            label,
            data.get("n_iter", "?"),
        )
        return checkpoint_write_time

    def configure_jax_cache(self) -> None:
        """Enable JAX's persistent XLA compilation cache under ``checkpoint_dir/jax_cache``.

        Sets ``jax_compilation_cache_dir`` to ``{checkpoint_dir}/jax_cache`` so
        that compiled functions are stored to disk and reused across processes
        (e.g., after a crash-and-resume).  Also sets
        ``jax_persistent_cache_min_compile_time_secs`` to ``0.0`` so that all
        compilations are cached regardless of their duration.

        No-op if ``checkpoint_dir`` is ``None``.  Safe to call multiple times.
        """
        if self.checkpoint_dir is None:
            return

        cache_dir = self.checkpoint_dir / "jax_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        if jax.config.jax_compilation_cache_dir != str(cache_dir):
            # Changing the setting alone leaves JAX's previous cache handle open.
            compilation_cache.reset_cache()
            jax.config.update("jax_compilation_cache_dir", str(cache_dir))
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)


class _ShardingMixin(BaseModel):
    """Single-host device sharding — included by NSS and SwiG (not NS AW)."""

    n_devices: int = Field(default=1, ge=1, strict=True)


# ----------------------------------------------------------------------
# Live-set mixin
# ----------------------------------------------------------------------

# NS AW, NSS and SwiG maintain a live-particle set and delete/replace a fraction
# of it each step.


class _LiveSetConfigMixin(BaseModel):
    """Shared ``n_live``/``n_delete_frac`` fields and validation for nested samplers."""

    n_live: int = Field(strict=True)
    n_delete_frac: float

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("n_delete_frac")
    @classmethod
    def _n_delete_frac_range(cls, value: float) -> float:
        if not (0.0 < value < 1.0):
            raise ValueError("n_delete_frac must be strictly between 0 and 1")
        return value

    @model_validator(mode="after")
    def _n_live_n_delete_consistency(self) -> Self:
        if self.n_live < 2:
            raise ValueError(f"n_live must be >= 2 (got {self.n_live}).")
        n_delete = int(self.n_live * self.n_delete_frac)
        if n_delete < 1:
            raise ValueError(
                f"n_live * n_delete_frac = {self.n_live * self.n_delete_frac} "
                f"yields n_delete = {n_delete}; require n_delete >= 1. "
                "Increase n_live or n_delete_frac."
            )
        # n_devices is only present on samplers that also mix in _ShardingMixin
        # (NSS, SwiG); absent (default 1) elsewhere, so this is a no-op for NS AW.
        n_devices = getattr(self, "n_devices", 1)
        if n_devices > 1 and self.n_live % n_devices:
            raise ValueError("n_live must be divisible by n_devices when sharding")
        if n_devices > 1 and n_delete % n_devices:
            raise ValueError("n_delete must be divisible by n_devices when sharding")
        return self


# ----------------------------------------------------------------------
# flowMC sub-configs
# ----------------------------------------------------------------------


class FlowMCParallelTemperingConfig(BaseModel):
    """Parallel-tempering settings for the flowMC backend.

    Construct directly or pass a plain ``dict`` to ``FlowMCConfig.parallel_tempering``.
    Use ``True`` to enable with all defaults, ``False`` / ``None`` to disable.
    """

    model_config = {"extra": "forbid", "allow_inf_nan": False}

    n_temperatures: int = Field(default=5, ge=2, strict=True)
    max_temperature: float = Field(default=10.0, ge=1.0)
    n_tempered_steps: int = Field(default=5, ge=1, strict=True)


class FlowMCMALAConfig(BaseModel):
    """MALA local-kernel settings for the flowMC backend.

    ``step_size`` may be a scalar ``float`` (applied uniformly to all
    dimensions) or a 1-D ``np.ndarray`` of length ``n_dims`` for
    per-dimension step sizes.
    """

    model_config = {
        "extra": "forbid",
        "arbitrary_types_allowed": True,
        "allow_inf_nan": False,
    }

    kernel: Literal["MALA"] = "MALA"
    step_size: float | np.ndarray = 2e-3


class FlowMCHMCConfig(BaseModel):
    """HMC local-kernel settings for the flowMC backend.

    ``step_size`` may be a scalar ``float`` (applied uniformly) or a 1-D
    ``np.ndarray`` of length ``n_dims`` for per-dimension sizes.
    ``condition_matrix`` may also be a scalar or 1-D array and is used
    as the mass matrix / preconditioning for HMC leapfrog steps.
    """

    model_config = {
        "extra": "forbid",
        "arbitrary_types_allowed": True,
        "allow_inf_nan": False,
    }

    kernel: Literal["HMC"] = "HMC"
    step_size: float = 2e-3
    condition_matrix: float | np.ndarray = 1.0
    n_leapfrog_steps: int = Field(default=10, ge=1, strict=True)


class FlowMCGRWConfig(BaseModel):
    """Gaussian random-walk local-kernel settings for the flowMC backend.

    ``step_size`` may be a scalar ``float`` (applied uniformly to all
    dimensions) or a 1-D ``np.ndarray`` of length ``n_dims`` for
    per-dimension step sizes.
    """

    model_config = {
        "extra": "forbid",
        "arbitrary_types_allowed": True,
        "allow_inf_nan": False,
    }

    kernel: Literal["GRW"] = "GRW"
    step_size: float | np.ndarray = 2e-3


FlowMCLocalKernelConfig = Annotated[
    Union[FlowMCMALAConfig, FlowMCHMCConfig, FlowMCGRWConfig], Discriminator("kernel")
]
"""Discriminated union of every flowMC local-kernel config, by its own
``kernel`` field -- the same pattern `SamplerConfig` itself uses (there via
``type``), so the active kernel's settings live in exactly one place with no
separate selector field to fall out of sync with it."""


class FlowMCConfig(BaseSamplerConfig[Literal["flowmc"]], _CheckpointMixin):
    """Configuration for [`FlowMCSampler`][jimgw.samplers.flowmc.FlowMCSampler].

    The ``local_kernel`` field selects the MCMC kernel used for local
    proposals -- pass a ``FlowMCMALAConfig`` (default), ``FlowMCHMCConfig``, or
    ``FlowMCGRWConfig`` instance (or an equivalent ``dict`` with a ``"kernel"`` key,
    or just the bare kernel name as a string for its defaults, e.g.
    ``local_kernel="HMC"``):

    * ``FlowMCMALAConfig`` — Metropolis-Adjusted Langevin; default.
    * ``FlowMCHMCConfig`` — Hamiltonian Monte Carlo.
    * ``FlowMCGRWConfig`` — Gaussian random walk.

    Parallel tempering is **off by default**.  To enable, pass a
    [`FlowMCParallelTemperingConfig`][jimgw.samplers.config.FlowMCParallelTemperingConfig],
    a ``dict`` of its fields, or simply ``True`` (uses all defaults).
    ``False`` disables it.

    !!! note
        Periodic parameters are **not** configured here.  Pass a ``periodic``
        argument to [`Jim`][jimgw.core.jim.Jim] instead; Jim resolves
        parameter names to dimension indices and passes them to the sampler.
    """

    type: Literal["flowmc"] = "flowmc"

    n_chains: int = Field(default=1000, ge=1, strict=True)
    n_local_steps: int = Field(default=100, ge=1, strict=True)
    n_global_steps: int = Field(default=1000, ge=1, strict=True)
    n_training_loops: int = Field(default=20, ge=1, strict=True)
    n_production_loops: int = Field(default=10, ge=1, strict=True)
    n_epochs: int = Field(default=20, ge=1, strict=True)

    local_kernel: FlowMCLocalKernelConfig = Field(default_factory=FlowMCMALAConfig)
    parallel_tempering: Optional[FlowMCParallelTemperingConfig] = None

    rq_spline_hidden_units: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=lambda: [128, 128]
    )
    rq_spline_n_bins: int = Field(default=10, ge=1, strict=True)
    rq_spline_n_layers: int = Field(default=8, ge=1, strict=True)
    n_NFproposal_batch_size: int = Field(default=1000, ge=1, strict=True)

    learning_rate: float = Field(default=1e-3, gt=0.0)
    batch_size: int = Field(default=10000, ge=1, strict=True)
    n_max_examples: int = Field(default=30000, ge=2, strict=True)
    history_window: int = Field(default=100, ge=1, strict=True)

    # chain_batch_size=0 means "full batch" (flowMC's off sentinel), not a lower bound of 1.
    chain_batch_size: int = Field(default=0, ge=0, strict=True)
    local_thinning: int = Field(default=1, ge=1, strict=True)
    global_thinning: int = Field(default=100, ge=1, strict=True)

    early_stopping: bool = True
    early_stopping_tolerance: float = Field(default=0.1, ge=0.0)
    early_stopping_patience: int = Field(default=3, ge=1, strict=True)
    early_stopping_min_acceptance: float = Field(default=0.1, ge=0.0, le=1.0)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("local_kernel", mode="before")
    @classmethod
    def _resolve_local_kernel(cls, v: object) -> object:
        if isinstance(v, str):
            return {"kernel": v}
        return v

    @field_validator("parallel_tempering", mode="before")
    @classmethod
    def _resolve_parallel_tempering(
        cls, v: object
    ) -> Optional[FlowMCParallelTemperingConfig]:
        if v is None or v is False:
            return None
        if v is True:
            return FlowMCParallelTemperingConfig()
        if isinstance(v, dict):
            return FlowMCParallelTemperingConfig.model_validate(v)
        if isinstance(v, FlowMCParallelTemperingConfig):
            return v
        raise ValueError(
            "parallel_tempering must be None, False, True, a dict of FlowMCParallelTemperingConfig "
            f"fields, or a FlowMCParallelTemperingConfig instance; got {type(v).__name__}."
        )


class BlackJAXNSAWConfig(
    BaseSamplerConfig[Literal["blackjax-ns-aw"]], _CheckpointMixin, _LiveSetConfigMixin
):
    """Configuration for the BlackJAX acceptance-walk nested sampler.

    !!! note
        This sampler requires the sampling space to be the unit hypercube
        ``[0, 1]^n_dims``.  When using Jim, this means all
        ``sample_transforms`` must map the prior support onto the unit cube.

    !!! note
        Periodic parameters are **not** configured here.  Pass a
        ``periodic`` argument to [`Jim`][jimgw.core.jim.Jim] instead.
        For NS AW, bounds are implicit as ``[0, 1]``; just list the
        parameter names.
    """

    type: Literal["blackjax-ns-aw"] = "blackjax-ns-aw"

    n_live: int = Field(default=1000, strict=True)
    n_delete_frac: float = 0.5
    n_target: int = Field(default=60, ge=1, strict=True)
    max_mcmc: int = Field(default=5000, ge=1, strict=True)
    termination_dlogz: float = Field(default=0.1, gt=0.0)


class BlackJAXNSSConfig(
    BaseSamplerConfig[Literal["blackjax-nss"]],
    _CheckpointMixin,
    _LiveSetConfigMixin,
    _ShardingMixin,
):
    """Configuration for the BlackJAX nested slice sampler.

    !!! note
        Periodic parameters are **not** configured here.  Pass a ``periodic``
        argument to [`Jim`][jimgw.core.jim.Jim] instead.
    """

    type: Literal["blackjax-nss"] = "blackjax-nss"

    n_live: int = Field(default=2000, strict=True)
    n_delete_frac: float = 0.5
    num_inner_steps_per_dim: int = Field(default=20, ge=1, strict=True)
    termination_dlogz: float = Field(default=0.1, gt=0.0)


class BlackJAXSwiGConfig(
    BaseSamplerConfig[Literal["blackjax-swig"]],
    _CheckpointMixin,
    _LiveSetConfigMixin,
    _ShardingMixin,
):
    """Configuration for Nested Slice within Gibbs (SwiG) sampling.

    ``blocks`` are expressed in sampling-space parameter names.
    A supported likelihood validates that they form an exact partition and
    identifies which blocks refresh its cache.
    """

    type: Literal["blackjax-swig"] = "blackjax-swig"

    blocks: list[list[str]]
    n_live: int = Field(default=500, strict=True)
    n_delete_frac: float = 0.5
    num_gibbs_sweeps: int = Field(default=2, ge=1, strict=True)
    num_inner_steps_per_dim: int = Field(default=1, ge=1, strict=True)
    termination_dlogz: float = Field(default=0.1, gt=0.0)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("blocks")
    @classmethod
    def _validate_blocks(cls, blocks: list[list[str]]) -> list[list[str]]:
        if not blocks:
            raise ValueError("blocks must contain at least one parameter block")
        if any(not block for block in blocks):
            raise ValueError("blocks cannot contain empty parameter blocks")
        flat = [name for block in blocks for name in block]
        duplicates = sorted({name for name in flat if flat.count(name) > 1})
        if duplicates:
            raise ValueError(f"parameters appear in multiple blocks: {duplicates}")
        return blocks


# ----------------------------------------------------------------------
# BlackJAX SMC sub-configs
# ----------------------------------------------------------------------


class SMCGRWConfig(BaseModel):
    """Gaussian random-walk kernel settings for the BlackJAX SMC backend.

    Each mutation runs ``n_mcmc_steps_per_dim * n_dims`` steps with proposal
    covariance ``s * Cov(particles)``.  After it, ``s`` is multiplied by
    ``exp(scale_adaptation_gain * (acceptance - target_acceptance_rate))``;
    ``initial_cov_scale`` is the first ``s``.
    """

    model_config = {"extra": "forbid", "allow_inf_nan": False}

    kernel: Literal["GRW"] = "GRW"
    n_mcmc_steps_per_dim: int = Field(default=100, ge=1, strict=True)
    initial_cov_scale: float = Field(default=0.5, gt=0.0)
    target_acceptance_rate: float = Field(default=0.234, gt=0.0, lt=1.0)
    scale_adaptation_gain: float = Field(default=3.0, gt=0.0)


class SMCTPCNConfig(BaseModel):
    """t-pCN kernel settings for the BlackJAX SMC backend.

    A mutation stops once the particles' mean log posterior has not improved
    for ``n_patience_per_dim * n_dims`` steps, a count that grows as the step
    size shrinks, or after ``n_max_per_dim * n_dims`` steps.  The step size
    adapts towards ``target_acceptance_rate``.
    """

    model_config = {"extra": "forbid", "allow_inf_nan": False}

    kernel: Literal["tpCN"] = "tpCN"
    n_patience_per_dim: int = Field(default=20, ge=1, strict=True)
    n_max_per_dim: int = Field(default=100, ge=1, strict=True)
    target_acceptance_rate: float = Field(default=0.15, gt=0.0, lt=1.0)


SMCKernelConfig = Annotated[Union[SMCTPCNConfig, SMCGRWConfig], Discriminator("kernel")]
"""Discriminated union of the BlackJAX SMC mutation kernels, by their own
``kernel`` field, as `FlowMCLocalKernelConfig` is for flowMC."""


class SMCFlowConfig(BaseModel):
    """Normalizing-flow settings for the BlackJAX SMC backend.

    At every mutation a newly initialised masked-coupling rational-quadratic
    spline flow trains on the particles for ``n_epochs``, and the kernel moves
    the particles in the flow's latent space.
    """

    model_config = {"extra": "forbid", "allow_inf_nan": False}

    n_layers: int = Field(default=6, ge=1, strict=True)
    hidden_size: list[Annotated[int, Field(strict=True, ge=1)]] = Field(
        default_factory=lambda: [64, 64]
    )
    n_bins: int = Field(default=8, ge=1, strict=True)
    n_epochs: int = Field(default=200, ge=1, strict=True)
    batch_size: int = Field(default=500, ge=1, strict=True)
    learning_rate: float = Field(default=1e-3, gt=0.0)


class BlackJAXSMCConfig(BaseSamplerConfig[Literal["blackjax-smc"]], _CheckpointMixin):
    """Configuration for the BlackJAX SMC sampler.

    ``mcmc_kernel`` selects the kernel that moves the particles at each
    temperature: an ``SMCTPCNConfig`` (default) or an ``SMCGRWConfig``, an
    equivalent ``dict`` with a ``"kernel"`` key, or the bare kernel name for
    its defaults (``mcmc_kernel="GRW"``).  ``flow`` moves the particles in the
    latent space of a normalizing flow, with either kernel: an
    ``SMCFlowConfig`` (default), a ``dict`` of its fields, ``True`` for the
    defaults, or ``False``/``None`` for no flow.

    Without ``target_ess`` or ``target_ess_fraction``, the ESS target is
    ``3.0 * n_particles`` with persistent sampling and ``0.9 * n_particles``
    without.

    Parameters
    ----------
    batch_size : int, optional
        Number of particles to process per sequential batch during the MCMC
        update step. When ``batch_size > 0``, the sampler uses ``jax.lax.map``
        instead of ``jax.vmap``, which reduces peak GPU memory at the cost
        of sequential execution. ``0`` (default) uses the original full
        ``jax.vmap`` behaviour.

    !!! note
        Periodic parameters are **not** configured here.  Pass a ``periodic``
        argument to [`Jim`][jimgw.core.jim.Jim] instead.
    """

    type: Literal["blackjax-smc"] = "blackjax-smc"

    n_particles: int = Field(default=5000, ge=1, strict=True)
    target_ess: Optional[int] = Field(default=None, strict=True)
    target_ess_fraction: Optional[float] = None
    # 0 = full vmap; >0 = lax.map batch size to reduce peak memory
    batch_size: int = Field(default=0, ge=0, strict=True)

    mcmc_kernel: SMCKernelConfig = Field(default_factory=SMCTPCNConfig)
    flow: Union[SMCFlowConfig, Literal[False]] = Field(default_factory=SMCFlowConfig)

    persistent_sampling: bool = True
    temperature_ladder: Optional[list[float]] = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @field_validator("mcmc_kernel", mode="before")
    @classmethod
    def _resolve_mcmc_kernel(cls, v: object) -> object:
        if isinstance(v, str):
            return {"kernel": v}
        return v

    @field_validator("flow", mode="before")
    @classmethod
    def _resolve_flow(cls, v: object) -> object:
        # False, not None, marks "no flow", so it survives a dump that drops None.
        if v is None or v is False:
            return False
        if v is True:
            return SMCFlowConfig()
        return v

    @field_validator("temperature_ladder")
    @classmethod
    def _validate_temperature_ladder(
        cls, v: Optional[list[float]]
    ) -> Optional[list[float]]:
        if v is None:
            return v
        arr = np.asarray(v, dtype=float)
        if arr.ndim != 1 or arr.size < 2:
            raise ValueError(
                "temperature_ladder must be a 1-D sequence of length >= 2."
            )
        if not np.all(np.diff(arr) > 0):
            raise ValueError("temperature_ladder must be strictly increasing.")
        if arr[0] != 0.0 or arr[-1] != 1.0:
            raise ValueError("temperature_ladder must start at 0.0 and end at 1.0.")
        return v

    @model_validator(mode="after")
    def _validate_ess_args(self) -> Self:
        both_set = self.target_ess is not None and self.target_ess_fraction is not None
        if both_set:
            raise ValueError(
                "BlackJAXSMCConfig: set exactly one of `target_ess` or "
                "`target_ess_fraction`, not both."
            )

        # Apply default if neither was set.
        if self.target_ess is None and self.target_ess_fraction is None:
            default_fraction = 3.0 if self.persistent_sampling else 0.9
            object.__setattr__(self, "target_ess_fraction", default_fraction)

        # Validate target_ess.
        if self.target_ess is not None:
            if self.target_ess <= 0:
                raise ValueError(f"target_ess must be > 0, got {self.target_ess}.")
            if not self.persistent_sampling and self.target_ess > self.n_particles:
                raise ValueError(
                    f"target_ess ({self.target_ess}) > n_particles "
                    f"({self.n_particles}) is not valid when persistent_sampling=False; "
                    "the ESS cannot exceed the number of particles. "
                    "Set persistent_sampling=True or lower target_ess."
                )

        # Validate target_ess_fraction.
        if self.target_ess_fraction is not None:
            if self.target_ess_fraction <= 0:
                raise ValueError(
                    f"target_ess_fraction must be > 0, got {self.target_ess_fraction}."
                )
            if not self.persistent_sampling and self.target_ess_fraction > 1.0:
                raise ValueError(
                    f"target_ess_fraction ({self.target_ess_fraction}) > 1.0 is not valid "
                    "when persistent_sampling=False; the ESS fraction cannot exceed 1. "
                    "Set persistent_sampling=True or use a fraction in (0, 1]."
                )

        # Warn if a fixed temperature ladder is given alongside an ESS target.
        if self.temperature_ladder is not None and (
            "target_ess" in self.model_fields_set
            or "target_ess_fraction" in self.model_fields_set
        ):
            warnings.warn(
                "BlackJAXSMCConfig: ESS target has no effect when "
                "`temperature_ladder` is provided (fixed-ladder mode).",
                UserWarning,
                stacklevel=2,
            )
        return self

    def _resolve_target_ess_fraction(self) -> float:
        """Return the ESS target as a fraction of n_particles."""
        if self.target_ess_fraction is not None:
            return self.target_ess_fraction
        assert self.target_ess is not None
        return self.target_ess / self.n_particles


class LightningConfig(BaseSamplerConfig[Literal["lightning"]]):
    """Differential-evolution nested sampling of a JAX likelihood on the unit cube.

    Each batch replaces n_delete of the n_live points using steps constrained
    moves per replacement. chunk_size limits simultaneous likelihood calls.
    """

    type: Literal["lightning"] = "lightning"
    backend: Literal["jax"] = "jax"
    n_live: int = Field(default=512, strict=True, ge=6, lt=2**31)
    n_delete: int = Field(default=128, strict=True, ge=1, lt=2**31)
    steps: int = Field(default=112, strict=True, ge=1, lt=2**31)
    dlogz: float = Field(default=0.1, strict=True, gt=0)
    max_iter: int = Field(default=1000, strict=True, ge=2, lt=2**31)
    chunk_size: int | None = Field(default=None, strict=True, ge=1)

    @model_validator(mode="after")
    def _check_batches(self) -> Self:
        survivors = self.n_live - self.n_delete
        if survivors < 4 or survivors % 2:
            raise ValueError("n_live - n_delete must be even and at least four")
        if self.n_delete * self.steps >= 2**31:
            raise ValueError("n_delete * steps exceeds the acceptance counter limit")
        if self.chunk_size and (
            self.n_live % self.chunk_size or self.n_delete % self.chunk_size
        ):
            raise ValueError("chunk_size must divide n_live and n_delete")
        return self


SamplerConfig = Annotated[
    Union[
        FlowMCConfig,
        LightningConfig,
        BlackJAXNSAWConfig,
        BlackJAXNSSConfig,
        BlackJAXSwiGConfig,
        BlackJAXSMCConfig,
    ],
    Discriminator("type"),
]
"""Discriminated union of every concrete sampler config."""
