import logging
from collections.abc import Sequence
from typing import Any, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Key
from ripplegw.interfaces import Waveform

from jimgw._logging import ensure_logger_handler
from jimgw.core.base import LikelihoodBase
from jimgw.core.prior import Prior
from jimgw.core.single_event.blocked_likelihood import (
    _build_rebuild_required_by_block,
    _validate_parameter_blocks,
)
from jimgw.core.single_event.likelihood import SingleEventLikelihood
from jimgw.core.transforms import BijectiveTransform, NtoMTransform
from jimgw.samplers import Sampler, SamplerConfig, build_sampler
from jimgw.typing import FloatLike, FloatScalar

logger = logging.getLogger(__name__)

# Number of prior draws used to verify the posterior at construction time.
# More than half returning NaN is treated as a hard error; any non-zero count
# triggers a warning.
_NAN_TEST_POINTS = 10
_NAN_FAIL_THRESHOLD = 5

# Fixed key used for downsampling in get_samples.
_DOWNSAMPLE_KEY: Key[Array, ""] = jax.random.key(42)


class Jim:
    """Master class for gravitational-wave parameter estimation.

    Wires together a [`LikelihoodBase`][jimgw.core.base.LikelihoodBase], a
    [`Prior`][jimgw.core.prior.Prior], optional parameter transforms, and a
    pluggable JAX [`Sampler`][jimgw.samplers.base.Sampler] selected via a typed
    ``sampler_config`` object.
    """

    likelihood: LikelihoodBase
    prior: Prior
    sample_transforms: Sequence[BijectiveTransform]
    likelihood_transforms: Sequence[NtoMTransform]
    sampling_parameter_names: tuple[str, ...]
    prior_parameter_names: tuple[str, ...]
    likelihood_parameter_names: tuple[str, ...]
    marginalized_parameter_names: tuple[str, ...]
    sampler: Sampler

    def __init__(
        self,
        likelihood: LikelihoodBase,
        prior: Prior,
        sampler_config: SamplerConfig,
        *,
        sample_transforms: Sequence[BijectiveTransform] = (),
        likelihood_transforms: Sequence[NtoMTransform] = (),
        periodic: Optional[list[str] | dict[str, tuple[float, float]]] = None,
        seed: int = 0,
        verbose: bool = False,
    ) -> None:
        """Initialise Jim and build the internal sampler.

        Args:
            likelihood: The likelihood to evaluate.
            prior: The prior distribution.
            sampler_config: Pydantic config selecting and configuring the
                sampler backend (e.g. [`FlowMCConfig`][jimgw.samplers.config.FlowMCConfig]).
            sample_transforms: Bijective transforms applied in the sampling
                space (reversed when retrieving posterior samples).
            likelihood_transforms: Transforms applied to reach the likelihood
                parameter space from the prior parameter space.
            periodic: Periodic sampling-space parameters.  For most samplers,
                pass a ``dict`` mapping parameter name to ``(lo, hi)`` bounds
                (e.g. ``{"phase_c": (0.0, 6.2832)}``). For BlackJAX NS AW
                and Lightning (unit-cube space), pass a ``list`` of parameter
                names (bounds are implicit as ``[0, 1]``).
            seed: Integer random seed. The keys for sampling, the initial
                positions and the posterior check are all derived from it at
                construction time, so `sample` gives the same result
                regardless of any calls made before it.
            verbose: Enable DEBUG-level logging for all ``jimgw`` components.
                At ``False`` (default) INFO-level messages are always shown.
                Pass ``True`` to also see per-step diagnostics and
                backend-specific progress output (e.g. flowMC training loss).
        """
        if sampler_config.type == "flowmc":
            ensure_logger_handler("flowMC", logging.INFO)
        if verbose:
            logging.getLogger("jimgw").setLevel(logging.DEBUG)
            if sampler_config.type == "flowmc":
                logging.getLogger("flowMC").setLevel(logging.DEBUG)

        self.prior_parameter_names = prior.parameter_names
        self.sampling_parameter_names = self.prior_parameter_names
        for transform in sample_transforms:
            self.sampling_parameter_names = transform.propagate_name(
                self.sampling_parameter_names
            )
        self.likelihood_parameter_names = self.prior_parameter_names
        for transform in likelihood_transforms:
            self.likelihood_parameter_names = transform.propagate_name(
                self.likelihood_parameter_names
            )
        if isinstance(likelihood, SingleEventLikelihood):
            self.marginalized_parameter_names = tuple(
                parameter_name
                for flag_name, parameter_name in (
                    ("time_marginalization", "t_c"),
                    ("phase_marginalization", "phase_c"),
                    ("distance_marginalization", "d_L"),
                )
                if getattr(likelihood, flag_name, False)
            )
        else:
            self.marginalized_parameter_names = ()

        self._validate_problem(
            likelihood,
            prior,
            sample_transforms,
            likelihood_transforms,
            sampler_config,
        )
        self._validate_normalized_prior(prior, sampler_config)
        self._setup_problem(
            likelihood,
            prior,
            sample_transforms,
            likelihood_transforms,
            sampler_config,
        )
        # All keys are fixed here, so no later call can change what `sample` does.
        self._sampler_key, self._init_key, self._check_key = jax.random.split(
            jax.random.key(seed), 3
        )
        self._sampler_config = sampler_config

        # Resolve periodic parameter names → dimension indices.
        if periodic:
            names = self.sampling_parameter_names

            unknown = [name for name in periodic if name not in names]
            if unknown:
                raise ValueError(
                    f"Periodic parameter(s) {unknown} not found in "
                    f"sampling parameters {self.sampling_parameter_names}."
                )

            if isinstance(periodic, list):
                # Convert unit-cube names to indices.
                if sampler_config.type not in ("blackjax-ns-aw", "lightning"):
                    raise ValueError(
                        "List-form periodic (names without bounds) is only supported for "
                        "'blackjax-ns-aw' and 'lightning'. For other samplers pass a dict "
                        "mapping parameter names to (lo, hi) bounds, e.g. "
                        '{"phase_c": (0.0, 6.2832)}.'
                    )
                periodic_resolved = [names.index(name) for name in periodic]
            elif isinstance(periodic, dict):
                # dict[str, (lo, hi)] → dict[int, (lo, hi)]
                periodic_resolved = {
                    names.index(name): bounds for name, bounds in periodic.items()
                }
        else:
            periodic_resolved = None

        self.sampler = build_sampler(
            sampler_config,
            n_dims=len(self.sampling_parameter_names),
            log_prior_fn=self._log_prior_fn,
            log_likelihood_fn=self._log_likelihood_fn,
            log_posterior_fn=self._log_posterior_fn,
            periodic=periodic_resolved,
            **self._sampler_backend_kwargs,
        )
        self._verify_posterior()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_problem(
        self,
        likelihood: LikelihoodBase,
        prior: Prior,
        sample_transforms: Sequence[BijectiveTransform],
        likelihood_transforms: Sequence[NtoMTransform],
        sampler_config: SamplerConfig,
    ) -> None:
        """Validate that the prior and likelihood parameter spaces are compatible.

        Args:
            likelihood: The likelihood to evaluate.
            prior: The prior distribution.
            sample_transforms: Bijective transforms from prior space to sampling space.
            likelihood_transforms: Transforms from prior space to likelihood space.
            sampler_config: Configuration for the selected sampler.

        Raises:
            ValueError: If any transform (sample or likelihood) produces a parameter
                that already exists in the current parameter space but is not consumed
                by that same transform; if prior parameters overlap with fixed
                parameters; if analytically marginalized parameters appear in the
                prior, sampling, or likelihood parameter spaces; if prior parameters
                are not consumed by the likelihood; or if the likelihood requires
                parameters not provided by the prior or fixed_parameters.
            TypeError: If a cache-aware sampler is paired with a likelihood that
                does not support waveform caching.
        """
        if sampler_config.type == "blackjax-swig" and not isinstance(
            likelihood, SingleEventLikelihood
        ):
            raise TypeError(
                "The selected cache-aware sampler requires a waveform-cache-capable "
                "single-event likelihood."
            )

        current_sampling_names = self.prior_parameter_names
        for transform in sample_transforms:
            consumed = set(transform.name_mapping[0])
            produced = set(transform.name_mapping[1])
            overwritten = (produced & set(current_sampling_names)) - consumed
            if overwritten:
                raise ValueError(
                    f"Sample transform {transform!r} produces parameter(s) "
                    f"{sorted(overwritten)} that already exist in the parameter "
                    "space but are not consumed by this transform. Remove the "
                    "prior on these parameters or remove the conflicting transform."
                )
            current_sampling_names = transform.propagate_name(current_sampling_names)
        if isinstance(likelihood, SingleEventLikelihood):
            marginalized_names = set(self.marginalized_parameter_names)
            if sampler_config.type == "blackjax-swig":
                _validate_parameter_blocks(
                    sampler_config.blocks,
                    parameter_names=self.sampling_parameter_names,
                )

            current_likelihood_names = self.prior_parameter_names
            for transform in likelihood_transforms:
                consumed = set(transform.name_mapping[0])
                produced = set(transform.name_mapping[1])
                overwritten = (produced & set(current_likelihood_names)) - consumed
                if overwritten:
                    raise ValueError(
                        f"Likelihood transform {transform!r} produces parameter(s) "
                        f"{sorted(overwritten)} that already exist in the parameter "
                        "space but are not consumed by this transform. Remove the "
                        "prior on these parameters or remove the conflicting transform."
                    )
                current_likelihood_names = transform.propagate_name(
                    current_likelihood_names
                )

            invalid_marginalized_names = sorted(
                marginalized_names
                & (
                    set(self.prior_parameter_names)
                    | set(self.sampling_parameter_names)
                    | set(self.likelihood_parameter_names)
                )
            )
            if invalid_marginalized_names:
                raise ValueError(
                    f"Marginalized parameter(s) {invalid_marginalized_names} "
                    "must not appear in the prior, sampling, or likelihood "
                    "parameter spaces."
                )

            if likelihood.fixed_parameters:
                overlap = set(self.likelihood_parameter_names) & set(
                    likelihood.fixed_parameters.keys()
                )
                if overlap:
                    raise ValueError(
                        f"Prior defines parameter(s) {sorted(overlap)} that are "
                        "also in fixed_parameters. Either remove them from the prior "
                        "or from fixed_parameters."
                    )

            # Waveforms that publish a `parameter_names` attribute can be
            # cross-checked against the prior.
            wf_param_names = getattr(likelihood.waveform, "parameter_names", None)
            if isinstance(likelihood.waveform, Waveform) and wf_param_names is not None:
                consumed: set[str] = set(wf_param_names)
                consumed |= {"ra", "dec", "psi", "t_c"}
                consumed -= marginalized_names

                fixed = set(likelihood.fixed_parameters or {})
                provided = set(self.likelihood_parameter_names) | fixed

                # Trace the consumed names back through the likelihood transforms.
                needed = consumed - fixed
                for transform in reversed(likelihood_transforms):
                    inputs, outputs = transform.name_mapping
                    if needed & set(outputs):
                        needed = (needed - set(outputs)) | set(inputs)
                        needed |= set(getattr(transform, "conditional_names", ()))
                unused = sorted(
                    (set(self.prior_parameter_names) - needed) | (fixed - consumed)
                )
                if unused:
                    raise ValueError(
                        f"Parameter(s) {unused} in the prior or fixed_parameters are "
                        f"not consumed by the likelihood, which uses {sorted(consumed)}. "
                        "Remove them or add appropriate likelihood_transforms."
                    )
                missing = consumed - provided
                if missing:
                    raise ValueError(
                        f"Likelihood requires parameter(s) {sorted(missing)} that are "
                        "not provided by the prior or fixed_parameters. Add them to "
                        "the prior or to fixed_parameters."
                    )

    def _setup_problem(
        self,
        likelihood: LikelihoodBase,
        prior: Prior,
        sample_transforms: Sequence[BijectiveTransform],
        likelihood_transforms: Sequence[NtoMTransform],
        sampler_config: SamplerConfig,
    ) -> None:
        """Wire together the likelihood, prior, and transforms.

        Constructs ``_log_prior_fn``, ``_log_likelihood_fn``, and
        ``_log_posterior_fn`` — flat-array callables used by the sampler.
        Validation is performed separately by ``_validate_problem`` before this
        method is called.

        Args:
            likelihood: The likelihood to evaluate.
            prior: The prior distribution.
            sample_transforms: Bijective transforms from prior space to sampling space.
            likelihood_transforms: Transforms from prior space to likelihood space.
            sampler_config: Configuration for the selected sampler.
        """
        self.likelihood = likelihood
        self.prior = prior
        self.sample_transforms = sample_transforms
        self.likelihood_transforms = likelihood_transforms

        if not sample_transforms:
            logger.info(
                "No sample transforms provided. Using prior parameters as sampling parameters."
            )
        else:
            logger.info("Using sample transforms.")
            logger.debug(f"Sampling parameter names = {self.sampling_parameter_names}")

        if not likelihood_transforms:
            logger.info(
                "No likelihood transforms provided. Using prior parameters as likelihood parameters."
            )
        else:
            logger.debug(
                f"Using {len(likelihood_transforms)} likelihood transform(s): {[type(t).__name__ for t in likelihood_transforms]}"
            )

        # Build sampling-space callables. These operate on flat arrays of shape
        # (n_dims,) and are injected into the sampler.
        names = self.sampling_parameter_names

        def _sampling_array_to_likelihood_parameters(
            arr: Float[Array, " n_dims"],
        ) -> dict[str, FloatLike]:
            named: dict[str, FloatLike] = dict(zip(names, arr, strict=True))
            for transform in reversed(sample_transforms):
                named, _ = transform.inverse(named)
            for transform in likelihood_transforms:
                named = transform.forward(named)
            return named

        def _log_prior_fn(arr: Float[Array, " n_dims"]) -> FloatScalar:
            named = dict(zip(names, arr, strict=True))
            jac: FloatScalar = jnp.zeros(())
            for transform in reversed(sample_transforms):
                named, j = transform.inverse(named)
                jac += j
            return prior.log_prob(named) + jac

        def _log_likelihood_fn(arr: Float[Array, " n_dims"]) -> FloatScalar:
            named = _sampling_array_to_likelihood_parameters(arr)
            return likelihood.evaluate(named)

        def _log_posterior_fn(arr: Float[Array, " n_dims"]) -> FloatScalar:
            named = dict(zip(names, arr, strict=True))
            jac: FloatScalar = jnp.zeros(())
            for transform in reversed(sample_transforms):
                named, j = transform.inverse(named)
                jac = jac + j
            log_prior = prior.log_prob(named) + jac
            for transform in likelihood_transforms:
                named = transform.forward(named)
            return likelihood.evaluate(named) + log_prior

        self._log_prior_fn = _log_prior_fn
        self._log_likelihood_fn = _log_likelihood_fn
        self._log_posterior_fn = _log_posterior_fn
        self._sampler_backend_kwargs: dict[str, Any] = {}

        if sampler_config.type == "blackjax-swig":
            # `_validate_problem` has already established the waveform-cache API.
            assert isinstance(likelihood, SingleEventLikelihood)
            self._rebuild_required_by_block = _build_rebuild_required_by_block(
                likelihood,
                sampler_config.blocks,
                parameter_names=self.sampling_parameter_names,
                sample_transforms=sample_transforms,
                likelihood_transforms=likelihood_transforms,
            )

            def build_cache(position):
                return likelihood.generate_waveform(
                    _sampling_array_to_likelihood_parameters(position)
                )

            def log_likelihood_from_cache_fn(position, cache):
                return likelihood.evaluate_from_waveform(
                    _sampling_array_to_likelihood_parameters(position), cache
                )

            self._sampler_backend_kwargs = {
                "rebuild_required_by_block": self._rebuild_required_by_block,
                "build_cache": build_cache,
                "log_likelihood_from_cache_fn": log_likelihood_from_cache_fn,
            }

    def _verify_posterior(self) -> None:
        """Draw test points from the prior and verify the posterior is not mostly NaN.

        Raises:
            ValueError: If more than ``_NAN_FAIL_THRESHOLD`` out of
                ``_NAN_TEST_POINTS`` test points return NaN posterior values.
        """
        check_positions = self._draw_initial_positions(
            self._check_key, _NAN_TEST_POINTS
        )
        log_posteriors = jax.vmap(self._log_posterior_fn)(check_positions)
        n_nan = int(jnp.sum(jnp.isnan(log_posteriors)))
        if n_nan > _NAN_FAIL_THRESHOLD:
            raise ValueError(
                f"The posterior returned NaN for {n_nan}/{_NAN_TEST_POINTS} test "
                "points sampled from the prior. Check your likelihood and "
                "transforms for correctness."
            )
        elif n_nan > 0:
            logger.warning(
                "%d/%d test points sampled from the prior returned NaN posterior "
                "values. This may indicate issues at the boundaries of your prior.",
                n_nan,
                _NAN_TEST_POINTS,
            )

    def _validate_normalized_prior(
        self, prior: Prior, sampler_config: SamplerConfig
    ) -> None:
        """Raise if a normalization-requiring sampler is paired with an unnormalized prior.

        Args:
            prior: The prior to check.
            sampler_config: The sampler configuration to check against.

        Raises:
            ValueError: If an evidence-computing sampler is paired with an
                unnormalized prior.
        """
        if (
            sampler_config.type
            in ("blackjax-nss", "blackjax-swig", "blackjax-smc", "lightning")
            and not prior.is_normalized
        ):
            raise ValueError(
                f"{type(sampler_config).__name__} computes Bayesian evidence and "
                "therefore requires a normalized prior (∫ exp(log_prob(x)) dx = 1). "
                "If your custom prior is normalized, override the is_normalized "
                "property to return True."
            )

    def _draw_initial_positions(
        self, key: Key[Array, ""], n: int
    ) -> Float[Array, "n n_dims"]:
        """Sample ``n`` initial positions from the prior in sampling space.

        Args:
            key: JAX PRNG key.
            n: Number of positions to draw.

        Returns:
            Array of shape ``(n, n_dims)`` in sampling space.

        Raises:
            ValueError: If any drawn position contains non-finite values.
        """
        initial = self.prior.sample(key, n)
        for transform in self.sample_transforms:
            initial = jax.vmap(transform.forward)(initial)
        arr = jnp.array([initial[name] for name in self.sampling_parameter_names]).T
        if not jnp.all(jnp.isfinite(arr)):
            raise ValueError(
                "Initial positions contain non-finite values (NaN or inf). "
                "Check your priors and transforms for validity."
            )
        return arr

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_name(self, x: Float[Array, " n_dims"]) -> dict[str, FloatScalar]:
        """Convert a flat sampling-space array to a named dict."""
        return dict(zip(self.sampling_parameter_names, x, strict=True))

    def evaluate_prior(self, params: Float[Array, " n_dims"]) -> FloatLike:
        """Log-prior in the sampling space (with Jacobian corrections from sample_transforms)."""
        return self._log_prior_fn(params)

    def evaluate_posterior(self, params: Float[Array, " n_dims"]) -> FloatLike:
        """Log-posterior in the sampling space."""
        return self._log_posterior_fn(params)

    def sample_initial_positions(
        self,
        n_points: int,
        rng_key: Key[Array, ""],
    ) -> Float[Array, "n_points n_dims"]:
        """Draw ``n_points`` initial positions from the prior in sampling space.

        Args:
            n_points: Number of positions to draw.
            rng_key: JAX PRNG key.

        Returns:
            Array of shape ``(n_points, n_dims)`` in sampling space.
        """
        return self._draw_initial_positions(rng_key, n_points)

    def sample(
        self,
        initial_position: Optional[Float[Array, "n_chains n_dims"]] = None,
    ) -> None:
        """Run the sampler.

        Every key comes from ``seed`` at construction time, so the result does
        not depend on any call made before this one. Calling it again on the
        same ``Jim`` replays the run.

        Args:
            initial_position: Starting positions in sampling space, or
                ``None`` (default) to draw them from the prior. The
                expected shape depends on the backend:

                - flowMC: ``(n_chains, n_dims)`` or ``(n_dims,)`` (broadcast
                  to all chains).
                - BlackJAX NS AW / NSS and Lightning: exactly ``(n_live, n_dims)``.
                - BlackJAX SMC: exactly ``(n_particles, n_dims)``.

                The concrete sampler validates the shape and raises
                ``ValueError`` on mismatch.
        """
        if initial_position is None:
            cfg = self._sampler_config
            counts = {
                attr: getattr(cfg, attr)
                for attr in ("n_chains", "n_live", "n_particles")
                if hasattr(cfg, attr)
            }
            if len(counts) != 1:
                raise TypeError(
                    f"Cannot determine number of initial positions from "
                    f"{type(cfg).__name__}: expected exactly one of n_chains, "
                    f"n_live, n_particles, found {list(counts)}"
                )
            n = next(iter(counts.values()))
            initial_position = self._draw_initial_positions(self._init_key, n)
        self.sampler.sample(self._sampler_key, initial_position)

    def get_samples(
        self,
        n_samples: int = 0,
    ) -> dict[str, np.ndarray]:
        """Retrieve posterior samples in prior space, optionally downsampled.

        Calls [`Sampler.get_samples`][jimgw.samplers.base.Sampler.get_samples] on the
        underlying sampler, which returns equally-weighted posterior samples.
        Pass ``n_samples`` to further downsample.

        Args:
            n_samples: Target number of samples.  If 0 (default) returns all
            available samples, otherwise downsample uniformly without replacement.

        Returns:
            Dict mapping prior parameter names to 1-D numpy arrays in prior
            space, plus an extra item containing the log-likelihood values.
        """
        result = self.sampler.get_samples()
        sample_array = result["samples"]  # (n, n_dims) in sampling space
        log_likelihood = result["log_likelihood"]  # (n,)
        n_available = sample_array.shape[0]

        if n_samples > 0:
            if n_samples > n_available:
                logger.warning(
                    "Requested %d samples but only %d available. Returning all available samples.",
                    n_samples,
                    n_available,
                )
                n_samples = n_available
            if n_samples < n_available:
                indices = np.array(
                    jax.random.choice(
                        _DOWNSAMPLE_KEY, n_available, shape=(n_samples,), replace=False
                    )
                )
                sample_array = sample_array[indices]
                log_likelihood = log_likelihood[indices]

        # Backward-transform from sampling space to prior space and add names.
        named = jax.vmap(self.add_name)(jnp.array(sample_array))
        for transform in reversed(self.sample_transforms):
            named = jax.vmap(transform.backward)(named)
        out = {k: np.array(named[k]) for k in self.prior_parameter_names}
        out["log_likelihood"] = np.asarray(log_likelihood)
        return out

    def get_diagnostics(self) -> dict[str, Any]:
        """Return run-level diagnostics from the most recent `sample` call.

        Returns:
            Plain dict of backend-specific diagnostics.
        """
        return self.sampler.get_diagnostics()
