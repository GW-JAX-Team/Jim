"""Lightning nested sampling for a scalar likelihood in unit-cube coordinates."""

from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import random

from jimgw.samplers.base import Sampler
from jimgw.samplers.config import LightningConfig
from jimgw.samplers.lightning import engine
from jimgw.samplers.periodic import to_unit_cube_stepper
from jimgw.samplers.unit_cube import validate_unit_cube_prior

# Log likelihood that stands for -inf in the live points. Its exponential is zero.
_ZERO_LIKELIHOOD = -1e300


class LightningSampler(Sampler):
    """Sample a JAX likelihood with differential-evolution replacement walks.

    Supply a normalized uniform prior on the unit cube and live points
    drawn from it. Periodic dimensions wrap at the edges of the cube.
    """

    _config: LightningConfig

    def __init__(
        self,
        *,
        n_dims: int,
        log_prior_fn: Callable,
        log_likelihood_fn: Callable,
        log_posterior_fn: Callable,
        config: LightningConfig,
        periodic: list[int] | None = None,
    ):
        super().__init__(
            n_dims=n_dims,
            log_prior_fn=log_prior_fn,
            log_likelihood_fn=log_likelihood_fn,
            log_posterior_fn=log_posterior_fn,
            config=config,
        )
        if not jax.config.x64_enabled:
            raise ValueError("Enable JAX x64 for Lightning")
        if periodic is not None and not isinstance(periodic, list):
            raise ValueError("Lightning expects a list of periodic unit-cube indices")
        self._stepper = to_unit_cube_stepper(periodic, n_dims) if periodic else None
        validate_unit_cube_prior(n_dims, log_prior_fn, periodic)

    @property
    def sampler_name(self) -> str:
        """Return the sampler name."""
        return "lightning"

    def _evaluate(self, points):
        def score(point):
            value = jnp.asarray(self._log_likelihood_fn(point))
            if value.shape or not jnp.issubdtype(value.dtype, jnp.floating):
                raise ValueError("Expected a scalar real log likelihood")
            return value.astype(jnp.float64)

        chunk = self._config.chunk_size
        if chunk is None:
            return jax.vmap(score)(points)
        blocks = points.reshape(-1, chunk, self.n_dims)
        return jax.lax.map(jax.vmap(score), blocks).reshape(-1)

    def _sample(self, rng_key, initial_position):
        self._sampled = False
        cfg = self._config
        points = np.asarray(initial_position)
        if (
            points.shape != (cfg.n_live, self.n_dims)
            or points.dtype.kind != "f"
            or not np.all((points > 0) & (points < 1))
        ):
            raise ValueError(
                f"initial_position must be a floating array of shape "
                f"({cfg.n_live}, {self.n_dims}) strictly inside the unit cube"
            )
        points = points.astype(np.float64, copy=False)
        levels = jax.jit(self._evaluate)(points)
        first = np.asarray(levels)
        if not (first < np.inf).all() or not np.isfinite(first).any():
            raise ValueError(
                "Lightning requires initial log likelihoods that are finite or -inf, and one "
                "that is finite"
            )
        # Zero likelihood takes the smallest level. The level has to be finite for the stopping rule.
        levels = jnp.maximum(levels, _ZERO_LIKELIHOOD)
        post_key, walk_key = random.split(rng_key)
        counts = np.full(cfg.max_iter, cfg.steps, dtype=np.int32)
        run = engine.kernel(
            self._evaluate,
            cfg.n_live,
            cfg.n_delete,
            cfg.max_iter,
            cfg.dlogz,
            paired=True,
            move_walk=partial(engine.walk, stepper=self._stepper),
        )
        state = run(walk_key, points, levels, counts, np.ones(cfg.max_iter))
        rng = np.random.default_rng(np.asarray(random.key_data(post_key)))
        self._posterior = engine.summarize(
            state,
            np.zeros(self.n_dims),
            np.ones(self.n_dims),
            counts,
            hits=cfg.n_live,
            trials=cfg.n_live,
            rng=rng,
            paired=True,
            whole_stage=False,
            dlogz=cfg.dlogz,
        )
        weights = self._posterior.weights
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        positions = (np.arange(len(weights)) + rng.random()) / len(weights)
        positions = np.minimum(positions, np.nextafter(1.0, 0.0))
        self._indices = np.searchsorted(cdf, positions, side="right")
        rng.shuffle(self._indices)

    def get_samples(self) -> dict[str, np.ndarray]:
        """Return equal-weight draws and their corresponding log likelihoods."""
        if not self._sampled:
            raise RuntimeError("get_samples() called before sample()")
        return {
            "samples": self._posterior.points[self._indices],
            "log_likelihood": self._posterior.log_density[self._indices],
        }

    def _get_diagnostics(self):
        p = self._posterior
        return {
            "log_Z": p.log_evidence,
            "log_Z_error": p.error,
            "remaining_dlogz": p.remaining_dlogz,
            "n_iterations": len(p.accepted),
            "n_accept_history": p.accepted,
            "n_likelihood_evaluations": self._config.n_live + int(p.attempts.sum()),
            "ess": p.ess,
        }
