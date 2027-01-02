"""Prior validation for nested samplers with uniform unit-cube coordinates."""

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp


def validate_unit_cube_prior(
    n: int, log_prior_fn: Callable, periodic: Sequence[int] | None = None
) -> None:
    """Raise ValueError if log_prior_fn is not the normalized uniform on [0, 1]^n_dims.

    Args:
        n: Number of dimensions.
        log_prior_fn: Log prior density of one point.
        periodic: Dimensions that the sampler wraps. Their prior may also repeat
            outside [0, 1], as that of an angle does.
    """
    # Use interior points only (avoid 0.0 and 1.0 boundaries)
    diag_vs = jnp.linspace(0.0 + 1e-3, 1.0 - 1e-3, 5)
    diag_pts = jnp.stack([jnp.full(n, v) for v in diag_vs])
    random_pts = jax.random.uniform(jax.random.key(123), (5, n))
    # Clip random_pts to avoid exact 0.0 and 1.0 boundaries
    random_pts = jnp.clip(random_pts, 0.0 + 1e-3, 1.0 - 1e-3)
    in_support = jnp.concatenate([diag_pts, random_pts], axis=0)
    # Probe one coordinate at a time so an unbounded dimension cannot hide
    # behind a valid support check on another coordinate.
    offsets = (0.5 + 1e-3) * jnp.eye(n)
    out_support = jnp.concatenate((0.5 - offsets, 0.5 + offsets))

    log_prior_vmap = jax.vmap(log_prior_fn)
    lp_in = log_prior_vmap(in_support)
    lp_out = log_prior_vmap(out_support)

    if lp_in.shape != (len(in_support),):
        raise ValueError("log_prior_fn must return a scalar log prior")
    if not jnp.allclose(lp_in, jnp.zeros_like(lp_in)):
        raise ValueError(
            "log_prior_fn must return 0.0 for all points in [0, 1]^n_dims. "
        )
    wraps = jnp.zeros(n, dtype=bool).at[jnp.array(periodic or [], dtype=int)].set(True)
    repeats = jnp.tile(wraps, 2) & jnp.isclose(lp_out, 0.0)
    if not jnp.all(jnp.isnan(lp_out) | jnp.isneginf(lp_out) | repeats):
        raise ValueError(
            "log_prior_fn must return -inf for all points outside [0, 1]^n_dims. "
        )
