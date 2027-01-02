"""Diagnostic phase quadrature for the aligned linear calibration model.

The calibration perturbation multiplies each complex match by
1 + amplitude - i * phase and each power by its squared modulus.
Integrate the independent Gaussian nodes at fixed orbital phase, without
a shift cutoff. This linear model does not include nonlinear calibration.
"""

import jax.numpy as jnp
from jax.scipy.linalg import solve_triangular
from jax.scipy.special import logsumexp


def phase_terms(matches, powers, bases, sigmas):
    """Return a quadratic form in (1, cos(2 phi), sin(2 phi)) for the network.

    The first index of each detector's prior widths is its first amplitude
    node. All phase widths for that detector follow its amplitude widths.
    Work in standardized coordinates so zero widths are well defined.
    """
    if not matches or sigmas.ndim != 1:
        raise ValueError("Expected detectors and a vector of node widths")
    offset = 0
    terms = jnp.zeros((3, 3), dtype=sigmas.dtype)
    for z, h, b in zip(matches, powers, bases, strict=True):
        if (
            z.ndim != 1
            or not z.size
            or h.shape != z.shape
            or b.ndim != 2
            or b.shape[0] != z.size
            or not b.shape[1]
        ):
            raise ValueError("Invalid detector dimensions")
        n = b.shape[1]
        if offset + 2 * n > sigmas.size:
            raise ValueError("Missing node widths")
        dz = b.T @ z
        dh = b.T @ h
        gram = b.T @ (h[:, None] * b)
        total = z.sum()
        terms = terms.at[0].add(jnp.stack((-h.sum() / 2, total.real, -total.imag)))
        for response, linear in ((dz, dh), (-1j * dz, jnp.zeros_like(dh))):
            widths = sigmas[offset : offset + n]
            offset += n
            precision = (
                jnp.eye(n, dtype=h.dtype) + widths[:, None] * gram * widths[None, :]
            )
            chol = jnp.linalg.cholesky(precision)
            # Solve only the three coefficients of the phase-dependent score.
            rhs = widths[:, None] * jnp.stack(
                (-linear, response.real, -response.imag), axis=1
            )
            solved = solve_triangular(chol, rhs, lower=True)
            terms = terms + 0.5 * (solved.T @ solved)
            terms = terms.at[0, 0].add(-jnp.log(jnp.diag(chol)).sum())
    if offset != sigmas.size:
        raise ValueError("Unused node widths")
    return (terms + terms.T) / 2


def log_average(terms, angles):
    """Average over a single shared doubled orbital phase in log space."""
    if terms.shape != (3, 3) or type(angles) is not int or angles < 1:
        raise ValueError("Expected a 3 by 3 matrix and a positive angle count")
    theta = jnp.arange(angles, dtype=terms.dtype) * (2 * jnp.pi / angles)
    q = jnp.stack((jnp.ones_like(theta), jnp.cos(theta), jnp.sin(theta)))
    return logsumexp(jnp.sum(q * (terms @ q), axis=0)) - jnp.log(
        jnp.asarray(angles, dtype=terms.dtype)
    )


def network_terms(model, x):
    """Project a physical point on the dense grid already corrected at the prior mean."""
    from .proposals import products

    band = model.band
    if band is None or model.product_kernel is not None:
        raise ValueError("Expected a dense band without a native product kernel")
    waves = band.project(model.point(x), band.grid)
    pairs = [
        products(wave, data, weight, mixed=False)
        for wave, data, weight in zip(waves, band.data, band.weights, strict=True)
    ]
    if not pairs:
        raise ValueError("Missing detector data")
    matches, powers = zip(*pairs, strict=True)
    return phase_terms(matches, powers, band.basis, band.sigmas)
