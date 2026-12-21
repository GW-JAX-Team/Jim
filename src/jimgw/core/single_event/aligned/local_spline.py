"""Host conversion of fixed native bin tables to a local cubic basis."""

import numpy as np


def _prior(nodes, size, sigma):
    from scipy.interpolate import BSpline

    # Jim uses not-a-knot cubic interpolation on equally spaced log nodes.
    # A maps local coefficients to the original node values.
    knots = np.r_[np.zeros(4), np.arange(2, nodes - 2), np.full(4, nodes - 1)]
    a = BSpline(knots, np.eye(nodes), 3)(np.arange(nodes))
    transform = np.eye(nodes + 1)
    transform[1:, 1:] = a
    # Embed smaller detectors with independent, unobserved unit priors.
    prior = np.zeros((2, size, 10))
    for block, scales in zip(prior, sigma, strict=True):
        mapping = np.eye(size)
        mapping[:nodes, :nodes] = a / scales[:, None]
        precision = mapping.T @ mapping
        sign, logdet = np.linalg.slogdet(mapping)
        if (
            sign == 0
            or np.triu(precision, 4).any()
            or np.triu(mapping, 3).any()
            or np.tril(mapping, -3).any()
        ):
            return None
        for d in range(4):
            block[: size - d, d] = precision.diagonal(d)
        for d in range(-2, 3):
            block[max(0, -d) : size - max(0, d), 6 + d] = mapping.diagonal(d)
        block[0, 9] = logdet
    return (transform, prior) if np.isfinite(prior).all() else None


def _gram(table, transform):
    # The first column is the constant mode. Only the spline submatrix
    # is banded. Refuse nonlocal moments instead of silently truncating.
    n = len(transform)
    i, j = np.triu_indices(n)
    dense = np.empty((len(table), n, n))
    dense[:, i, j] = dense[:, j, i] = np.asarray(table)
    local = transform.T @ dense @ transform
    dropped = (i > 0) & (j - i > 3)
    scale = np.max(np.abs(dense[:, 1:, 1:]), axis=(1, 2))
    if not np.isfinite(local).all() or np.any(
        np.abs(local[:, i[dropped], j[dropped]])
        > (64 * n * np.finfo(float).eps * scale)[:, None]
    ):
        return None
    packed = local[:, i, j]
    packed[:, dropped] = 0
    return packed


def fast_prior(band):
    """Pack the ten-node calibration priors used by the fast walk."""
    sites = len(band.basis)
    sigmas = np.asarray(band.sigmas)
    if (
        sites not in (2, 3)
        or any(b.shape != (len(band.grid), 10) for b in band.basis)
        or sigmas.shape != (20 * sites,)
        or not np.isfinite(sigmas).all()
        or np.any(sigmas <= 0)
    ):
        raise ValueError("Fast walks require ten-node banded tables")
    metadata = []
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for pair in sigmas.reshape(sites, 2, 10):
            setup = _prior(10, 10, pair)
            if setup is None:
                raise ValueError("Invalid fast calibration prior")
            metadata.append(setup[1].reshape(20, 10))
        packed = np.asarray(metadata, dtype=np.float32)
    if not np.isfinite(packed).all():
        raise ValueError("Nonfinite fast calibration prior")
    return packed


def convert(tables, sigmas):
    """Return local tables and prior metadata, or None for dense fallback."""
    size = max(m.shape[1] for m, _, _ in tables) - 1
    sigmas = np.asarray(sigmas)
    if size < 5 or not np.isfinite(sigmas).all() or np.any(sigmas <= 0):
        return None
    result, metadata = [], []
    offset = 0
    for m, d, c in tables:
        n = m.shape[1] - 1
        if n < 4:
            return None
        pair = sigmas[offset : offset + 2 * n].reshape(2, n)
        offset += 2 * n
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            setup = _prior(n, size, pair)
        if setup is None:
            return None
        transform, prior = setup
        diag, cross = _gram(d, transform), _gram(c, transform)
        match = np.asarray(m) @ transform
        if diag is None or cross is None or not np.isfinite(match).all():
            return None
        result.append((match, diag, cross))
        metadata.append(prior.reshape(20, size))
    return result, np.stack(metadata)
