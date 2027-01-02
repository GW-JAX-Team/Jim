"""Host conversion of fixed native bin tables to a local cubic basis."""

from itertools import pairwise

import numpy as np

from jimgw.core.single_event.aligned.limits import WIDTH_RANGE, widths_in_range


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
    ):
        raise ValueError("Fast walks require ten-node banded tables")
    if not widths_in_range(sigmas):
        low, high = WIDTH_RANGE
        raise ValueError(
            f"Fast walks require calibration standard deviations from {low:g} to {high:g}"
        )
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


def compact_exact(table):
    """Pack four local coefficients per frequency and a nodal back-transform.

    Work from the actual cardinal rows so detector-specific nodes, clamped
    edges and the small extrapolation collar retain their original semantics.
    The final twenty rows contain the 10 by 10 inverse collocation matrix.
    """
    rows = np.asarray(table, dtype=np.float64)
    if (
        rows.ndim != 2
        or rows.shape[1] != 10
        or len(rows) < 2
        or not np.isfinite(rows).all()
    ):
        raise ValueError("Invalid dense calibration basis")
    setup = _prior(10, 10, np.ones((2, 10)))
    if setup is None:
        raise ValueError("Unavailable cubic basis transform")
    collocation = setup[0][1:, 1:]
    inverse = np.linalg.inv(collocation)
    local = rows @ collocation
    tolerance = 64 * np.finfo(float).eps
    # Choose the four-column window minimizing the largest omitted
    # coefficient. Even a tiny active term near a knot can matter after
    # the inverse transform, so do not threshold individual columns.
    outside = np.zeros((len(rows), 7))
    outside[:, 1:] = np.maximum.accumulate(np.abs(local[:, :6]), axis=1)
    right = np.maximum.accumulate(np.abs(local[:, 4:][:, ::-1]), axis=1)
    outside[:, :-1] = np.maximum(outside[:, :-1], right[:, ::-1])
    first = np.argmin(outside, axis=1)
    columns = first[:, None] + np.arange(4)
    indices = np.arange(len(rows))[:, None], columns
    weights = local[indices]
    check = np.zeros_like(local)
    check[indices] = weights
    if (
        not np.isfinite(local).all()
        or not np.allclose(rows.sum(axis=1), 1.0, atol=tolerance, rtol=0)
        or not np.allclose(check @ inverse, rows, atol=tolerance, rtol=0)
    ):
        raise ValueError("Calibration basis is not a local cubic")
    return np.vstack((np.column_stack((first, weights)), inverse.reshape(20, 5)))


def tiled_exact(table):
    """Pack shared four-column rows, the nodal inverse and contiguous CUDA tiles.

    Each directory row holds the start, length, first local column and a
    reserved zero. Split at every change of window, including reversals at
    knots. No padded frequency is evaluated.
    """
    packed = compact_exact(table)
    start = packed[:-20, 0]
    edges = np.r_[0, np.flatnonzero(start[1:] != start[:-1]) + 1, len(start)]
    tiles = [
        (offset, min(128, end - offset), start[offset], 0)
        for begin, end in pairwise(edges)
        for offset in range(begin, end, 128)
    ]
    return np.vstack((packed[:-20, 1:], packed[-20:].reshape(25, 4), tiles))
