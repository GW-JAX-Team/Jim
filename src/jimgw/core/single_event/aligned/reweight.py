"""Dense posterior correction for aligned binned nested sampling."""

from dataclasses import dataclass, replace

import jax
import numpy as np
from scipy.special import logsumexp

from jimgw.core import nested


@dataclass(frozen=True)
class Correction:
    """Distinct physical rows resampled from the final stage with replacement.

    The normalized weights already include multiplicity. The Kish fraction
    is relative to all draws. The evidence error adds the conditional
    reweighting error and nested sampling error in quadrature.
    """

    index: np.ndarray
    count: np.ndarray
    points: np.ndarray
    binned: np.ndarray
    dense: np.ndarray
    weights: np.ndarray
    ess_fraction: float
    log_mean_weight: float
    log_mean_weight_error: float
    log_evidence: float
    error: float
    batch: int


def correct(posterior: nested.Posterior, prior, exact, *, seed, draws=5000, batch=4):
    """Rescore selected rows in bounded batches, preserving the original evidence.

    With batch="draws", pass all distinct rows in one array padded to
    the requested number of draws. The exact scorer must accept a second
    argument (the int32 active count) and return NaN in every unused slot.

    Both callbacks take batches in physical coordinates. The stored density
    includes the physical prior, which cancels in the likelihood ratio.
    Use the original event seed, independent of the last stage's subkey.
    """
    counted = type(batch) is str and batch == "draws"
    if counted:
        batch = draws
    if type(draws) is not int or draws < 2 or type(batch) is not int or batch < 1:
        raise ValueError("Invalid draw or batch count")
    if counted and draws > 65535:
        raise ValueError("Active correction exceeds the CUDA row limit")
    w = np.asarray(posterior.weights, dtype=float)
    if (
        w.ndim != 1
        or not w.size
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or not np.isclose(w.sum(), 1, atol=0, rtol=1e-10)
        or posterior.points.ndim != 2
        or len(posterior.points) != w.size
        or posterior.log_density.shape != w.shape
        or not np.isfinite(posterior.log_evidence)
        or not np.isfinite(posterior.error)
        or posterior.error < 0
    ):
        raise ValueError("Invalid binned posterior")
    picks = np.random.default_rng(seed).choice(w.size, draws, p=w / w.sum())
    index, count = np.unique(picks, return_counts=True)
    x = posterior.points[index]
    if not np.isfinite(x).all():
        raise ValueError("Invalid physical draw")
    lp = np.asarray(prior(x), dtype=float)
    if lp.shape != index.shape or not np.isfinite(lp).all():
        raise ValueError("Invalid sampled prior")
    approx = posterior.log_density[index] - lp
    if not np.isfinite(approx).all():
        raise ValueError("Invalid binned likelihood")
    dense = np.empty(index.size)
    for start in range(0, index.size, batch):
        block = x[start : start + batch]
        padded = np.pad(block, ((0, batch - len(block)), (0, 0)), mode="edge")
        if counted:
            score = np.asarray(exact(padded, np.int32(len(block))))
            if score.shape != (batch,) or not np.isnan(score[len(block) :]).all():
                raise ValueError("Invalid inactive dense likelihood rows")
        else:
            score = np.asarray(exact(padded))
        if score.shape != (batch,) or not np.isfinite(score[: len(block)]).all():
            raise ValueError("Invalid dense likelihood")
        dense[start : start + len(block)] = score[: len(block)]

    delta = dense - approx
    norm = logsumexp(delta, b=count)
    shift = float(norm - np.log(draws))
    weights = np.exp(delta - norm) * count
    if not np.isfinite(shift) or not np.isclose(weights.sum(), 1, atol=0, rtol=1e-10):
        raise ValueError("Invalid importance weights")
    # Expand only scalar weights, never the costly waveform arrays.
    ratios = np.repeat(weights / count, count) * draws
    retention = float(draws / (ratios @ ratios))
    uncertainty = float(ratios.std(ddof=1) / np.sqrt(draws))
    return Correction(
        index,
        count,
        x,
        approx,
        dense,
        weights,
        retention,
        shift,
        uncertainty,
        float(posterior.log_evidence + shift),
        float(np.hypot(posterior.error, uncertainty)),
        batch,
    )


def unit_walk(sample, density, bounds, **kwargs):
    """Keep proposals and scores in float32 and expand the box in float64.

    Use the float32 random generator’s native unit resolution. Expanding after promotion avoids rounding narrow mass
    intervals to the precision of the much larger absolute mass.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable double precision for physical coordinates")
    lo, hi = np.asarray(bounds, dtype=float).T
    width = hi - lo
    if not np.isfinite(width).all() or np.any(width <= 0):
        raise ValueError("Invalid transformed box")
    volume = float(np.log(width).sum())

    def score(u):
        return density(lo + width * u.astype(jax.numpy.float64)) + volume

    result = sample(
        score,
        np.column_stack([np.zeros_like(lo), np.ones_like(lo)]),
        paired=True,
        precision="single",
        resolution=np.full_like(lo, np.finfo(np.float32).eps),
        **kwargs,
    )
    return replace(
        result,
        points=lo + width * result.points.astype(float),
        log_density=result.log_density.astype(float) - volume,
    )
