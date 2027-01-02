"""Compiled differential-evolution nested sampling over a rectangular integration domain."""

import math
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random

from jimgw.samplers.lightning import engine

IterationLimitError = engine.IterationLimitError
Posterior = engine.Posterior
SamplerState = engine.SamplerState
_displacement = engine.displacement
_integrate = engine.integrate


@dataclass(frozen=True)
class Stage:
    """Change move count and scale at a zero-based batch boundary."""

    start: int
    steps: int
    scale: float = 1.0


def _schedule(stages, limit):
    if not stages or stages[0].start != 0:
        raise ValueError("Schedule must start at zero")
    counts = np.zeros(limit, np.int32)
    scales = np.ones(limit)
    last = -1
    for stage in stages:
        if (
            type(stage.start) is not int
            or not last < stage.start < limit
            or type(stage.steps) is not int
            or not 0 < stage.steps < 2**31
            or type(stage.scale) not in (int, float)
            or not math.isfinite(stage.scale)
            or stage.scale <= 0
        ):
            raise ValueError("Invalid stage")
        counts[stage.start :] = stage.steps
        scales[stage.start :] = stage.scale
        last = stage.start
    return counts, scales


def _walk(*args, transition_kernel=None, **kwargs):
    if transition_kernel is None:
        return engine.walk(*args, **kwargs)
    from .single_event.aligned.native import Walk

    if isinstance(transition_kernel, Walk):
        return engine.walk(*args, native_walk=transition_kernel.run, **kwargs)
    from .single_event.fused import transition

    return engine.walk(
        *args, transition=partial(transition, kernel=transition_kernel), **kwargs
    )


def _kernel(
    evaluate,
    n,
    k,
    limit,
    tolerance,
    trace=False,
    *,
    slice_limit=None,
    paired=False,
    transition_kernel=None,
):
    if slice_limit is not None and not trace:
        raise ValueError("Coordinate diagnostic requires trace")

    if paired and (n - k) % 2:
        raise ValueError("Rank pairing needs an even survivor count")

    if transition_kernel is not None:
        from .single_event.aligned.native import Walk

        if isinstance(transition_kernel, Walk) and transition_kernel.whole_stage:
            if not paired or slice_limit is not None:
                raise ValueError(
                    "Native stage requires paired sampling without slice refresh"
                )
            return transition_kernel.stage(n, k, limit, tolerance, trace)

    update = None
    if slice_limit is not None:
        from .slice_refresh import refresh

        update = partial(refresh, limit=slice_limit)
    return engine.kernel(
        evaluate,
        n,
        k,
        limit,
        tolerance,
        trace,
        paired=paired,
        refresh=update,
        move_walk=partial(_walk, transition_kernel=transition_kernel),
    )


def initial_batch(initial, index, n_live, dimension, dtype):
    """Draw the entire proposal array before any memory-bounded scoring."""
    return random.uniform(
        random.fold_in(initial, index), (4 * n_live, dimension), dtype
    )


def invalid_initial(values):
    """Distinguish a failed calculation from excluded prior support."""
    return np.isnan(values) | np.isposinf(values)


def batch_scorer(log_density, lo, width, dtype):
    """Evaluate the physical density on unit-box proposals."""

    def score(u):
        value = jnp.asarray(log_density(lo + width * u))
        if value.shape or not jnp.issubdtype(value.dtype, jnp.floating):
            raise ValueError("Expected scalar real log density")
        return value.astype(dtype)

    return jax.vmap(score)


def _check_resolution(lo, hi, width, resolution):
    """Bound the physical grid step of both the box and its unit-cube mapping."""
    limit = np.asarray(resolution)
    if (
        limit.shape != width.shape
        or limit.dtype.kind not in "iuf"
        or not np.all(np.isfinite(limit) & (limit > 0))
    ):
        raise ValueError(
            "Supply a finite positive resolution for each single-precision coordinate"
        )
    # At powers of two use the larger, outward step. Include the unit draw's
    # 23 random mantissa bits and avoid relying on subnormal arithmetic in XLA.
    peak = np.maximum(abs(lo), abs(hi))
    with np.errstate(over="ignore"):
        step = np.spacing(peak)
    fp = np.finfo(np.float32)
    grid = np.maximum(np.maximum(step, fp.tiny), width.astype(float) * fp.eps)
    if np.any((grid > limit) | (width <= grid)):
        raise ValueError(
            "Insufficient float32 resolution. Recenter the box or use double precision"
        )


_DEFAULT_STAGES = (Stage(0, 40),)


def sample(
    log_density,
    bounds,
    *,
    seed,
    n_live=512,
    n_delete=128,
    stages=_DEFAULT_STAGES,
    dlogz=0.1,
    max_iter=1000,
    precision="double",
    resolution=None,
    chunk_size=None,
    execute=None,
    trace_walkers=False,
    paired=False,
    transition_kernel=None,
    device_draws=False,
    stage_clock=None,
    _initial_draw=None,
):
    """Integrate a scalar JAX log density in physical coordinates, including its normalized prior.

    Supply a finite (dimension, 2) box. Negative infinity denotes excluded
    support. A plateau at a deletion boundary or a stalled batch fails closed.
    The initial support fraction is estimated by rejection sampling.
    Single precision requires one maximum grid step per axis in physical
    units via resolution. Use offsets in both bounds and density for large
    epochs. This representability check cannot guarantee mixing.
    chunk_size limits simultaneous density evaluations. The optional
    execute(name, jitted_fn, *args) hook instruments initialization and walks.
    paired=True forms adjacent survivor pairs by rank, chooses a random
    side for donors, and keeps stable sorting through equal cutoffs. The
    proposal still has to beat the cutoff. Stalls remain fatal. This mode
    accumulates the stopping statistic in double precision.
    trace_walkers retains start, end and accepted moves per replacement for that hook.
    Pass a registered transition_kernel for single-precision native selection
    and proposal arithmetic. The likelihood remains a compiled JAX callable.
    """
    box = np.asarray(bounds)
    if (
        box.ndim != 2
        or box.shape[1] != 2
        or not len(box)
        or box.dtype.kind not in "iuf"
    ):
        raise ValueError("Expected rectangular bounds")
    if (
        any(
            type(t) is not int or not 0 < t < 2**31
            for t in (n_live, n_delete, max_iter)
        )
        or n_live - n_delete < 4
        or type(seed) is not int
        or not 0 <= seed < 2**32
    ):
        raise ValueError("Invalid sampler counts or seed")
    if (
        precision not in ("single", "double")
        or type(dlogz) not in (float, int)
        or not math.isfinite(dlogz)
        or dlogz <= 0
    ):
        raise ValueError("Invalid precision or stopping tolerance")
    if transition_kernel is not None and precision != "single":
        raise ValueError("Native transitions require single precision")
    dtype = np.float64 if precision == "double" else np.float32
    if dtype == np.float64 and not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64 for double precision")
    counts, scales = _schedule(stages, max_iter)
    fast_walk = None
    if transition_kernel is not None:
        from .single_event.aligned.native import Walk

        if isinstance(transition_kernel, Walk) and not np.all(
            counts == transition_kernel.steps
        ):
            raise ValueError("Native walk requires fixed moves per stage")
        if isinstance(transition_kernel, Walk) and transition_kernel.fast:
            fast_walk = transition_kernel
    if _initial_draw is not None and (
        fast_walk is None
        or not callable(_initial_draw)
        or not (
            fast_walk.target.startswith("aligned_stage_cpu_fast_")
            or (
                fast_walk.target.startswith("aligned_stage_cuda_fast_")
                and jax.default_backend() == "gpu"
                and jax.config.jax_default_device is None
                and jax.config.x64_enabled
                and not jax.config.jax_disable_jit
            )
        )
    ):
        raise ValueError(
            "Prepared initial draws require a fast CPU stage or CUDA stage"
        )
    if type(device_draws) is not bool or (
        device_draws
        and (fast_walk is None or seed + 1 >= 2**32 or not jax.config.x64_enabled)
    ):
        raise ValueError(
            "device_draws requires a fast fp64-enabled walk and a 32-bit history seed"
        )
    lo, hi = box.astype(dtype).T
    width = hi - lo
    if not np.all(np.isfinite(width) & (width > 0)) or not np.all(
        np.isfinite(scales.astype(dtype)) & (scales.astype(dtype) > 0)
    ):
        raise ValueError("Invalid bounds or scales")

    if precision == "single":
        _check_resolution(lo, hi, width, resolution)
    elif resolution is not None:
        raise ValueError("Only single precision accepts a resolution")

    if type(paired) is not bool or (
        paired and (not jax.config.x64_enabled or (n_live - n_delete) % 2)
    ):
        raise ValueError("Rank pairing requires fp64 and even survivor count")
    if fast_walk is not None:
        if len(box) != 10 or np.any(lo != 0) or np.any(width != 1):
            raise ValueError("Fast scoring requires the ten-dimensional unit box")
        evaluate = fast_walk.initial_scores
    else:
        evaluate = batch_scorer(log_density, lo, width, dtype)
    if chunk_size is not None:
        if (
            type(chunk_size) is not int
            or chunk_size < 1
            or n_delete % chunk_size
            or (4 * n_live) % chunk_size
        ):
            raise ValueError(
                "Expected a positive chunk size dividing both sampler batches"
            )
        batch = evaluate

        def evaluate(points):
            chunks = points.reshape(-1, chunk_size, points.shape[-1])
            return lax.map(batch, chunks).reshape(-1)

    if execute is None:

        def execute(name, fn, *args):
            return fn(*args)

    initialize = (
        fast_walk.initial_program(chunk_size)
        if fast_walk is not None
        else jax.jit(evaluate)
    )
    initial, transitions = random.split(random.key(seed))
    points = []
    levels = []
    hits = trials = 0
    whole_stage = getattr(transition_kernel, "whole_stage", False)
    for i in range(250):
        if stage_clock is not None:
            stage_clock("draw")
        if whole_stage:
            # The native stage uses the reference's successive split keys.
            initial, draw = random.split(initial)
            if _initial_draw is None:
                u = random.uniform(draw, (4 * n_live, len(box)), dtype)
            else:
                u = _initial_draw(draw)
                if u.shape != (4 * n_live, len(box)) or u.dtype != dtype:
                    raise ValueError("Wrong prepared draw shape or precision")
        else:
            u = initial_batch(initial, i, n_live, len(box), dtype)
        values = np.asarray(execute("initial", initialize, u))
        if np.any(invalid_initial(values)):
            raise ValueError("Nonfinite initial density")
        valid = np.isfinite(values)
        hits += int(valid.sum())
        trials += len(values)
        points.append(np.asarray(u)[valid])
        levels.append(values[valid])
        if hits >= n_live:
            break
    else:
        raise ValueError("Insufficient finite prior support")
    kernel = _kernel(
        evaluate,
        n_live,
        n_delete,
        max_iter,
        dlogz,
        trace_walkers,
        paired=paired,
        transition_kernel=transition_kernel,
    )
    state = execute(
        "walk",
        kernel,
        transitions,
        np.concatenate(points)[:n_live],
        np.concatenate(levels)[:n_live],
        counts,
        scales.astype(dtype),
    )
    device = None
    if (
        fast_walk is not None
        and jax.config.x64_enabled
        and state.history.device.platform == "gpu"
    ):
        device = state.history.device
    if device_draws and device is None:
        raise ValueError("device_draws requires a GPU walk")
    return engine.summarize(
        state,
        lo,
        width,
        counts,
        hits=hits,
        trials=trials,
        rng=np.random.default_rng(seed + 1),
        paired=paired,
        whole_stage=whole_stage,
        dlogz=dlogz,
        device=device,
        history_seed=seed + 1 if device_draws else None,
    )
