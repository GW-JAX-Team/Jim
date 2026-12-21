"""Compiled differential-evolution nested sampling over a rectangular integration domain."""

import math
from dataclasses import dataclass
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, random
from scipy.special import logsumexp


class IterationLimitError(RuntimeError):
    """The evidence stopping test was not satisfied within the iteration budget."""


@dataclass(frozen=True)
class Stage:
    """Change move count and scale at a zero-based batch boundary."""

    start: int
    steps: int
    scale: float = 1.0


@dataclass(frozen=True)
class Posterior:
    """Weighted rows, integration diagnostics and per-batch proposal acceptance."""

    points: np.ndarray
    log_density: np.ndarray
    weights: np.ndarray
    log_evidence: float
    error: float
    log_volume_fraction: float
    accepted: np.ndarray
    attempts: np.ndarray
    remaining_dlogz: float
    support_hits: int
    support_trials: int

    @property
    def ess(self):
        """Return the Kish effective count, without a decorrelation correction."""
        return 1.0 / float(self.weights @ self.weights)


class SamplerState(NamedTuple):
    iteration: jax.Array
    live: jax.Array
    levels: jax.Array
    history: jax.Array
    accepts: jax.Array
    log_mass: jax.Array
    log_integral: jax.Array
    remaining: jax.Array
    invalid: jax.Array
    trace: tuple = ()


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


def _displacement(gamma, diff, jitter):
    """Keep the product exact until the jitter addition in fp64-enabled runs."""
    if diff.dtype == jnp.float32 and jax.config.x64_enabled:
        # A binary32 product fits in binary64. Widen *before* multiplying
        # so XLA cannot round it separately when fusing the noise generator.
        return (gamma.astype(jnp.float64) * diff.astype(jnp.float64) + jitter).astype(
            jnp.float32
        )
    return gamma * diff + jitter


def _walk(
    key,
    walkers,
    scores,
    donors,
    threshold,
    evaluate,
    steps,
    scale,
    trace=False,
    *,
    transition_kernel=None,
):
    batch, dim = walkers.shape
    dtype = walkers.dtype
    size = donors.shape[0]

    def draw(i):
        pair, mask, axis, rate, noise, jump = random.split(random.fold_in(key, i), 6)
        first = random.randint(pair, (batch,), 0, size)
        # A nonzero cyclic offset samples a distinct partner uniformly.
        offset = random.randint(random.fold_in(pair, 1), (batch,), 1, size)
        second = (first + offset) % size
        diff = donors[first] - donors[second]
        forced = jax.nn.one_hot(random.randint(axis, (batch,), 0, dim), dim, dtype=bool)
        active = forced | (random.uniform(mask, walkers.shape, dtype) < 0.9)
        gamma = (
            scale
            * 2.38
            / math.sqrt(2 * max(1, 0.9 * dim))
            * jnp.exp2(random.uniform(rate, (batch, 1), dtype, minval=-3, maxval=1))
        )
        gamma = jnp.where(random.uniform(jump, (batch, 1), dtype) < 0.1, 1, gamma)
        return diff, gamma, 1e-4 * random.normal(noise, walkers.shape, dtype), active

    def accept(points, values, count, bad, proposal, trial, inside):
        invalid = jnp.any(jnp.isnan(trial) | jnp.isposinf(trial))
        take = inside & (trial > threshold) & jnp.isfinite(trial)
        return (
            jnp.where(take[:, None], proposal, points),
            jnp.where(take, trial, values),
            count + (take.astype(jnp.int32) if trace else take.sum(dtype=jnp.int32)),
            bad | invalid,
        )

    zero = jnp.zeros(batch, jnp.int32) if trace else jnp.int32(0)
    if transition_kernel is not None:
        from .single_event.aligned.native import Walk

        if isinstance(transition_kernel, Walk):
            return transition_kernel.run(walkers, scores, threshold, draw, trace)
        from .single_event.fused import transition

        # The trial from iteration i is scored once. Its selection and the
        # next unit-box proposal share one native pass at iteration i+1.
        def advance(i, carry):
            points, values, count, bad, proposal, trial, inside = carry
            x, y, candidate, valid, take, faults = transition(
                points,
                values,
                proposal,
                trial,
                inside,
                threshold,
                *draw(i),
                kernel=transition_kernel,
            )
            accepted = take.astype(jnp.int32) if trace else take.sum(dtype=jnp.int32)
            return (
                x,
                y,
                count + accepted,
                bad | jnp.any(faults),
                candidate,
                evaluate(candidate),
                valid,
            )

        # An empty mask primes the loop without an extra likelihood call.
        initial = (
            walkers,
            scores,
            zero,
            jnp.bool_(False),
            walkers,
            jnp.zeros_like(scores),
            jnp.zeros(batch, bool),
        )
        return accept(*lax.fori_loop(0, steps, advance, initial))

    def propose(i, carry):
        points, values, count, bad = carry
        diff, gamma, jitter, active = draw(i)
        proposal = points + jnp.where(active, _displacement(gamma, diff, jitter), 0)
        inside = jnp.all((proposal > 0) & (proposal < 1), axis=1)
        trial = evaluate(jnp.where(inside[:, None], proposal, points))
        return accept(points, values, count, bad, proposal, trial, inside)

    return lax.fori_loop(0, steps, propose, (walkers, scores, zero, jnp.bool_(False)))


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

    def run(key, points, scores, counts, scales):
        dtype = points.dtype
        accumulator = np.dtype(np.float64) if paired else dtype
        shrink = 1 / jnp.arange(n, n - k, -1, dtype=accumulator)
        portions = jnp.log(-jnp.expm1(-shrink)) - jnp.cumsum(shrink) + shrink
        initial = SamplerState(
            jnp.int32(0),
            points,
            scores,
            jnp.empty((limit, k, points.shape[1] + 1), dtype),
            jnp.zeros(limit, jnp.int32),
            jnp.asarray(0, dtype=accumulator),
            jnp.asarray(-np.inf, dtype=accumulator),
            jnp.asarray(np.inf, dtype=accumulator),
            jnp.bool_(False),
            (
                jnp.zeros((limit, k, points.shape[1]), dtype),
                jnp.zeros((limit, k, points.shape[1]), dtype),
                jnp.zeros((limit, k), jnp.int32),
            )
            + (
                (
                    jnp.zeros((limit, k, points.shape[1]), dtype),
                    jnp.zeros((limit, k), jnp.int32),
                    jnp.zeros(limit, bool),
                )
                if slice_limit is not None
                else ()
            )
            if trace
            else (),
        )

        def advance(s):
            i = s.iteration
            mix, seed, move = random.split(random.fold_in(key, i), 3)
            order = jnp.argsort(s.levels)
            dead = order[:k]
            boundary = s.levels[dead[-1]]
            donor_count = (n - k) // 2
            if paired:
                # Neighbouring ranks supply one start and one donor.
                pairs = order[k:].reshape(donor_count, 2)
                side = random.bernoulli(mix).astype(jnp.int32)
                pool = pairs[:, side]
                donors = pairs[:, 1 - side]
            else:
                survivors = random.permutation(mix, order[k:])
                pool = survivors[donor_count:]
                donors = survivors[:donor_count]
            starts = pool[random.randint(seed, (k,), 0, pool.size)]
            x, y, accepted, invalid = _walk(
                move,
                s.live[starts],
                s.levels[starts],
                s.live[donors],
                boundary,
                evaluate,
                counts[i],
                scales[i],
                trace,
                transition_kernel=transition_kernel,
            )
            logs = ()
            if trace:
                begin, end, moves = s.trace[:3]
                extra = ()
                if slice_limit is not None:
                    from .slice_refresh import refresh

                    before, draws, faults = s.trace[3:]
                    original = x
                    x, y, trials, failed = refresh(
                        random.fold_in(random.fold_in(key, 0x270000), i),
                        x,
                        boundary,
                        evaluate,
                        slice_limit,
                    )
                    invalid = invalid | failed
                    extra = (
                        before.at[i].set(original),
                        draws.at[i].set(trials),
                        faults.at[i].set(failed),
                    )
                logs = (
                    begin.at[i].set(s.live[starts]),
                    end.at[i].set(x),
                    moves.at[i].set(accepted),
                ) + extra
                accepted = accepted.sum(dtype=jnp.int32)
            if paired:
                points_next = jnp.concatenate((x, s.live[order[k:]]))
                levels = jnp.concatenate((y, s.levels[order[k:]]))
            else:
                points_next = s.live.at[dead].set(x)
                levels = s.levels.at[dead].set(y)
            mass = s.log_mass - jnp.sum(shrink)
            increment = s.log_mass + jax.scipy.special.logsumexp(
                s.levels[dead] + portions
            )
            integral = jnp.logaddexp(s.log_integral, increment)
            residual = (
                mass
                + jax.scipy.special.logsumexp(levels.astype(accumulator))
                - jnp.log(jnp.asarray(n, accumulator))
            )
            delta = jnp.logaddexp(0.0, residual - integral)
            rows = jnp.column_stack((s.live[dead], s.levels[dead]))
            bad = (
                invalid
                | ((s.levels[order[k]] <= boundary) & (not paired))
                | (accepted == 0)
                | ~jnp.isfinite(delta)
            )
            return SamplerState(
                i + 1,
                points_next,
                levels,
                s.history.at[i].set(rows),
                s.accepts.at[i].set(accepted),
                mass,
                integral,
                delta,
                bad,
                logs,
            )

        return lax.while_loop(
            lambda s: (s.iteration < limit) & (s.remaining > tolerance) & ~s.invalid,
            advance,
            initial,
        )

    return jax.jit(run)


def _integrate(levels, live_counts, log_volume, rng):
    # Expected log shrinkage for the main estimate and independent Beta draws for its spread.
    def terms(loss):
        return levels + np.log(-np.expm1(-loss)) + loss - np.cumsum(loss, axis=-1)

    log_weights = terms(1.0 / live_counts)
    norm = logsumexp(log_weights)
    simulations = []
    for _ in range(20):
        losses = rng.standard_exponential((10, len(levels))) / live_counts
        simulations.extend(logsumexp(terms(losses), axis=1))
    return (
        np.exp(log_weights - norm),
        float(norm + log_volume),
        float(np.std(simulations)),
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

    initialize = jax.jit(evaluate)
    initial, transitions = random.split(random.key(seed))
    points = []
    levels = []
    hits = trials = 0
    whole_stage = getattr(transition_kernel, "whole_stage", False)
    for i in range(250):
        if whole_stage:
            # The native stage uses the reference's successive split keys.
            initial, draw = random.split(initial)
            u = random.uniform(draw, (4 * n_live, len(box)), dtype)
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
    it = int(state.iteration)
    if bool(state.invalid):
        raise ValueError("Invalid density, tied cutoff or stalled constrained walk")
    if it >= max_iter:
        raise IterationLimitError(f"Reached {it} batches")
    order = (
        slice(None)
        if whole_stage
        else np.argsort(np.asarray(state.levels), kind="stable" if paired else None)
    )
    live = np.column_stack(
        (np.asarray(state.live)[order], np.asarray(state.levels)[order])
    )
    saved = np.vstack((np.asarray(state.history[:it]).reshape(-1, len(box) + 1), live))
    sizes = np.r_[np.tile(n_live - np.arange(n_delete), it), np.arange(n_live, 0, -1)]
    fraction = hits / trials
    log_volume = math.log(fraction) + np.log(width.astype(float)).sum()
    weights, log_z, spread = _integrate(
        saved[:, -1].astype(float), sizes, log_volume, np.random.default_rng(seed + 1)
    )
    return Posterior(
        lo + width * saved[:, :-1],
        saved[:, -1],
        weights,
        log_z,
        math.hypot(spread, math.sqrt((1 - fraction) / hits)),
        math.log(fraction),
        np.asarray(state.accepts[:it]),
        counts[:it].astype(np.int64) * n_delete,
        float(state.remaining),
        hits,
        trials,
    )
