"""Compiled differential-evolution walks and nested quadrature on a unit box."""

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
    iteration: jax.Array | int
    live: jax.Array | np.ndarray
    levels: jax.Array | np.ndarray
    history: jax.Array
    accepts: jax.Array | np.ndarray
    log_mass: jax.Array
    log_integral: jax.Array
    remaining: jax.Array
    invalid: jax.Array
    trace: tuple | None = ()


def displacement(gamma, diff, jitter):
    """Keep the product exact until the jitter addition in fp64-enabled runs."""
    if diff.dtype == jnp.float32 and jax.config.x64_enabled:
        # A binary32 product fits in binary64. Widen *before* multiplying
        # so XLA cannot round it separately when fusing the noise generator.
        return (gamma.astype(jnp.float64) * diff.astype(jnp.float64) + jitter).astype(
            jnp.float32
        )
    return gamma * diff + jitter


def walk(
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
    native_walk=None,
    transition=None,
    stepper=None,
):
    """Evolve a replacement batch using shared donor draws and strict cutoffs."""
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
    if native_walk is not None:
        return native_walk(walkers, scores, threshold, draw, trace)
    if transition is not None:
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
        delta = jnp.where(active, displacement(gamma, diff, jitter), 0)
        proposal = points + delta if stepper is None else stepper(points, delta, 1.0)
        inside = jnp.all((proposal > 0) & (proposal < 1), axis=1)
        trial = evaluate(jnp.where(inside[:, None], proposal, points))
        return accept(points, values, count, bad, proposal, trial, inside)

    return lax.fori_loop(0, steps, propose, (walkers, scores, zero, jnp.bool_(False)))


def kernel(
    evaluate,
    n,
    k,
    limit,
    tolerance,
    trace=False,
    *,
    refresh=None,
    paired=False,
    move_walk=walk,
):
    """Compile the live-set update and stopping rule for a batch scorer."""
    if refresh is not None and not trace:
        raise ValueError("Coordinate diagnostic requires trace")

    if paired and (n - k) % 2:
        raise ValueError("Rank pairing needs an even survivor count")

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
                if refresh is not None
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
            x, y, accepted, invalid = move_walk(
                move,
                s.live[starts],
                s.levels[starts],
                s.live[donors],
                boundary,
                evaluate,
                counts[i],
                scales[i],
                trace,
            )
            logs = ()
            if trace:
                begin, end, moves = s.trace[:3]
                extra = ()
                if refresh is not None:
                    before, draws, faults = s.trace[3:]
                    original = x
                    x, y, trials, failed = refresh(
                        random.fold_in(random.fold_in(key, 0x270000), i),
                        x,
                        boundary,
                        evaluate,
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


_HISTORIES = 200
_HISTORY_BATCH = 10
_HISTORY_BLOCK = 8192
_MAX_PACKED_BLOCKS = 8


@jax.jit
def _history_step(state, levels, counts, draws):
    """Combine the integral over one block with the preceding volume and integral."""
    log_volume, log_integral = state
    loss = draws / counts
    spent = jnp.cumsum(loss, axis=1)
    terms = levels + jnp.log(-jnp.expm1(-loss)) + loss - spent
    contribution = log_volume + jax.scipy.special.logsumexp(terms, axis=1)
    return log_volume - spent[:, -1], jnp.logaddexp(log_integral, contribution)


def _device_histories(levels, live_counts, rng, device):
    """Reduce simulated histories in fp64 using the same row-major draws as NumPy."""
    n = len(levels)
    # Keep one compiled shape across stages. Zero loss gives padded rows no
    # probability mass and leaves the remaining volume unchanged.
    blocks = []
    for start in range(0, n, _HISTORY_BLOCK):
        cols = slice(start, min(start + _HISTORY_BLOCK, n))
        pad = _HISTORY_BLOCK - (cols.stop - start)
        levels_block = np.pad(levels[cols], (0, pad))
        counts_block = np.pad(live_counts[cols], (0, pad), constant_values=1)
        blocks.append((cols, pad, jax.device_put((levels_block, counts_block), device)))

    # Cap the grouped host draws at 100 MiB and stream longer stages in tens.
    batch = _HISTORIES if len(blocks) <= _MAX_PACKED_BLOCKS else _HISTORY_BATCH
    initial = jax.device_put((np.zeros(batch), np.full(batch, -np.inf)), device)
    histories = []
    for _ in range(_HISTORIES // batch):
        draws = [
            rng.standard_exponential((_HISTORY_BATCH, n))
            for _ in range(batch // _HISTORY_BATCH)
        ]
        state = initial
        for cols, pad, (values, counts) in blocks:
            if len(draws) == 1:
                chunk = draws[0][:, cols]
                if pad:
                    chunk = np.pad(chunk, ((0, 0), (0, pad)))
            else:
                chunk = np.empty((batch, _HISTORY_BLOCK))
                stop = _HISTORY_BLOCK - pad
                np.concatenate([group[:, cols] for group in draws], out=chunk[:, :stop])
                chunk[:, stop:] = 0.0
            state = _history_step(state, values, counts, jax.device_put(chunk, device))
        histories.append(np.asarray(state[1]))
    return np.concatenate(histories)


@jax.jit
def _history_draws(meta):
    """Use one independent key per block and a dynamic tail length."""
    seed, index, used = meta
    key = random.fold_in(random.key(seed, impl="threefry2x32"), index)
    draws = random.exponential(key, (_HISTORIES, _HISTORY_BLOCK), dtype=jnp.float64)
    return jnp.where(jnp.arange(_HISTORY_BLOCK) < used, draws, 0.0)


def _keyed_histories(levels, live_counts, seed, device):
    """Generate and reduce fp64 shrinkages in bounded blocks on one device."""
    state = jax.device_put((np.zeros(_HISTORIES), np.full(_HISTORIES, -np.inf)), device)
    for index, start in enumerate(range(0, len(levels), _HISTORY_BLOCK)):
        used = min(_HISTORY_BLOCK, len(levels) - start)
        cols = slice(start, start + used)
        pad = (0, _HISTORY_BLOCK - used)
        values, counts, meta = jax.device_put(
            (
                np.pad(levels[cols], pad),
                np.pad(live_counts[cols], pad, constant_values=1),
                np.array([seed, index, used], dtype=np.uint32),
            ),
            device,
        )
        state = _history_step(state, values, counts, _history_draws(meta))
    return np.asarray(state[1])


def integrate(levels, live_counts, log_volume, rng, *, device=None, history_seed=None):
    """Integrate expected shrinkage and simulate the evidence uncertainty.

    Set device to run the simulated shrinkage histories on that JAX device
    in double precision. Set history_seed to use a separate Threefry stream
    on that device for uncertainty draws instead of consuming rng.
    Weights and the point estimate always use NumPy.
    """

    levels = np.asarray(levels)
    live_counts = np.asarray(live_counts)
    if (
        levels.ndim != 1
        or not levels.size
        or levels.shape != live_counts.shape
        or not np.isfinite(live_counts).all()
        or not (live_counts > 0).all()
        or not np.isfinite(levels).any()
        or np.isnan(levels).any()
        or np.isposinf(levels).any()
    ):
        raise ValueError("Expected valid levels and live counts of equal length")
    if device is not None and not jax.config.x64_enabled:
        raise ValueError("Enable JAX x64 for evidence histories")

    if history_seed is not None:
        if device is None:
            raise ValueError("A history seed requires a device")
        if type(history_seed) is not int or not 0 <= history_seed < 2**32:
            raise ValueError("Expected a 32-bit history seed")

    def terms(loss):
        return levels + np.log(-np.expm1(-loss)) + loss - np.cumsum(loss, axis=-1)

    log_weights = terms(1.0 / live_counts)
    norm = logsumexp(log_weights)
    if device is None:
        simulations = []
        for _ in range(_HISTORIES // _HISTORY_BATCH):
            losses = (
                rng.standard_exponential((_HISTORY_BATCH, len(levels))) / live_counts
            )
            simulations.extend(logsumexp(terms(losses), axis=1))
    elif history_seed is not None:
        simulations = _keyed_histories(levels, live_counts, history_seed, device)
    else:
        simulations = _device_histories(levels, live_counts, rng, device)
    return (
        np.exp(log_weights - norm),
        float(norm + log_volume),
        float(np.std(simulations)),
    )


def summarize(
    state,
    lo,
    width,
    counts,
    *,
    hits,
    trials,
    rng,
    paired,
    whole_stage,
    dlogz,
    device=None,
    history_seed=None,
):
    """Integrate ordered dead and terminal live rows with their prior volumes."""
    n_live = len(state.levels)
    max_iter, n_delete = state.history.shape[:2]
    it = int(state.iteration)
    if bool(state.invalid):
        raise ValueError("Invalid density, tied cutoff or stalled constrained walk")
    if it >= max_iter and not float(state.remaining) <= dlogz:
        raise IterationLimitError(f"Reached {it} batches")
    order = (
        slice(None)
        if whole_stage
        else np.argsort(np.asarray(state.levels), kind="stable" if paired else None)
    )
    live = np.column_stack(
        (np.asarray(state.live)[order], np.asarray(state.levels)[order])
    )
    saved = np.vstack((np.asarray(state.history[:it]).reshape(-1, len(lo) + 1), live))
    sizes = np.r_[np.tile(n_live - np.arange(n_delete), it), np.arange(n_live, 0, -1)]
    fraction = hits / trials
    log_volume = math.log(fraction) + np.log(width.astype(float)).sum()
    weights, log_z, spread = integrate(
        saved[:, -1].astype(float),
        sizes,
        log_volume,
        rng,
        device=device,
        history_seed=history_seed,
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
