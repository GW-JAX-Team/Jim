"""Experimental coordinate slice step for a constrained uniform live set."""

import jax.numpy as jnp
from jax import lax, random


def refresh(key, points, threshold, evaluate, limit):
    """Update every interior survivor once, irrespective of past acceptances.

    The caller must supply points strictly above the threshold. Start with
    the whole unit interval and shrink toward the current coordinate on
    rejection. The same sequence of rejected positions is possible in
    reverse between any two endpoints left in the bracket. This preserves
    a uniform conditional law but does not produce independent live points.

    Return positions, scores, per-row trial counts and a fatal batch flag.
    Discard the whole batch on a numerical fault, repeated draw at the
    original coordinate or exhausted bracket budget. Counts exclude padding
    for already finished rows, so are not a measure of computational cost.
    """
    if points.ndim != 2 or not points.size or type(limit) is not int or limit < 1:
        raise ValueError("Expected a nonempty matrix and positive trial budget")
    batch, dim = points.shape
    axis, draw = random.split(key)
    index = (jnp.arange(batch), random.randint(axis, (batch,), 0, dim))
    origin = points[index]
    low = jnp.zeros_like(origin)
    high = jnp.ones_like(origin)
    count = jnp.zeros(batch, jnp.int32)
    pending = jnp.ones(batch, bool)
    invalid = ~jnp.all((points > 0) & (points < 1)) | ~jnp.isfinite(threshold)

    def more(state):
        i, _, _, _, _, _, active, bad = state
        return (i < limit) & jnp.any(active) & ~bad

    def step(state):
        i, lo, hi, x, v, n, active, bad = state
        u = random.uniform(random.fold_in(draw, i), origin.shape, origin.dtype)
        t = lo + (hi - lo) * u
        inside = (t > lo) & (t < hi) & active
        trial = x.at[index].set(jnp.where(inside, t, x[index]))
        score = evaluate(trial)
        bad = bad | jnp.any(
            active & ((t == origin) | jnp.isnan(score) | jnp.isposinf(score))
        )
        take = inside & (score > threshold) & jnp.isfinite(score)
        return (
            i + 1,
            jnp.where(inside & (t < origin), t, lo),
            jnp.where(inside & (t > origin), t, hi),
            jnp.where(take[:, None], trial, x),
            jnp.where(take, score, v),
            n + active,
            active & ~take,
            bad,
        )

    _, _, _, x, v, n, active, bad = lax.while_loop(
        more, step, (0, low, high, points, low, count, pending, invalid)
    )
    return x, v, n, bad | jnp.any(active)
