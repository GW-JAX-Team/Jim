"""Small analytic checks for compiled differential-evolution nested sampling."""

import jax.numpy as jnp
import numpy as np
import pytest


def test_chunk_trace():
    """A normalized triangular density has integral one and mean 2/3 on the unit interval."""
    from jimgw.core import nested

    states = []

    def capture(name, fn, *args):
        state = fn(*args)
        if name == "walk":
            states.append(state)
        return state

    def density(x):
        return jnp.log(2 * x[0])

    options = {"seed": 3, "n_live": 32, "n_delete": 4, "max_iter": 100}
    direct = nested.sample(density, [[0.0, 1.0]], **options)
    traced = nested.sample(
        density,
        [[0.0, 1.0]],
        chunk_size=2,
        trace_walkers=True,
        execute=capture,
        **options,
    )
    for field in ("points", "log_density", "weights", "accepted", "attempts"):
        np.testing.assert_array_equal(getattr(traced, field), getattr(direct, field))
    assert traced.log_evidence == direct.log_evidence
    assert traced.log_evidence == pytest.approx(0.0, abs=0.25)
    assert traced.weights @ traced.points[:, 0] == pytest.approx(2 / 3, abs=0.12)
    (state,) = states
    n = len(traced.accepted)
    starts, ends, counts = (np.asarray(field[:n]) for field in state.trace)
    assert starts.shape == ends.shape == (n, 4, 1)
    np.testing.assert_array_equal(counts.sum(axis=1), traced.accepted)
    np.testing.assert_array_equal(starts[counts == 0], ends[counts == 0])


def test_traced_failures():
    """Reject invalid batch sizes and ties even with diagnostics enabled."""
    from jimgw.core import nested

    def plateau(x):
        return jnp.zeros_like(x[0])

    opts = {
        "seed": 3,
        "n_live": 16,
        "n_delete": 4,
        "max_iter": 10,
        "trace_walkers": True,
        "execute": lambda _, fn, *args: fn(*args),
    }
    with pytest.raises(ValueError, match="chunk size"):
        nested.sample(plateau, [[0, 1]], chunk_size=3, **opts)
    with pytest.raises(ValueError, match="tied cutoff"):
        nested.sample(plateau, [[0, 1]], chunk_size=2, **opts)


@pytest.mark.parametrize(
    ("fast", "platform", "on_device"),
    [(True, "gpu", True), (False, "gpu", False), (True, "cpu", False)],
)
def test_native_evidence_device(monkeypatch, fast, platform, on_device):
    """Use the native fast walk's GPU for the history reduction only."""
    from types import SimpleNamespace

    from jimgw.core import nested
    from jimgw.core.single_event.aligned.native import Walk

    device = SimpleNamespace(platform=platform)
    state = SimpleNamespace(history=SimpleNamespace(device=device))
    backend = "cuda" if platform == "gpu" else "cpu"
    variant = "fast_" if fast else ""
    target = f"aligned_stage_{backend}_{variant}test"
    transition = Walk(target, 40, *(np.ones(1) for _ in range(5)))

    def execute(name, fn, *args):
        return np.zeros(len(args[0])) if name == "initial" else state

    def summarize(actual, *args, **kwargs):
        assert actual is state
        return kwargs.get("device")

    monkeypatch.setattr(nested.engine, "summarize", summarize)
    selected = nested.sample(
        lambda p: p[0],
        [[0, 1]] * 10,
        seed=3,
        n_live=16,
        n_delete=4,
        max_iter=12,
        paired=True,
        precision="single",
        resolution=np.full(10, 0.001),
        transition_kernel=transition,
        execute=execute,
    )
    assert selected is (device if on_device else None)
