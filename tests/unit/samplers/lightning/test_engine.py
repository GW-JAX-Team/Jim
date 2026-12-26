"""Quadrature and dispatch checks for Lightning's simulated evidence error."""

import math

import jax
import numpy as np
import pytest

from jimgw.samplers.lightning import engine


def test_history_quadrature():
    """Compare every simulated integral to a direct prior-volume calculation."""
    levels = np.array([-4.0, -0.5, 1.0, 3.0, 5.0])
    sizes = np.array([4, 3, 3, 2, 1])
    rng = np.random.default_rng(42)
    expected = []
    for row in rng.standard_exponential((200, len(levels))):
        volume = 1.0
        total = 0.0
        for log_l, deviate, size in zip(levels, row, sizes, strict=True):
            remaining = volume * math.exp(-deviate / size)
            total += math.exp(log_l) * (volume - remaining)
            volume = remaining
        expected.append(math.log(total))
    actual = engine._device_histories(
        levels, sizes, np.random.default_rng(42), jax.devices()[0]
    )
    assert actual.shape == (200,)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)


def test_device_evidence():
    """Hold the sampled rows and random stream fixed across both reductions."""
    levels = np.array([-800.0, -200.0, 700.0, 900.0])
    counts = np.array([4, 3, 2, 1])
    host_rng = np.random.default_rng(51)
    device_rng = np.random.default_rng(51)
    expected = engine.integrate(levels, counts, -3.0, host_rng)
    actual = engine.integrate(levels, counts, -3.0, device_rng, device=jax.devices()[0])
    np.testing.assert_array_equal(actual[0], expected[0])
    assert actual[1] == expected[1]
    assert actual[2] == pytest.approx(expected[2], abs=1e-12, rel=0)
    assert device_rng.bit_generator.state == host_rng.bit_generator.state


def test_history_blocks(monkeypatch):
    """Cover tails, a block with zero likelihood and a nontrivial carried volume."""
    width = engine._HISTORY_BLOCK
    device = jax.devices()[0]
    calls = []
    step = engine._history_step

    def track(state, values, counts, draws):
        assert values.shape == counts.shape == (width,)
        assert draws.shape == (200, width)
        assert draws.dtype == np.float64 and draws.device == device
        calls.append(draws.shape)
        return step(state, values, counts, draws)

    monkeypatch.setattr(engine, "_history_step", track)
    engine_rng = np.random.default_rng(16)
    host_rng = np.random.default_rng(16)
    for n in (width, width + 1, 2 * width + 37):
        levels = np.linspace(-75.0, 100.0, n)
        if n == width + 1:
            levels[:width] = -np.inf
        counts = np.maximum(1, 1024 - np.arange(n) % 512)
        levels[-1] += 10.0
        counts[-1] = 1
        calls.clear()
        expected = engine.integrate(levels, counts, 0.3, host_rng)
        actual = engine.integrate(levels, counts, 0.3, engine_rng, device=device)
        assert len(calls) == math.ceil(n / width)
        np.testing.assert_array_equal(actual[0], expected[0])
        assert actual[1] == expected[1]
        assert actual[2] == pytest.approx(expected[2], abs=1e-11, rel=0)
        assert engine_rng.bit_generator.state == host_rng.bit_generator.state


def test_history_batch_limit(monkeypatch):
    """Check all simulated values and the batch width on both sides of the cap."""
    width = 32
    monkeypatch.setattr(engine, "_HISTORY_BLOCK", width)
    device = jax.devices()[0]
    step = engine._history_step
    batches = []
    calls = []

    def track(state, values, counts, draws):
        batches.append(draws.shape)
        return step(state, values, counts, draws)

    class Stream:
        def __init__(self):
            self.rng = np.random.default_rng(72)

        def standard_exponential(self, shape):
            calls.append(shape)
            return self.rng.standard_exponential(shape)

    monkeypatch.setattr(engine, "_history_step", track)
    stream = Stream()
    reference = np.random.default_rng(72)
    for n, batch in ((8 * width, 200), (8 * width + 1, 10), (2 * width - 1, 200)):
        levels = np.linspace(-90.0, 40.0, n)
        counts = np.arange(n, 0, -1)
        draws = reference.standard_exponential((200, n))
        loss = draws / counts
        log_volume = -np.cumsum(loss, axis=1)
        mass = np.exp(log_volume + loss) * -np.expm1(-loss)
        expected = np.log(np.sum(np.exp(levels) * mass, axis=1))
        batches.clear()
        calls.clear()
        actual = engine._device_histories(levels, counts, stream, device)
        assert calls == [(10, n)] * 20
        assert batches == [(batch, width)] * (200 // batch * math.ceil(n / width))
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
        assert stream.rng.bit_generator.state == reference.bit_generator.state


def test_history_reuse(monkeypatch):
    """Reuse the compiled program for each batch width across different lengths."""
    monkeypatch.setattr(engine, "_HISTORY_BLOCK", 32)
    rng = np.random.default_rng(8)
    device = jax.devices()[0]
    events = []

    def record(event, start, end, **metadata):
        if event.startswith("/jax/core/compile/"):
            events.append(event)

    engine._history_step.clear_cache()
    jax.monitoring.register_event_time_span_listener(record)
    try:
        for n, first in (
            (4, True),
            (37, False),
            (257, True),
            (300, False),
            (33, False),
        ):
            events.clear()
            engine.integrate(
                np.arange(n, dtype=float), np.arange(n, 0, -1), 0.0, rng, device=device
            )
            jax.effects_barrier()
            if first:
                assert any(e.endswith("backend_compile_duration") for e in events)
            else:
                assert not events
    finally:
        jax.monitoring.unregister_event_time_span_listener(record)


def test_invalid_history_inputs():
    """Reject invalid quadrature inputs before consuming the random stream."""
    rng = np.random.default_rng(1)
    original = rng.bit_generator.state
    for levels, counts in [([], []), ([1], [1, 2]), ([1], [0]), ([[1]], [1])]:
        with pytest.raises(ValueError, match="levels and live counts"):
            engine.integrate(
                np.array(levels), np.array(counts), 0.0, rng, device=jax.devices()[0]
            )
    with jax.enable_x64(False), pytest.raises(ValueError, match="x64"):
        engine.integrate(np.ones(1), np.ones(1), 0.0, rng, device=jax.devices()[0])
    assert original == rng.bit_generator.state


def test_summary_preserves_support_error(monkeypatch):
    """Combine the simulated uncertainty with the initial support uncertainty."""
    history = np.array([[[0.1, -3.0], [0.2, -2.0]], [[0.0, 0.0], [0.0, 0.0]]])
    state = engine.SamplerState(
        iteration=1,
        live=np.array([[0.3], [0.4], [0.6], [0.9]]),
        levels=np.array([-1.0, 0.0, 1.0, 2.0]),
        history=history,
        accepts=np.array([2, 0]),
        log_mass=-1.0,
        log_integral=1.0,
        remaining=0.01,
        invalid=False,
    )
    args = (state, np.array([-1.0]), np.array([2.0]), np.array([8, 8]))
    options = {
        "hits": 5,
        "trials": 16,
        "paired": True,
        "whole_stage": True,
        "dlogz": 0.1,
    }
    observed = []
    histories = engine._device_histories

    def track(*args):
        values = histories(*args)
        observed.append(values)
        return values

    monkeypatch.setattr(engine, "_device_histories", track)
    host = engine.summarize(*args, rng=np.random.default_rng(7), **options)
    assert not observed
    candidate = engine.summarize(
        *args, rng=np.random.default_rng(7), device=jax.devices()[0], **options
    )
    (draws,) = observed
    assert candidate.error == math.hypot(np.std(draws), math.sqrt((1 - 5 / 16) / 5))
    assert candidate.error == pytest.approx(host.error, abs=1e-12, rel=0)
    assert candidate.log_evidence == host.log_evidence
    np.testing.assert_array_equal(candidate.weights, host.weights)
    np.testing.assert_array_equal(candidate.points, host.points)


@pytest.mark.parametrize(("remaining", "converged"), [(0.1, True), (0.2, False)])
def test_last_permitted_batch(remaining, converged):
    """Accept a run that meets the tolerance on its last batch, and no other."""
    state = engine.SamplerState(
        iteration=1,
        live=np.array([[0.3], [0.4], [0.6], [0.9]]),
        levels=np.array([-1.0, 0.0, 1.0, 2.0]),
        history=np.array([[[0.1, -3.0], [0.2, -2.0]]]),
        accepts=np.array([2]),
        log_mass=-1.0,
        log_integral=1.0,
        remaining=remaining,
        invalid=False,
    )

    def summarize():
        return engine.summarize(
            state,
            np.zeros(1),
            np.ones(1),
            np.array([8]),
            hits=4,
            trials=4,
            rng=np.random.default_rng(1),
            paired=True,
            whole_stage=True,
            dlogz=0.1,
        )

    if converged:
        assert summarize().remaining_dlogz == remaining
    else:
        with pytest.raises(engine.IterationLimitError):
            summarize()
