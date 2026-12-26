"""Tests for opt-in device histories and correction-only dense scoring."""

from types import SimpleNamespace

import jax
import numpy as np
import pytest
from scipy.special import logsumexp

from jimgw.core.single_event.aligned import staged
from jimgw.samplers.lightning import engine


def test_keyed_histories(monkeypatch):
    """Compare two complete blocks and a partial tail to direct quadrature."""
    monkeypatch.setattr(engine, "_HISTORY_BLOCK", 8)
    levels = np.linspace(-12.0, 3.0, 19)
    counts = np.arange(25, 6, -1)
    device = jax.devices("cpu")[0]
    rng = np.random.default_rng(42)
    previous = rng.bit_generator.state
    args = (levels, counts, -3.0, rng)
    weights, evidence, error = engine.integrate(*args, device=device, history_seed=42)
    assert rng.bit_generator.state == previous
    reference = engine.integrate(*args, device=device)
    np.testing.assert_array_equal(weights, reference[0])
    assert evidence == reference[1]
    draws = []
    for index in range(3):
        key = jax.random.fold_in(jax.random.key(42, impl="threefry2x32"), index)
        draws.append(
            np.asarray(jax.random.exponential(key, (200, 8), dtype=np.float64))
        )
    losses = np.hstack(draws)[:, :19] / counts
    previous_volume = np.c_[np.zeros(200), -np.cumsum(losses, axis=1)[:, :-1]]
    shells = previous_volume + np.log(-np.expm1(-losses))
    expected = logsumexp(shells + levels, axis=1)
    actual = engine._keyed_histories(levels, counts, 42, device)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-12)
    assert np.std(expected) == pytest.approx(error, abs=1e-12, rel=0.0)
    again = engine._keyed_histories(levels, counts, 42, device)
    np.testing.assert_array_equal(actual, again)
    assert not np.array_equal(
        actual, engine._keyed_histories(levels, counts, 43, device)
    )


@pytest.mark.parametrize("seed", [True, -1, 2**32, 0.1])
def test_bad_stream_seed(seed):
    with pytest.raises(ValueError, match="history seed"):
        engine.integrate(
            [0.0], [1], 0.0, None, device=jax.devices("cpu")[0], history_seed=seed
        )


@pytest.mark.parametrize("seed", [True, -1, 2**32 - 2001, 0.1])
def test_bad_run_seed(seed):
    """Refuse a seed before the search if a later stage would leave the range."""
    with pytest.raises(ValueError, match="integer seed"):
        staged.run(None, None, None, None, seed=seed)


def test_missing_device():
    with pytest.raises(ValueError, match="device"):
        engine.integrate([0.0], [1], 0.0, None, history_seed=0)


def test_select_correction(monkeypatch):
    """The refit handler must stay intact even when the last scorer changes."""
    model = object()
    control = object()
    target = "aligned_exact_power_cuda_123"
    refit = "aligned_exact_cuda_234"
    calls = []

    def build(m, name, *, phase_fallback):
        calls.append((m, name, phase_fallback))
        return object()

    monkeypatch.setattr(staged.native, "exact_likelihood", build)
    monkeypatch.setattr(
        staged.fused, "registered_library", lambda _: SimpleNamespace(_handle=1)
    )
    assert staged._correction_scorer(model, control, refit, None) is control
    assert calls == []
    assert staged._correction_scorer(model, control, refit, target) is not control
    assert calls == [(model, target, True)]
    monkeypatch.setattr(
        staged.fused, "registered_library", lambda n: SimpleNamespace(_handle=n)
    )
    with pytest.raises(ValueError, match="same library"):
        staged._correction_scorer(model, control, refit, target)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"device_draws": 1},
        {"device_draws": True},
        {"device_draws": True, "walk_kernel": "aligned_walk_cpu_fast_0"},
        {"correction_kernel": "aligned_exact_power_cuda_12"},
        {
            "correction_kernel": "aligned_exact_cuda_12",
            "exact_kernel": "aligned_exact_cuda_4",
            "binned_reweight": True,
        },
        {
            "correction_kernel": "aligned_exact_power_cuda_12",
            "exact_kernel": "aligned_exact_cpu_4",
            "binned_reweight": True,
        },
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError, match="device_draws|correction_kernel"):
        staged.run(None, None, None, None, seed=3, **kwargs)


@pytest.mark.parametrize("draws", [False, True])
@pytest.mark.parametrize("powers", [False, True])
@pytest.mark.parametrize("width", [None, 128])
def test_pipeline_routing(monkeypatch, draws, powers, width):
    """Check all option combinations through both pilot refits and the final call."""
    from dataclasses import dataclass

    @dataclass
    class Model:
        calibration: object = True
        likelihood: object = None
        bounds: object = None
        batch_prior: object = None
        log_density: object = None

    native = staged.native
    fid = SimpleNamespace(intrinsic={"M_c": 1.0})
    refit = "aligned_exact_cuda_1"
    correction = "aligned_exact_power_cuda_2" if powers else None
    samples, refits = [], []

    def sample(*args, **kwargs):
        samples.append((kwargs["seed"], kwargs["chunk_size"], kwargs["device_draws"]))
        return SimpleNamespace(log_density=None)

    def fit(model, posterior, exact, prior):
        refits.append(exact)
        return fid, (), ()

    monkeypatch.setattr(staged.likelihood, "from_band", lambda *a, **k: Model())
    monkeypatch.setattr(staged.search, "search", lambda *a, **k: None)
    monkeypatch.setattr(staged, "search_fiducial", lambda *a, **k: fid)
    monkeypatch.setattr(staged, "_physical", lambda chart, result, **k: result)
    monkeypatch.setattr(staged, "_refit", fit)
    monkeypatch.setattr(staged.proposals, "sampling_chart", lambda *a: (object(), None))
    monkeypatch.setattr(staged.binning, "fast_pilot", lambda *a: ([1, 2], None))
    monkeypatch.setattr(staged.reweight, "unit_walk", sample)
    monkeypatch.setattr(
        staged.reweight, "correct", lambda p, prior, exact, **k: (exact, k["batch"])
    )
    monkeypatch.setattr(native, "validate_walk", lambda *a: None)
    monkeypatch.setattr(native, "exact_likelihood", lambda model, target, **k: target)
    monkeypatch.setattr(
        native,
        "prepare_walk",
        lambda *a, **k: SimpleNamespace(banded=True, candidates=1),
    )
    monkeypatch.setattr(
        staged.fused, "registered_library", lambda n: SimpleNamespace(_handle=1)
    )
    result = staged.run(
        {"waveform": "IMRPhenomD", "lambda_max": None},
        None,
        None,
        None,
        seed=3,
        binned_reweight=True,
        bin_kernel="projected_moments_cuda_1",
        waveform_kernel="waveform_cuda_1",
        density_kernels=native.Kernels("chart", "cal"),
        walk_kernel="aligned_stage_cuda_fast_1",
        exact_kernel=refit,
        correction_kernel=correction,
        device_draws=draws,
        chunk_size=width,
    )
    assert samples == [(seed, width, draws) for seed in (3, 1003, 2003)]
    assert refits == [refit, refit]
    assert result.correction == (correction or refit, 256)
    assert result.device_draws == draws
    assert result.correction_kernel == correction


def _run_summary(monkeypatch, platform, draws):
    """Use a tiny completed stage to drive sample and summarize through integration."""
    from jimgw.core import nested

    device = SimpleNamespace(platform=platform)
    seen = []

    class History:
        shape = (2, 2, 11)

        def __getitem__(self, selection):
            return np.zeros(self.shape)[selection]

    history = History()
    history.device = device

    def execute(name, fn, *args):
        if name == "initial":
            return np.ones(len(args[0]))
        assert name == "walk"
        return SimpleNamespace(
            iteration=1,
            invalid=False,
            history=history,
            live=np.zeros((6, 10)),
            levels=np.arange(1, 7),
            accepts=np.array([1]),
            remaining=0.01,
        )

    def integrate(levels, counts, volume, rng, *, device=None, history_seed=None):
        seen.append((device, history_seed))
        return np.full(len(levels), 1.0 / len(levels)), -2.0, 0.1

    monkeypatch.setattr(engine, "integrate", integrate)
    walk = staged.native.Walk(
        "aligned_stage_cuda_fast_1", 40, None, None, None, None, None
    )
    nested.sample(
        None,
        [(0.0, 1.0)] * 10,
        seed=1001,
        n_live=6,
        n_delete=2,
        max_iter=2,
        precision="single",
        resolution=[1e-4] * 10,
        execute=execute,
        transition_kernel=walk,
        paired=True,
        device_draws=draws,
    )
    return device, seen


@pytest.mark.parametrize("draws", [True, False])
def test_summary_history_seed(monkeypatch, draws):
    """Both forwarding boundaries must preserve the option and stage key."""
    device, seen = _run_summary(monkeypatch, "gpu", draws)
    assert seen == [(device, 1002 if draws else None)]


def test_history_requires_gpu_output(monkeypatch):
    """A CUDA target name is insufficient when the returned history is on CPU."""
    with pytest.raises(ValueError, match="requires a GPU walk"):
        _run_summary(monkeypatch, "cpu", True)


@pytest.mark.parametrize(
    "refit,correction",
    [(None, 1), (1, None), (1, 2)],
)
def test_reject_correction_before_model(monkeypatch, refit, correction):
    """Fail before spending time building the model, searching or sampling."""
    plain = "aligned_exact_cuda_1"
    power = "aligned_exact_power_cuda_2"

    def library(target):
        handle = {plain: refit, power: correction}[target]
        return SimpleNamespace(_handle=handle) if handle is not None else None

    def unexpected(*args, **kwargs):
        pytest.fail("Started model setup before validating the correction scorer")

    monkeypatch.setattr(staged.fused, "registered_library", library)
    monkeypatch.setattr(staged.likelihood, "from_band", unexpected)
    with pytest.raises(ValueError, match="registered|same library"):
        staged.run(
            {"waveform": "IMRPhenomD", "lambda_max": None},
            None,
            None,
            None,
            seed=1,
            binned_reweight=True,
            exact_kernel=plain,
            correction_kernel=power,
        )
