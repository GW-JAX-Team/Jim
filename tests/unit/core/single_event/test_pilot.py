"""Small analytic controls for the optional pilot likelihood."""

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event.aligned import binning, likelihood, staged

from .test_staged import band


def fixture(tidal):
    s, _, _, _ = band(tidal)
    s["df"] = 0.25
    f = np.arange(25.0, 89.0, s["df"])
    s["detectors"] = ["L1", "H1"]
    s["calibration"]["H1"] = s["calibration"]["L1"]
    data = {name: np.full(len(f), 1e-23 + 2e-24j) for name in s["detectors"]}
    psd = {name: np.full_like(f, 1e-44) for name in data}
    psd["H1"][:5] = np.inf
    return s, f, data, psd


@pytest.mark.parametrize("tidal", [False, True])
def test_tables(tidal):
    s, f, d, psd = fixture(tidal)
    model = likelihood.from_band(s, f, d, psd)
    x = model.bounds.mean(axis=1)
    x[2:4] = [0.1, -0.1]
    intrinsic = {
        k: v
        for k, v in model.point(x).items()
        if k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2")
    }
    ref = staged.Fiducial(intrinsic, {"H1": 0.51, "L1": 0.48})
    fid = binning.detector_fiducials(model, ref)
    np.testing.assert_allclose(
        fid[1] / fid[0], np.exp(-2j * np.pi * f * 0.03), rtol=1e-12, atol=0.0
    )
    edges, score = binning.pilot_tables(model, ref)
    assert (
        edges[0] == 0
        and edges[1] == 1
        and edges[-1] == len(f) - 1
        and len(edges) < len(f)
    )
    # Independent direct sums on linearly interpolated complex ratios.
    matches, powers = [], []
    waves = model.band.project(model.point(x), model.band.grid[edges])
    for h, h0, weight, data in zip(
        waves, fid, model.band.weights, model.band.data, strict=True
    ):
        reconstructed = h0 * np.interp(f, f[edges], np.asarray(h) / h0[edges])
        matches.append(weight * data.conj() * reconstructed)
        powers.append(weight * abs(reconstructed) ** 2)
    oracle = likelihood.calibration_result(
        matches, powers, model.band.basis, model.band.sigmas
    )
    assert oracle.valid
    assert jax.jit(score)(x) == pytest.approx(float(oracle.value), rel=1e-10, abs=0.0)
    assert model.band.weights[1][:5].sum() == 0.0


def test_rebuild(monkeypatch):
    s, f, d, psd = fixture(False)
    calls = []
    tables = []
    summarize = binning._summarize

    def capture(model, fid, idx):
        tables.append(fid.copy())
        return summarize(model, fid, idx)

    monkeypatch.setattr(binning, "_summarize", capture)

    def factory(model, ref):
        calls.append(ref)
        return binning.pilot(model, ref)

    def sample(density, bounds, **kwargs):
        points = np.tile(bounds.mean(axis=1), (10, 1))
        points[:, 2:4] = [0.1, -0.1]
        points[:, 0] += np.arange(10) * 0.01
        return SimpleNamespace(points=points, log_density=np.arange(10.0))

    monkeypatch.setattr(staged.nested, "sample", sample)
    result = staged.run(s, f, d, psd, seed=5, pilot_factory=factory)
    assert calls == [r.fiducial for r in result.stages[:-1]]
    assert calls[0].arrival == result.trigger.arrival
    assert len(tables) == 2
    assert not np.allclose(tables[0], tables[1], atol=0.0, rtol=1e-10)


def test_fallback(monkeypatch):
    model = likelihood.from_band(*fixture(False))
    ref = staged.Fiducial({}, {})
    monkeypatch.setattr(binning, "detector_fiducials", lambda *_: np.zeros((2, 256)))
    assert binning.pilot(model, ref) == model.log_likelihood
    monkeypatch.setattr(
        binning,
        "pilot_tables",
        lambda *_: (None, lambda x: jnp.where(x > 0, x, jnp.nan)),
    )
    fn = jax.jit(binning.pilot(SimpleNamespace(log_likelihood=lambda x: -x), ref))
    assert fn(3.0) == 3.0 and fn(-7.0) == 7.0


def test_product_guard():
    with pytest.raises(ValueError, match="portable"):
        binning.pilot(likelihood.from_band(*band(), product_kernel="native"), None)


def test_grid():
    f = np.arange(20.0, 2049.0)
    for tidal in (False, True):
        idx = binning.phase_edges(f, tidal=tidal)
        assert np.all(np.diff(idx) > 0)
        if tidal:
            assert np.diff(f[idx]).max() <= 4
    for bad in ([], [0, 1], [1, 1], [1, 2, 4]):
        with pytest.raises(ValueError):
            binning.phase_edges(bad, tidal=False)


def test_zero_tide_reference():
    """Only the reference loses its tidal phase and taper."""
    s, _, _, _ = band(True)
    f = np.arange(20.0, 2049.0)
    model = likelihood.from_band(
        s, f, {"L1": np.zeros_like(f, dtype=complex)}, {"L1": np.full_like(f, 1e-44)}
    )
    p = {
        "M_c": 1.2001,
        "q": 0.8,
        "chi_1": 0.1,
        "chi_2": -0.1,
        "lambda_1": 1000.0,
        "lambda_2": 1000.0,
    }
    fid = staged.Fiducial(p, {"L1": 0.5})
    no_tides = staged.Fiducial(dict(p, lambda_1=0.0, lambda_2=0.0), fid.arrival)
    h0 = binning.detector_fiducials(model, fid)
    assert np.isfinite(h0).all() and (h0 != 0).all()
    np.testing.assert_array_equal(h0, binning.detector_fiducials(model, no_tides))
    assert p["lambda_1"] == p["lambda_2"] == 1000.0
    _, raw = binning.pilot_tables(model, fid)
    assert raw is not None
    x = model.bounds.mean(axis=1)
    x[1:4] = [0.8, 0.1, -0.1]
    x[-2:] = 1000.0
    physical = model.band.project(model.point(x), model.band.grid)[0]
    assert physical[-1] == 0.0 and abs(physical[0]) > 0.0
