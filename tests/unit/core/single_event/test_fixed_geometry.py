"""Fixed-site setup must preserve the physical network and trigger convention."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event import detector, time_utils
from jimgw.core.single_event.aligned import likelihood, proposals, staged


@pytest.mark.parametrize("name", ["H1", "L1", "V1"])
def test_fixed_site(name):
    """Check all aligned presets and the detector responses that use the cached arrays."""
    (default,) = likelihood.network([name])
    (fixed,) = likelihood.network([name], fixed_geometry=True)
    assert not default.is_frozen
    assert fixed.is_frozen
    with pytest.raises(RuntimeError, match="frozen"):
        fixed.latitude = 0.0
    assert fixed.tensor is fixed.tensor
    assert fixed.vertex is fixed.vertex
    np.testing.assert_allclose(fixed.tensor, default.tensor, rtol=0, atol=2e-15)
    np.testing.assert_allclose(fixed.vertex, default.vertex, rtol=0, atol=3e-9)
    ra = jnp.array([0.0, 0.6, 2 * np.pi])
    dec = jnp.array([-np.pi / 2, 0.25, np.pi / 2])
    for site in [fixed, default]:
        assert site.tensor.dtype == site.vertex.dtype == jnp.float64
    a, b = [d.antenna_pattern(ra, dec, 0.7, 1.2) for d in (fixed, default)]
    for mode in ("p", "c"):
        np.testing.assert_allclose(a[mode], b[mode], rtol=0, atol=3e-15)
    np.testing.assert_allclose(
        fixed.delay_from_geocenter(ra, dec, 1.2),
        default.delay_from_geocenter(ra, dec, 1.2),
        rtol=0,
        atol=2e-17,
    )


@pytest.mark.parametrize("gps", [1126259462.4, 1187008882.43])
def test_trigger_angle(gps):
    """Compare the two trigger angles with LAL and uncached Jim."""
    lal = pytest.importorskip("lal")
    actual = time_utils.fixed_greenwich_mean_sidereal_time(gps)
    assert float(actual) == float(time_utils.greenwich_mean_sidereal_time(gps))
    assert float(actual) == lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(gps))


@pytest.mark.parametrize("bad", [True, float("nan"), float("inf"), 1 + 1j, [1.0]])
def test_bad_site_parameter(bad):
    """Validate original inputs before casting or freezing site geometry."""
    with pytest.raises(ValueError, match="latitude must be a finite real scalar"):
        detector.GroundBased2G("test", latitude=bad, fixed_geometry=True)


def test_fixed_site_inside_jit():
    """Frozen site fields must never leak tracers through the preset."""

    def pattern(ra):
        h = detector.get_H1(fixed_geometry=True)
        return h.antenna_pattern(ra, 0.2, 0.3, 0.4)["p"]

    np.testing.assert_allclose(jax.jit(pattern)(0.7), pattern(0.7), rtol=0, atol=2e-15)


@pytest.mark.parametrize(
    "t",
    [
        0.0,
        46828800.0,
        46828801.0,
        1167264016.5,
        1167264017.0,
        1167264018.5,
        1284599889.125,
    ],
)
def test_calendar(t):
    """Exercise exact leap boundaries and subsecond GPS inputs with Jim's convention."""
    expected = time_utils.greenwich_mean_sidereal_time(t)
    assert float(time_utils.fixed_greenwich_mean_sidereal_time(t)) == float(expected)


@pytest.mark.parametrize("tidal", [True, False])
def test_consistent_network_and_refits(tidal, monkeypatch):
    """The native chart, physical beams, proposal and refit share one fixed network."""
    pytest.importorskip("ripplegw.waveforms.cbc.aligned", exc_type=ModuleNotFoundError)
    from jimgw.core.single_event.aligned import coordinates, native
    from jimgw.core.single_event.aligned.sites import response_geometry

    f = np.arange(25.0, 33.0)
    data = {
        n: np.full_like(f, 1e-23 + 1e-24j, dtype=np.complex128) for n in ("L1", "H1")
    }
    psd = {n: np.full_like(f, 1e-44) for n in data}
    nodes = np.geomspace(20.0, 160.0, 4)
    cal = {
        "f": nodes,
        "mu_A": nodes * 0.0001,
        "mu_phi": nodes * 0.001,
        "sigma_A": nodes * 1e-7,
        "sigma_phi": nodes * 1e-7,
    }
    s = {
        "detectors": list(data),
        "calibration": dict.fromkeys(data, cal),
        "gps": 1187008882.43,
        "start": 1187008881.93,
        "waveform": "IMRPhenomD_NRTidalv2" if tidal else "IMRPhenomD",
        "f_ref": 25.0,
        "phase_c": 0.0,
        "df": 1.0,
        "truth": {"ra": 1.0, "dec": 0.4},
        "lambda_max": 5000.0 if tidal else None,
        "bounds": {
            "M_c": [1.2, 1.3] if tidal else [25.0, 25.3],
            "q_min": 0.5,
            "a_max": 0.8,
            "d_L": [100.0, 800.0],
            "t_c": [-0.1, 0.1],
        },
    }
    a, b = [
        likelihood.from_band(s, f, data, psd, fixed_geometry=v) for v in (False, True)
    ]
    x = b.bounds.mean(axis=1)

    def evaluate(model):
        sites, gmst = response_geometry(model)
        chart, bounds = proposals.sampling_chart(model, x[0])
        if not tidal:
            chart, bounds = coordinates.detector_chart(chart, bounds)
        cfg = np.asarray(native._configuration(chart))
        fid = staged.point_fiducial(model, x)
        assert [d.name for d in sites] == list(data)
        assert list(fid.arrival) == list(data)
        beams = model.detector_beams(model.point(x))
        return cfg, list(fid.arrival.values()), np.asarray(beams), bounds, float(gmst)

    expected = evaluate(a)

    def reject(*args, **kwargs):
        pytest.fail("unexpected site reconstruction")

    monkeypatch.setattr(likelihood, "network", reject)
    for actual, ref in zip(evaluate(b), expected, strict=True):
        np.testing.assert_allclose(actual, ref, rtol=1e-14, atol=2e-15)
    assert b.fixed_sites.detectors is response_geometry(b)[0]
    x[7] += 0.01
    assert np.all(
        np.abs(np.asarray(b.detector_beams(b.point(x)))[:, 2] - expected[2][:, 2])
        > 0.009
    )
    s["detectors"].reverse()
    with pytest.raises(ValueError, match="order or epoch"):
        response_geometry(b)
    s["detectors"].reverse()
    s["gps"] += 1
    with pytest.raises(ValueError, match="order or epoch"):
        response_geometry(b)
