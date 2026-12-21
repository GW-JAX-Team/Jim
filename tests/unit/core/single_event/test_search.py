"""Small analytic controls for the aligned search."""

import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip(
    "ripplegw.waveforms.cbc.aligned",
    reason="Install ripple with aligned waveform support to run these tests.",
    exc_type=ModuleNotFoundError,
)


def test_banks():
    from jimgw.core.single_event.search import template_bank

    bank = template_bank("IMRPhenomD", (20, 20.25), 0.5)
    assert bank.shape == (12, 3)
    np.testing.assert_array_equal(
        bank[:6, 1:], [[q, c] for q in (1, 0.5) for c in (-0.2, 0.15, 0.5)]
    )
    np.testing.assert_allclose(bank[::6, 0], [20, 20 * np.exp(0.01)])
    tide = template_bank("IMRPhenomD_NRTidalv2", (1.2, 1.2002), 0.5)
    assert tide.shape == (2, 3)
    np.testing.assert_array_equal(tide[:, 1:], [[0.9, 0.0]] * 2)
    for limits in ([], (2, 2), (0, 1), (np.nan, 1)):
        with pytest.raises(ValueError, match="bounds"):
            template_bank("IMRPhenomD", limits, 0.5)


@pytest.mark.parametrize("mixed", [False, True])
def test_direct_sum(mixed):
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    from jimgw.core.single_event.search import search

    f = np.arange(25.0, 54.0)
    # Choose the second of three equal-mass templates and distinct arrival
    # times across the periodic boundary. The FFT uses 32 time samples.
    params = jnp.array([24.0, 0.25, 0.15, 0.15, 1.0, 0.0, 0.0])
    amp, phase = aligned_parts(jnp.asarray(f), params, 25.0)
    h = np.asarray(amp * jnp.exp(1j * phase))
    times = np.array([31 / 32, 2 / 32])
    data = np.exp(-2j * np.pi * times[:, None] * f) * h / 200
    psd = (
        np.array([np.linspace(1.0, 2.0, len(f)), np.linspace(3.0, 1.0, len(f))]) * 1e-45
    )
    model = {
        "waveform": "IMRPhenomD",
        "detectors": ["L1", "H1"],
        "gps": 10.0,
        "start": 10.0,
        "df": 1.0,
        "f_ref": 25.0,
        "bounds": {"M_c": [24.0, 24.1], "q_min": 0.8},
    }
    result = search(
        model,
        f,
        dict(zip(model["detectors"], data, strict=True)),
        dict(zip(model["detectors"], psd, strict=True)),
        mixed=mixed,
        batch_size=2,
    )
    np.testing.assert_array_equal(list(result.arrival.values()), times)
    assert result.chi == 0.15
    assert result.n_templates == 3
    direct = np.sum(
        4 * h.conj() * data * np.exp(2j * np.pi * times[:, None] * f) / psd, axis=1
    )
    expected = abs(direct) ** 2 / np.sum(4 * abs(h) ** 2 / psd, axis=1)
    np.testing.assert_allclose(
        list(result.snr_squared.values()),
        expected,
        rtol=2e-6 if mixed else 1e-11,
        atol=0,
    )


def test_tidal_search_band():
    """Exclude high-frequency contamination, including the first bin above 1024 Hz."""
    from jimgw.core.single_event.search import search

    model = {
        "waveform": "IMRPhenomD_NRTidalv2",
        "detectors": ["H1"],
        "gps": 10.0,
        "start": 10.0,
        "df": 1.0,
        "f_ref": 25.0,
        "bounds": {"M_c": [1.2, 1.20001], "q_min": 0.5},
    }
    f = np.arange(1018.0, 1028.0)
    d = np.full(f.shape, 1e-23j)
    psd = np.full_like(f, 1e-46)

    def peak(f, d, noise, **kwargs):
        return search(model, f, {"H1": d}, {"H1": noise}, **kwargs)

    expected = peak(f[:7], d[:7], psd[:7])
    d[7:] = 1e-14j
    assert peak(f, d, psd) == expected
    d[6] = 1e-15j
    assert peak(f, d, psd).snr_squared["H1"] > expected.snr_squared["H1"]
    assert expected.n_templates == 1
    assert expected.q == 0.9 and expected.chi == 0.0
    with pytest.raises(ValueError, match="tidal search band"):
        peak(f[6:], d[6:], psd[6:])
    with pytest.raises(ValueError, match="frequency grid"):
        peak(f[:0], d[:0], psd[:0])
    with pytest.raises(ValueError, match="strain or PSD"):
        peak(f, d, psd * 0.0)
    with pytest.raises(ValueError, match="network peak"):
        peak(f, d * 0.0, psd)
    with pytest.raises(ValueError, match="batch size"):
        peak(f, d, psd, batch_size=0)
    model["start"] = 9.95
    with pytest.raises(ValueError, match="arrival window"):
        peak(f, d, psd, window=0.01)


def test_network_peak_and_time_window():
    """The first detector favors a different spin and a stronger late peak lies outside the window."""
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    from jimgw.core.single_event.search import search

    f = np.arange(25.0, 57.0)
    settings = {
        "waveform": "IMRPhenomD",
        "detectors": ["H1", "L1"],
        "gps": 100.0,
        "start": 100.0,
        "df": 1.0,
        "f_ref": 25.0,
        "bounds": {"M_c": [24.0, 24.1], "q_min": 0.8},
    }

    def template(chi):
        p = jnp.array([24.0, 0.25, chi, chi, 1.0, 0.0, 0.0])
        amplitude, phase = aligned_parts(jnp.asarray(f), p, 25.0)
        return np.asarray(amplitude * jnp.exp(1j * phase))

    data = {"H1": template(-0.2) / 1000, "L1": template(0.5) / 100}
    noise = {name: np.full_like(f, 1e-45) for name in data}
    assert search(settings, f, data, noise).chi == 0.5
    single = {**settings, "detectors": ["H1"]}
    assert search(single, f, {"H1": data["H1"]}, {"H1": noise["H1"]}).chi == -0.2
    late = {"H1": data["H1"] * np.exp(-2j * np.pi * f * 0.25)}
    narrow = search(single, f, late, {"H1": noise["H1"]}, window=0.01)
    wide = search(single, f, late, {"H1": noise["H1"]}, window=0.3)
    assert narrow.arrival["H1"] == 0
    assert wide.arrival["H1"] == 0.25
    assert wide.snr_squared["H1"] > narrow.snr_squared["H1"]


def test_detector_mask():
    """A later low-frequency start excludes the marked bins from numerator and norm."""
    from jimgw.core.single_event.search import search

    f = np.arange(25.0, 57.0)
    settings = {
        "waveform": "IMRPhenomD",
        "detectors": ["H1", "L1"],
        "gps": 100.0,
        "start": 100.0,
        "df": 1.0,
        "f_ref": 25.0,
        "bounds": {"M_c": [24.0, 24.1], "q_min": 0.8},
    }
    data = {n: np.full(len(f), 1e-24j) for n in settings["detectors"]}
    psd = {n: np.full_like(f, 1e-46) for n in data}
    psd["L1"][:6] = np.inf
    expected = search(settings, f, data, psd)
    data["L1"][:6] = 1e-13j
    assert search(settings, f, data, psd) == expected
    psd["L1"][8] = np.inf
    with pytest.raises(ValueError, match="prefix"):
        search(settings, f, data, psd)
    psd["L1"][:] = np.inf
    with pytest.raises(ValueError, match="usable PSD"):
        search(settings, f, data, psd)
    psd["L1"][6:] = 1e-46
    for bad in (np.nan, -np.inf, 0.0, -1.0):
        psd["L1"][0] = bad
        with pytest.raises(ValueError, match="strain or PSD"):
            search(settings, f, data, psd)
