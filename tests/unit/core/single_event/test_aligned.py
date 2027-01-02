"""Small aligned-likelihood checks with no catalogue files."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event.aligned import binning, likelihood, proposals
from jimgw.core.single_event.aligned.local_spline import fast_prior

pytest.importorskip(
    "ripplegw.waveforms.cbc.aligned",
    reason="Install ripple with aligned waveform support to run these tests.",
    exc_type=ModuleNotFoundError,
)


def test_conditioned_band():
    """Evaluate the packaged ripple waveform, calibration and proposal together."""
    nodes = np.geomspace(20.0, 160.0, 4)
    calibration = {
        "f": nodes,
        "mu_A": np.zeros_like(nodes),
        "mu_phi": np.zeros_like(nodes),
        "sigma_A": np.full_like(nodes, 0.001),
        "sigma_phi": np.full_like(nodes, 0.001),
    }
    settings = {
        "waveform": "IMRPhenomD",
        "f_ref": 25.0,
        "phase_c": 0.0,
        "gps": 1126259462.4,
        "start": 1126259460.4,
        "df": 1.0,
        "detectors": ["L1"],
        "bounds": {
            "M_c": [20, 32],
            "q_min": 0.5,
            "a_max": 0.8,
            "d_L": [100, 800],
            "t_c": [-0.1, 0.1],
        },
        "lambda_max": None,
        "calibration": {"L1": calibration},
    }
    f = np.arange(25.0, 33.0)
    strain = np.zeros_like(f, dtype=np.complex128)
    model = likelihood.from_band(
        settings, f, {"L1": strain}, {"L1": np.full_like(f, 1e-44)}
    )
    x = jnp.array([26.0, 0.8, 0.2, -0.1, 400.0, 0.4, 0.1, 0.0, 0.3, 0.2])
    p = model.point(x)
    (wave,) = model.band.project(p, model.band.grid)
    expected = -2 * np.vdot(wave, wave).real / 1e-44
    assert expected < 0
    assert model.phase_only(p) == pytest.approx(expected, rel=1e-12, abs=0)
    assert np.isfinite(model.log_density(x))
    chart = proposals.aligned(model, reference_mass=26.0)
    recovered, _ = chart.inverse(chart.forward(x))
    np.testing.assert_allclose(recovered, x, rtol=1e-12, atol=1e-14)
    strict = model.log_likelihood
    assert binning.safe_likelihood(strict, lambda _: 0.0) is strict


@pytest.mark.parametrize(
    ("snr", "width", "errors"),
    [
        (10, 0.03, (0.0, 0.0)),
        (50, 0.03, (0.05, 0.04)),
        (100, 0.03, (0.15, -0.2)),
        (50, 0.1, (-0.3, 0.4)),
    ],
)
def test_calibration_integral(snr, width, errors):
    """Compare with a direct numerical integral, also for shifts above three widths."""
    from scipy.special import i0e

    rng = np.random.default_rng(3)
    n = 40
    h = np.exp(1j * np.cumsum(rng.normal(size=n))) * rng.uniform(0.5, 1.5, n)
    w = snr**2 / np.sum(abs(h) ** 2)
    a, p = errors
    offset = 0.7 + 0.1 * np.linspace(-1, 1, n)
    data = h * (1 + a) * (2 + 1j * p) / (2 - 1j * p) * np.exp(1j * offset)
    match, power = w * data.conj() * h, w * abs(h) ** 2
    result = likelihood.calibration_result(
        [jnp.asarray(match)],
        [jnp.asarray(power)],
        [jnp.ones((n, 1))],
        jnp.full(2, width),
    )
    # Integrate over one amplitude and one phase error in units of their widths.
    x, y = np.meshgrid(
        np.linspace(-25, 25, 2001), np.linspace(-25, 25, 2001), indexing="ij"
    )
    size, phase = 1 + width * x, width * y
    z = abs(match.sum() * size * (2 + 1j * phase) / (2 - 1j * phase))
    logs = np.log(i0e(z)) + z - (power.sum() * size**2 + x**2 + y**2) / 2
    top = logs.max()
    expected = top + np.log(np.exp(logs - top).sum() * 0.025**2 / (2 * np.pi))
    assert result.valid
    np.testing.assert_allclose(result.value, expected, rtol=0, atol=0.2)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("width", "accepted"),
    [
        (1e-5, True),
        (0.1, True),
        (1e3, True),
        (0.0, False),
        (1e-9, False),
        (9.9e-6, False),
        (1.01e3, False),
        (np.inf, False),
        (np.nan, False),
    ],
)
def test_fast_walk_width_range(dtype, width, accepted):
    """The prior of the fast walk refuses widths that single precision cannot hold on CUDA."""
    sigmas = np.full(40, 0.1, dtype=dtype)
    sigmas[7] = width
    band = SimpleNamespace(
        grid=np.ones(12), basis=(np.ones((12, 10)),) * 2, sigmas=sigmas
    )
    if accepted:
        assert np.isfinite(fast_prior(band)).all()
    else:
        with pytest.raises(ValueError, match="standard deviations from 1e-05 to 1000"):
            fast_prior(band)
