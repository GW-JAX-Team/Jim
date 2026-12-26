"""Small aligned-likelihood checks with no catalogue files."""

import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event.aligned import binning, likelihood, proposals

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
