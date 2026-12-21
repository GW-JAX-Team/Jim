"""Direct controls for the aligned pilot at the PhenomD termination."""

import jax
import numpy as np

from jimgw.core.single_event.aligned import binning, likelihood, staged

from .test_staged import band


def test_cutoff():
    s, _, _, _ = band()
    s["bounds"]["M_c"] = [20.0, 32.0]
    f = np.arange(20.0, 1025.0)
    noise = np.full_like(f, 1.0e-44)
    noise[:7] = np.inf
    data = np.full(f.size, 1.0e-23 + 2.0e-24j)
    model = likelihood.from_band(s, f, {"L1": data}, {"L1": noise})
    ref = staged.Fiducial(
        {"M_c": 28.0, "q": 0.8, "chi_1": 0.1, "chi_2": -0.1}, {"L1": 0.5}
    )
    fid = binning.detector_fiducials(model, ref)[0]
    assert fid[0] != 0 and fid[-1] == 0
    idx, score = binning.pilot_tables(model, ref)
    assert score is not None and len(idx) < len(f)
    x = model.bounds.mean(axis=1)
    x[:4] = [21.0, 0.8, 0.1, -0.1]
    b = model.band
    wave = np.asarray(b.project(model.point(x), b.grid[idx])[0])
    valid = fid[idx] != 0
    assert (wave[~valid] != 0).any()
    ratio = np.zeros_like(wave)
    ratio[valid] = wave[valid] / fid[idx][valid]
    h = fid * np.interp(f, f[idx], ratio)
    assert (h[fid == 0] == 0).all()
    z = b.weights[0] * b.data[0].conj() * h
    power = b.weights[0] * np.abs(h) ** 2
    oracle = likelihood.calibration_result([z], [power], b.basis, b.sigmas)
    assert oracle.valid
    np.testing.assert_allclose(jax.jit(score)(x), oracle.value, rtol=1.0e-10, atol=0.0)
    # A detector with only out-of-band noise support must fall back.
    noise[fid != 0] = np.inf
    empty = likelihood.from_band(s, f, {"L1": data}, {"L1": noise})
    assert binning.pilot_tables(empty, ref)[1] is None


def test_mask_contract():
    """Only allow terminal zeros and keep derivatives finite on both branches."""
    import jax.numpy as jnp

    w = np.ones(4)
    h = np.array([1.0, 2.0, 0.0, 0.0])
    assert not binning._usable(h, w, False)
    assert binning._usable(h, w, True)
    assert not binning._usable(np.array([1.0, 0.0, 1.0, 0.0]), w, True)
    assert not binning._usable(h, np.array([0.0, 0.0, 1.0, 1.0]), True)
    ref = jnp.asarray(h, dtype=complex)
    grad = jax.grad(lambda x: binning._ratio(x, ref).real.sum())(jnp.ones(4))
    np.testing.assert_array_equal(grad, [1.0, 0.5, 0.0, 0.0])
