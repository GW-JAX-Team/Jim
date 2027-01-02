"""Small analytic checks for the aligned relative likelihood."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

pytest.importorskip("ripplegw.waveforms.cbc.aligned", exc_type=ModuleNotFoundError)
from jimgw.core.single_event.relative import bin_indices, contract, moments


@pytest.mark.parametrize("epsilon", [0.01, 1.0, 100.0])
def test_edges(epsilon):
    """Cover both endpoints exactly once and enforce the width limit."""
    f = np.arange(20.0, 100.0, 0.25)
    idx = bin_indices(f, epsilon, max_hz=1.1)
    assert idx[0] == 0
    assert idx[-1] == len(f) - 1
    assert np.all((np.diff(idx) > 0) & (np.diff(idx) <= 4))


@pytest.mark.parametrize("edges", [[0, 6], [0, 1, 3, 6], list(range(7))])
def test_affine(edges):
    """Recover a weighted dense sum and its derivative for any affine ratio."""
    f = np.arange(7.0) / 4 + 20
    h = (1 + 1j * f) * 1e-24
    data = (2 - 1j * f) * 1e-24
    psd = np.linspace(1.0, 3.0, 7) * 1e-46
    psd[2] = np.inf
    idx = np.array(edges)
    summary = moments(f, idx, data, h, psd)

    def ratio(x):
        return 2 - 1j + (f - 20.5) * (x + 2j)

    def dense(x):
        y = h * ratio(x)
        return jnp.sum(((data.conj() * y).real - 0.5 * jnp.abs(y) ** 2) / psd)

    def approx(x):
        return contract(summary, ratio(x)[idx])

    for fn in (dense, approx):
        assert np.isfinite(fn(2.0))
    np.testing.assert_allclose(
        jax.value_and_grad(approx)(2.0),
        jax.value_and_grad(dense)(2.0),
        rtol=1e-13,
        atol=0.0,
    )


@pytest.mark.parametrize(
    "edges", [[1, 6], [0, 5], [0, 3, 3, 6], [0, 4, 3, 6], [0.0, 6.0]]
)
def test_invalid_edges(edges):
    """Reject lost bins, reversed intervals and non-integral indexing."""
    f = np.arange(7.0) + 20
    with pytest.raises(ValueError, match="edges"):
        moments(f, np.array(edges), f, f, f)


def tiny_likelihood(tidal=False):
    """Set up a short artificial segment with nonzero complex data."""
    from jimgw.core.single_event.data import Data, PowerSpectrum
    from jimgw.core.single_event.detector import get_H1
    from jimgw.core.single_event.likelihood import TransientLikelihoodFD
    from jimgw.core.single_event.waveform import (
        RippleIMRPhenomD,
        RippleIMRPhenomD_NRTidalv2,
    )

    det = get_H1()
    f = jnp.arange(65, dtype=jnp.float64)
    gps = 1126259462.4
    det.set_data(
        Data.from_fd((2.0 + 1j * f) * 1e-24, f, start_time=gps - 0.75, trigger_time=gps)
    )
    det.set_psd(PowerSpectrum(jnp.full_like(f, 1e-45), f))
    model = RippleIMRPhenomD_NRTidalv2 if tidal else RippleIMRPhenomD
    dense = TransientLikelihoodFD([det], model(f_ref=20.0), f_min=20.0, f_max=63.0)
    params = {
        "M_c": 26.0,
        "eta": 0.23,
        "s1_z": 0.05,
        "s2_z": -0.02,
        "d_L": 500.0,
        "t_c": 0.002,
        "phase_c": 0.3,
        "iota": 0.6,
        "ra": 1.1,
        "dec": 0.4,
        "psi": 0.9,
    }
    if tidal:
        params.update(M_c=1.2, lambda_1=300.0, lambda_2=450.0)
    return dense, params


def test_sparse_likelihood():
    """At full resolution recover a new position, distance, inclination and arrival."""
    from jimgw.core.single_event.relative import AlignedRelativeLikelihood

    dense, p = tiny_likelihood()
    candidate = {**p, "M_c": 26.1, "d_L": 600.0, "t_c": 0.003, "iota": 0.5, "ra": 1.2}
    exact = dense.evaluate(candidate)
    likelihood = AlignedRelativeLikelihood(dense, p, epsilon=0.0, enabled=True)
    assert likelihood.usable
    assert float(likelihood.evaluate(candidate)) == pytest.approx(
        float(exact), abs=1e-9, rel=1e-11
    )
    assert float(
        AlignedRelativeLikelihood(dense, p, epsilon=10.0).evaluate(candidate)
    ) == float(exact)
    singular = AlignedRelativeLikelihood(
        dense, {**p, "M_c": 400.0}, epsilon=1.0, enabled=True
    )
    assert not singular.usable
    assert float(singular.evaluate(candidate)) == float(exact)


def test_tidal_sweep():
    """Different reference tides must yield the same bins while physical tides matter."""
    from jimgw.core.single_event.relative import AlignedRelativeLikelihood

    dense, p = tiny_likelihood(tidal=True)
    approx = AlignedRelativeLikelihood(dense, p, epsilon=0.0, enabled=True)
    no_tides = dict(p, lambda_1=0.0, lambda_2=0.0)
    other = AlignedRelativeLikelihood(dense, no_tides, epsilon=0.0, enabled=True)
    np.testing.assert_array_equal(approx.fiducial, other.fiducial)
    assert not np.array_equal(
        approx.ratios(p, mixed=False)[0], approx.ratios(no_tides, mixed=False)[0]
    )
