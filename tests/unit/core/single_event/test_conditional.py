"""Oracles for proposal measures and coordinate transforms."""

import numpy as np
import pytest

from jimgw.core.single_event.conditional import ConditionalChart, slope_weights

CENTER = np.array([0.0, 0.0, 1.0])


def test_slope():
    """An arbitrary phase origin does not change a time translation."""
    f = np.array([20.0, 31.0, 54.0, 55.0])
    w = slope_weights(f, np.array([1.0, 0.0, 3.0, 5.0]))
    assert w @ (12.0 + 2 * np.pi * f * 0.003) == pytest.approx(0.003)
    with pytest.raises(ValueError, match="Degenerate"):
        slope_weights(f, [1, 0, 0, 0])


@pytest.mark.parametrize("time", [False, True])
@pytest.mark.parametrize("distance", [False, True])
def test_chart(time, distance):
    """Check clipped and smooth regions, pushforward volume and flat prior moments."""
    chart = ConditionalChart(
        0.05, np.array([-0.09, -0.02, 0, 0.03, 0.08]), time, distance
    )
    for m in (-0.049, -0.003, 0.01, 0.049):
        x = np.array([m, 0.007, 0.9])
        y, det = chart.forward(x)
        assert abs(y[1] - x[1]) <= 0.05000000000001
        np.testing.assert_allclose(chart.inverse(y), x, atol=1e-16, rtol=1e-14)
        jac = np.stack(
            [
                (chart.forward(x + d)[0] - chart.forward(x - d)[0]) / 2e-7
                for d in np.eye(3) * 1e-7
            ]
        )
        assert np.linalg.det(jac) == pytest.approx(det, rel=1e-8)
    u, w = np.polynomial.legendre.leggauss(10)
    grid = np.stack(
        np.meshgrid(u * 0.05, u * 0.01, 1 + u * 0.5, indexing="ij"), axis=-1
    )
    y, det = chart.forward(grid)
    density = 1 / det
    # Integrate physical moments over the transformed box using its actual slice widths.
    weights = np.einsum("i,j,k->ijk", w, w, w) * density / 8
    if distance:
        weights /= (1 + grid[..., 0]) ** (5 / 6)
    assert weights.sum() == pytest.approx(1)
    np.testing.assert_allclose(
        weights.ravel() @ chart.inverse(y).reshape(-1, 3), CENTER, atol=1e-14
    )
