"""Independent controls for resampling, phase fallback and rank pairing."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core import nested
from jimgw.core.single_event.aligned import likelihood, reweight


def posterior():
    return nested.Posterior(
        np.array([[0.0], [1.0], [2.0]]),
        np.array([2.0, -3.0, 5.0]),
        np.array([0.6, 0.3, 0.1]),
        3.0,
        0.2,
        0.0,
        np.array([1]),
        np.array([1]),
        0.0,
        3,
        3,
    )


def test_correction():
    post = posterior()
    seen = []

    def exact(x):
        seen.append(len(x))
        return 2 + x[:, 0]

    c = reweight.correct(
        post, lambda x: np.array([0.0, -5.0, 3.0]), exact, seed=5, batch=2
    )
    draws = np.random.default_rng(5).choice(3, 5000, p=post.weights)
    ratios = np.exp(draws)
    assert seen == [2, 2]
    assert c.batch == seen[0]
    np.testing.assert_array_equal(c.count, np.bincount(draws))
    np.testing.assert_allclose(
        c.weights, np.bincount(draws, weights=ratios / ratios.sum())
    )
    assert c.log_evidence == pytest.approx(3 + np.log(ratios.mean()))
    assert c.ess_fraction == pytest.approx(ratios.sum() ** 2 / 5000 / (ratios @ ratios))
    assert c.error == pytest.approx(
        np.hypot(0.2, ratios.std(ddof=1) / np.sqrt(5000) / ratios.mean())
    )


@pytest.mark.parametrize(
    "weights", [[], [0.1, 0.0, 0.0], [-1.0, 1.0, 1.0], [np.nan, 0.0, 1.0]]
)
def test_bad_weights(weights):
    with pytest.raises(ValueError, match="posterior"):
        reweight.correct(
            replace(posterior(), weights=np.array(weights)), None, None, seed=1
        )


def test_bad_exact():
    with pytest.raises(ValueError, match="dense"):
        reweight.correct(
            posterior(), lambda x: x[:, 0], lambda x: np.full(len(x), np.nan), seed=1
        )


def test_calibration_branch():
    r = likelihood.CalibrationResult(jnp.nan, 5.0, jnp.nan, jnp.nan, False)
    assert r.phase_fallback() == 5.0
    assert r._replace(valid=True, value=7.0).phase_fallback() == 7.0
    assert np.isnan(r._replace(base=-np.inf).phase_fallback())


def test_rank_cutoff():
    # The second and third ranks tie, but higher proposals can still move.
    levels = jnp.array([0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], dtype=jnp.float32)
    points = levels[:, None] / 10 + 0.1
    args = (
        jax.random.key(1),
        points,
        levels,
        jnp.array([8]),
        jnp.ones(1, dtype=jnp.float32),
    )

    def run(paired):
        return nested._kernel(lambda x: x[:, 0] + 8, 8, 2, 1, 0.1, paired=paired)(*args)

    assert run(False).invalid
    result = run(True)
    assert not result.invalid
    np.testing.assert_array_equal(result.levels[2:], levels[2:])
    assert result.remaining.dtype == jnp.float64


def test_unit_box():
    box = np.array([[1.2, 1.200001]])
    r = reweight.unit_walk(
        nested.sample,
        lambda x: jnp.log(1.0e6) + jnp.log(2.0e6 * (x[0] - 1.2)),
        box,
        seed=3,
        n_live=64,
        n_delete=8,
        stages=(nested.Stage(0, 20),),
    )
    assert abs(r.log_evidence) < 0.4
    np.testing.assert_allclose(
        r.log_density, np.log(2.0e12 * (r.points[:, 0] - 1.2)), atol=2e-6, rtol=0
    )
