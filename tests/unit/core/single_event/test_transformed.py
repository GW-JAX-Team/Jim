"""Small transformed inference controls in both physical prior layouts."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.single_event.aligned import likelihood, proposals, staged

from .test_staged import band


@pytest.mark.parametrize("tidal", [False, True])
def test_run(tidal):
    args = band(tidal)
    plan = staged.Schedule(12, 2, 112)
    result = staged.run(
        *args,
        seed=4,
        pilot=plan,
        final=plan,
        chunk_size=2,
        dlogz=1.0,
        max_iter=160,
        transformed=True,
    )
    model = likelihood.from_band(*args)
    assert result.transformed
    for stage in result.stages:
        post = stage.posterior
        assert np.isfinite(post.log_evidence)
        assert post.weights.sum() == pytest.approx(1.0)
        assert np.all(np.diff(stage.sampling_log_density) >= 0)
        assert post.support_hits < post.support_trials
        # Independently integrate in chart volume with the measured support.
        counts = np.r_[np.tile([12.0, 11.0], len(post.accepted)), np.arange(12, 0, -1)]
        volume = np.r_[1.0, np.cumprod(np.exp(-1.0 / counts))]
        quadrature = -np.diff(volume) * np.exp(stage.sampling_log_density)
        np.testing.assert_allclose(
            post.weights, quadrature / quadrature.sum(), rtol=1.0e-10, atol=0.0
        )
        full = np.prod(np.diff(stage.sampling_bounds, axis=1))
        assert post.log_evidence == pytest.approx(
            np.log(quadrature.sum() * full * post.support_hits / post.support_trials),
            abs=1.0e-10,
        )
        assert stage.sampling_bounds[4, 1] == (4000 if tidal else 2000)
        prior = np.asarray(jax.vmap(model.log_prior)(post.points))
        assert np.isfinite(prior).all()
        if stage.refit_indices:
            ranking = post.log_density - prior
            np.testing.assert_array_equal(np.argsort(ranking)[-8:], stage.refit_indices)
            np.testing.assert_allclose(
                ranking[list(stage.refit_indices)],
                stage.refit_scores,
                rtol=1.0e-8,
                atol=1.0e-10,
            )


@pytest.mark.parametrize("tidal", [False, True])
def test_box(tidal):
    model = likelihood.from_band(*band(tidal))
    mass = model.bounds[0, 0]
    chart, box = proposals.sampling_chart(model, mass)
    x = jnp.asarray(model.bounds.mean(axis=1)).at[2:4].set(jnp.array([0.25, -0.11]))
    for transform in (chart, replace(chart, response=lambda _: 0.0)):
        c = transform.forward(x)
        assert np.all((c > box[:, 0]) & (c < box[:, 1]))
        y, det = transform.inverse(c)
        np.testing.assert_allclose(y, x, rtol=1e-13, atol=1e-14)
        jac = jax.jacfwd(lambda z, transform=transform: transform.inverse(z)[0])(c)
        assert float(det) == pytest.approx(
            np.linalg.slogdet(np.array(jac))[1], abs=1e-12
        )
        assert c[7] == pytest.approx(
            float(x[7] - transform.shift(model.point(x))), abs=1e-14
        )
        pulled = transform.log_prior
        assert float(pulled(c)) == pytest.approx(float(model.log_prior(x) + det))
        assert jnp.isneginf(pulled(c.at[7].set(box[7, 0])))
        assert jnp.isneginf(pulled(c.at[4].set(1e-10)))
        assert jnp.isneginf(pulled(c.at[3].set(0.0)))
    # Uniform physical distance integrated over two disjoint support segments.
    blind = replace(chart, response=lambda _: 0.0)
    lo, hi = model.bounds[4]
    width = hi - lo

    def density(y):
        z = (y[4] - lo) / width
        valid = ((z > 0) & (z < 0.25)) | ((z > 0.75) & (z < 1))
        return jnp.where(valid, jnp.log(2.0 / width), -jnp.inf)

    c = blind.forward(x)
    _, full = blind.inverse(c)
    other = full - jnp.log(blind.minimum_scale)
    grid = (np.arange(800) + 0.5) * box[4, 1] / 800
    values = jax.vmap(lambda d: blind.pullback(c.at[4].set(d), density))(grid)
    assert float(jnp.exp(values - other).mean() * box[4, 1]) == pytest.approx(
        1.0, abs=1e-12
    )


def test_one_bin():
    s, f, d, psd = band()
    psd["L1"][:-1] = np.inf
    model = likelihood.from_band(s, f, d, psd)
    with pytest.raises(ValueError, match="two distinct"):
        proposals.sampling_chart(model, 25.0)
