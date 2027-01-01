"""Lightning operates on flat sampling coordinates and a scalar log likelihood."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pydantic import ValidationError

from jimgw.samplers import build_sampler
from jimgw.samplers.config import LightningConfig


def prior(x):
    return jnp.where(jnp.all((x >= 0) & (x <= 1)), 0.0, -jnp.inf)


def likelihood(x):
    return jnp.log(2 * x[0])


def make_sampler(**kwargs):
    return build_sampler(
        LightningConfig(n_live=32, n_delete=4, steps=40, max_iter=100, chunk_size=2),
        n_dims=1,
        log_prior_fn=kwargs.pop("log_prior_fn", prior),
        log_likelihood_fn=kwargs.pop("log_likelihood_fn", likelihood),
        log_posterior_fn=lambda x: prior(x) + likelihood(x),
        **kwargs,
    )


def test_registered_sampler_replays_unit_box():
    """The normalized density 2x on [0,1] has log evidence zero and mean 2/3."""
    from jimgw.core import nested

    key = jax.random.key(3)
    initial = nested.initial_batch(jax.random.split(key)[0], 0, 32, 1, jnp.float64)[:32]
    reference = nested.sample(
        likelihood,
        [[0.0, 1.0]],
        seed=3,
        n_live=32,
        n_delete=4,
        max_iter=100,
        chunk_size=2,
        paired=True,
    )
    sampler = make_sampler()
    with pytest.raises(RuntimeError, match="before"):
        sampler.get_samples()
    sampler.sample(key, initial)
    diag = sampler.get_diagnostics()
    assert diag["log_Z"] == reference.log_evidence
    assert diag["log_Z"] == pytest.approx(0.0, abs=0.25)
    assert np.isfinite(diag["log_Z_error"])
    np.testing.assert_array_equal(diag["n_accept_history"], reference.accepted)
    samples = sampler.get_samples()
    x = samples["samples"][:, 0]
    assert x.mean() == pytest.approx(2 / 3, abs=0.12)
    np.testing.assert_allclose(samples["log_likelihood"], np.log(2 * x))
    sampler.sample(key, initial)
    np.testing.assert_array_equal(samples["samples"], sampler.get_samples()["samples"])
    assert diag["log_Z_error"] == sampler.get_diagnostics()["log_Z_error"]


@pytest.mark.parametrize(
    "settings",
    [
        {"n_live": 132, "n_delete": 129},
        {"steps": 0},
        {"n_delete": True},
        {"chunk_size": 3},
        {"backend": "cuda"},
        {"dlogz": 0.0},
    ],
)
def test_bad_schedule(settings):
    with pytest.raises(ValidationError):
        LightningConfig(**settings)


def test_invalid_prior_and_initial_state():
    with pytest.raises(ValueError, match="must return 0"):
        make_sampler(log_prior_fn=likelihood)
    sampler = make_sampler()
    key = jax.random.key(1)
    for points in (
        np.empty((0, 1)),
        np.ones((32, 2)),
        np.full((32, 1), np.nan),
        np.full((32, 1), 1.01),
    ):
        with pytest.raises(ValueError, match="initial_position"):
            sampler.sample(key, points)


def test_reject_incomplete_or_vector_prior():
    with pytest.raises(ValueError, match="outside"):
        build_sampler(
            LightningConfig(),
            n_dims=2,
            log_prior_fn=lambda x: prior(x[:1]),
            log_likelihood_fn=likelihood,
            log_posterior_fn=likelihood,
        )
    with pytest.raises(ValueError, match="scalar"):
        make_sampler(log_prior_fn=lambda x: jnp.atleast_1d(prior(x)))


def test_invalid_scores_and_periodic_indices():
    with pytest.raises(ValueError, match="out of bounds"):
        make_sampler(periodic=[1])
    points = jnp.linspace(0.01, 0.99, 32)[:, None]
    key = jax.random.key(42)
    with pytest.raises(ValueError, match="scalar"):
        make_sampler(log_likelihood_fn=lambda x: x).sample(key, points)
    with pytest.raises(ValueError, match="one that is finite"):
        make_sampler(log_likelihood_fn=lambda x: jnp.log(-x[0])).sample(key, points)
    with pytest.raises(ValueError, match="stalled"):
        make_sampler(log_likelihood_fn=lambda x: x[0] * 0.0).sample(key, points)


def test_live_points_may_have_zero_likelihood():
    """The density 2x above 0.3 and zero below has the evidence 0.91, also if live points start below."""
    sampler = build_sampler(
        LightningConfig(n_live=512, n_delete=64, steps=40, max_iter=200),
        n_dims=1,
        log_prior_fn=prior,
        log_likelihood_fn=lambda x: jnp.where(x[0] > 0.3, likelihood(x), -jnp.inf),
        log_posterior_fn=likelihood,
    )
    points = jax.random.uniform(jax.random.key(1), (512, 1))
    assert (points < 0.3).sum() > 100
    sampler.sample(jax.random.key(2), points)
    samples, diagnostics = sampler.get_samples(), sampler.get_diagnostics()
    assert samples["samples"].min() > 0.3
    np.testing.assert_allclose(diagnostics["log_Z"], np.log(0.91), atol=0.06)
    mean = 2 / 3 * (1 - 0.3**3) / 0.91
    np.testing.assert_allclose(samples["samples"].mean(), mean, atol=0.03)
    with pytest.raises(ValueError, match="one that is finite"):
        make_sampler(log_likelihood_fn=lambda x: x[0] - jnp.inf).sample(
            jax.random.key(42), points[:32]
        )
