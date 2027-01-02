"""Tests of the prior check that the unit-cube samplers share."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jimgw.core.base import LikelihoodBase
from jimgw.core.jim import Jim
from jimgw.core.prior import CombinePrior, CosinePrior, UniformPrior
from jimgw.core.single_event.data import Data
from jimgw.core.single_event.detector import get_H1, get_L1
from jimgw.core.single_event.helpers import (
    get_default_periodic,
    get_default_sample_transforms,
)
from jimgw.samplers.config import BlackJAXNSAWConfig, LightningConfig
from jimgw.samplers.unit_cube import validate_unit_cube_prior


class _Sky(LikelihoodBase):
    def evaluate(self, params):
        return -0.5 * (params["ra"] - 1.0) ** 2


def _second_repeats(arr):
    """Return a flat prior that repeats outside [0, 1] in the second dimension only."""
    return jnp.where((arr[0] >= 0.0) & (arr[0] <= 1.0), 0.0, -jnp.inf)


def test_a_periodic_dimension_may_repeat():
    validate_unit_cube_prior(
        3, lambda x: _second_repeats(x[:2]) + _second_repeats(x[2:]), [1]
    )


@pytest.mark.parametrize("periodic", [None, [], [0]])
def test_any_other_dimension_may_not_repeat(periodic):
    with pytest.raises(ValueError, match="must return -inf for all points outside"):
        validate_unit_cube_prior(2, _second_repeats, periodic)


def test_a_periodic_dimension_needs_the_same_density_outside():
    def tilted(arr):
        inside = (arr[1] >= 0.0) & (arr[1] <= 1.0)
        return _second_repeats(arr) + jnp.where(inside, 0.0, 0.5)

    with pytest.raises(ValueError, match="must return -inf for all points outside"):
        validate_unit_cube_prior(2, tilted, [1])


@pytest.mark.parametrize("config", [BlackJAXNSAWConfig, LightningConfig])
def test_the_samplers_accept_the_default_sky_coordinates(config):
    """The azimuth about the line between the detectors wraps, so its prior repeats."""
    if config is BlackJAXNSAWConfig:
        pytest.importorskip("blackjax")
    ifos = [get_H1(), get_L1()]
    for ifo in ifos:
        ifo.data = Data.from_td(
            jnp.asarray(np.random.default_rng(0).normal(size=64)),
            1 / 16,
            trigger_time=1126259462.4,
        )
    prior = CombinePrior(
        [
            UniformPrior(0.0, 2 * jnp.pi, parameter_names=["ra"]),
            CosinePrior(parameter_names=["dec"]),
        ]
    )
    transforms = get_default_sample_transforms(prior, ifos, space="unit_cube")
    with jax.enable_x64(True):
        jim = Jim(
            likelihood=_Sky(),
            prior=prior,
            sample_transforms=transforms,
            likelihood_transforms=[],
            sampler_config=config(),
            periodic=get_default_periodic(prior, transforms),
        )
    assert "azimuth_unit" in jim.sampling_parameter_names
