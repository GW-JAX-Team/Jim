import jax
import jax.numpy as jnp
import pytest
from jax.scipy.special import logsumexp

from jimgw.core.prior import UniformPrior
from jimgw.core.single_event.marginalization import (
    CombinedMarginalization,
    DistanceMarginalization,
    Marginalization,
    PhaseMarginalization,
    TimeMarginalization,
)


class _TrivialMarginalization(Marginalization):
    """Marginalization that leaves the integrand as it is."""

    def __init__(self, name, is_analytic=False):
        self.reference_parameters = {name: 0.0}
        self.is_analytic = is_analytic

    def _check_assumptions(self, detectors, waveform, frequencies):
        pass

    def marginalize(self, d_inner_h, h_inner_h, integrand):
        return integrand(d_inner_h, h_inner_h)


def _distance():
    return DistanceMarginalization(UniformPrior(100.0, 1000.0, ["d_L"]))


@pytest.mark.parametrize("member", sorted(Marginalization.__abstractmethods__))
def test_a_subclass_must_define_every_abstract_member(member):
    members = {name: None for name in Marginalization.__abstractmethods__ - {member}}
    incomplete = type("Incomplete", (Marginalization,), members)
    with pytest.raises(TypeError, match=member):
        incomplete()


class TestCombination:
    @pytest.mark.parametrize("numerical", [_distance(), TimeMarginalization()])
    @pytest.mark.parametrize("reverse", [False, True])
    def test_the_analytic_marginalization_is_innermost(self, numerical, reverse):
        phase = PhaseMarginalization()
        given = [phase, numerical] if reverse else [numerical, phase]
        assert CombinedMarginalization(given).components == (numerical, phase)

    def test_no_marginalization(self):
        assert CombinedMarginalization([]).components == ()

    @pytest.mark.parametrize(
        ("is_analytic", "reason"),
        [(False, "too slow"), (True, "the formula of each")],
    )
    def test_two_of_the_same_kind_raise(self, is_analytic, reason):
        with pytest.raises(ValueError, match=reason):
            CombinedMarginalization(
                [_TrivialMarginalization(name, is_analytic) for name in "ab"]
            )

    def test_a_repeated_parameter_raises(self):
        with pytest.raises(ValueError, match="phase_c is marginalized more than once"):
            CombinedMarginalization([PhaseMarginalization(), PhaseMarginalization()])


class TestMarginalize:
    d_inner_h = jnp.asarray(30.0 + 12.0j)
    h_inner_h = jnp.asarray(50.0)

    def test_no_marginalization_is_the_likelihood(self):
        assert (
            CombinedMarginalization(()).marginalize(self.d_inner_h, self.h_inner_h)
            == 30.0 - 25.0
        )

    def test_phase_matches_quadrature(self):
        phases = jnp.linspace(0.0, 2 * jnp.pi, 1000, endpoint=False)
        values = (self.d_inner_h * jnp.exp(2j * phases)).real - self.h_inner_h / 2
        assert jnp.isclose(
            CombinedMarginalization((PhaseMarginalization(),)).marginalize(
                self.d_inner_h, self.h_inner_h
            ),
            logsumexp(values) - jnp.log(1000),
            rtol=1e-13,
        )

    @pytest.mark.parametrize("phase", [False, True])
    def test_distance_matches_quadrature(self, phase):
        distance = _distance()
        inner = (PhaseMarginalization(),) if phase else ()
        scaling = distance.reference_parameters["d_L"] / jnp.linspace(
            100.0, 1000.0, 200_001
        )
        values = CombinedMarginalization(inner).marginalize(
            self.d_inner_h * scaling, self.h_inner_h * scaling**2
        )
        # Trapezoidal rule with the prior density 1 / 900.
        weights = jnp.ones(200_001).at[jnp.array([0, -1])].set(0.5) / 200_000
        assert jnp.isclose(
            CombinedMarginalization((distance, *inner)).marginalize(
                self.d_inner_h, self.h_inner_h
            ),
            logsumexp(values, b=weights),
            atol=1e-3,
        )

    @pytest.mark.parametrize("combine_phase", [False, True])
    def test_gradients_are_finite(self, combine_phase):
        inner = (PhaseMarginalization(),) if combine_phase else ()

        def log_likelihood(x, h_inner_h):
            return CombinedMarginalization((_distance(), *inner)).marginalize(
                x * (1 + 0.4j), h_inner_h
            )

        gradient = jax.grad(log_likelihood, argnums=(0, 1))(30.0, self.h_inner_h)
        assert jnp.all(jnp.isfinite(jnp.asarray(gradient)))
