"""Marginalizations of the likelihood over source parameters."""

import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from copy import copy
from functools import partial
from typing import Literal, Optional, Self, final

import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from jaxtyping import Array, Complex, Float
from ripplegw.interfaces import Waveform
from scipy.fft import next_fast_len

from jimgw.core.prior import Prior
from jimgw.core.single_event.detector import Detector
from jimgw.core.utils import log_i0
from jimgw.typing import FloatScalar

logger = logging.getLogger(__name__)


# ----------------------------------------------------------------------
# Base class
# ----------------------------------------------------------------------


class Marginalization(ABC):
    r"""Integral of the likelihood over the prior of one or more parameters.

    The likelihood depends on the marginalized parameters through two inner
    products of the data $d$ and the template $h$, summed over the detectors:
    ``d_inner_h`` $= \langle d, h \rangle$ and ``h_inner_h`` $= \langle h, h \rangle$.
    Its logarithm is $\mathrm{Re}\langle d, h \rangle - \langle h, h \rangle / 2$.

    Attributes:
        reference_parameters: The marginalized parameters and their values in the
            template.
        is_analytic: Whether the integral is a formula, rather than a sum over a grid.
        inner_product_axes: Axes of the ``d_inner_h`` that `marginalize` takes, for
            example one value per frequency. By default it is a single number, the total.
    """

    reference_parameters: dict[str, float]
    is_analytic: bool
    inner_product_axes: tuple[Literal["frequency"], ...] = ()

    @final
    @property
    def parameter_names(self) -> tuple[str, ...]:
        """Parameters that are integrated out."""
        return tuple(self.reference_parameters)

    @final
    def prepare(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> Self:
        """Return a copy that is checked and ready for one likelihood.

        Args:
            detectors: Detectors of the likelihood, with their data.
            waveform: Waveform model of the likelihood.
            frequencies: Frequencies at which the likelihood is evaluated.

        Raises:
            ValueError: If the marginalization is not valid for the likelihood.
        """
        # A copy, so that one marginalization can be given to several likelihoods.
        prepared = copy(self)
        prepared._check_assumptions(detectors, waveform, frequencies)
        prepared._precompute(detectors, waveform, frequencies)
        return prepared

    @abstractmethod
    def _check_assumptions(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> None:
        """Raise an error if the result would be wrong, warn if it may be inaccurate."""

    def _precompute(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> None:
        """Store what ``marginalize`` needs from the likelihood; nothing by default."""

    @abstractmethod
    def marginalize(
        self,
        d_inner_h: Complex[Array, "..."],
        h_inner_h: Float[Array, "..."],
        integrand: Callable[..., Float[Array, "..."]],
    ) -> Float[Array, "..."]:
        r"""Return the log of the likelihood integrated over the prior of the parameters.

        Args:
            d_inner_h: Inner product of the data and the template at the reference
                values; its last axes are ``inner_product_axes``.
            h_inner_h: Inner product of the template with itself.
            integrand: Log-likelihood to integrate, as a function of ``d_inner_h`` and
                ``h_inner_h``; it may already be marginalized over other parameters.
                An analytic integral does not use it: its formula is for
                $\mathrm{Re}\langle d, h \rangle - \langle h, h \rangle / 2$.
        """


# ----------------------------------------------------------------------
# Combination
# ----------------------------------------------------------------------


class CombinedMarginalization:
    r"""Marginalizations applied together, one integral inside the other.

    One numerical and one analytic marginalization can be combined. The analytic one
    is innermost, because its formula is for a likelihood that is not marginalized yet.

    Args:
        marginalizations: Marginalizations in any order.

    Attributes:
        components: The marginalizations, from the outermost to the innermost.
        parameter_names: Parameters that are integrated out by any of them.
        reference_parameters: These parameters and their values in the template.
        inner_product_axes: Axes of ``d_inner_h`` that any of them needs.

    Raises:
        ValueError: If the marginalizations cannot be combined.
    """

    def __init__(self, marginalizations: Sequence[Marginalization]) -> None:
        names = [name for m in marginalizations for name in m.parameter_names]
        for name in names:
            if names.count(name) > 1:
                raise ValueError(f"{name} is marginalized more than once.")
        numerical = [m for m in marginalizations if not m.is_analytic]
        analytic = [m for m in marginalizations if m.is_analytic]
        for group, reason in (
            (numerical, "it would be too slow"),
            (analytic, "the formula of each assumes that the other is not used"),
        ):
            if len(group) > 1:
                classes = " and ".join(type(m).__name__ for m in group)
                raise ValueError(
                    f"{classes} cannot be used together, because {reason}. Keep one "
                    "of them and sample the other parameters."
                )
        self.components = (*numerical, *analytic)
        self.parameter_names = tuple(
            name for m in self.components for name in m.parameter_names
        )
        self.reference_parameters = {
            name: value
            for m in self.components
            for name, value in m.reference_parameters.items()
        }
        self.inner_product_axes = tuple(
            dict.fromkeys(
                axis for m in self.components for axis in m.inner_product_axes
            )
        )

    def prepare(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> Self:
        """Return a copy whose components are checked and ready for one likelihood."""
        return type(self)(
            [m.prepare(detectors, waveform, frequencies) for m in self.components]
        )

    def marginalize(
        self, d_inner_h: Complex[Array, "..."], h_inner_h: Float[Array, "..."]
    ) -> Float[Array, "..."]:
        r"""Return the log of the likelihood integrated over all the parameters.

        Args:
            d_inner_h: Inner product $\langle d, h \rangle$ of the data and the
                template; its last axes are ``inner_product_axes``.
            h_inner_h: Inner product $\langle h, h \rangle$ of the template with itself.
        """

        def integrand(d_inner_h, h_inner_h):
            return d_inner_h.real - h_inner_h / 2

        for marginalization in reversed(self.components):
            integrand = partial(marginalization.marginalize, integrand=integrand)
        return integrand(d_inner_h, h_inner_h)


# ----------------------------------------------------------------------
# Phase
# ----------------------------------------------------------------------


class PhaseMarginalization(Marginalization):
    """Marginalization over ``phase_c`` with a uniform prior.

    It is exact for a signal with only the (2, 2) mode.
    """

    is_analytic = True

    def __init__(self) -> None:
        self.reference_parameters = {"phase_c": 0.0}

    def _check_assumptions(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> None:
        metadata = getattr(waveform, "waveform_metadata", {})
        reasons = []
        if metadata.get("is_precessing"):
            reasons.append("precession")
        if (metadata.get("highest_mode") or 2) > 2:
            reasons.append(f"modes up to m = {metadata['highest_mode']}")
        if reasons:
            logger.warning(
                "PhaseMarginalization assumes a signal with only the (2, 2) mode, "
                "but %r has %s, so the marginalized likelihood may be inaccurate.",
                waveform,
                " and ".join(reasons),
            )

    def marginalize(
        self,
        d_inner_h: Complex[Array, "..."],
        h_inner_h: Float[Array, "..."],
        integrand: Callable[..., Float[Array, "..."]],
    ) -> Float[Array, "..."]:
        return log_i0(jnp.abs(d_inner_h)) - h_inner_h / 2


# ----------------------------------------------------------------------
# Distance
# ----------------------------------------------------------------------


class DistanceMarginalization(Marginalization):
    r"""Marginalization over ``d_L`` on a uniform grid in distance.

    Args:
        distance_prior: Bounded one-dimensional prior on ``d_L``.
        n_dist_points: Number of grid points.
        ref_dist: Distance of the template in $\mathrm{Mpc}$. Defaults to the
            midpoint of the prior.
    """

    is_analytic = False

    def __init__(
        self,
        distance_prior: Prior,
        n_dist_points: int = 10000,
        ref_dist: Optional[float] = None,
    ) -> None:
        # --------------------------------------------------------------
        # Input validation
        # --------------------------------------------------------------

        if n_dist_points < 2:
            raise ValueError(f"n_dist_points must be at least 2, got {n_dist_points}.")
        if ref_dist is not None and not (jnp.isfinite(ref_dist) and ref_dist > 0):
            raise ValueError("ref_dist must be finite and positive.")
        if list(distance_prior.parameter_names) != ["d_L"]:
            raise ValueError(
                f"distance_prior must be a 1D prior with parameter_names=['d_L'], "
                f"got parameter_names={list(distance_prior.parameter_names)}."
            )
        bounds = distance_prior.get_bounds()
        if bounds is None:
            raise ValueError(
                "distance_prior must have a lower and an upper bound. Use a bounded "
                "prior such as PowerLawPrior or UniformPrior."
            )
        dist_min, dist_max = bounds
        if not jnp.all(jnp.isfinite(jnp.asarray(bounds))):
            raise ValueError("The d_L prior bounds must be finite.")
        if dist_min <= 0:
            raise ValueError(
                "The d_L prior's xmin must be > 0 (distance must be positive)"
            )
        if dist_max <= dist_min:
            raise ValueError("The d_L prior's xmax must be greater than xmin")

        # --------------------------------------------------------------
        # Distance grid
        # --------------------------------------------------------------

        if ref_dist is None:
            ref_dist = dist_min + (dist_max - dist_min) / 2.0
        distance_grid = jnp.linspace(dist_min, dist_max, n_dist_points)
        delta_d = (dist_max - dist_min) / (n_dist_points - 1)
        self.reference_parameters = {"d_L": ref_dist}
        self._scaling = ref_dist / distance_grid
        if not jnp.all(jnp.isfinite(self._scaling**2)):
            raise ValueError(
                "ref_dist is too large compared with the lower bound of distance_prior."
            )

        log_prob_fn = jax.vmap(lambda d: distance_prior.log_prob({"d_L": d}))
        log_w = log_prob_fn(distance_grid) + jnp.log(delta_d)
        if log_w.shape != distance_grid.shape:
            raise ValueError("distance_prior must return a scalar log probability.")
        max_log_weight = jnp.max(log_w)
        if not jnp.isfinite(max_log_weight):
            raise ValueError(
                "distance_prior must have finite, nonzero probability between its "
                "bounds."
            )
        # Remove the common offset before normalization so a large finite log
        # density cannot erase the relative weights through cancellation.
        log_w = log_w - max_log_weight
        self._log_weights = log_w - logsumexp(log_w)

    def _check_assumptions(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> None:
        """Nothing to check: every template scales as the inverse of ``d_L``."""

    def marginalize(
        self,
        d_inner_h: Complex[Array, "..."],
        h_inner_h: Float[Array, "..."],
        integrand: Callable[..., Float[Array, "..."]],
    ) -> Float[Array, "..."]:
        values = integrand(
            d_inner_h[..., None] * self._scaling,
            h_inner_h[..., None] * self._scaling**2,
        )
        return logsumexp(values + self._log_weights, axis=-1)


# ----------------------------------------------------------------------
# Time
# ----------------------------------------------------------------------


class TimeMarginalization(Marginalization):
    r"""Marginalization over ``t_c`` with a uniform prior.

    Args:
        tc_range: Lower and upper bound of ``t_c`` in $\mathrm{s}$.
    """

    is_analytic = False
    inner_product_axes = ("frequency",)

    def __init__(self, tc_range: tuple[float, float] = (-0.1, 0.1)) -> None:
        low, high = tc_range
        if not (jnp.isfinite(low) and jnp.isfinite(high) and low < high):
            raise ValueError("tc_range must contain finite, increasing bounds.")
        self.tc_range = (float(low), float(high))
        self.reference_parameters = {"t_c": 0.0}

    def _check_assumptions(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
    ) -> None:
        low, high = self.tc_range
        # A shift of t_c is cyclic with the duration of the data as its period.
        half_period = float(detectors[0].data.duration) / 2
        if high <= -half_period or low >= half_period:
            raise ValueError(
                f"tc_range ({low}, {high}) lies outside the time span of the data, "
                f"({-half_period}, {half_period}) s."
            )
        if low < -half_period or high > half_period:
            logger.warning(
                "tc_range (%s, %s) extends beyond the time span of the data, "
                "(%s, %s) s, so the marginalized likelihood may be inaccurate.",
                low,
                high,
                -half_period,
                half_period,
            )

    def _precompute(
        self,
        detectors: Sequence[Detector],
        waveform: Waveform,
        frequencies: Float[Array, " n_freq"],
        density: int = 8,
        padding: int = 8,
    ) -> None:
        """Set up the start grid of the time integral."""
        low, high = self.tc_range
        duration = detectors[0].data.duration
        df = 1 / float(duration)
        # `density` cells per cycle of f_max tile tc_range, plus `padding` on each side.
        bins = jnp.rint(frequencies * duration).astype(jnp.int64)
        first, last = int(bins.min()), int(bins.max())
        n_cells = int(jnp.ceil(density * last * df * (high - low)))
        spacing = (high - low) / n_cells
        n_grid = n_cells + 2 * padding
        start = low + (0.5 - padding) * spacing
        # Chirp-z transform: 2 q m = q^2 + m^2 - (m - q)^2 makes the sum a convolution.
        rate = df * spacing
        offsets = bins - first
        lags = jnp.arange(first - last, n_grid)
        # A 5-smooth length: GPU FFTs are slow for factors 7 and 11.
        length = next_fast_len(last - first + n_grid, real=True)
        kernel = jnp.zeros(length, dtype=jnp.complex128)
        kernel = kernel.at[lags % len(kernel)].set(
            jnp.exp(1j * jnp.pi * rate * lags**2)
        )
        grid = jnp.arange(n_grid)
        consecutive = bool(jnp.all(jnp.diff(offsets) == 1))
        self._bins = slice(0, len(offsets)) if consecutive else offsets
        self._chirp = jnp.exp(
            -2j * jnp.pi * bins * df * start - 1j * jnp.pi * rate * offsets**2
        )
        self._kernel = jnp.fft.fft(kernel)
        self._dechirp = jnp.exp(
            -2j * jnp.pi * first * rate * grid - 1j * jnp.pi * rate * grid**2
        )
        # Removing the band centre makes the inner product low-pass for interpolation.
        self._centre_frequency = (first + last) / 2 * df
        self._demodulation = jnp.exp(
            2j * jnp.pi * self._centre_frequency * (start + spacing * grid)
        )
        self._spacing = spacing
        self._cells = n_cells
        self._padding = padding

    def _inner_product_on_start_grid(
        self, d_inner_h: Complex[Array, " n_freq"]
    ) -> Complex[Array, " n_grid"]:
        """Return the inner product of data and template at the start-grid times."""
        signal = jnp.zeros(len(self._kernel), dtype=d_inner_h.dtype)
        signal = signal.at[self._bins].add(d_inner_h * self._chirp)
        convolution = jnp.fft.ifft(jnp.fft.fft(signal) * self._kernel)
        return convolution[: len(self._dechirp)] * self._dechirp

    def marginalize(
        self,
        d_inner_h: Complex[Array, " n_freq"],
        h_inner_h: FloatScalar,
        integrand: Callable[..., Float[Array, "..."]],
        cells: int = 64,
        factor: int = 8,
        levels: int = 3,
    ) -> FloatScalar:
        """Return the log of the time integral over tc_range, divided by its width.

        The midpoint rule on the start grid; while the cells holding more than
        $e^{-20}$ of the integral, with their neighbours, number at most ``cells``,
        each is split into ``factor`` cells, at most ``levels`` times. There the
        inner product is interpolated from the start grid. The endpoint term of
        the midpoint rule is added.
        """
        padding = self._padding
        spacing = self._spacing
        low, high = self.tc_range
        log_width = jnp.log(high - low)
        d_inner_h_grid = self._inner_product_on_start_grid(d_inner_h)
        lowpass = d_inner_h_grid * self._demodulation
        nodes = jnp.arange(-padding, padding + 1)
        same = nodes[:, None] == nodes

        def lagrange_weights(offsets):
            # Weights of the 2 * padding + 1 nearest start cells, at offsets in cells.
            ratios = (offsets[:, None, None] - nodes) / jnp.where(
                same, 1, nodes[:, None] - nodes
            )
            return jnp.prod(jnp.where(same, 1, ratios), axis=-1)

        def interpolate(cell, weights):
            return jnp.sum(weights * lowpass[cell[:, None] + padding + nodes], axis=1)

        def carrier(times):
            return jnp.exp(-2j * jnp.pi * self._centre_frequency * times)

        values = integrand(d_inner_h_grid, h_inner_h)[padding : padding + self._cells]
        position = jnp.arange(self._cells)
        valid = jnp.ones(self._cells, dtype=bool)
        edge_levels = jnp.zeros(2)
        refine = jnp.bool_(True)
        kept = []
        for level in range(levels):
            terms = jnp.where(valid, values + jnp.log(spacing) - log_width, -jnp.inf)
            heavy = terms >= logsumexp(jnp.concatenate([*kept, terms])) - 20
            adjacent = (position[1:] - position[:-1] == 1) & valid[1:] & valid[:-1]
            grow = (
                heavy
                | jnp.pad(heavy[:-1] & adjacent, (1, 0))
                | jnp.pad(heavy[1:] & adjacent, (0, 1))
            )
            refine = refine & (jnp.sum(grow) <= cells)
            kept.append(jnp.where(refine & grow, -jnp.inf, terms))
            ends = jnp.array([0, self._cells * factor**level - 1])
            edge_levels += refine * jnp.any(grow & (position == ends[:, None]), axis=1)
            selected = jnp.nonzero(grow, size=cells, fill_value=0)[0]
            valid = jnp.repeat(refine & (jnp.arange(cells) < jnp.sum(grow)), factor)
            position = (
                position[selected][:, None] * factor + jnp.arange(factor)
            ).ravel()
            spacing /= factor
            subdivisions = factor ** (level + 1)
            offsets = (jnp.arange(subdivisions) + 0.5) / subdivisions - 0.5
            cell, branch = jnp.divmod(position, subdivisions)
            # Carrier: the start cell's times the offset's, folded into the weights.
            weights = (
                lagrange_weights(offsets) * carrier(offsets * self._spacing)[:, None]
            )
            signal = interpolate(cell, weights[branch])
            demodulation = self._demodulation[cell + padding]
            values = integrand(signal * jnp.conj(demodulation), h_inner_h)
        terms = jnp.where(valid, values + jnp.log(spacing) - log_width, -jnp.inf)
        total = logsumexp(jnp.concatenate([*kept, terms]))

        # Endpoint term of the midpoint rule: h^2 / 24 [L'(high) - L'(low)].
        edges = jnp.array([-0.5, 0.5])
        weights = lagrange_weights(edges)
        # Derivative of the Lagrange basis: l_j(u) sum_{m != j} 1 / (u - x_m).
        slopes = weights * jnp.sum(
            jnp.where(same, 0, 1 / (edges[:, None, None] - nodes)), axis=-1
        )
        cell = jnp.array([0, self._cells - 1])
        signal = interpolate(cell, weights)
        rate = (
            interpolate(cell, slopes) / self._spacing
            - 2j * jnp.pi * self._centre_frequency * signal
        )
        phase = carrier(jnp.array([low, high]))
        log_edges, log_slopes = jax.jvp(
            lambda d_inner_h_edges: integrand(d_inner_h_edges, h_inner_h),
            (signal * phase,),
            (rate * phase,),
        )
        log_edges = log_edges - log_width
        widths = self._spacing / factor**edge_levels
        shift = jnp.maximum(total, jnp.max(log_edges))
        correction = jnp.sum(
            jnp.array([-1, 1]) * widths**2 * log_slopes * jnp.exp(log_edges - shift)
        )
        return shift + jnp.log(jnp.exp(total - shift) + correction / 24)
