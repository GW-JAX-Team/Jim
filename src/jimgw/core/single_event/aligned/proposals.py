"""Dense aligned-spin sampling coordinates and conditional phase controls."""

from collections.abc import Callable
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import likelihood as dense

SHIFT_MAX = 0.05


def fixed_phase(match, power, phase):
    """Apply the orbital phase relative to the zero-phase template."""
    return jnp.real(match * jnp.exp(2j * phase)) - power / 2


@dataclass(frozen=True)
class Chart:
    """Replace q, spins, distance and geocentric time in the physical vector."""

    model: dense.Dense
    response: Callable
    shift: Callable
    minimum_scale: float = 0.0

    @property
    def mapping(self):
        """Keep only the parameters needed to convert physical draws."""
        return CoordinateMap(
            self.model.coordinates,
            self.model.settings["bounds"]["a_max"],
            self.response,
            self.shift,
            self.minimum_scale or None,
        )

    def scale(self, p):
        return self.mapping.scale(p)

    def segment(self, effective, q):
        return self.mapping.segment(effective, q)

    def forward(self, x):
        """Map physical points on the open support to proposal coordinates."""
        p = self.model.point(x)
        q = p["q"]
        effective = (p["chi_1"] + q * p["chi_2"]) / (1 + q)
        low, span = self.segment(effective, q)
        scale = self.scale(p)
        transformed = x.at[1:5].set(
            jnp.stack(
                [jnp.log(q), effective, (p["chi_2"] - low) / span, p["d_L"] / scale]
            )
        )
        return transformed.at[7].set(p["t_c"] - self.shift(p))

    def inverse(self, c):
        """Return physical coordinates and the inverse map's log absolute determinant."""
        return self.mapping.inverse(c)

    def log_prior(self, c):
        """Pull back the normalized physical prior and exclude degenerate spin segments."""
        return self.pullback(c, self.model.log_prior)

    def pullback(self, c, physical):
        """Apply the inverse Jacobian once to a physical log density."""
        return pullback(self.inverse, c, physical)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class CoordinateMap:
    """Inverse parameters independent of the model's likelihood functions."""

    coordinates: dense.PhysicalCoordinates
    cap: float
    response: Callable
    shift: Callable
    minimum_scale: float | None

    def scale(self, p):
        """Keep all physical distances representable even near an antenna null."""
        value = p["M_c"] ** (5 / 6) * self.response(p)
        return (
            jnp.maximum(value, self.minimum_scale)
            if self.minimum_scale is not None
            else value
        )

    def segment(self, effective, q):
        """Intersect the constant effective-spin line with both component limits."""
        cap = self.cap
        total = effective * (1 + q)
        low = jnp.maximum(-cap, (total - cap) / q)
        high = jnp.minimum(cap, (total + cap) / q)
        return low, high - low

    def inverse(self, c):
        """Return physical coordinates and the inverse map's log absolute determinant."""
        q = jnp.exp(c[1])
        low, span = self.segment(c[2], q)
        second = low + span * c[3]
        first = (1 + q) * c[2] - q * second
        x = c.at[1:4].set(jnp.stack([q, first, second]))
        p = self.coordinates.point(x)
        scale = self.scale(p)
        x = x.at[4].set(c[4] * scale).at[7].set(c[7] + self.shift(p))
        return x, c[1] + jnp.log((1 + q) * span) + jnp.log(scale)


def pullback(inverse, c, physical):
    """Apply a chart's inverse Jacobian within its open spin and distance support."""
    x, logdet = inverse(c)
    inside = (c[1] < 0) & (c[3] > 0) & (c[3] < 1) & (c[4] > 0) & jnp.isfinite(logdet)
    return jnp.where(inside, physical(x) + logdet, -jnp.inf)


def products(h, data, weight, mixed):
    """Round only after weighting to avoid overflow of inverse PSD and underflow of strain power."""
    match = weight * data.conj() * h
    power = weight * (h.real**2 + h.imag**2)
    if mixed:
        return match.astype(jnp.complex64), power.astype(jnp.float32)
    return match, power


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class ChirpShift:
    """Leading inspiral time shift and its reference mass."""

    factor: Array
    reference: float

    def __call__(self, p):
        return jnp.clip(
            self.factor * (p["M_c"] ** (-5 / 3) - self.reference ** (-5 / 3)),
            -SHIFT_MAX,
            SHIFT_MAX,
        )


def phase_slope(grid, weights, mc0):
    """Regress the leading negative inspiral phase difference on frequency about a reference mass."""
    return ChirpShift(_slope_factor(grid, weights), mc0)


def _slope_factor(grid, weights):
    """The regression coefficient is independent of the reference mass."""
    from ripplegw.constants import MTSUN

    # A GPU sum may round differently in another process. Fix its order on the host.
    grid, weights = np.asarray(grid), np.asarray(weights)
    w = weights / np.sum(weights)
    centered = grid - np.sum(w * grid)
    shape = -3 / 128 * (np.pi * MTSUN * grid) ** (-5 / 3)
    factor = np.sum(w * centered * shape) / (2 * np.pi * np.sum(w * centered**2))
    return jnp.asarray(factor)


def response_data(model):
    """Fixed network weights and tensors for the distance coordinate."""
    from .sites import response_geometry

    band = model.band
    if band is None:
        raise ValueError("Expected a conditioned detector band")
    detectors, gmst = response_geometry(model)
    sensitivity = jnp.stack(band.weights) * band.grid ** (-7 / 3)
    weights = jnp.sum(sensitivity, axis=1) / jnp.sum(sensitivity)

    return detectors, gmst, weights, sensitivity


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _Response:
    """Network response with dynamic detector tensors and sidereal time."""

    tensors: tuple
    gmst: Array
    weights: Array
    modes: tuple = field(metadata={"static": True})

    def __call__(self, p):
        from ..detector import GroundBased2G

        cos = jnp.cos(p["iota"])
        total = 0.0
        for tensor, modes, w in zip(
            self.tensors, self.modes, self.weights, strict=True
        ):
            ant = GroundBased2G.antenna_from_tensor(
                tensor, modes, p["ra"], p["dec"], p["psi"], self.gmst
            )
            total += w * ((ant["p"] * (1 + cos**2) / 2) ** 2 + (ant["c"] * cos) ** 2)
        return jnp.sqrt(total)


def aligned(model, *, reference_mass):
    """Use the fixed trigger angle for the proposal response, leaving physical rotation to the model."""
    mass = _reference_mass(reference_mass)
    response, weights = _network_terms(model)
    return Chart(model, response, phase_slope(model.band.grid, weights, mass))


def _reference_mass(reference_mass):
    mass = np.asarray(reference_mass)
    if mass.ndim or mass.dtype.kind not in "iuf" or not np.isfinite(mass) or mass <= 0:
        raise ValueError("Expected a positive finite reference chirp mass")
    return float(mass)


def _network_terms(model):
    detectors, gmst, weights, sensitivity = response_data(model)
    response = _Response(
        tuple(d.tensor for d in detectors),
        gmst,
        weights,
        tuple(tuple(d.polarization_mode) for d in detectors),
    )
    return response, sensitivity.sum(axis=0)


def sampling_chart(model, reference_mass):
    """Cover the physical prior with a finite transformed integration box.

    The response floor alters the proposal geometry near blind spots,
    never the physical waveform or the prior. Time is geocentric.
    """
    base = aligned(model, reference_mass=reference_mass)
    bounds, floor = _sampling_box(model)
    return Chart(model, base.response, base.shift, floor), bounds


def _prepare_sampling_chart(model):
    """Reuse only this model's fixed terms. Bind the real mass at each stage."""
    bounds, floor = _sampling_box(model)
    response, weights = _network_terms(model)
    factor = _slope_factor(model.band.grid, weights)
    jax.block_until_ready((response, factor))

    def bind(reference_mass):
        shift = ChirpShift(factor, _reference_mass(reference_mass))
        return Chart(model, response, shift, floor), bounds.copy()

    return bind


def _sampling_box(model):
    bounds = model.bounds.copy()
    cap = 2000.0 if model.settings["lambda_max"] is None else 4000.0
    if np.count_nonzero(np.asarray(model.band.weights).sum(axis=0) > 0) < 2:
        raise ValueError("Need two distinct weighted frequencies for the time shift")
    floor = bounds[4, 1] / cap
    bounds[1] = np.log(bounds[1])
    bounds[3] = (0.0, 1.0)
    bounds[4] = (0.0, cap)
    bounds[7] += np.array([-SHIFT_MAX, SHIFT_MAX])
    return bounds, floor


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PhaseFit:
    edges: Array
    coeff: Array
    anchor: Array

    def __call__(self, phase):
        delta = phase - self.anchor
        slope = self.coeff @ ((delta[1:] + delta[:-1]) / 2)
        return jnp.clip(slope, -SHIFT_MAX, SHIFT_MAX)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class FullShift:
    fit: PhaseFit
    phase: Callable

    def __call__(self, p):
        return self.fit(self.phase(p))


def _phase_fit(edges, power, reference):
    """Fit the midpoint phase difference with a free intercept and return seconds."""
    centres = (edges[:-1] + edges[1:]) / 2
    if (
        power.shape != centres.shape
        or reference.shape != edges.shape
        or not np.isfinite(power).all()
        or not np.isfinite(reference).all()
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
        or np.any(power < 0)
        or np.count_nonzero(power) < 2
    ):
        raise ValueError("Invalid phase fit")
    weights = power / power.sum()
    x = centres - weights @ centres
    coeff = jnp.asarray(weights * x / (2 * np.pi * (weights @ (x**2))))
    return PhaseFit(jnp.asarray(edges), coeff, jnp.asarray(reference))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class SparsePhase:
    """Expose the grid and phase convention to the native walk and JAX inverse."""

    edges: Array
    f_ref: float
    tidal: bool = field(metadata={"static": True})

    def parameters(self, p):
        q = p["q"]
        params = [p["M_c"], q / (1 + q) ** 2, p["chi_1"], p["chi_2"]]
        if self.tidal:
            params.extend([p["lambda_1"], p["lambda_2"]])
        return jnp.asarray([*params, 1.0, 0.0, 0.0], dtype=jnp.float64)

    def __call__(self, p):
        from ripplegw.waveforms.cbc.aligned import aligned_phase

        return aligned_phase(self.edges, self.parameters(p), self.f_ref)


def linear_free_shift(model, intrinsic, *, fit_setup=None):
    """Build an optional full phase shear for Chart.shift on a conditioned band.

    Fit unwrapped ripple phases using network fiducial power. The reference
    omits tides to keep high frequency bins populated. Candidates retain
    their sampled tides. The time translation has unit Jacobian.
    """
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    from .binning import phase_edges

    band = model.band
    if band is None:
        raise ValueError("Expected a conditioned detector band")
    grid = np.asarray(band.grid)
    tidal = model.settings["lambda_max"] is not None
    idx = phase_edges(grid, tidal=tidal, keep_second=False)
    edges = jnp.asarray(grid[idx])

    fid = dict(intrinsic, lambda_1=0.0, lambda_2=0.0)
    f_ref = model.settings["f_ref"]
    phase = SparsePhase(edges, f_ref, tidal)
    if fit_setup is None:
        amplitude, _ = aligned_parts(band.grid, phase.parameters(fid), f_ref)
        # Match the cutoff inferred from the sparse grid.
        reference = phase(fid)
    else:
        if tidal or fit_setup not in ("amplitude", "shared"):
            raise ValueError("Unsupported BBH fit setup")
        from ripplegw.waveforms.cbc.aligned import _fit_parts

        amplitude, reference = _fit_parts(
            band.grid, edges, phase.parameters(fid), f_ref, share=fit_setup == "shared"
        )
    power = np.asarray(band.weights).sum(axis=0) * np.asarray(amplitude) ** 2
    fit = _phase_fit(grid[idx], np.add.reduceat(power, idx[:-1]), np.asarray(reference))

    return FullShift(fit, phase)
