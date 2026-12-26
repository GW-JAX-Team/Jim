"""Dense aligned adapters for a scalar likelihood and a normalized physical prior."""

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.integrate import quad


def intervals(s):
    """Use geocentric time and equatorial angles for a common physical integration box."""
    b = s["bounds"]
    spin = (-b["a_max"], b["a_max"])
    limits = {
        "M_c": b["M_c"],
        "q": (b["q_min"], 1.0),
        "chi_1": spin,
        "chi_2": spin,
        "d_L": b["d_L"],
        "iota": (0.0, np.pi),
        "psi": (0.0, np.pi),
        "t_c": b["t_c"],
    }
    if s["lambda_max"] is None:
        limits.update(ra=(0.0, 2 * np.pi), dec=(-np.pi / 2, np.pi / 2))
    else:
        limits.update(lambda_1=(0.0, s["lambda_max"]), lambda_2=(0.0, s["lambda_max"]))
    return limits


def prior_normalization(s):
    """Log normalization shared by both physical prior evaluators."""
    limits = intervals(s)
    lo, hi = limits["M_c"]
    mass = (
        (hi - lo)
        * (hi + lo)
        / 2
        * quad(lambda q: (1 + q) ** 0.4 * q**-1.2, *limits["q"])[0]
    )
    lo, hi = limits["d_L"]
    volume = (hi**3 - lo**3) / 3
    duration = limits["t_c"][1] - limits["t_c"][0]
    tidal = s["lambda_max"]
    area = 4 * np.pi if tidal is None else tidal**2
    return np.log(mass * volume * duration * 2 * np.pi * area)


def physical_prior(s):
    """Normalize each factor in physical coordinates including the component mass Jacobian."""
    return _PhysicalPrior(
        prior_normalization(s), s["bounds"]["a_max"], s["lambda_max"] is None
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _PhysicalPrior:
    norm: float
    cap: float
    free_sky: bool = field(metadata={"static": True})

    def __call__(self, p):
        cap = self.cap
        q = p["q"]
        result = (
            jnp.log(p["M_c"])
            + 0.4 * jnp.log1p(q)
            - 1.2 * jnp.log(q)
            + 2 * jnp.log(p["d_L"])
            + jnp.log(jnp.sin(p["iota"]))
            - self.norm
        )
        for key in ("chi_1", "chi_2"):
            # The aligned projection of a uniform spin magnitude has an integrable pole at zero.
            result += jnp.log(
                jnp.log(cap / jnp.maximum(abs(p[key]), 1e-300)) / (2 * cap)
            )
        if self.free_sky:
            result += jnp.log(jnp.cos(p["dec"]))
        return result


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PhysicalCoordinates:
    """Ordered parameters and fixed sky values without any event closures."""

    names: tuple[str, ...] = field(metadata={"static": True})
    sky: dict

    def point(self, x):
        """Attach the fixed sky for the tidal case."""
        if x.shape != (len(self.names),) or x.dtype != jnp.float64:
            raise ValueError("Expected a double precision physical vector")
        return dict(zip(self.names, x, strict=True)) | self.sky


def _bounded_prior(prior, coordinates, bounds, x):
    lo, hi = bounds.T
    return jnp.where(
        jnp.all((x > lo) & (x < hi)), prior(coordinates.point(x)), -jnp.inf
    )


_PRIOR_BLOCK = 8192
_batch_prior = jax.jit(jax.vmap(_bounded_prior, in_axes=(None, None, None, 0)))


class FixedSites(NamedTuple):
    """Fixed Earth-frame geometry and sidereal angle for a specific trigger."""

    detectors: tuple
    gmst: jax.Array
    gps: float


class Band(NamedTuple):
    """Fixed detector arrays and the same projection on arbitrary subsets of the original grid."""

    grid: jax.Array
    project: Callable
    data: tuple
    weights: tuple
    basis: tuple
    sigmas: jax.Array


@dataclass(frozen=True)
class Dense:
    """A physical log density and open integration bounds, with no box factor in the density."""

    settings: dict
    prior: Callable
    likelihood: Callable
    phase_only: Callable
    diagnostics: Callable | None = None
    calibration: Callable | None = None
    band: Band | None = None
    product_kernel: str | None = None
    mode_inputs: Callable | None = None
    detector_beams: Callable | None = None
    fixed_sites: FixedSites | None = None

    @property
    def names(self):
        """Ordered physical coordinates."""
        return tuple(intervals(self.settings))

    @property
    def bounds(self):
        """Integration bounds in physical units."""
        return np.array(list(intervals(self.settings).values()), dtype=float)

    @property
    def coordinates(self):
        """Parameter metadata used by the prior and inverse chart."""
        names = self.names
        sky = (
            {}
            if "ra" in names
            else {k: self.settings["truth"][k] for k in ("ra", "dec")}
        )
        return PhysicalCoordinates(names, sky)

    def point(self, x):
        """Attach the fixed sky for the tidal case."""
        return self.coordinates.point(x)

    def log_prior(self, x):
        """Return minus infinity outside the open prior support."""
        return _bounded_prior(self.prior, self.coordinates, self.bounds, x)

    def batch_prior(self, points):
        """Share the physical prior program across refits and corrections."""
        return _batch_prior(self.prior, self.coordinates, self.bounds, points)

    def fixed_batch_prior(self, points):
        """Use a fixed physical prior shape for pilot ranking and correction.

        Only the compiled program is shared. Each call supplies this
        model's own physical coordinates, bounds and normalized prior.
        The final block repeats its last row and drops the padded scores.
        """
        return self._prior_blocks(points, self.batch_prior)

    def _compile_fixed_prior(self):
        """Keep all model values dynamic, including the normalized prior."""
        return self._bind_fixed_prior(self._lower_fixed_prior().compile())

    def _lower_fixed_prior(self):
        spec = jax.ShapeDtypeStruct((_PRIOR_BLOCK, len(self.names)), np.float64)
        return _batch_prior.lower(self.prior, self.coordinates, self.bounds, spec)

    def _bind_fixed_prior(self, execute):
        """Pass the current model on each block, even with a cached executable."""
        args = (self.prior, self.coordinates, self.bounds)

        def apply(points):
            return self._prior_blocks(points, lambda block: execute(*args, block))

        return apply

    def _prior_blocks(self, points, evaluate):
        x = np.asarray(points)
        if (
            x.ndim != 2
            or not len(x)
            or x.shape[1] != len(self.names)
            or x.dtype != np.float64
        ):
            raise ValueError("Expected nonempty fp64 physical point rows")
        width = _PRIOR_BLOCK
        scores = np.empty(len(x), dtype=np.float64)
        for start in range(0, len(x), width):
            block = x[start : start + width]
            n = len(block)
            if n < width:
                block = np.pad(block, ((0, width - n), (0, 0)), mode="edge")
            values = np.asarray(evaluate(block))
            scores[start : start + n] = values[:n]
        return scores

    def log_likelihood(self, x):
        """Phase and calibration marginalized log likelihood relative to noise."""
        return self.likelihood(self.point(x))

    def log_density(self, x):
        """Normalized prior times the likelihood ratio, in log units."""
        lp = self.log_prior(x)
        return jnp.where(jnp.isneginf(lp), -jnp.inf, lp + self.log_likelihood(x))


def log_phase(vector):
    """Log uniform phase average of the exponential of a complex matched filter."""
    from jax.scipy.special import i0e

    squared = vector @ vector
    # Match the branch below. maximum would halve the derivative at equality.
    radius = jnp.sqrt(jnp.where(squared < 1e-8, 1e-8, squared))
    # Analytic expansion avoids the undefined derivative of the modulus at zero.
    return jnp.where(
        squared < 1e-8, squared / 4 - squared**2 / 64, jnp.log(i0e(radius)) + radius
    )


class CalibrationResult(NamedTuple):
    """Expose the actual branch taken by the local calibration approximation."""

    value: jax.Array
    base: jax.Array
    correction: jax.Array
    peak: jax.Array
    valid: jax.Array

    def phase_fallback(self):
        """Use the uncorrected phase integral outside the local expansion.

        This explicit approximation also covers singular curvature. A
        nonfinite base likelihood is still a numerical failure.
        """
        return jnp.where(
            self.valid,
            self.value,
            jnp.where(jnp.isfinite(self.base), self.base, jnp.nan),
        )

    def reason(self):
        """Classify a scalar result on the host, giving numerical failure precedence."""
        if bool(self.valid):
            return "accepted"
        if not np.isfinite(self.value):
            return "numerical"
        return "shift"


def integrate(
    matches, powers, basis, sigmas, *, return_result=False, allow_shift_fallback=False
):
    """Report a branch decision or supply a scalar for the nested sampler.

    With return_result=True the record includes the phase-only value for
    finite shifts at or above three sigma. Its valid flag is false there.
    Scalar evaluation rejects these shifts unless explicitly allowed.
    Numerical failures yield NaN so samplers can abort, including
    under jit and vmap. Negative infinity would denote excluded support.
    """
    result = calibration_result(matches, powers, basis, sigmas)
    if return_result:
        return result
    return _calibration_value(result, allow_shift_fallback)


def _calibration_value(result, allow_shift_fallback):
    if allow_shift_fallback is True:
        return result.value
    if allow_shift_fallback is not False:
        raise TypeError("Expected a boolean fallback policy")
    return jnp.where(result.valid, result.value, jnp.nan)


def calibration_result(matches, powers, basis, sigmas):
    """Integrate the quadratic calibration expansion in standard-normal node coordinates.

    Assemble the complete curvature matrix directly. The phase integral
    contributes its two-dimensional Hessian through the linearized complex
    filter. The remaining curvature is the noise-weighted template Gram matrix.
    """
    sums = [
        _moments(m, h, b, (jnp.sum(m), jnp.sum(h)))
        for m, h, b in zip(matches, powers, basis, strict=True)
    ]
    return from_sums(sums, sigmas)


def _moments(m, h, b, totals):
    """Retain frequency products for the calibration projections and Gram matrix."""
    return (*totals, b.T @ m, b.T @ h, b.T @ (h[:, None] * b))


def from_sums(sums, sigmas):
    """Use identical phase, calibration and validity rules for dense and summarized products."""
    from jax.scipy.linalg import block_diag, cho_solve

    z = sum(row[0] for row in sums)
    xy = jnp.stack([z.real, z.imag])
    base = log_phase(xy) - sum(row[1] for row in sums) / 2
    columns = []
    linear = []
    blocks = []
    for _, _, dz, dh, gram in sums:
        columns.extend([dz, -1j * dz])
        linear.extend([dh, jnp.zeros_like(dz.real)])
        blocks.extend([gram, gram])
    u = jnp.concatenate(columns) * sigmas
    jac = jnp.stack([u.real, u.imag])
    gradient = jac.T @ jax.grad(log_phase)(xy) - sigmas * jnp.concatenate(linear)
    precision = (
        jnp.eye(len(u))
        + sigmas[:, None] * block_diag(*blocks) * sigmas[None, :]
        - jac.T @ jax.hessian(log_phase)(xy) @ jac
    )
    factor = jnp.linalg.cholesky(precision)
    shift = cho_solve((factor, True), gradient)
    correction = gradient @ shift / 2 - jnp.log(jnp.diag(factor)).sum()
    # Restrict the local expansion to posterior displacements below three prior sigmas.
    peak = jnp.max(abs(shift))
    corrected = base + correction
    finite = (
        jnp.all(jnp.isfinite(factor))
        & jnp.isfinite(peak)
        & jnp.isfinite(base)
        & jnp.isfinite(correction)
        & jnp.isfinite(corrected)
    )
    valid = finite & (peak < 3.0)
    value = jnp.where(valid, corrected, jnp.where(finite, base, jnp.nan))
    return CalibrationResult(value, base, correction, peak, valid)


def calibration_curve(f, cal):
    """Interpolate the mean calibration and spline basis, holding edge values outside the nodes."""
    return _calibration_curve(f, cal, None)


def _calibration_curve(f, cal, bases):
    """Validate each site and share only its fixed spline matrix within this model."""
    from scipy.interpolate import CubicSpline

    f = np.asarray(f)
    if (
        f.ndim != 1
        or not f.size
        or not np.isfinite(f).all()
        or f[0] <= 0
        or np.any(np.diff(f) <= 0)
    ):
        raise ValueError("Invalid frequency grid")
    nodes = np.asarray(cal["f"], dtype=float)
    if (
        nodes.ndim != 1
        or len(nodes) < 4
        or not np.isfinite(nodes).all()
        or nodes[0] <= 0
        or np.any(np.diff(nodes) <= 0)
    ):
        raise ValueError("Invalid calibration frequencies")
    log_nodes = np.linspace(np.log(nodes[0]), np.log(nodes[-1]), len(nodes))
    if not np.allclose(log_nodes, np.log(nodes), atol=np.log(10) * 1e-6, rtol=0):
        raise ValueError("Calibration nodes must be log-spaced")
    for key in ("mu_A", "mu_phi", "sigma_A", "sigma_phi"):
        column = np.asarray(cal[key])
        if (
            column.shape != nodes.shape
            or not np.isfinite(column).all()
            or (key.startswith("sigma") and np.any(column < 0))
        ):
            raise ValueError("Invalid calibration prior")
    key = None if bases is None else nodes.tobytes()
    if bases is not None and key in bases:
        basis, matrix = bases[key]
    else:
        x = np.where(
            f < nodes[0] * (1 - 1e-9),
            nodes[0],
            np.where(f > nodes[-1] * (1 + 1e-9), nodes[-1], f),
        )
        basis = CubicSpline(log_nodes, np.eye(len(nodes)))(np.log(x))
        matrix = basis
        if bases is not None:
            matrix = jnp.asarray(basis)
            bases[key] = (basis, matrix)
    amp = 1 + basis @ cal["mu_A"]
    phase = basis @ cal["mu_phi"]
    factor = amp * (2 + 1j * phase) / (2 - 1j * phase)
    if not np.isfinite(factor).all() or np.any(amp == 0):
        raise ValueError("Singular calibration")
    return matrix, factor


def network(names, *, fixed_geometry=False):
    """Build the interferometers in the order of the supplied data."""
    from jimgw.core.single_event.detector import DETECTOR_PRESETS, native_detector_names

    allowed = native_detector_names()
    if not names or len(set(names)) != len(names) or not set(names).issubset(allowed):
        raise ValueError(
            f"Invalid detector network {names}. Supported native sites: {allowed}"
        )
    sites = []
    for name in names:
        site = DETECTOR_PRESETS[name].build(fixed_geometry=fixed_geometry)
        if isinstance(site, list) or site.name != name:
            raise ValueError(
                f"Native site {name!r} must resolve to one matching detector"
            )
        sites.append(site)
    return sites


def from_band(
    s,
    f,
    data,
    psd,
    *,
    allow_shift_fallback=False,
    product_kernel=None,
    waveform_kernel=None,
    fixed_geometry=False,
    reuse_calibration_basis=False,
):
    """Build a phase- and calibration-marginalized aligned model in fp64.

    Supply a uniform positive grid in Hz, complex Fourier strains and
    one-sided PSDs keyed by detector. A positive infinite PSD prefix
    masks low frequencies. Optional product_kernel selects a registered
    native double-precision detector product implementation. Settings specify detector order,
    calibration splines, waveform, reference frequency, phase, GPS trigger
    and segment start, frequency spacing and physical prior limits. Use
    lambda_max=None for a free sky or a positive tidal limit and fixed
    truth["ra"], truth["dec"] in radians for a tidal signal.

    With fixed_geometry=True prepare the detector tensors, vertices and
    trigger angle once. Sky projection still follows each physical time.

    With reuse_calibration_basis=True build one basis per distinct
    calibration frequency vector for this grid. Each site still has
    its own validation, mean curve, strain, weights and prior widths.

    A finite calibration shift at or above three sigma yields NaN by
    default. Explicitly enabling the phase-only fallback changes the
    likelihood. Inspect model.calibration(model.point(x)) for the decision.
    """
    from jimgw.core.constants import EARTH_ROTATION_RATE
    from jimgw.core.single_event import waveform
    from jimgw.core.single_event.time_utils import cached_greenwich_mean_sidereal_time

    if type(reuse_calibration_basis) is not bool:
        raise TypeError("reuse_calibration_basis must be a boolean")
    if not jax.config.x64_enabled:
        raise ValueError("Enable double precision")
    f = np.asarray(f)
    if (
        f.ndim != 1
        or f.size < 2
        or f.dtype != np.float64
        or not np.isfinite(f).all()
        or f[0] <= 0
        or not np.isfinite(s["df"])
        or s["df"] <= 0
        or not np.allclose(np.diff(f), s["df"], atol=0, rtol=1e-10)
    ):
        raise ValueError("Invalid frequency grid or bin spacing")
    model = getattr(waveform, "Ripple" + s["waveform"])(f_ref=s["f_ref"])
    names = s["detectors"]
    detectors = network(names, fixed_geometry=fixed_geometry)
    if any(set(obj) != set(names) for obj in (data, psd, s["calibration"])):
        raise ValueError("Invalid detector network")
    grid = jnp.asarray(f)
    fixed_sites = None
    if fixed_geometry:
        from jimgw.core.single_event.time_utils import (
            fixed_greenwich_mean_sidereal_time,
        )

        gmst = fixed_greenwich_mean_sidereal_time(s["gps"])
        fixed_sites = FixedSites(tuple(detectors), gmst, float(s["gps"]))
    else:
        gmst = cached_greenwich_mean_sidereal_time(s["gps"])
    epoch = s["gps"] - s["start"]
    weights = []
    basis = []
    sigmas = []
    corrected_data = []
    corrected_weights = []
    bases = {} if reuse_calibration_basis else None
    for det in detectors:
        cal = s["calibration"][det.name]
        if bases is None:
            matrix, factor = calibration_curve(f, cal)
            basis.append(jnp.asarray(matrix))
        else:
            matrix, factor = _calibration_curve(f, cal, bases)
            basis.append(matrix)
        strain, noise = data[det.name], psd[det.name]
        if (
            strain.shape != f.shape
            or noise.shape != f.shape
            or strain.dtype != np.complex128
            or noise.dtype != np.float64
            or not np.isfinite(strain).all()
            or not (noise > 0).all()
            or not np.isfinite(noise[-1])
            or (np.isfinite(noise[:-1]) & ~np.isfinite(noise[1:])).any()
        ):
            raise ValueError("Invalid detector data")
        corrected_data.append(jnp.asarray(strain / factor))
        corrected_weights.append(jnp.asarray(4 * s["df"] * np.abs(factor) ** 2 / noise))
        sigmas.extend(cal["sigma_A"])
        sigmas.extend(cal["sigma_phi"])
        weights.append(jnp.asarray(4 * s["df"] / psd[det.name]))
    sigma = jnp.asarray(sigmas)

    def responses(p):
        angle = gmst + EARTH_ROTATION_RATE * p["t_c"]
        for det in detectors:
            antenna = det.antenna_pattern(p["ra"], p["dec"], p["psi"], angle)
            delay = det.delay_from_geocenter(p["ra"], p["dec"], angle)
            arrival = epoch + p["t_c"] + delay
            yield antenna, arrival

    def mode_inputs(p, frequencies, beams=None):
        from ripplegw.waveforms.cbc.aligned import aligned_parts

        tidal = s["lambda_max"] is not None
        if s["waveform"] != ("IMRPhenomD_NRTidalv2" if tidal else "IMRPhenomD"):
            raise ValueError("Unsupported waveform for native projection")
        q = p["q"]
        tides = [p["lambda_1"], p["lambda_2"]] if tidal else []
        theta = jnp.asarray(
            [
                p["M_c"],
                q / (1 + q) ** 2,
                p["chi_1"],
                p["chi_2"],
                *tides,
                p["d_L"],
                0.0,
                s["phase_c"],
            ]
        )
        if waveform_kernel is None:
            amp, phase = aligned_parts(frequencies, theta, s["f_ref"], delta_f=s["df"])
        else:
            from ripplegw.waveforms.cbc import native

            amp, phase = native.aligned_parts(
                frequencies, theta, s["f_ref"], delta_f=s["df"], kernel=waveform_kernel
            )
        return amp, phase, detector_beams(p) if beams is None else beams

    def detector_beams(p):
        ci = jnp.cos(p["iota"])
        return tuple(
            jnp.asarray([a["p"] * (1 + ci**2) / 2, -a["c"] * ci, arrival])
            for a, arrival in responses(p)
        )

    def project(p, frequencies, phase=None):
        q = p["q"]
        params = {
            **p,
            "eta": q / (1 + q) ** 2,
            "s1_z": p["chi_1"],
            "s2_z": p["chi_2"],
            "phase_c": s["phase_c"] if phase is None else phase,
        }
        sky = model(frequencies, params)
        projected = []
        for antenna, arrival in responses(p):
            h = sum(antenna[k] * sky[k] for k in ("p", "c")) * jnp.exp(
                -2j * jnp.pi * frequencies * arrival
            )
            projected.append(h)
        return tuple(projected)

    # Phase-only diagnostics use raw data. Calibrated consumers, including
    # callers of band.project, use strain/K and PSD/|K|² at the prior mean.
    raw_data = tuple(jnp.asarray(data[det.name]) for det in detectors)
    band = Band(
        grid,
        project,
        tuple(corrected_data),
        tuple(corrected_weights),
        tuple(basis),
        sigma,
    )

    def products(p, *, apply_mean=False):
        rows = []
        wts, observed = (band.weights, band.data) if apply_mean else (weights, raw_data)
        for h, w, d in zip(project(p, grid), wts, observed, strict=True):
            if product_kernel is None:
                z, power = w * d.conj() * h, w * (h.real**2 + h.imag**2)
                reduced = ()
            else:
                from jimgw.core.single_event.fused import weighted_products

                z, power, *reduced = weighted_products(h, d, w, kernel=product_kernel)
            totals = tuple(reduced) if reduced else (jnp.sum(z), jnp.sum(power))
            rows.append((z, power, totals))
        return rows

    def moments(rows):
        return [_moments(m, h, b, t) for (m, h, t), b in zip(rows, basis, strict=True)]

    def phase(p):
        totals = [row[2] for row in products(p)]
        z = sum(m for m, _ in totals)
        return log_phase(jnp.stack([z.real, z.imag])) - sum(h for _, h in totals) / 2

    def calibration(p):
        return from_sums(moments(products(p, apply_mean=True)), sigma)

    def calibrated(p):
        return _calibration_value(calibration(p), allow_shift_fallback)

    def diagnostics(p):
        rows = products(p)
        totals = [row[2] for row in rows]
        result = from_sums(moments(rows), jnp.zeros_like(sigma))
        return (
            sum(m for m, _ in totals),
            sum(h for _, h in totals),
            _calibration_value(result, False),
        )

    return Dense(
        s,
        physical_prior(s),
        calibrated,
        phase,
        diagnostics,
        calibration,
        band,
        product_kernel,
        mode_inputs,
        detector_beams,
        fixed_sites,
    )
