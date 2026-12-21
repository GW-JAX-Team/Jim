"""Opt-in native coordinate, prior and marginalized likelihood evaluation."""

import ctypes
import os
from dataclasses import dataclass, field
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jimgw.core.constants import C_SI, EARTH_ROTATION_RATE

from .. import fused
from . import coordinates, likelihood, proposals


class Kernels(NamedTuple):
    """Registered targets for a single device type."""

    chart: str
    calibration: str


def register(path, backend):
    """Register native density handlers built with fused.compile_native."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    names = []
    for symbol in ("aligned_chart", "aligned_calibration"):
        name = f"{symbol}_{backend}_{id(lib)}"
        jax.ffi.register_ffi_target(
            name,
            jax.ffi.pycapsule(getattr(lib, symbol)),
            platform="CUDA" if backend == "cuda" else "cpu",
        )
        fused.retain_library(name, lib)
        names.append(name)
    return Kernels(*names)


def _validate(kernels):
    if (
        not isinstance(kernels, Kernels)
        or any(
            not isinstance(target, str)
            or not target.startswith(prefix)
            or fused.registered_library(target) is None
            for target, prefix in zip(
                kernels, ("aligned_chart_", "aligned_calibration_"), strict=True
            )
        )
        or fused.registered_library(kernels.chart)
        is not fused.registered_library(kernels.calibration)
    ):
        raise ValueError("Expected registered density kernels")


def _configuration(chart):
    """Pack physical bounds, normalization, geometry, shear and weighted tensors."""
    rotated = isinstance(chart, coordinates.DetectorChart)
    base = chart.base if rotated else chart
    model = base.model
    detectors, gmst, weights, _ = proposals.response_data(model)
    settings = model.settings
    tidal = settings["lambda_max"] is not None
    sky = settings["truth"] if tidal else {"ra": 0.0, "dec": 0.0}
    cfg = [
        *model.bounds.ravel(),
        likelihood.prior_normalization(settings),
        base.minimum_scale,
        float(tidal),
        sky["ra"],
        sky["dec"],
        gmst,
        float(rotated),
    ]
    if rotated:
        geom = chart.geometry
        if not (geom.time and geom.sky) or tidal:
            raise ValueError(
                "Native geometry requires joint sky and arrival coordinates"
            )
        cfg.extend([*geom.frame.ravel(), *geom.light])
    else:
        cfg.extend([0.0] * 12)
    shift = base.shift
    if isinstance(shift, proposals.ChirpShift):
        cfg.extend([shift.factor, shift.reference ** (-5 / 3), proposals.SHIFT_MAX])
    else:
        cfg.extend([0.0, 0.0, 0.0])
    cfg.extend([settings["gps"] - settings["start"], EARTH_ROTATION_RATE])
    for det, weight in zip(detectors, weights, strict=True):
        cfg.extend(
            [weight, *np.asarray(det.tensor).ravel(), *(np.asarray(det.vertex) / C_SI)]
        )
    return jnp.asarray(cfg, dtype=jnp.float64)


def transform(chart, kernels, *, with_beams=False):
    """Build the inverse sampling chart and normalized log prior including Jacobians."""
    _validate(kernels)
    config = _configuration(chart)
    base = chart.base if isinstance(chart, coordinates.DetectorChart) else chart
    call = jax.ffi.ffi_call(
        kernels.chart,
        jax.ShapeDtypeStruct(
            (11 + 3 * len(base.model.settings["detectors"]),), jnp.float64
        ),
        vmap_method="expand_dims",
    )

    @jax.custom_jvp
    def inverse(c):
        if c.shape != (10,) or c.dtype != jnp.float64:
            raise ValueError("Expected ten fp64 sampling coordinates")
        # A full phase fit depends on the sampled intrinsic parameters.
        extra = 0.0
        if not isinstance(base.shift, proposals.ChirpShift):
            q = jnp.exp(c[1])
            low, span = base.segment(c[2], q)
            second = low + span * c[3]
            intrinsic = c.at[1:4].set(
                jnp.stack([q, (1 + q) * c[2] - q * second, second])
            )
            extra = base.shift(base.model.point(intrinsic))
        result = call(jnp.append(c, extra), config)
        if with_beams:
            return result[:10], result[10], result[11:].reshape(-1, 3)
        return result[:10], result[10]

    @inverse.defjvp
    def derivative(primals, tangents):
        def control(c):
            x = chart.inverse(c)[0]
            if with_beams:
                return (
                    x,
                    chart.log_prior(c),
                    jnp.stack(base.model.detector_beams(base.model.point(x))),
                )
            return x, chart.log_prior(c)

        return inverse(*primals), jax.jvp(control, primals, tangents)[1]

    return inverse


def calibration(sums, sigmas, kernels):
    """Integrate phase and calibration using independent blocks and a rank-two update."""
    _validate(kernels)
    if not 1 <= len(sums) <= 3 or sigmas.dtype != jnp.float64:
        raise ValueError("Expected one to three detectors and fp64 sigmas")
    sizes = [len(row[2]) for row in sums]
    n = max(sizes)
    if not min(sizes) or sigmas.shape != (2 * sum(sizes),):
        raise ValueError("Invalid calibration dimensions")
    call = jax.ffi.ffi_call(
        kernels.calibration,
        (
            jax.ShapeDtypeStruct((5,), jnp.float64),
            jax.ShapeDtypeStruct((2 * len(sums) * n, n + 3), jnp.float64),
        ),
        vmap_method="broadcast_all",
    )

    @jax.custom_jvp
    def evaluate(rows, sigma):
        z = sum(row[0] for row in rows)
        totals = jnp.stack([z.real, z.imag, sum(row[1] for row in rows)])
        tables = []
        offset = 0
        for (_, _, dz, dh, gram), k in zip(rows, sizes, strict=True):
            if gram.shape != (k, k) or dz.shape != (k,) or dh.shape != (k,):
                raise ValueError("Inconsistent calibration moments")
            table = jnp.column_stack(
                [
                    dz.real,
                    dz.imag,
                    dh,
                    sigma[offset : offset + k],
                    sigma[offset + k : offset + 2 * k],
                    gram,
                ]
            )
            tables.append(jnp.pad(table, ((0, n - k), (0, n - k))))
            offset += 2 * k
        out, _ = call(totals, jnp.stack(tables))
        return likelihood.CalibrationResult(*out[:4], out[4] > 0)

    @evaluate.defjvp
    def derivative(primals, tangents):
        return evaluate(*primals), jax.jvp(likelihood.from_sums, primals, tangents)[1]

    return evaluate(sums, sigmas)


def register_walk(path, backend, *, stage=False):
    """Register a whole constrained walk from a waveform-enabled build."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    symbol = "aligned_stage" if stage else "aligned_walk"
    # Select the ABI by exported symbol even when a bundle renames the library.
    variants = [
        v
        for v in ("split", "pipeline", "windowed", "factored", "concurrent", "fast")
        if hasattr(lib, f"{symbol}_{v}")
    ]
    if len(variants) > 1:
        raise ValueError("Ambiguous walk handlers")
    if variants and variants[0] != "fast" and backend != "cuda":
        raise ValueError("Specialized walk handlers require CUDA")
    variant = variants[0] + "_" if variants else ""
    name = f"{symbol}_{backend}_{variant}{id(lib)}"
    if variants:
        symbol += "_" + variants[0]
    jax.ffi.register_ffi_target(
        name,
        jax.ffi.pycapsule(getattr(lib, symbol)),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    fused.retain_library(name, lib)
    if stage and variant == "fast_":
        # Score initial draws with the identical one-step walk and packed tables.
        sibling = initial_target(name)
        jax.ffi.register_ffi_target(
            sibling,
            jax.ffi.pycapsule(lib.aligned_walk_fast),
            platform="CUDA" if backend == "cuda" else "cpu",
        )
        fused.retain_library(sibling, lib)
    return name


def register_exact(path, backend):
    """Register the fused fp64 exact dense likelihood handler from a waveform build."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    name = f"aligned_exact_{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        name,
        jax.ffi.pycapsule(lib.aligned_exact),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    fused.retain_library(name, lib)
    return name


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _ExactScores:
    """Keep the handler static and pass all event data as runtime operands."""

    target: str = field(metadata={"static": True})
    operands: tuple[jax.Array, ...]

    @jax.jit
    def __call__(self, points):
        pts = jnp.asarray(points, dtype=jnp.float64)
        if pts.ndim != 2 or not pts.shape[0] or pts.shape[1] != 10:
            raise ValueError("Expected (M, 10) physical coordinate array")
        call = jax.ffi.ffi_call(
            self.target,
            jax.ShapeDtypeStruct((pts.shape[0],), jnp.float64),
        )
        return call(pts, *self.operands)

    def lower(self, points):
        """Bind this event for callers compiling a points-only executable."""
        return jax.jit(self).lower(points)


def exact_likelihood(model, target, *, phase_fallback=False):
    """Batched fp64 dense scores. Invalid calibration is fatal by default.

    Construct one scorer per event. Reuse the registered target to share the
    compiled program across events with the same array shapes and dtypes.
    """
    from ripplegw.waveforms.cbc import aligned

    if (
        not isinstance(target, str)
        or not target.startswith("aligned_exact_")
        or fused.registered_library(target) is None
    ):
        raise ValueError("Expected registered exact likelihood handler")
    if model.band is None:
        raise ValueError("Model lacks frequency band data")
    if type(phase_fallback) is not bool:
        raise TypeError("Expected boolean phase fallback")
    s = model.settings
    detectors, gmst, weights, _ = proposals.response_data(model)
    tidal = s["lambda_max"] is not None
    if s["waveform"] != ("IMRPhenomD_NRTidalv2" if tidal else "IMRPhenomD"):
        raise ValueError("Unsupported waveform for native exact likelihood")
    sky = s["truth"] if tidal else {"ra": 0.0, "dec": 0.0}
    cfg = [
        *model.bounds.ravel(),
        likelihood.prior_normalization(s),
        0.0,
        float(tidal),
        sky["ra"],
        sky["dec"],
        gmst,
        0.0,
        *([0.0] * 12),
        0.0,
        0.0,
        0.0,
        s["gps"] - s["start"],
        EARTH_ROTATION_RATE,
    ]
    for det, weight in zip(detectors, weights, strict=True):
        cfg.extend(
            [weight, *np.asarray(det.tensor).ravel(), *(np.asarray(det.vertex) / C_SI)]
        )
    config = jnp.asarray(cfg, dtype=jnp.float64)
    meta = jnp.asarray(
        [s["f_ref"], s["df"], s["phase_c"], float(phase_fallback)], dtype=jnp.float64
    )
    freq = jnp.asarray(model.band.grid, dtype=jnp.float64)
    data = jnp.stack([jnp.asarray(d, dtype=jnp.complex128) for d in model.band.data])
    weight = jnp.stack([jnp.asarray(w, dtype=jnp.float64) for w in model.band.weights])
    basis = jnp.stack([jnp.asarray(b, dtype=jnp.float64) for b in model.band.basis])
    sites = len(detectors)
    sigma = jnp.asarray(model.band.sigmas, dtype=jnp.float64).reshape(2 * sites, -1)
    rd = jnp.asarray(aligned.tables.QNMData_fRD, dtype=jnp.float64)
    damp = jnp.asarray(aligned.tables.QNMData_fdamp, dtype=jnp.float64)

    operands = (config, meta, freq, data, weight, basis, sigma, rd, damp)
    return _ExactScores(target, operands)


def validate_walk(target, waveform, bins, kernels):
    """Require the same binary for initialization and replacement scores."""
    from ripplegw.waveforms.cbc import native as ripple

    _validate(kernels)
    if (
        not isinstance(target, str)
        or not target.startswith(("aligned_walk_", "aligned_stage_"))
        or fused.registered_library(target) is None
    ):
        raise ValueError("Expected registered walk handler")
    lib = fused.registered_library(target)
    if any(
        other is None or other._handle != lib._handle
        for other in (
            ripple.registered_library(waveform),
            fused.registered_library(bins),
            fused.registered_library(kernels.chart),
        )
    ):
        raise ValueError("Register all walk handlers from the same binary")


def initial_target(target: str) -> str:
    """Standalone handler for scoring a batch with a zero displacement."""
    return target.replace("aligned_stage_", "aligned_walk_", 1)


class Walk(NamedTuple):
    """Fixed stage data for the native constrained loop."""

    target: str
    steps: int
    config: jax.Array
    box: jax.Array
    grid: jax.Array
    data: jax.Array
    sigma: jax.Array
    candidates: int = 1

    @property
    def banded(self):
        """Actual solver selection after checking all detector tables."""
        return self.sigma.shape[1] == 20

    @property
    def whole_stage(self):
        return self.target.startswith("aligned_stage_")

    @property
    def stride(self):
        if _pipeline(self.target) or is_fast_target(self.target):
            return 1  # Shared scratch. Keep the existing FFI result rank.
        sites, _, nodes = self.sigma.shape
        k = nodes + 1
        return self.candidates * (
            4 * len(self.grid)
            + 2 * k
            + (k + 4 * nodes - 6 if self.banded else k * (k + 1) // 2)
            + sites * nodes * (3 * nodes + 11)
        )

    def initial_program(self, chunk_size):
        """Bind this stage's tables to the shared initialization program."""
        return WalkProgram(self.target, 1, self.candidates, self.buffers, chunk_size)

    @property
    def buffers(self):
        """The event-dependent arguments of the native walk and stage."""
        return self.config, self.box, self.grid, self.data, self.sigma

    def stage(self, n, k, limit, tolerance, trace):
        """Bind a fixed native schedule and the current event tables."""
        return WalkProgram(
            self.target,
            self.steps,
            self.candidates,
            self.buffers,
            schedule=(n, k, limit, tolerance, trace),
        )

    def _run_stage(
        self, n, k, limit, tolerance, trace, key, points, scores, counts, scales
    ):
        from ripplegw.waveforms.cbc import aligned

        from ...nested import SamplerState

        shape = jax.ShapeDtypeStruct
        shapes = (
            shape((n, 11), jnp.float32),
            shape((n, 11), jnp.float32),
            shape((limit, k, 11), jnp.float32),
            shape((limit,), jnp.int32),
            shape((limit if trace else 1, k, 21), jnp.float32),
            shape((5,), jnp.float64),
            shape((k, 10), jnp.float32),
            shape((k,), jnp.float32),
            shape((k,), jnp.int32),
            shape((k,), jnp.bool_),
            shape((k, self.stride), jnp.float64),
        )
        call = jax.ffi.ffi_call(self.target, shapes)

        rd = (
            jnp.asarray(aligned.tables.QNMData_fRD, dtype=jnp.float32)
            if is_fast_target(self.target)
            else aligned.tables.QNMData_fRD
        )
        damp = (
            jnp.asarray(aligned.tables.QNMData_fdamp, dtype=jnp.float32)
            if is_fast_target(self.target)
            else aligned.tables.QNMData_fdamp
        )

        words = jax.random.key_data(key).reshape(2)
        _, live, history, accepts, logs, state, *_ = call(
            points,
            scores,
            words,
            scales,
            self.config,
            self.box,
            self.grid,
            self.data,
            self.sigma,
            rd,
            damp,
            steps=np.int64(self.steps),
            tolerance=np.float64(tolerance),
        )
        records = (
            (logs[:, :, :10], logs[:, :, 10:20], logs[:, :, 20].astype(jnp.int32))
            if trace
            else ()
        )
        return SamplerState(
            state[0].astype(jnp.int32),
            live[:, :10],
            live[:, 10],
            history,
            accepts,
            state[1],
            state[2],
            state[3],
            state[4] != 0,
            records,
        )

    def initial_scores(self, points):
        """Use the replacement kernel, including its open support and volume."""
        single = self._replace(target=initial_target(self.target), steps=1)

        def stationary(_):
            zero = jnp.zeros_like(points)
            return zero, zero[:, :1], zero, zero

        floor = jnp.float32(-jnp.inf)
        _, values, _, bad = single.run(
            points, jnp.full((len(points),), floor), floor, stationary, False
        )
        return jnp.where(bad, jnp.float32(jnp.nan), values)

    @property
    def fast(self):
        return is_fast_target(self.target)

    def run(self, points, scores, cut, draw, trace):
        from ripplegw.waveforms.cbc import aligned

        rows = len(points)
        stride = self.stride
        shapes = (
            jax.ShapeDtypeStruct((rows, 10), jnp.float32),
            jax.ShapeDtypeStruct((rows,), jnp.float32),
            jax.ShapeDtypeStruct((rows,), jnp.int32),
            jax.ShapeDtypeStruct((rows,), jnp.bool_),
            jax.ShapeDtypeStruct((rows, stride), jnp.float64),
        )
        call = jax.ffi.ffi_call(self.target, shapes)

        def pack(i):
            diff, gamma, jitter, active = draw(i)
            return jnp.concatenate((diff, gamma, jitter, active), axis=1)

        rd = (
            jnp.asarray(aligned.tables.QNMData_fRD, dtype=jnp.float32)
            if is_fast_target(self.target)
            else aligned.tables.QNMData_fRD
        )
        damp = (
            jnp.asarray(aligned.tables.QNMData_fdamp, dtype=jnp.float32)
            if is_fast_target(self.target)
            else aligned.tables.QNMData_fdamp
        )
        draws = jax.vmap(pack)(jnp.arange(self.steps, dtype=jnp.int32))
        x, y, count, bad, _ = call(
            points,
            scores,
            draws,
            cut,
            self.config,
            self.box,
            self.grid,
            self.data,
            self.sigma,
            rd,
            damp,
        )
        return x, y, count if trace else count.sum(dtype=jnp.int32), jnp.any(bad)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class WalkProgram:
    """Share one function per layout while keeping each event's inputs dynamic."""

    target: str = field(metadata={"static": True})
    steps: int = field(metadata={"static": True})
    candidates: int = field(metadata={"static": True})
    buffers: tuple[jax.Array, ...]
    chunk_size: int | None = field(default=None, metadata={"static": True})
    schedule: tuple[int, int, int, float, bool] | None = field(
        default=None, metadata={"static": True}
    )

    @jax.jit
    def __call__(self, *args):
        walk = Walk(self.target, self.steps, *self.buffers, self.candidates)
        if self.schedule is not None:
            return walk._run_stage(*self.schedule, *args)
        (points,) = args
        if self.chunk_size is None:
            return walk.initial_scores(points)
        chunks = points.reshape(-1, self.chunk_size, points.shape[-1])
        return jax.lax.map(walk.initial_scores, chunks).reshape(-1)

    def lower(self, *args):
        """Bind these tables for callers explicitly lowering one stage."""
        return jax.jit(self).lower(*args)


@jax.jit
def _split_columns(data):
    """Reorder each detector's ten-node banded moments once per stage.

    Keep the fiducial strain first. Follow it with the constant power and
    match, 32 power pairs, then the remaining 12 powers and ten matches.
    The extra axis distinguishes pairs from the ordinary flat ABI.
    """
    if (
        data.ndim != 2
        or not data.shape[0]
        or data.shape[1] < 228
        or data.shape[1] % 114
        or data.dtype != jnp.float64
    ):
        raise ValueError("Invalid double precision detector tables")
    sites, width = data.shape
    n = width // 114
    ref = data[:, : 2 * n].reshape(sites, n, 2)
    match = data[:, 2 * n : 24 * n].reshape(sites, n, 11, 2)
    power = data[:, 24 * n :].reshape(sites, 2, n, 45).transpose(0, 2, 3, 1)
    constants = jnp.stack((power[:, :, 0], match[:, :, 0]), axis=2)
    tail = jnp.concatenate((power[:, :, 33:], match[:, :, 1:]), axis=2)
    parts = (ref, constants, power[:, :, 1:33], tail)
    return jnp.concatenate([part.reshape(sites, -1, 2) for part in parts], axis=1)


def is_fast_target(target):
    return target.startswith(
        (
            "aligned_walk_cuda_fast_",
            "aligned_stage_cuda_fast_",
            "aligned_walk_cpu_fast_",
            "aligned_stage_cpu_fast_",
        )
    )


def _fast_pack(grid, fast_meta, settings):
    """Build coalesced float4 edge/bin/B-spline tables for the fast fp32 walk."""
    from scipy.interpolate import BSpline

    det_names = settings["detectors"]
    sites = len(det_names)
    if sites not in (2, 3) or len(set(det_names)) != sites:
        raise ValueError("Fast walk requires two or three distinct detectors")
    f = np.asarray(grid, dtype=np.float64)
    n = f.size
    if (
        f.ndim != 1
        or not 2 <= n <= (1024 if sites == 3 else 320)
        or not np.isfinite(f).all()
        or f[0] <= 0
        or np.any(np.diff(f) <= 0)
    ):
        raise ValueError("Invalid fast walk edge grid")
    epl = (n + 31) // 32
    places = 32 * epl
    nb = n - 1
    face_amp, face_phase, arrivals, bins_ab_list, bins_uv_list, log_f_eff_list = (
        fast_meta
    )
    face_amp = np.asarray(face_amp, dtype=np.float64)
    face_phase = np.asarray(face_phase, dtype=np.float64)
    arrivals = np.asarray(arrivals, dtype=np.float64)
    if (
        face_amp.shape != (n,)
        or face_phase.shape != (n,)
        or arrivals.shape != (sites,)
        or np.shape(bins_ab_list) != (sites, nb, 4)
        or np.shape(bins_uv_list) != (sites, nb, 3)
        or np.shape(log_f_eff_list) != (sites, nb)
    ):
        raise ValueError("Inconsistent fast detector tables")

    # Coalesced edge records: 3 * places float4 + 2 meta float4 rows.
    # place = 32 * (e % epl) + (e // epl).
    inv_amp = np.zeros(n, dtype=np.float64)
    np.divide(1.0e-22, face_amp, out=inv_amp, where=face_amp != 0)
    f_pad = np.empty(places, dtype=np.float64)
    f_pad[:n] = f
    f_pad[n:] = f[-1]
    inv_pad = np.zeros(places, dtype=np.float64)
    inv_pad[:n] = inv_amp
    phi_pad = np.zeros(places, dtype=np.float64)
    phi_pad[:n] = face_phase

    e_idx = np.arange(places)
    p_idx = 32 * (e_idx % epl) + (e_idx // epl)
    ea = np.zeros((places, 4), dtype=np.float32)
    eb = np.zeros((places, 4), dtype=np.float32)
    ec = np.zeros((places, 4), dtype=np.float32)
    f13 = np.cbrt(f_pad)
    ea[p_idx, 0] = f_pad
    ea[p_idx, 1] = np.log(f_pad)
    ea[p_idx, 2] = f13
    ea[p_idx, 3] = 1.0 / f13
    eb[p_idx, 0] = f_pad**0.75
    eb[p_idx, 1] = f_pad ** (-7.0 / 6.0)
    eb[p_idx, 2] = 1.0 / f_pad
    ec[p_idx, 0] = inv_pad
    ec[p_idx, 1] = phi_pad
    ec[p_idx, 2] = 2.0 * np.pi * f_pad

    # Evaluate the 10 clamped cubic B-splines at each bin's power-weighted log-frequency.
    knots = np.r_[np.zeros(4), np.arange(2, 8, dtype=float), np.full(4, 9.0)]
    spline_eval = BSpline(knots, np.eye(10), 3)

    site_first = []
    site_weights = []
    for name, log_f_eff in zip(det_names, log_f_eff_list, strict=True):
        nodes = np.asarray(settings["calibration"][name]["f"], dtype=float)
        if (
            nodes.shape != (10,)
            or not np.isfinite(nodes).all()
            or np.any(np.diff(nodes) <= 0)
        ):
            raise ValueError("Fast walk requires ten increasing calibration nodes")
        ln0, ln1 = np.log(nodes[0]), np.log(nodes[-1])
        x = np.clip(
            (np.asarray(log_f_eff, dtype=float) - ln0) / (ln1 - ln0) * 9.0, 0.0, 9.0
        )
        bvals = spline_eval(x)  # (nb, 10)
        # Clamped knot interval determines the 4 active B-splines [j0..j0+3].
        j0 = np.searchsorted(knots[4:10], x, side="right")  # in 0..6
        j0 = np.clip(j0, 0, 6)
        w4 = np.zeros((nb, 4), dtype=np.float32)
        rows = np.arange(nb)
        for off in range(4):
            w4[:, off] = bvals[rows, j0 + off]
        site_first.append(j0)
        site_weights.append(w4)

    shared_basis = bool(
        sites == 2
        and np.array_equal(site_first[0], site_first[1])
        and np.array_equal(site_weights[0], site_weights[1])
    )
    use_window = epl > 2
    if use_window:
        # Verify every lane's contiguous epl bins span at most 6 B-splines.
        for j0 in site_first:
            for lane in range(32):
                b0 = lane * epl
                b1 = min((lane + 1) * epl, nb)
                if b0 < b1 and int(j0[b0:b1].max()) + 3 - int(j0[b0:b1].min()) >= 6:
                    use_window = False
                    break

    site_rec = (4 * places + 32) if use_window else (12 * places + 10)
    data_out = np.zeros((sites, site_rec, 4), dtype=np.float32)
    b_idx = np.arange(nb)
    bp_idx = 32 * (b_idx % epl) + (b_idx // epl)
    for d in range(sites):
        ab = np.asarray(bins_ab_list[d], dtype=np.float32)
        uv = np.asarray(bins_uv_list[d], dtype=np.float32)
        data_out[d, bp_idx, :] = ab
        data_out[d, places + bp_idx, :3] = uv
        # Store 2*pi*f of every edge in .w of bins_uv for direct phasor evaluation.
        data_out[d, places : 2 * places, 3] = ec[:, 2]
        j0 = site_first[d]
        w4 = site_weights[d]
        if use_window:
            ww = data_out[d, 2 * places : 4 * places, :].reshape(places, 2, 4)
            wm = data_out[d, 4 * places : 4 * places + 32, :]
            la = np.full(10, 32, dtype=int)
            lb = np.zeros(10, dtype=int)
            for lane in range(32):
                b0 = lane * epl
                b1 = min((lane + 1) * epl, nb)
                if b0 >= b1:
                    continue
                w_lo = min(int(j0[b0:b1].min()), 4)  # 10 - 6 = 4
                wm[lane, 0] = float(w_lo)
                for j in range(w_lo, w_lo + 6):
                    la[j] = min(la[j], lane)
                    lb[j] = max(lb[j], lane + 1)
                for b in range(b0, b1):
                    place = 32 * (b % epl) + lane
                    for off in range(4):
                        idx_w = int(j0[b]) + off - w_lo
                        if 0 <= idx_w < 6:
                            ww[place, idx_w // 4, idx_w % 4] = w4[b, off]
            for j in range(10):
                if lb[j] > la[j]:
                    wm[j, 1] = float(la[j])
                    wm[j, 2] = float(lb[j])
        else:
            wb = data_out[d, 2 * places : 12 * places, :].reshape(10, places, 4)
            rng = data_out[d, 12 * places : 12 * places + 10, :]
            lo = np.full(10, nb, dtype=int)
            hi = np.zeros(10, dtype=int)
            for b in range(nb):
                base = int(j0[b])
                for i in range(4):
                    j = base + i
                    for k in range(4 - i):
                        wb[j, b, k] = w4[b, i + k]
                    lo[j] = min(lo[j], b)
                    hi[j] = max(hi[j], b + 1)
            for j in range(10):
                if lo[j] < hi[j]:
                    rng[j, 0] = float(lo[j])
                    rng[j, 1] = float(hi[j])

    t_rel = arrivals - float(settings["gps"] - settings["start"])
    meta = np.zeros((2, 4), dtype=np.float32)
    meta[0] = [
        float(f[-1]),
        float(t_rel[0]),
        float(t_rel[1]),
        1.0 if use_window else 0.0,
    ]
    meta[1] = [1.0 if shared_basis else 0.0, float(n), 0.0, 0.0]
    if sites == 3:
        # The two reserved words remain zero for existing two-site packs.
        meta[1, 2:] = [t_rel[2], sites]
    grid_out = np.concatenate([ea, eb, ec, meta], axis=0)
    if not np.isfinite(grid_out).all() or not np.isfinite(data_out).all():
        raise ValueError("Nonfinite fast walk tables")
    return jnp.asarray(grid_out), jnp.asarray(data_out)


def _pipeline(target):
    return _windowed(target) or target.startswith(
        ("aligned_walk_cuda_pipeline_", "aligned_stage_cuda_pipeline_")
    )


def _inverse_reference(host):
    ref = host[:, :, 0] + 1j * host[:, :, 1]
    # The waveform kernel uses the same amplitude unit. A zero reference
    # denotes an inactive edge in the original ratio computation.
    inv = np.zeros_like(ref)
    np.divide(1e-22, ref, out=inv, where=ref != 0)
    return np.stack((inv.real, inv.imag), axis=-1).astype(np.float32)


def _factored(target):
    return target.startswith(
        (
            "aligned_walk_cuda_factored_",
            "aligned_stage_cuda_factored_",
            "aligned_walk_cuda_concurrent_",
            "aligned_stage_cuda_concurrent_",
        )
    )


def _windowed(target):
    return _factored(target) or target.startswith(
        ("aligned_walk_cuda_windowed_", "aligned_stage_cuda_windowed_")
    )


def _window_site(row, grid, nodes):
    """Pack one detector's integrated local sums for 32 contiguous edge ranges.

    An edge touches both neighboring bins. The union of the cubic supports
    over those intervals covers the linear, diagonal and adjacent-edge terms.
    Use the same log knots as calibration_curve and the not-a-knot transform.
    """
    nodes = np.asarray(nodes, dtype=float)
    if (
        nodes.shape != (10,)
        or not np.isfinite(nodes).all()
        or nodes[0] <= 0
        or np.any(np.diff(nodes) <= 0)
    ):
        raise ValueError("Windowed calibration requires ten increasing frequencies")
    n = len(grid)
    width = (n + 31) // 32
    # Interior knots of the local basis. Keep both pieces at exact joins.
    knots = np.linspace(np.log(nodes[0]), np.log(nodes[-1]), 10)[2:-2]
    x = np.log(grid)
    start = np.arange(0, n, width)
    first = np.searchsorted(knots, x[np.maximum(start - 1, 0)], side="left")
    stop = np.searchsorted(knots, x[np.minimum(start + width, n - 1)], side="right") + 4
    if np.any(stop - first > 5):
        raise ValueError("An edge window spans more than five local splines")
    # Include one extra node in narrower windows. Gather only lanes that
    # contribute to each node, in increasing order for both detectors.
    first = np.minimum(first, 5)
    meta = np.zeros((32, 2), dtype=np.float32)
    meta[: len(first), 0] = first
    j = np.arange(10)
    meta[:10, 1] = 33 * np.searchsorted(first, j - 4) + np.searchsorted(
        first, j, side="right"
    )
    base = first[np.arange(n) // width, None]
    local = base + np.arange(5)
    # The first power is constant, followed by ten linear products and
    # the four upper diagonals of the B-spline Gram matrix.
    power = row[24 * n :].reshape(2, n, 45).transpose(1, 2, 0)
    match = row[2 * n : 24 * n].reshape(n, 11, 2)
    offsets = (11, 21, 30, 38)
    gram = np.column_stack(
        [offset + local[:, : 5 - d] for d, offset in enumerate(offsets)]
    )

    def select(data, indices):
        # The nodal-to-local matrix products can leave roundoff outside
        # exact support. Enforce the conversion guard used in _gram.
        keep = np.zeros(data.shape[:2], dtype=bool)
        keep[:, 0] = True
        i = np.arange(n)[:, None]
        keep[i, indices] = True
        scale = np.max(np.abs(data), axis=(1, 2))
        if np.any(
            np.max(np.abs(data) * ~keep[:, :, None], axis=(1, 2))
            > 64 * 11 * np.finfo(float).eps * scale
        ):
            raise ValueError("Nonlocal coefficient outside the spline window")
        return data[i, indices]

    matches = select(match, local + 1)
    powers = select(power, np.column_stack([local + 1, gram]))
    # 26 pairs per edge. A warp reads consecutive pairs for each term.
    values = np.zeros((32 * width, 26, 2), dtype=np.float32)
    values[:n] = np.concatenate((power[:, :1], match[:, :1], matches, powers), axis=1)
    packed = values.reshape(32, width, 26, 2).transpose(1, 2, 0, 3)
    return np.concatenate([meta, packed.reshape(-1, 2)])


def _window_columns(data, grid, settings):
    """Keep the original scaled inverse fiducials and compact the remaining pairs."""
    grid = np.asarray(grid)
    n = len(grid)
    if (
        not 2 <= n <= 320
        or not np.isfinite(grid).all()
        or grid[0] <= 0
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("Invalid windowed edge grid")
    host = np.asarray(data)
    if (
        host.shape != (2, 114 * n)
        or host.dtype != np.float64
        or not np.isfinite(host).all()
    ):
        raise ValueError("Invalid windowed detector tables")
    sites = np.stack(
        [
            _window_site(row, grid, settings["calibration"][name]["f"])
            for row, name in zip(host, settings["detectors"], strict=True)
        ]
    )
    ref = host[:, : 2 * n].reshape(2, n, 2)
    out = np.concatenate((_inverse_reference(ref), sites), axis=1)
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite windowed coefficients")
    return jnp.asarray(out)


def _pipeline_columns(data):
    """Scale inverse fiducials before rounding to keep tiny strains representable."""
    packed = _split_columns(data)
    sites, width, _ = packed.shape
    n = width // 57
    if sites != 2 or n > 320:
        raise ValueError("Pipeline requires two detectors and at most 320 edges")
    host = np.asarray(packed)
    out = host.astype(np.float32)
    out[:, :n] = _inverse_reference(host[:, :n])
    if not np.isfinite(out).all():
        raise ValueError("Nonfinite pipeline tables")
    return jnp.asarray(out)


def prepare_walk(
    target,
    steps,
    chart,
    bounds,
    grid,
    references=None,
    tables=None,
    *,
    banded=False,
    speculative=False,
    fast_meta=None,
):
    """Pack read-only tables once per stage.

    For a banded fast walk, pass the grid and fast_meta from fast_pilot.
    Other walks require the references and tables from pilot_tables.
    """
    if (
        not isinstance(target, str)
        or not target.startswith(("aligned_walk_", "aligned_stage_"))
        or fused.registered_library(target) is None
    ):
        raise ValueError("Expected registered walk handler")
    base = chart.base if isinstance(chart, coordinates.DetectorChart) else chart
    fit_data = []
    if isinstance(base.shift, proposals.FullShift):
        fit = base.shift.fit
        from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD import fM_CUT

        fit_data = [
            proposals.SHIFT_MAX,
            float(fit.edges[1] - fit.edges[0]),
            fM_CUT,
            *np.asarray(fit.edges),
            *np.asarray(fit.anchor),
            *np.asarray(fit.coeff),
        ]
    elif not isinstance(base.shift, proposals.ChirpShift):
        raise TypeError("Unknown native time transformation")
    settings = base.model.settings
    lo, hi = np.asarray(bounds, dtype=float).T
    width = hi - lo
    box = jnp.asarray(
        [
            *lo,
            *width,
            np.log(width).sum(),
            settings["phase_c"],
            settings["f_ref"],
            settings["df"],
            *fit_data,
        ]
    )
    fast = is_fast_target(target)
    if tables is None and (not fast or references is not None or not banded):
        raise ValueError("Compact summaries require a banded fast walk")
    sigmas = base.model.band.sigmas
    if type(speculative) is not bool:
        raise TypeError("Expected boolean speculative walk flag")
    if type(banded) is not bool:
        raise TypeError("Expected boolean banded solver flag")
    metadata = None
    if tables is None:
        from .local_spline import fast_prior

        metadata = fast_prior(base.model.band)
        k = 11
    else:
        k = max(m.shape[1] for m, _, _ in tables)
        if banded:
            from .local_spline import convert

            local = convert(tables, sigmas)
            if local is not None:
                tables, metadata = local
    split = target.startswith(("aligned_walk_cuda_split_", "aligned_stage_cuda_split_"))
    pipeline = _pipeline(target)
    if (pipeline or fast) and (fit_data or speculative):
        raise ValueError("Pipeline requires a chirp shift and a single candidate")
    if (split or pipeline or fast) and (metadata is None or k != 11):
        raise ValueError("Split columns require ten-node banded tables")
    if fast:
        if fast_meta is None:
            raise ValueError("Fast walk requires per-bin fast_meta from binning")
        if "_cpu_" in target and len(settings["detectors"]) != 2:
            raise ValueError("Fast CPU walk requires two detectors")
        grid_f32, data_f32 = _fast_pack(grid, fast_meta, settings)
        sigma_f32 = jnp.asarray(metadata, dtype=jnp.float32)
        return Walk(
            target,
            steps,
            _configuration(chart),
            box,
            grid_f32,
            data_f32,
            sigma_f32,
            1,
        )
    if references is None or tables is None:
        raise ValueError("General walks require references and calibration tables")
    data = []
    sigma = []
    offset = 0
    for ref, (m, d, c) in zip(references, tables, strict=True):
        size = m.shape[1]
        nodes = size - 1
        pair = sigmas[offset : offset + 2 * nodes].reshape(2, nodes)
        sigma.append(jnp.pad(pair, ((0, 0), (0, k - size))))
        offset += 2 * nodes
        i, j = np.triu_indices(size)
        packed = k * (k + 1) // 2
        cols = i * k - i * (i - 1) // 2 + j - i
        keep = slice(None)
        if metadata is not None:
            # Constant row, then the four spline diagonals, in offset order.
            keep = (i == 0) | (j - i <= 3)
            delta = j - i
            cols = np.where(
                i == 0, j, k + delta * (k - 1) - delta * (delta - 1) // 2 + i - 1
            )[keep]
            packed = k + 4 * (k - 1) - 6

        def padded(a, cols=cols, keep=keep, packed=packed):
            return (
                jnp.zeros((len(grid), packed), dtype=a.dtype)
                .at[: len(a), cols]
                .set(a[:, keep])
            )

        parts = (
            ref.view(jnp.float64),
            jnp.pad(m, ((0, 0), (0, k - size))).view(jnp.float64),
            padded(d),
            padded(c),
        )
        data.append(jnp.concatenate([a.ravel() for a in parts]))
    if offset != len(sigmas):
        raise ValueError("Inconsistent calibration sizes")
    packed_data = jnp.stack(data)
    if _windowed(target):
        if any(m.shape[1] != 11 for m, _, _ in tables):
            raise ValueError("Windowed calibration needs ten nodes per detector")
        packed_data = _window_columns(packed_data, grid, settings)
        if _factored(target):
            from ripplegw.waveforms.cbc.native import frequency_powers

            grid = jnp.asarray(frequency_powers(grid))
    elif pipeline:
        packed_data = _pipeline_columns(packed_data)
    elif split:
        packed_data = _split_columns(packed_data)
    return Walk(
        target,
        steps,
        _configuration(chart),
        box,
        grid,
        packed_data,
        jnp.stack(sigma) if metadata is None else jnp.asarray(metadata),
        3 if speculative and settings["lambda_max"] is None else 1,
    )
