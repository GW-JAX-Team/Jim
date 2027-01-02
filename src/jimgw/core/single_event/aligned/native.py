"""Opt-in native coordinate, prior and marginalized likelihood evaluation."""

import ctypes
import os
from dataclasses import dataclass, field
from threading import Lock
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from jimgw.core.constants import C_SI, EARTH_ROTATION_RATE

from .. import fused
from . import coordinates, likelihood, proposals
from .limits import check_widths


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


def _configuration(chart, *, reuse_response=False):
    """Pack physical bounds, normalization, geometry, shear and weighted tensors."""
    rotated = isinstance(chart, coordinates.DetectorChart)
    base = chart.base if rotated else chart
    model = base.model
    if reuse_response:
        from .sites import response_geometry

        detectors, gmst = response_geometry(model)
        weights = base.response.weights
    else:
        detectors, gmst, weights, _ = proposals.response_data(model)
    # Iterating over a device array fetches one element at a time. Copy whole arrays.
    weights = np.asarray(weights)
    settings = model.settings
    tidal = settings["lambda_max"] is not None
    sky = settings["truth"] if tidal else {"ra": 0.0, "dec": 0.0}
    cfg = [
        *np.asarray(model.bounds).ravel(),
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
        cfg.extend([*np.asarray(geom.frame).ravel(), *np.asarray(geom.light)])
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
    return jnp.asarray(np.array(jax.device_get(cfg), dtype=np.float64))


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
    """Integrate over the calibration in independent blocks, and then over the phase."""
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
        out, work = call(totals, jnp.stack(tables))
        best = work[:, n].reshape(len(rows), 2, n)
        shift = [best[i, part, :k] for i, k in enumerate(sizes) for part in (0, 1)]
        return out[0], jnp.concatenate(shift)

    @evaluate.defjvp
    def derivative(primals, tangents):
        return evaluate(*primals), jax.jvp(likelihood.linear_sums, primals, tangents)[1]

    return likelihood.finish(sums, sigmas, *evaluate(sums, sigmas))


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


def register_exact(
    path,
    backend,
    *,
    precompute_powers=False,
    compact=False,
    shared_basis=False,
    local_basis=False,
    active_rows=False,
):
    """Register a fused fp64 dense likelihood from a waveform build.

    Set precompute_powers=True to reuse ripple's frequency powers
    across draws and mass powers within a draw. This adds eight fp64
    vectors per scorer and changes floating-point evaluation order.
    Use compact=True on CPU to accumulate local cubic moments before
    projecting back into the original ten-node calibration solver.
    On CUDA, shared_basis=True reuses a single identical spline table
    for three detectors during the final power-table correction.
    Add local_basis=True to contract the four local cubic coefficients
    before restoring the ten original nodal coordinates. Select
    active_rows=True with either shared basis to score a dynamic
    prefix of a fixed-capacity array in one correction call.
    """
    if type(precompute_powers) is not bool:
        raise TypeError("Expected boolean precompute_powers")
    if type(compact) is not bool:
        raise TypeError("Expected boolean compact")
    if type(shared_basis) is not bool:
        raise TypeError("Expected boolean shared_basis")
    if type(local_basis) is not bool:
        raise TypeError("Expected boolean local_basis")
    if type(active_rows) is not bool:
        raise TypeError("Expected boolean active_rows")
    if active_rows and not shared_basis:
        raise ValueError("Active CUDA rows require shared_basis")
    if local_basis and not shared_basis:
        raise ValueError("Local CUDA basis requires shared_basis")
    if shared_basis and (backend != "cuda" or not precompute_powers):
        raise ValueError("Shared calibration requires CUDA and precomputed powers")
    if compact and backend != "cpu":
        raise ValueError("Compact exact calibration requires CPU")
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    symbol = "aligned_exact_power" if precompute_powers else "aligned_exact"
    if compact:
        symbol += "_compact"
    if shared_basis:
        symbol = "aligned_exact_shared_local" if local_basis else "aligned_exact_shared"
        if active_rows:
            symbol += "_active"
    entry = getattr(lib, symbol, None)
    if entry is None:
        raise ValueError(f"Rebuild the waveform library with {symbol} support")
    name = f"{symbol}_{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        name,
        jax.ffi.pycapsule(entry),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    fused.retain_library(name, lib)
    return name


class CompactCalibration:
    """Retain the first compact basis for one fixed grid and detector order.

    Pass the same instance to repeated calls. A change to any basis
    value, the grid or detector order requires a new instance. This
    object never holds strain, weights, priors, scorers or device arrays.
    """

    __slots__ = ("_entry", "_lock")

    def __init__(self):
        self._lock = Lock()
        self._entry = None

    def _table(self, model, common):
        from .local_spline import tiled_exact

        grid = np.asarray(model.band.grid)
        sites = tuple(model.settings["detectors"])
        if (
            grid.dtype != np.float64
            or not np.isfinite(grid).all()
            or grid[0] <= 0
            or not np.all(grid[1:] > grid[:-1])
            or not all(type(name) is str and name for name in sites)
            or len(set(sites)) != len(sites)
        ):
            raise ValueError("Invalid compact calibration grid or detectors")
        # _shared_basis already checked all three tables and returned
        # an independent (nf, 10) fp64 snapshot. Keep exact bytes so an
        # in-place edit, including a sign of zero, cannot alias a hit.
        key = (sites, grid.tobytes(), common.tobytes())
        with self._lock:
            if self._entry is None:
                packed = tiled_exact(common)
                self._entry = (key, packed.tobytes())
            source, raw = self._entry
        if key != source:
            raise ValueError("Changed compact calibration inputs")
        return np.frombuffer(raw, dtype=np.float64).reshape(-1, 4)


_LOCAL_ACTIVE = "aligned_exact_shared_local_active_cuda_"


def _validate_reuse(target, owner):
    if owner is None:
        return
    if type(owner) is not CompactCalibration:
        raise TypeError("Expected a CompactCalibration instance")
    if not isinstance(target, str) or not target.startswith(_LOCAL_ACTIVE):
        raise ValueError("Reuse requires compact CUDA correction with active rows")


def active_target(target):
    """Only these handlers take an additional live count in the metadata."""
    return isinstance(target, str) and target.startswith(
        ("aligned_exact_shared_active_cuda_", _LOCAL_ACTIVE)
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _ExactScores:
    """Keep the handler static and pass all event data as runtime operands."""

    target: str = field(metadata={"static": True})
    operands: tuple[jax.Array, ...]

    @jax.jit
    def __call__(self, points, active=None):
        pts = jnp.asarray(points, dtype=jnp.float64)
        if pts.ndim != 2 or not pts.shape[0] or pts.shape[1] != 10:
            raise ValueError("Expected (M, 10) physical coordinate array")
        operands = self.operands
        if active_target(self.target):
            if active is None or active.shape != () or active.dtype != jnp.int32:
                raise ValueError("Expected a scalar int32 active row count")
            config, meta, *rest = operands
            # The count is exact in fp64. Keep it dynamic across posterior sizes.
            counted = jnp.concatenate((meta, active.astype(jnp.float64)[None]))
            operands = (config, counted, *rest)
        elif active is not None:
            raise ValueError("Unexpected active row count")
        call = jax.ffi.ffi_call(
            self.target,
            jax.ShapeDtypeStruct((pts.shape[0],), jnp.float64),
        )
        return call(pts, *operands)

    def lower(self, points, active=None):
        """Lower with the same argument structure as the registered handler."""
        if active is None:
            return jax.jit(self).lower(points)
        return jax.jit(self).lower(points, active)


def _check_shared_backend():
    if jax.default_backend() != "gpu" or not jax.config.x64_enabled:
        raise ValueError("Shared calibration requires CUDA and JAX x64")
    try:
        devices = jax.devices("cuda")
    except RuntimeError as error:
        raise ValueError("Shared calibration requires CUDA") from error
    if not devices or jax.devices()[0] not in devices:
        raise ValueError("Shared calibration requires a CUDA device")


def _shared_basis(rows, nf):
    """Validate all three evaluated splines before dropping redundant rows."""
    if len(rows) != 3 or nf < 2:
        raise ValueError("Expected basis tables for three sites")
    tables = [np.asarray(row) for row in rows]
    if any(
        t.shape != (nf, 10) or t.dtype != np.float64 or not np.isfinite(t).all()
        for t in tables
    ):
        raise ValueError("Invalid shared calibration basis")
    first = tables[0].tobytes()
    if any(t.tobytes() != first for t in tables[1:]):
        raise ValueError("Detector basis mismatch")
    return tables[0][None].copy()


def _shared_operands(model, *, local=False, compact_calibration=None):
    """Only spline values may be shared. Keep every detector's other operands."""
    band = model.band
    if len(model.settings["detectors"]) != 3:
        raise ValueError("Shared calibration requires three detectors")
    if np.ndim(band.grid) != 1:
        raise ValueError("Invalid calibration grid")
    nf = len(band.grid)
    for values in (band.data, band.weights):
        if len(values) != 3 or any(np.shape(row) != (nf,) for row in values):
            raise ValueError("Invalid three-detector data or weights")
    if np.shape(band.sigmas) != (60,):
        raise ValueError("Expected sixty detector calibration uncertainties")
    common = _shared_basis(band.basis, nf)
    if compact_calibration is not None:
        common = compact_calibration._table(model, common[0])[None]
    elif local:
        from .local_spline import tiled_exact

        common = tiled_exact(common[0])[None]
    return jnp.asarray(common)


def exact_likelihood(model, target, *, compact_calibration=None):
    """Batched fp64 dense scores.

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
    local = target.startswith(("aligned_exact_shared_local_cuda_", _LOCAL_ACTIVE))
    shared = (
        local
        or active_target(target)
        or target.startswith("aligned_exact_shared_cuda_")
    )
    _validate_reuse(target, compact_calibration)
    basis = None
    if shared:
        _check_shared_backend()
        basis = _shared_operands(
            model, local=local, compact_calibration=compact_calibration
        )
    powers = shared or target.startswith("aligned_exact_power_")
    compact = target.startswith(
        ("aligned_exact_compact_cpu_", "aligned_exact_power_compact_cpu_")
    )
    if (powers or compact) and not jax.config.x64_enabled:
        raise ValueError("Optimized exact likelihood requires JAX x64")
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
    meta = jnp.asarray([s["f_ref"], s["df"], s["phase_c"], 0.0], dtype=jnp.float64)
    if powers:
        from ripplegw.waveforms.cbc.native import frequency_powers

        grid = np.asarray(model.band.grid)
        if grid.ndim != 1 or not 2 <= grid.size <= np.iinfo(np.int32).max // 8:
            raise ValueError("Invalid frequency grid for dense powers")
        table = frequency_powers(grid)
        if (
            table.dtype != np.float64
            or table.shape != (9, grid.size)
            or not np.array_equal(table[0], grid)
            or not np.isfinite(table).all()
        ):
            raise ValueError("Invalid frequency power table")
        freq = jnp.asarray(table)
    else:
        freq = jnp.asarray(model.band.grid, dtype=jnp.float64)
    data = jnp.stack([jnp.asarray(d, dtype=jnp.complex128) for d in model.band.data])
    weight = jnp.stack([jnp.asarray(w, dtype=jnp.float64) for w in model.band.weights])
    if not shared:
        tables = model.band.basis
        if compact:
            from .local_spline import compact_exact

            tables = [compact_exact(b) for b in tables]
        basis = jnp.stack([jnp.asarray(b, dtype=jnp.float64) for b in tables])
    assert basis is not None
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
        if is_fast_target(self.target):
            return self.candidates
        if _pipeline(self.target):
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
        slots = 1 if self.fast else self.candidates
        return WalkProgram(self.target, 1, slots, self.buffers, chunk_size)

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
        single = self._replace(
            target=initial_target(self.target),
            steps=1,
            candidates=1 if self.fast else self.candidates,
        )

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


def _check_paired_walk(target, settings, *, full=False):
    """Reject unsupported settings and older one-candidate libraries."""
    if (
        not target.startswith(("aligned_walk_cuda_fast_", "aligned_stage_cuda_fast_"))
        or settings["lambda_max"] is not None
        or len(settings["detectors"]) != 2
        or settings["waveform"] != "IMRPhenomD"
        or not hasattr(fused.registered_library(target), "aligned_cuda_two_move_v1")
        or (
            full
            and not (
                hasattr(fused.registered_library(target), "aligned_cuda_phase_v1")
                and hasattr(
                    fused.registered_library(target), "aligned_cuda_paired_phase_v1"
                )
                and jax.config.x64_enabled
            )
        )
    ):
        raise ValueError(
            "Fast lookahead requires a two-site CUDA IMRPhenomD paired library"
        )


def _fast_candidates(target, settings, edges, speculative):
    """Three candidate slots cover both outcomes of the first move."""
    if not speculative:
        return 1
    _check_paired_walk(target, settings)
    if not 33 <= edges <= 64:
        raise ValueError("Fast lookahead requires 33 to 64 edges")
    return 3


def _bind_fast_inputs(model, grid, *, wait=False):
    """Retain one immutable edge grid and prior for this staged call only."""
    from .binning import _detector_signature
    from .local_spline import fast_prior

    band = model.band
    if not isinstance(grid, jax.Array) or not isinstance(band.sigmas, jax.Array):
        raise TypeError("Expected immutable walk inputs")
    signature = _detector_signature(model)
    layout = _edge_layout(grid, model.settings)
    sigma = jnp.asarray(fast_prior(band), dtype=jnp.float32)
    if wait:
        jax.block_until_ready((grid, sigma))

    def pack(current, edges, meta):
        if (
            current is not model
            or current.band is not band
            or edges is not grid
            or _detector_signature(current) != signature
        ):
            raise ValueError("Changed model, calibration or walk grid")
        return (*_pack_fiducial(layout, meta, current.settings, batched=True), sigma)

    return pack


def _window_starts(j0, width):
    """Return one six-column window per occupied lane or refuse the layout."""
    first = np.arange(0, len(j0), width)
    lo = np.minimum.reduceat(j0, first)
    hi = np.maximum.reduceat(j0, first)
    if np.any(hi - lo > 2):
        return None
    return np.minimum(lo, 4)


def _fill_splines(out, j0, weights, positions, width, starts):
    """Populate the existing CUDA and CPU layouts in bin order."""
    nb = len(j0)
    places = 32 * width
    bins = np.arange(nb)
    if starts is not None:
        # Compact entries are transposed by lane, two float4 records per bin.
        values = out[2 * places : 4 * places].reshape(places, 8)
        header = out[4 * places :]
        header[: len(starts), 0] = starts
        offset = j0 - starts[bins // width]
        values[positions[:, None], offset[:, None] + np.arange(4)] = weights
        owners = np.arange(len(starts))
        columns = starts[:, None] + np.arange(6)
        bounds = header[:10, 1:3]
    else:
        # Full tables use logical bin order and the upper triangle of a 4x4 block.
        values = out[2 * places : 12 * places].reshape(10, places, 4)
        i, j = np.triu_indices(4)
        values[j0[:, None] + i, bins[:, None], j - i] = weights[:, j]
        owners = bins
        columns = j0[:, None] + np.arange(4)
        bounds = out[12 * places :, :2]
    # The same column may occur many times, even on non-monotone grids.
    lo = np.full(10, len(owners), dtype=int)
    hi = np.zeros(10, dtype=int)
    np.minimum.at(lo, columns, owners[:, None])
    np.maximum.at(hi, columns, owners[:, None] + 1)
    bounds[:, 0] = np.where(hi, lo, 0)
    bounds[:, 1] = hi


def _fast_pack(grid, fast_meta, settings):
    """Build fresh tables when reuse is disabled."""
    return _pack_fiducial(
        _edge_layout(grid, settings), fast_meta, settings, batched=False
    )


def _edge_layout(grid, settings):
    """Separate the frequency powers and spline operator from each new fiducial."""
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
    # Coalesced edge records: 3 * places float4 + 2 meta float4 rows.
    # place = 32 * (e % epl) + (e // epl).
    f_pad = np.empty(places, dtype=np.float64)
    f_pad[:n] = f
    f_pad[n:] = f[-1]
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
    ec[p_idx, 2] = 2.0 * np.pi * f_pad

    # Evaluate the 10 clamped cubic B-splines at each bin's power-weighted log-frequency.
    knots = np.r_[np.zeros(4), np.arange(2, 8, dtype=float), np.full(4, 9.0)]
    spline_eval = BSpline(knots, np.eye(10), 3)

    words = np.concatenate([ea, eb, ec, np.zeros((2, 4), dtype=np.float32)])
    return f, p_idx, words, knots, spline_eval


def _pack_fiducial(layout, fast_meta, settings, *, batched):
    """Refresh all waveform, timing and detector-dependent rows for this stage."""
    f, p_idx, words, knots, spline_eval = layout
    n = len(f)
    nb = n - 1
    places = len(p_idx)
    epl = places // 32
    det_names = settings["detectors"]
    sites = len(det_names)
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

    grid_out = words.copy() if batched else words
    ec = grid_out[2 * places : 3 * places]
    meta = grid_out[-2:]
    inv_amp = np.zeros(n, dtype=np.float64)
    np.divide(1.0e-22, face_amp, out=inv_amp, where=face_amp != 0)
    ec[p_idx[:n], 0] = inv_amp
    ec[p_idx[:n], 1] = face_phase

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
    starts = [None] * sites
    if batched and use_window:
        starts = [_window_starts(j0, epl) for j0 in site_first]
        use_window = all(x is not None for x in starts)
    elif use_window:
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
        if batched:
            _fill_splines(
                data_out[d], j0, w4, bp_idx, epl, starts[d] if use_window else None
            )
        elif use_window:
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


def _fast_phase_tables(target, settings, shift):
    """Keep the phase fit in the precision of ripple's physical inverse."""
    from ripplegw.waveforms.cbc import aligned

    if (
        not is_fast_target(target)
        or (
            target.startswith(("aligned_walk_cuda_", "aligned_stage_cuda_"))
            and not hasattr(fused.registered_library(target), "aligned_cuda_phase_v1")
        )
        or len(settings["detectors"]) != 2
        or settings["lambda_max"] is not None
        or settings["waveform"] != "IMRPhenomD"
        or not jax.config.x64_enabled
    ):
        raise ValueError(
            "Fast phase fit requires two-site CPU or phase-enabled CUDA IMRPhenomD with x64"
        )
    fit, phase = shift.fit, shift.phase
    edges, anchor, coeff = map(np.asarray, (fit.edges, fit.anchor, fit.coeff))
    if (
        type(phase) is not proposals.SparsePhase
        or phase.tidal
        or phase.f_ref != settings["f_ref"]
        or not np.array_equal(edges, phase.edges)
        or edges.ndim != 1
        or edges.size < 3
        or anchor.shape != edges.shape
        or coeff.shape != (edges.size - 1,)
        or any(
            x.dtype != np.float64 or not np.isfinite(x).all()
            for x in (edges, anchor, coeff)
        )
        or edges[0] <= 0
        or not np.all(np.diff(edges) > 0)
        or not (coeff.min() < 0 < coeff.max())
    ):
        raise ValueError("Invalid fast phase fit")
    # The normal fast QNM arguments are rounded to fp32. Supply the original
    # tables separately for the shift, with an explicit edge count.
    tables = (
        np.array([edges.size]),
        aligned.tables.QNMData_fRD,
        aligned.tables.QNMData_fdamp,
    )
    library = fused.registered_library(target)
    if not hasattr(library, "aligned_factored_fit_v1"):
        return tables
    import zlib

    from ripplegw.waveforms.cbc import native as ripple

    # Phase edges need not be the same as the likelihood bin edges.
    powers = ripple.frequency_powers(edges)
    if (
        library.aligned_factored_fit_v1() != 1
        or powers.shape != (9, edges.size)
        or powers.dtype != np.float64
        or not np.array_equal(powers[0], edges)
        or not np.isfinite(powers).all()
    ):
        raise ValueError("Invalid factored phase table")
    # One extra word makes the two fitted packet lengths disjoint.
    # Bind the row order and values to the packet without recomputing powers.
    packed = powers.ravel()
    return (*tables, packed, np.array([zlib.adler32(packed)], dtype=np.float64))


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
    reuse_response=False,
    _walk_inputs=None,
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
    phase_tables = None
    if isinstance(base.shift, proposals.FullShift):
        fit = base.shift.fit
        if is_fast_target(target):
            phase_tables = _fast_phase_tables(target, base.model.settings, base.shift)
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
    if _walk_inputs is not None and (
        not fast or tables is not None or not banded or references is not None
    ):
        raise ValueError("Prepared walk inputs require a compact fast walk")
    if tables is None and (not fast or references is not None or not banded):
        raise ValueError("Compact summaries require a banded fast walk")
    sigmas = base.model.band.sigmas
    if fast:
        # The tables and the prepared inputs do not pass through fast_prior.
        check_widths(np.asarray(sigmas))
    if type(speculative) is not bool:
        raise TypeError("Expected boolean speculative walk flag")
    if type(banded) is not bool:
        raise TypeError("Expected boolean banded solver flag")
    metadata = None
    prepared = None
    if tables is None:
        from .local_spline import fast_prior

        if _walk_inputs is None:
            metadata = fast_prior(base.model.band)
        else:
            if fast_meta is None:
                raise ValueError("Prepared walk inputs require fast_meta")
            prepared = _walk_inputs(base.model, grid, fast_meta)
            metadata = prepared[2]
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
    if phase_tables is not None:
        box = jnp.asarray(np.concatenate((np.asarray(box), *phase_tables)))
    if fast and speculative and fit_data:
        if target.startswith(("aligned_walk_cpu_", "aligned_stage_cpu_")):
            raise ValueError("Fast CPU phase shifts require a single candidate")
        _check_paired_walk(target, settings, full=True)
    if (pipeline and speculative) or (
        (pipeline or fast) and fit_data and phase_tables is None
    ):
        raise ValueError("Pipeline requires a chirp shift and a single candidate")
    if (split or pipeline or fast) and (metadata is None or k != 11):
        raise ValueError("Split columns require ten-node banded tables")
    if fast:
        if fast_meta is None:
            raise ValueError("Fast walk requires per-bin fast_meta from binning")
        slots = _fast_candidates(target, settings, len(grid), speculative)
        if prepared is None:
            grid_f32, data_f32 = _fast_pack(grid, fast_meta, settings)
            sigma_f32 = jnp.asarray(metadata, dtype=jnp.float32)
        else:
            grid_f32, data_f32, sigma_f32 = prepared
        return Walk(
            target,
            steps,
            _configuration(chart, reuse_response=reuse_response),
            box,
            grid_f32,
            data_f32,
            sigma_f32,
            slots,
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
