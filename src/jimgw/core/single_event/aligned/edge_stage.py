"""Run the final stage with arrival times fitted from the likelihood edges."""

import ctypes
import hashlib
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
from ripplegw.waveforms.cbc import aligned
from ripplegw.waveforms.cbc import native as ripple

from jimgw.core import nested
from jimgw.core.single_event import fused
from jimgw.core.single_event.aligned import (
    binning,
    coordinates,
    native,
    proposals,
    reweight,
)

from . import edge_time


class StageAdapter(edge_time.Adapter):
    """Compile the native move loop with a time output and one phase pass."""

    translation = Path(__file__).with_suffix(".cpp")

    def build(self, args, source, include, output):
        """Keep the original proposal, detector, likelihood and acceptance arithmetic."""
        body = (source.parent / "aligned_cpu_fast.h").read_text()
        start = body.index("template<int Sites>\ninline void fast_cpu_walk_row_impl")
        stop = body.index("\ninline void fast_cpu_walk_row(", start)
        move = body[start:stop]
        before = move.index("    const FastPointF32 pt = walk.fit")
        after = move.index("    ripple_fast::PhaseWaveF32 pw;", before)
        move = (
            move[:before]
            + """
    double c[11], x[11]{};
    fast_coordinates(walk,trial,c);
    const double span=chart_intrinsic(c,walk.config,x);
    chart_response(c,walk.config,2,x,span,true,false);
    if (!density_finite(x[10])) continue;
    FastPointF32 pt{};
    for (int j=0;j<10;++j) pt.p[j]=float(x[j]);
"""
            + move[after:]
        )
        marker = "    const float ra = tidal ?"
        updates = {
            "fast_cpu_walk_row_impl(": "selected_move(",
            "int64_t row) {": "int64_t row, const float* weights, double& selected_time) {",
            marker: """
    c[10]=probe_shift(weights,edge_dphi,n,float(walk.config[41]));
    if (!density_finite(c[10])) { bad=true; continue; }
    chart_response(c,walk.config,2,x,span,false,false);
    if (!density_finite(x[10])) continue;
    for (int j=0;j<10;++j) pt.p[j]=float(x[j]);
    pt.log_prior=float(x[10]);
    pt.inside=true;
"""
            + marker,
            "      level = score;": "      level = score;\n      selected_time = x[7];",
        }
        for old, new in updates.items():
            if move.count(old) != 1:
                raise ValueError(f"Unexpected CPU walk fragment {old}")
            move = move.replace(old, new)
        if move.count("ripple_fast::eval_edge_f32(") != 1 or "fast_phase_point" in move:
            raise ValueError("Unexpected second fit")
        (include / "selected_move.inc").write_text(move)
        super().build(args, source, include, output)


def _digest(*arrays):
    h = hashlib.sha256()
    for part in arrays:
        value = np.asarray(part)
        h.update(repr((value.shape, value.dtype.str)).encode())
        h.update(value.tobytes())
    return h.digest()


@dataclass(frozen=True)
class Plan:
    """All mutable arrays used by this stage are bound to one preparation."""

    chart: proposals.Chart | coordinates.DetectorChart
    bounds: np.ndarray
    walk: native.Walk
    weights: np.ndarray
    exact_target: str
    seal: bytes

    def signature(self):
        """Bind native edge order, phase reference, detector moments, weights and chart."""
        model = self.chart.model
        band = model.band
        if band is None:
            raise ValueError("Model lacks frequency band data")
        return _digest(
            id(self.chart),
            self.exact_target,
            repr(model.settings),
            band.grid,
            *band.data,
            *band.weights,
            *band.basis,
            band.sigmas,
            *self.walk.buffers,
            self.weights,
            self.bounds,
            native._configuration(self.chart),
            self.walk.target,
            self.walk.steps,
            self.walk.candidates,
        )

    def verify(self):
        """Reject changed buffers before preparing native calls."""
        if self.signature() != self.seal:
            raise ValueError("Changed edge stage inputs")


def require_pipeline(
    settings,
    walk,
    exact,
    *,
    binned,
    banded,
    full_phase,
    lookahead,
    fixed_export,
    paired=False,
):
    """Refuse an unsupported final route before search or model construction."""
    lib = fused.registered_library(walk) if isinstance(walk, str) else None
    other = fused.registered_library(exact) if isinstance(exact, str) else None
    backend = {"cpu": "cpu", "gpu": "cuda"}.get(jax.default_backend())
    if (
        binned is not True
        or banded is not True
        or full_phase
        or lookahead
        or fixed_export
        or settings["waveform"] != "IMRPhenomD"
        or settings["lambda_max"] is not None
        or len(settings["detectors"]) != 2
        or len(set(settings["detectors"])) != 2
        or backend is None
        or not jax.config.x64_enabled
        or lib is None
        or other is None
        or lib._handle != other._handle
        or not walk.startswith(f"aligned_stage_{backend}_fast_")
        or (paired and not hasattr(lib, "selected_stage_paired"))
        or not exact.startswith(f"aligned_exact_{backend}_")
        or not all(
            hasattr(lib, fn)
            for fn in (
                "selected_initial",
                "selected_stage",
                "selected_initial_rows",
                "selected_batches",
            )
        )
    ):
        raise ValueError(
            "final_edge_fit needs a two-site banded edge build and its fp64 scorer"
        )


def _bind(chart, bounds, walk, grid, meta, exact):
    """Bind the final fit to the just-prepared moments without evaluating a waveform."""
    f = np.asarray(chart.model.band.grid)
    fit = f[binning.phase_edges(f, tidal=False, keep_second=False)]
    weights = edge_time.edge_weights(grid, fit, meta[4])
    if (
        not 33 <= len(weights) <= 64
        or walk.grid[-2, 3] != 0
        or walk.grid[-1, 1] != len(weights)
        or walk.config[39] != 0
        or walk.candidates not in (1, 3)
        or not walk.banded
    ):
        raise ValueError("Unsupported edge layout")
    plan = Plan(chart, np.asarray(bounds), walk, weights, exact, b"")
    return replace(plan, seal=plan.signature())


def _counters(target):
    lib = fused.registered_library(target)
    rows = lib.selected_initial_rows
    batches = lib.selected_batches
    for func in (rows, batches):
        func.restype = ctypes.c_uint64
        func.argtypes = []
    return rows(), batches()


class Execute:
    """Time direct synchronous calls separately from the JAX pilot executables."""

    def __init__(self, clock, observer, target):
        """Remember the native counts before the first call."""
        self.target = target
        self.before = _counters(target)
        self.clock = clock
        self.observer = observer
        self.compile_seconds = self.execute_seconds = 0.0
        self.draws = self.batches = 0

    def __call__(self, name, fn, *args):
        """Run one initial batch or the single stage call and wait for its result."""
        if (
            self.batches
            or name not in ("initial", "walk")
            or (name == "walk" and not self.draws)
        ):
            raise ValueError("Unexpected edge dispatch")
        if self.clock:
            self.clock("begin_" + name)
        start = perf_counter()
        out = jax.block_until_ready(fn(*args))
        self.execute_seconds += perf_counter() - start
        if self.clock:
            self.clock("end_" + name)
        if name == "initial":
            self.draws += len(out)
        else:
            self.batches = int(out.iteration)
        if self.observer is not None:
            self.observer(name, out)
        return out

    def dispatch(self, posterior):
        """Check the dispatch counts against the actual sampler history."""
        rows, batches = _counters(self.target)
        if (
            rows - self.before[0] != self.draws
            or batches - self.before[1] != self.batches
            or not self.batches
            or self.batches != len(posterior.accepted)
            or self.draws != posterior.support_trials
        ):
            raise ValueError("Missing or inconsistent final edge dispatch")
        return ("selected_initial", self.draws, "selected_stage", self.batches)


def prepare(model, fid, wf, target, *, steps, rotate=False):
    """Build the weights and scorer from one fast-pilot call, never from supplied fit tables."""
    if not isinstance(target, str) or not isinstance(wf, str):
        raise TypeError("Expected two registered target names")
    lib = fused.registered_library(target)
    if (
        type(steps) is not int
        or not 1 <= steps <= 1024
        or type(rotate) is not bool
        or not target.startswith("aligned_stage_cpu_fast_")
        or not hasattr(lib, "selected_stage")
        or not wf.startswith("ripple_aligned_cpu_")
        or getattr(ripple.registered_library(wf), "_handle", None) != lib._handle
        or model.band is None
        or model.settings["lambda_max"] is not None
        or model.settings["waveform"] != "IMRPhenomD"
        or len(model.settings["detectors"]) != 2
        or not jax.config.x64_enabled
        or jax.default_backend() != "cpu"
    ):
        raise ValueError("Expected the two-site CPU edge build")
    grid, meta = binning.fast_pilot(model, fid, wf)
    chart, bounds = proposals.sampling_chart(model, fid.intrinsic["M_c"])
    chart = replace(chart, shift=replace(chart.shift, factor=0.0))
    if rotate:
        chart, bounds = coordinates.detector_chart(chart, bounds)
    walk = native.prepare_walk(
        target, steps, chart, bounds, grid, fast_meta=meta, banded=True
    )
    return _bind(
        chart, bounds, walk, grid, meta, native.register_exact(lib._name, "cpu")
    )


@dataclass(frozen=True)
class Run:
    """Per-sample records use the exact dead-then-live ordering of engine.summarize."""

    posterior: nested.Posterior
    saved: np.ndarray
    times: np.ndarray
    trace: tuple
    initial: np.ndarray
    initial_time: np.ndarray
    seal: bytes

    def signature(self, plan):
        """Bind the time witnesses and every dense-correction operand."""
        p = self.posterior
        return _digest(
            plan.seal.hex(),
            self.saved,
            self.times,
            p.points,
            p.log_density,
            p.weights,
            p.log_evidence,
            p.error,
        )


def _stage(
    plan, initial, initial_time, key, scales, k, tolerance, *, trace_walkers=True
):
    walk = plan.walk
    size, limit = len(initial), len(scales)
    capacity = k * limit
    rd, damp = [
        np.ascontiguousarray(a, dtype=np.float32)
        for a in (aligned.tables.QNMData_fRD, aligned.tables.QNMData_fdamp)
    ]
    words = np.asarray(jax.random.key_data(key))
    if (
        not 1 <= k <= size - 4
        or (size - k) % 2
        or limit < 1
        or rd.ndim != 1
        or rd.shape != damp.shape
        or initial.shape != (size, 11)
        or initial_time.shape != (size,)
        or words.shape != (2,)
        or scales.shape != (limit,)
        or not np.isfinite(initial_time).all()
        or not np.isfinite(initial).all()
        or not np.isfinite(scales).all()
        or not np.isfinite(tolerance)
        or initial.dtype != np.float32
        or initial_time.dtype != np.float64
        or words.dtype != np.uint32
        or scales.dtype != np.float32
        or [buf.shape for buf in walk.buffers]
        != [(70,), (24,), (194, 4), (2, 778, 4), (2, 20, 10)]
        or plan.weights.shape != (len(plan.weights),)
    ):
        raise ValueError("Invalid stage buffers")
    saved = np.zeros((capacity + size, 11), np.float32)
    times = np.full(capacity + size, np.nan)
    trace = np.zeros((limit, k, 21), np.float32) if trace_walkers else None
    counts = np.zeros(limit, np.int32)
    state = np.zeros(5)
    # Three candidates cover both outcomes of the first of two moves.
    entry = "selected_stage" if walk.candidates == 1 else "selected_stage_paired"
    fn = getattr(fused.registered_library(walk.target), entry)
    fp, dp, wp, ip = [
        np.ctypeslib.ndpointer(t, flags="C_CONTIGUOUS")
        for t in (np.float32, np.float64, np.uint32, np.int32)
    ]
    fn.argtypes = [
        dp,
        dp,
        *([fp] * 8),
        dp,
        wp,
        fp,
        *([ctypes.c_int] * 6),
        ctypes.c_double,
        fp,
        dp,
        ctypes.c_void_p,
        ip,
        dp,
    ]
    fn.restype = ctypes.c_int
    code = fn(
        *map(np.ascontiguousarray, walk.buffers),
        plan.weights,
        rd,
        damp,
        np.ascontiguousarray(initial[:, :10]),
        np.ascontiguousarray(initial[:, 10]),
        initial_time,
        words,
        scales,
        len(plan.weights),
        rd.size,
        size,
        k,
        walk.steps,
        limit,
        tolerance,
        saved,
        times,
        None if trace is None else trace.ctypes.data,
        counts,
        state,
    )
    if code or not 1 <= state[0] <= limit:
        raise ValueError("Invalid native edge stage")
    if state[4]:
        raise ValueError(
            f"Native batch {int(state[0])} failed with {counts[int(state[0]) - 1]} accepted moves"
        )
    it = int(state[0])
    active = np.r_[0 : it * k, capacity : capacity + size]
    live = saved[capacity:]
    history = saved[:capacity].reshape(limit, k, 11)
    logs = None
    if trace is not None:
        logged = trace[:it]
        logs = logged[:, :, :10], logged[:, :, 10:20], logged[:, :, 20].astype(np.int32)
    result = nested.SamplerState(
        it,
        live[:, :10],
        live[:, 10],
        jnp.asarray(history),
        counts,
        *state[1:4],
        jnp.asarray(False),
        logs,
    )
    return result, saved[active], times[active]


def check_schedule(n_live, n_delete, steps, max_iter):
    """Refuse a final schedule the native walk cannot run, before search when called by Jim."""
    if (
        type(n_live) is not int
        or type(n_delete) is not int
        or type(steps) is not int
        or type(max_iter) is not int
        or not 1 <= n_delete <= n_live - 4
        or (n_live - n_delete) % 2
        or n_live > 8192
        or not 1 <= steps <= 1024
        or not 1 <= max_iter <= 65536
        or max_iter * n_delete > 2**20
    ):
        raise ValueError("Invalid edge stage size")


def driver(plan, n_live, n_delete, max_iter):
    """Bind the final walk to one sampler invocation and one ordered time output."""
    plan.verify()
    check_schedule(n_live, n_delete, plan.walk.steps, max_iter)
    lib = fused.registered_library(plan.walk.target)
    starts = []
    output = []

    class Transition(native.Walk):
        """One synchronous sample call owns the initial and ordered time arrays."""

        def initial_program(self, chunk_size):
            def initial(rows):
                rows = np.asarray(rows)
                pieces = []
                width = len(rows) if chunk_size is None else chunk_size
                for lo in range(0, len(rows), width):
                    block = rows[lo : lo + width]
                    times, levels = edge_time.initial(
                        lib._name, plan.walk, plan.weights, block
                    )
                    ok = np.isfinite(levels)
                    starts.append((block[ok], levels[ok], times[ok]))
                    pieces.append(levels)
                return np.concatenate(pieces)

            return initial

        def stage(self, n, k, limit, tolerance, trace):
            def run(key, points, scores, counts, scales):
                if (n, k, limit) != (n_live, n_delete, max_iter) or output:
                    raise ValueError("Unexpected walk schedule")
                u, y, t = [np.concatenate(col)[:n] for col in zip(*starts, strict=True)]
                if not np.array_equal(u, points) or not np.array_equal(y, scores):
                    raise ValueError("Initial time alignment lost")
                first = np.column_stack([u, y])
                state, saved, times = _stage(
                    plan, first, t, key, scales, k, tolerance, trace_walkers=trace
                )
                output.append((saved, times, state.trace, first, t))
                return state

            return run

    return Transition(*plan.walk), output


def sample(plan, *, seed, n_live, n_delete, max_iter, dlogz):
    """Use Jim's sampler and quadrature, retaining the selected time per ordered row."""
    transition, output = driver(plan, n_live, n_delete, max_iter)

    def unexpected(_):
        raise RuntimeError("The fast stage must own all scores")

    sample_result = reweight.unit_walk(
        nested.sample,
        unexpected,
        plan.bounds,
        seed=seed,
        n_live=n_live,
        n_delete=n_delete,
        stages=(nested.Stage(0, plan.walk.steps),),
        max_iter=max_iter,
        dlogz=dlogz,
        trace_walkers=True,
        transition_kernel=transition,
    )
    return export(plan, sample_result, output)


def export(plan, sample_result, output):
    """Attach the selected times after checking the exact dead and live order."""
    plan.verify()
    ((saved, times, trace, initial, initial_time),) = output
    lo, hi = np.asarray(plan.bounds).T
    if not np.array_equal(
        lo + (hi - lo) * saved[:, :10].astype(float), sample_result.points
    ):
        raise ValueError("Posterior order mismatch")
    # The translation has unit Jacobian. Convert non-time dimensions with
    # the zero-shear chart. Do not fit the waveform or cut on its base time.
    x, det = coordinates.batch_inverse(plan.chart, sample_result.points)
    points = np.array(x)
    points[:, 7] = times
    physical_lo, physical_hi = plan.chart.model.bounds.T
    levels = sample_result.log_density - np.asarray(det)
    if (
        not np.isfinite(levels).all()
        or not ((points > physical_lo) & (points < physical_hi)).all()
    ):
        raise ValueError("Invalid shifted export")
    posterior = replace(sample_result, points=points, log_density=levels)
    result = Run(posterior, saved, times, trace, initial, initial_time, b"")
    return replace(result, seal=result.signature(plan))


def correct(plan, result, *, seed, draws, batch):
    """Refuse a substituted result, changed weight or altered physical row."""
    plan.verify()
    if result.seal != result.signature(plan):
        raise ValueError("Changed posterior or selected times")
    exact = native.exact_likelihood(
        plan.chart.model, plan.exact_target, phase_fallback=True
    )
    return reweight.correct(
        result.posterior,
        plan.chart.model.batch_prior,
        exact,
        seed=seed,
        draws=draws,
        batch=batch,
    )
