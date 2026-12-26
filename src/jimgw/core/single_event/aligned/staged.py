"""Staged aligned inference with dense or explicitly reweighted binned sampling."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

import jax
import numpy as np

from jimgw.core import nested
from jimgw.core.constants import C_SI, EARTH_ROTATION_RATE
from jimgw.core.single_event import fused, search
from jimgw.core.single_event.aligned import (
    binning,
    coordinates,
    edge_stage,
    likelihood,
    native,
    proposals,
    reweight,
)
from jimgw.core.single_event.aligned.limits import check_schedule
from jimgw.core.single_event.aligned.sites import response_geometry
from jimgw.core.single_event.detector import GroundBased2G


@dataclass(frozen=True)
class Fiducial:
    """Intrinsic parameters and detector arrivals in seconds from segment start."""

    intrinsic: dict
    arrival: dict


@dataclass(frozen=True)
class Schedule:
    """Live points, simultaneous deletions and moves per replacement."""

    live: int
    delete: int
    steps: int


@dataclass(frozen=True)
class Record:
    """One stage including synchronized sampler timings in seconds."""

    seed: int
    schedule: Schedule
    fiducial: Fiducial
    posterior: nested.Posterior
    compile_seconds: float
    execute_seconds: float
    wall_seconds: float
    refit_indices: tuple
    refit_scores: tuple
    refit_seconds: float
    sampling_bounds: np.ndarray
    sampling_log_density: np.ndarray | None
    bins: int | None = None
    walk_layout: tuple[bool, int] | None = None
    edge_dispatch: tuple[str, int, str, int] | None = None


@dataclass(frozen=True)
class Result:
    """Only the last stage estimates the final posterior and evidence."""

    trigger: search.Trigger
    stages: tuple[Record, ...]
    search_seconds: float
    total_seconds: float
    product_kernel: str | None
    allow_shift_fallback: bool
    mixed_search: bool
    transformed: bool
    correction: reweight.Correction | None = None
    correction_seconds: float = 0.0
    detector_frame: bool = False
    linear_free: bool = False
    bin_kernel: str | None = None
    waveform_kernel: str | None = None
    transition_kernel: str | None = None
    density_kernels: native.Kernels | None = None
    walk_kernel: str | None = None
    final_phase_fit: bool = False
    exact_kernel: str | None = None
    correction_kernel: str | None = None
    device_draws: bool = False
    search_kernel: str | None = None
    compiled_refit_delays: bool = False
    final_edge_fit: bool = False

    @property
    def posterior(self):
        """Return the raw final stage. For binned runs use correction for inference."""
        return self.stages[-1].posterior


class _Execution:
    def __init__(
        self,
        target,
        observer=None,
        *,
        waveform_kernel=None,
        transition_kernel=None,
        density_kernels=None,
        walk_kernel=None,
        stage_clock=None,
    ):
        self.stage_clock = stage_clock
        self.walk_kernel = walk_kernel
        self.density_kernels = density_kernels
        self.transition_kernel = transition_kernel
        self.waveform_kernel = waveform_kernel
        self.observer = observer
        self.target = target
        self.compiled = {}
        self.compile_seconds = self.execute_seconds = 0.0

    def __call__(self, name, fn, *args):
        clock = self.stage_clock
        if clock is not None and name not in self.compiled:
            # Finish initial draws before excluding the explicit lower/compile interval.
            jax.block_until_ready(args)
        if isinstance(fn, native.WalkProgram):
            # Lower the shared method with explicit buffers, not a bound method
            # that captures this event's tables as constants.
            args = (fn, *args)
            fn = native.WalkProgram.__call__
        if name not in self.compiled:
            if clock is not None:
                clock("lower_" + name)
            start = perf_counter()
            executable = fn.lower(*args).compile()
            self.compile_seconds += perf_counter() - start
            if clock is not None:
                clock("compiled_" + name)
            hlo = executable.as_text() or ""
            if self.walk_kernel and (
                name == "walk" or native.is_fast_target(self.walk_kernel)
            ):
                expected = (
                    self.walk_kernel
                    if name == "walk"
                    else native.initial_target(self.walk_kernel)
                )
                if not hlo or expected not in hlo:
                    raise ValueError("Missing native walk dispatch")
            else:
                if self.waveform_kernel:
                    from ripplegw.waveforms.cbc.native import coefficient_target

                    targets = (
                        self.waveform_kernel,
                        coefficient_target(self.waveform_kernel),
                    )
                    valid_waveform = bool(hlo) and all(t in hlo for t in targets)
                else:
                    valid_waveform = bool(hlo) and not any(
                        prefix in hlo
                        for prefix in ("ripple_aligned_", "ripple_coefficients_")
                    )
                if not valid_waveform:
                    raise ValueError("Unexpected waveform dispatch")
                if (
                    self.target not in hlo
                    if self.target
                    else (
                        "detector_products_" in hlo
                        or "binned_moments_" in hlo
                        or "projected_moments_" in hlo
                    )
                ):
                    raise ValueError("Unexpected product dispatch")
                required = self.transition_kernel if name == "walk" else None
                if required not in hlo if required else "de_transition_" in hlo:
                    raise ValueError("Unexpected transition dispatch")
                if self.density_kernels is not None:
                    if any(target not in hlo for target in self.density_kernels):
                        raise ValueError("Missing native density dispatch")
                elif "aligned_chart_" in hlo or "aligned_calibration_" in hlo:
                    raise ValueError("Unexpected density dispatch")
            self.compiled[name] = executable
        if clock is not None:
            clock("begin_" + name)
        start = perf_counter()
        result = jax.block_until_ready(self.compiled[name](*args))
        self.execute_seconds += perf_counter() - start
        if clock is not None:
            clock("end_" + name)
        if self.observer is not None:
            self.observer(name, result)
        return result


_REFIT_SIZE = 8


def _compile_refit(lowered):
    """Compile on a worker without passing a live JAX tracer across threads."""
    return lowered.compile()


@partial(jax.jit, static_argnums=(1,))
def _initial_uniform(key, shape):
    """Compile the existing draw with a dynamic key and fixed shape."""
    return jax.random.uniform(key, shape, dtype=np.float32)


def _search_and_compile(search_call, plans, dimension):
    trigger, programs, _ = _search_with_programs(search_call, plans, dimension, None)
    return trigger, programs


def _prepare_cuda_stages(model, waveform_kernel, signature):
    """Run only trigger-independent setup and wait for device inputs here."""
    if (
        jax.config.jax_disable_jit
        or jax.config.jax_default_device is not None
        or not jax.config.x64_enabled
    ):
        raise ValueError("CUDA setup worker requires the default device, JIT and fp64")
    native._check_shared_backend()
    chart_at = proposals._prepare_sampling_chart(model)
    prepare_bins, edges = binning._bind_fast_pilot(
        model,
        waveform_kernel,
        reuse_stage_inputs=True,
        signature=signature,
        with_grid=True,
    )
    walk_inputs = native._bind_fast_inputs(model, edges, wait=True)
    return chart_at, prepare_bins, walk_inputs


def _search_with_programs(
    search_call, plans, dimension, prior_model, *, stage_setup=None
):
    """Lower on the caller, compile on one worker and join inside search.

    An empty sequence requests no draws. None skips the prior. No draw,
    key or score is evaluated before the original consumer requests it.
    """
    with ThreadPoolExecutor(max_workers=1) as pool:
        prior = None
        if prior_model is not None:
            prior = pool.submit(prior_model._lower_fixed_prior().compile)
        pending = {}
        key = jax.ShapeDtypeStruct((), jax.random.key_dtype())
        for plan in plans:
            live = plan.live
            if type(live) is not int or not 0 < live < 2**31:
                raise ValueError("Invalid live count for prepared draws")
            if live not in pending:
                lowered = _initial_uniform.lower(key, (4 * live, dimension))
                pending[live] = pool.submit(lowered.compile)
        tables = None if stage_setup is None else pool.submit(stage_setup)
        trigger = search_call()
        if tables is not None:
            trigger = trigger, tables.result()
        programs = {n: task.result() for n, task in pending.items()}
        prepared = (
            None if prior is None else prior_model._bind_fixed_prior(prior.result())
        )
        return trigger, programs, prepared


def _check_draw_runtime():
    """Only this CPU runtime was checked for shape-independent prefixes."""
    if (
        jax.__version__ != "0.12.1"
        or jax.lib.__version__ != "0.12.1"
        or jax.config.jax_default_prng_impl != "threefry2x32"
        or not jax.config.jax_threefry_partitionable
        or jax.config.jax_disable_jit
        or jax.default_backend() != "cpu"
    ):
        raise ValueError(
            "shared_initial_shape needs JAX and jaxlib 0.12.1 on CPU "
            "with JIT and partitionable Threefry2x32"
        )


def _draw_prefix(program, rows, key):
    """Reuse the executable only. Each rejection batch gets a fresh key."""
    _check_draw_runtime()
    values = program(key)
    # JAX 0.12.1 uses a flat iota for partitionable Threefry2x32.
    # A host view keeps the first counters without compiling a JAX slice.
    return values if rows == len(values) else np.asarray(values)[:rows]


def _shared_initial_draws(search_call, plans, dimension, overlap):
    """Prepare a single maximum-size CPU program for every live count."""
    _check_draw_runtime()
    if (
        dimension != 10
        or not plans
        or any(
            not isinstance(plan, Schedule)
            or type(plan.live) is not int
            or not 0 < plan.live <= 65536
            for plan in plans
        )
    ):
        raise ValueError("Invalid shared_initial_shape plan")
    largest = max(plans, key=lambda p: p.live)
    size = largest.live
    if size > 2 * min(p.live for p in plans):
        raise ValueError("shared_initial_shape would more than double a draw")
    if overlap:
        trigger, compiled = _search_and_compile(search_call, [largest], dimension)
        program = compiled[size]
    else:
        key = jax.ShapeDtypeStruct((), jax.random.key_dtype())
        program = _initial_uniform.lower(key, (4 * size, dimension)).compile()
        trigger = search_call()
    return trigger, {p.live: partial(_draw_prefix, program, 4 * p.live) for p in plans}


def _prepare_refit(exact, dimension, executor):
    """Lower once on the caller and start compiling before search."""
    spec = jax.ShapeDtypeStruct((_REFIT_SIZE, dimension), np.float64)
    return executor.submit(_compile_refit, exact.lower(spec))


def _check_setup_runtime():
    if (
        not jax.config.x64_enabled
        or jax.config.jax_disable_jit
        or jax.default_backend() != "cpu"
        or jax.config.jax_default_device is not None
    ):
        raise ValueError("overlap_cpu_setup needs the default CPU, JIT and fp64")


def _prepare_cpu_setup(model):
    """Prepare a fresh chart factory and prior for this call only."""
    # JAX settings may differ between the caller and the worker.
    _check_setup_runtime()
    return proposals._prepare_sampling_chart(model), model._compile_fixed_prior()


def _search_with_setup(search_call, model):
    """Join the worker before search ends, including exceptional exits."""
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(_prepare_cpu_setup, model)
        trigger = search_call()
        return trigger, future.result()


def _refit(model, posterior, exact, prior, *, compiled_delays=False):
    # The sampler stores log density. Rank by likelihood, without the prior.
    scores = posterior.log_density - np.asarray(prior(posterior.points))
    if len(scores) < _REFIT_SIZE or not np.isfinite(scores).all():
        raise ValueError("Need eight finite refit candidates")
    indices = np.argsort(scores)[-_REFIT_SIZE:]
    candidates = posterior.points[indices]
    values = np.asarray(exact(candidates))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite exact refit likelihood")
    best = point_fiducial(
        model, candidates[values.argmax()], compiled_delays=compiled_delays
    )
    return best, tuple(indices.tolist()), tuple(values.tolist())


@jax.jit
def _refit_arrivals(vertices, ra, dec, gmst, rotation, epoch, speed):
    """Project one direction onto the ordered sites, with all inputs dynamic."""
    omega = GroundBased2G._source_direction(ra, dec, gmst + rotation)
    # A dynamic speed keeps the same division as the eager site projection.
    # With a static divisor XLA can round via a reciprocal multiply.
    return tuple(
        epoch + GroundBased2G._project_delay(omega, vertex, speed)
        for vertex in vertices
    )


def _refit_runtime():
    return (
        jax.default_backend() == "cpu"
        and jax.config.jax_default_device is None
        and jax.config.x64_enabled
        and not jax.config.jax_disable_jit
    )


def point_fiducial(model, x, *, compiled_delays=False):
    """Project a physical refit row into a pilot reference."""
    point = model.point(x)
    s = model.settings
    intrinsic = {
        k: float(point[k])
        for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2")
        if k in point
    }
    detectors, gmst = response_geometry(model)
    if type(compiled_delays) is not bool or (compiled_delays and not _refit_runtime()):
        raise ValueError("compiled_delays requires a boolean and default fp64 CPU JIT")
    if compiled_delays:
        if model.fixed_sites is None or any(
            type(d) is not GroundBased2G for d in detectors
        ):
            raise ValueError("Expected fixed ground-based sites")
        tc = point["t_c"]
        times = _refit_arrivals(
            tuple(d.vertex for d in detectors),
            np.float64(point["ra"]),
            np.float64(point["dec"]),
            gmst,
            np.float64(EARTH_ROTATION_RATE * tc),
            np.float64(s["gps"] - s["start"] + tc),
            np.float64(C_SI),
        )
        return Fiducial(
            intrinsic,
            {d.name: float(t) for d, t in zip(detectors, times, strict=True)},
        )
    angle = gmst + EARTH_ROTATION_RATE * point["t_c"]
    arrival = {
        d.name: float(
            s["gps"]
            - s["start"]
            + point["t_c"]
            + d.delay_from_geocenter(point["ra"], point["dec"], angle)
        )
        for d in detectors
    }
    return Fiducial(intrinsic, arrival)


def search_fiducial(trigger, *, tidal):
    """Attach the aligned intrinsic settings to a matched-filter trigger."""
    intrinsic = {
        "M_c": trigger.chirp_mass,
        "q": trigger.q,
        "chi_1": trigger.chi,
        "chi_2": trigger.chi,
    }
    if tidal:
        intrinsic.update(lambda_1=300.0, lambda_2=300.0)
    return Fiducial(intrinsic, trigger.arrival)


def _physical(chart, result, *, fast=False, fixed_export_batch=False):
    # The Jacobian belongs in the sampled ordinate, never in the ranking
    # likelihood. Preserve the weights and evidence from that quadrature.
    if fixed_export_batch:
        points, logdet = coordinates.fixed_batch_inverse(chart, result.points)
    elif fast:
        points, logdet = coordinates.batch_inverse(chart, result.points)
    else:
        points, logdet = jax.jit(jax.vmap(chart.inverse))(result.points)
    points = np.asarray(points)
    levels = result.log_density - np.asarray(logdet)
    lo, hi = chart.model.bounds.T
    if not np.isfinite(levels).all() or not ((points > lo) & (points < hi)).all():
        raise ValueError("Invalid physical posterior conversion")
    return replace(result, points=points, log_density=levels)


_DEFAULT_PILOT = Schedule(1024, 512, 28)


def _fixed_prior_stage(target):
    """Match the prior device to the selected whole-stage implementation."""
    if not isinstance(target, str) or not jax.config.x64_enabled:
        return False
    backend = jax.default_backend()
    override = jax.config.jax_default_device
    if getattr(override, "platform", override) not in (None, backend):
        return False
    if backend == "cpu":
        return target.startswith("aligned_stage_cpu_fast_")
    if backend != "gpu" or not target.startswith("aligned_stage_cuda_fast_"):
        return False
    lib = fused.registered_library(target)
    return lib is not None and lib is fused.registered_library(
        native.initial_target(target)
    )


def _validate_correction(refit_target, target):
    """Check handler identities before model setup and again before use."""
    refit = fused.registered_library(refit_target)
    correction = fused.registered_library(target)
    if refit is None or correction is None:
        raise ValueError("Both exact scorers must be registered")
    if refit._handle != correction._handle:
        raise ValueError("Both exact scorers must use the same library")


def _correction_scorer(model, exact, refit_target, target, *, compact_calibration=None):
    """Keep the original fp64 scorer for refits."""
    if target is None:
        return exact
    _validate_correction(refit_target, target)
    if compact_calibration is not None:
        return native.exact_likelihood(
            model, target, phase_fallback=True, compact_calibration=compact_calibration
        )
    return native.exact_likelihood(model, target, phase_fallback=True)


def run(
    settings,
    frequencies,
    data,
    psd,
    *,
    seed,
    pilot=_DEFAULT_PILOT,
    final=None,
    dlogz=0.1,
    max_iter=1000,
    chunk_size=None,
    mixed_search=False,
    windowed_power=False,
    checked_bank=None,
    transformed=False,
    product_kernel=None,
    allow_shift_fallback=False,
    pilot_factory=None,
    observer=None,
    trace_walkers=False,
    binned_reweight=False,
    fixed_prior_batch=False,
    fixed_export_batch=False,
    detector_frame=False,
    linear_free=False,
    final_phase_fit=False,
    final_edge_fit=False,
    bin_kernel=None,
    waveform_kernel=None,
    transition_kernel=None,
    density_kernels=None,
    walk_kernel=None,
    banded=False,
    speculative=False,
    final_lookahead=False,
    reuse_bin_geometry=False,
    reuse_refit_batch=False,
    compiled_fiducial=False,
    fixed_geometry=False,
    compiled_refit_delays=False,
    refit_executor: ThreadPoolExecutor | None = None,
    exact_kernel=None,
    correction_kernel=None,
    correction_batch=None,
    compact_calibration=None,
    device_draws=False,
    stage_clock=None,
    overlap_cpu_setup=False,
    overlap_initial_compile=False,
    native_search=False,
    shared_initial_shape=False,
    reuse_calibration_basis=False,
    reuse_stage_inputs=False,
    cuda_setup=None,
    reuse_walk_inputs=False,
):
    """Search, pilot, refit and sample one conditioned aligned event.

    An optional stage_clock callback receives timing boundaries for
    binned runs. Supply a fresh callback per run, without an observer.
    On the native CUDA search set cuda_setup="prior", "draws" or "both"
    to compile the fixed-size physical prior, each distinct initialization
    shape or both while filtering. Requires a fixed prior batch and a fast
    CUDA stage. The search timer includes lowering and any remaining wait.
    Random draws and all model values remain dynamic. Default is None.
    Set cuda_setup="stages" for both programs and the trigger-independent
    parts of the chart, bins and walk. Requires reuse_walk_inputs=True
    and its fixed geometry and stage input prerequisites. Each refit
    still rebuilds all fiducial-dependent values on the caller.
    Set overlap_cpu_setup=True to prepare the fixed proposal terms and
    prior program during fast CPU search. Requires fixed geometry and
    fixed prior batches. The search timer includes any remaining wait.
    Set overlap_initial_compile=True for a fast, whole-stage CPU walk
    to compile the uniform draws during search. The search interval
    includes all lowering, worker startup and any wait for compilation.
    Keys are still split in order when each initial batch is needed.
    Set shared_initial_shape=True to prepare one fast CPU draw executable
    inside the search timer, either before or during search. The smaller
    stage scores only its original prefix. Requires JAX and jaxlib 0.12.1
    with partitionable Threefry2x32, up to 65,536 live points and at most
    a factor of two between live counts.
    For fast CPU and CUDA stages, native_search=True uses the registered
    ripple target to form search templates. The search bank and mixed
    filter are unchanged. Rounding can affect a close trigger decision.
    Result.search_kernel identifies the target or None for JAX templates.
    On a fast binned CPU stage, checked_bank accepts a preflight from
    search.prepare_checked_bank with the same band and default search
    options. Every new trigger must reproduce the real rows exactly.

    On a fast CPU stage, windowed_power=True selects the arrival window
    before power reduction. It works with either template backend.

    Pass a fused.register_bins target as bin_kernel to contract shared
    tables natively in each binned stage. Dense corrections remain portable.
    Pass a registered ripple waveform_kernel with a projected bin kernel
    to evaluate amplitude and phase natively once across the network.
    A transition_kernel combines selection and the next proposal in each
    single-precision walk. It does not change the random number stream.
    Pass density_kernels from aligned.native.register to enable the native
    prior, coordinate transform and marginalized score.
    Pass walk_kernel from aligned.native.register_walk
    in place of transition_kernel to run all constrained moves in one native call.
    Use speculative=True for two-move BBH lookahead on grouped CUDA or CPU,
    or on the fast two-site CUDA path with 33 to 64 edges and chirp pilots.
    The fast path keeps single-candidate initialization.
    Tidal walks retain one candidate.
    Use banded=True to request local spline solves in native walks.
    Incompatible moments or priors retain the dense node solver.
    Register with stage=True to include live-set evolution and stopping.
    Use final_phase_fit=True for chirp-only pilots and a full-phase final walk.
    Alternatively, final_edge_fit=True fits the final time directly from
    the two-site likelihood phases. The CPU requires the edge-stage build.
    CUDA evaluates the chart of each proposed point in single precision.
    The two pilots retain chirp timing. The mixed-precision phase fit can
    change the trajectory. The dense scorer is unchanged.
    Set final_lookahead=True with final_phase_fit=True or final_edge_fit=True
    for two-move proposals only during the fitted final stage. This requires
    the CUDA stage, two detectors, banded IMRPhenomD and speculative=False.
    With final_edge_fit=True the samples do not change.
    With reuse_refit_batch=True, a caller-owned refit_executor can
    compile the dense likelihood during search and the first pilot.
    Tracing and lowering stay on this thread. Use a separate pool
    with a free worker and shut it down when the run ends.
    With compiled_refit_delays=True compute the detector arrivals together
    in one fixed-geometry fast CPU refit program. The site positions,
    sky, epoch and rotation remain dynamic.
    With fixed_geometry=True prepare immutable sites and the trigger angle
    once for projections, refits and proposal coordinates.
    With compiled_fiducial=True compile the full face-on ripple
    evaluation for each binned grid shape. Masses and spins remain
    dynamic across stages. Detector arrival factors remain on the host.
    With fixed_export_batch=True, use one inverse program shape to
    export multiples of eight from 32 rows in 8192-row blocks. Other
    lengths keep the whole-array conversion. This requires the fast
    CPU stage and chirp-only timing with fp64 enabled.
    With fixed_prior_batch=True use one physical prior shape for
    pilot ranking and correction on the fast CPU or CUDA stage. The sampler
    and the number of likelihood evaluations stay unchanged.
    With reuse_calibration_basis=True share the spline matrix for
    detectors with identical calibration frequencies in this event.
    With reuse_walk_inputs=True bind the fast edge grid and calibration
    prior once and scatter each stage's spline rows with array operations.
    Requires reuse_stage_inputs and a fast banded walk.
    With reuse_stage_inputs=True prepare the weighted strain and fixed
    proposal terms once per run. Requires fixed geometry and bin reuse.
    Each refit supplies a new mass, waveform and detector arrival times.
    With reuse_bin_geometry=True the fast walk builds the grid edges
    and interpolation fractions on its first stage and reuses them
    for later stages in this call. Recompute the detector moments
    and effective calibration frequencies at every refit.
    With binned_reweight=True use mixed search, transformed coordinates,
    a single-precision unit-cube walk, and relative bins at every stage.
    Use phase-only scores when the local calibration expansion is invalid
    in both binned and dense evaluations. Refit against dense scores and
    correct 5000 resampled final rows with the same dense target. Read
    result.correction for inference. Set reuse_refit_batch=True to score
    corrections in batches of eight with the refit executable. By default
    corrections use four rows for tidal systems and 32 otherwise.
    The raw binned posterior is retained
    in result.posterior. Binning fails when compression is unavailable.
    The opt-in fast walk uses fp32 waveform and midpoint calibration tables
    for both initial and replacement scores with fp64 prior support.
    Full-phase shifts in fast walks require two-site IMRPhenomD on CPU
    or a phase-capable CUDA library. Pairing moves with final_phase_fit
    also requires the paired-phase CUDA specialization.
    Dense refits and corrections remain fp64. An exact_kernel runs these
    natively with 250 CPU or 256 GPU rows per correction batch.
    Keep exact_kernel as the original refit scorer. For correction only,
    select the CUDA power table or the CPU power table with compact
    calibration through correction_kernel from the same library.
    A shared-basis CUDA correction verifies the three spline tables
    before search. The optional local cubic variant uses the same
    checks. Both shared handlers accept correction_batch (default 256).
    For repeated compact corrections with active rows, an explicit
    native.CompactCalibration instance can retain the packed table.
    Use a new instance for a different detector order, grid or basis.
    With active_rows=True at registration, omit correction_batch.
    The correction uses one slot per draw and skips inactive rows.
    On a fast CUDA walk, chunk_size=None evaluates each initial batch in
    one call. Set device_draws=True to simulate evidence uncertainty on
    that GPU with Threefry using the stage seed plus one. This changes
    the Monte Carlo error estimate but leaves the quadrature unchanged.

    A pilot_factory(model, fiducial) may return an experimental scalar
    log likelihood on physical vectors. It must use the requested product
    target if one is selected. By default all stages use the same dense
    target, independent of the fiducial. Exact refits always use the dense
    likelihood. A finite-shift fallback changes that target and is only
    intended for explicit comparisons. Search and refit times include JIT.
    observer(stage_index, name, state) receives synchronized initialization
    scores and walk state before validity checks, even on failed samples.
    With transformed=True the fiducial sets the proposal time origin.
    With detector_frame=True, sample sky angles about the detector
    baseline and arrival at the first detector (free sky only).
    With linear_free=True, fit the time shift from the full ripple
    phase at each stage using its current intrinsic fiducial.
    Both options require transformed=True or binned_reweight=True.
    The observer sees sampler coordinates. Returned posterior points and
    densities are physical. Replay quadrature with sampling_log_density,
    sampling_bounds and the support fraction, not the physical densities.
    Only enable trace_walkers for small diagnostic runs with an observer.
    """
    # The third stage adds 2000 to the seed and its device draws one more.
    if type(seed) is not int or not 0 <= seed < 2**32 - 2001:
        raise ValueError("Expected an integer seed from 0 to 2**32 - 2002")
    if type(final_edge_fit) is not bool:
        raise TypeError("Expected boolean final_edge_fit")
    if final_edge_fit:
        edge_stage.require_pipeline(
            settings,
            walk_kernel,
            exact_kernel,
            binned=binned_reweight,
            banded=banded,
            full_phase=linear_free or final_phase_fit,
            lookahead=speculative,
            paired=final_lookahead,
            fixed_export=fixed_export_batch,
        )
    setup_stages = type(cuda_setup) is str and cuda_setup == "stages"
    if setup_stages:
        if not (
            reuse_walk_inputs is True
            and reuse_stage_inputs is True
            and reuse_bin_geometry is True
            and fixed_geometry is True
            and banded is True
        ):
            raise ValueError("cuda_setup='stages' requires the reusable fast walk")
        cuda_setup = "both"
    if cuda_setup is not None:
        if (
            type(cuda_setup) is not str
            or cuda_setup not in ("prior", "draws", "both")
            or fixed_prior_batch is not True
            or native_search is not True
            or binned_reweight is not True
            or not isinstance(walk_kernel, str)
            or not walk_kernel.startswith("aligned_stage_cuda_fast_")
            or not isinstance(exact_kernel, str)
            or not exact_kernel.startswith("aligned_exact_cuda_")
            or refit_executor is not None
            or jax.config.jax_disable_jit
            or jax.config.jax_default_device is not None
            or not jax.config.x64_enabled
            or jax.default_backend() != "gpu"
        ):
            raise ValueError(
                "cuda_setup requires prior, draws or both, native search, "
                "fixed prior batches, a fast CUDA stage, fp64 and JIT"
            )
        native._check_shared_backend()
    if type(reuse_calibration_basis) is not bool:
        raise TypeError("reuse_calibration_basis must be a boolean")
    if type(reuse_walk_inputs) is not bool or (
        reuse_walk_inputs
        and not (
            reuse_stage_inputs is True
            and binned_reweight is True
            and banded is True
            and isinstance(walk_kernel, str)
            and native.is_fast_target(walk_kernel)
        )
    ):
        raise ValueError(
            "reuse_walk_inputs requires stage reuse with a fast banded walk"
        )
    if type(reuse_stage_inputs) is not bool or (
        reuse_stage_inputs
        and not (fixed_geometry is True and reuse_bin_geometry is True)
    ):
        raise ValueError(
            "reuse_stage_inputs requires fixed_geometry and reuse_bin_geometry"
        )
    if type(overlap_cpu_setup) is not bool or (
        overlap_cpu_setup
        and not (
            fixed_geometry is True
            and fixed_prior_batch is True
            and binned_reweight is True
            and isinstance(walk_kernel, str)
            and walk_kernel.startswith("aligned_stage_cpu_fast_")
            and refit_executor is None
        )
    ):
        raise ValueError(
            "overlap_cpu_setup requires the fast binned CPU stage, fixed "
            "geometry, fixed prior batches and no refit executor"
        )
    if overlap_cpu_setup:
        _check_setup_runtime()
    if type(native_search) is not bool:
        raise ValueError("native_search must be a boolean")
    if type(compiled_refit_delays) is not bool or (
        compiled_refit_delays
        and not (
            fixed_geometry is True
            and binned_reweight is True
            and isinstance(walk_kernel, str)
            and walk_kernel.startswith("aligned_stage_cpu_fast_")
            and _refit_runtime()
        )
    ):
        raise ValueError(
            "compiled_refit_delays requires a fast binned CPU stage, fixed "
            "geometry, fp64 and JIT"
        )
    # validate_walk also checks registration and shared library identity.
    search._check_windowed_power(windowed_power)
    if checked_bank is not None and (
        type(checked_bank) is not search.CheckedBank or native_search or windowed_power
    ):
        raise ValueError("A checked bank requires the mixed portable CPU search")
    backend = search._template_backend(waveform_kernel) if native_search else "cpu"
    if (native_search or windowed_power or checked_bank is not None) and not (
        binned_reweight is True
        and isinstance(walk_kernel, str)
        and walk_kernel.startswith(f"aligned_stage_{backend}_fast_")
        and isinstance(waveform_kernel, str)
        and waveform_kernel.startswith(f"ripple_aligned_{backend}_")
        and isinstance(bin_kernel, str)
        and bin_kernel.startswith(f"projected_moments_{backend}_")
        and isinstance(density_kernels, native.Kernels)
        and all(
            isinstance(k, str) and k.startswith(prefix)
            for k, prefix in zip(
                density_kernels,
                (f"aligned_chart_{backend}_", f"aligned_calibration_{backend}_"),
                strict=True,
            )
        )
        and (
            exact_kernel is None
            or (
                isinstance(exact_kernel, str)
                and exact_kernel.startswith(f"aligned_exact_{backend}_")
            )
        )
        and (backend == "cuda" or jax.default_backend() == "cpu")
    ):
        if checked_bank is not None:
            raise ValueError("A checked bank requires a fast binned CPU stage")
        if windowed_power:
            raise ValueError("windowed_power requires a fast binned CPU stage")
        raise ValueError(
            "native_search requires a fast binned stage on the current device"
        )
    if type(shared_initial_shape) is not bool or (
        shared_initial_shape
        and not (
            binned_reweight is True
            and isinstance(walk_kernel, str)
            and walk_kernel.startswith("aligned_stage_cpu_fast_")
            and refit_executor is None
        )
    ):
        raise ValueError(
            "shared_initial_shape requires a fast binned CPU stage "
            "without a refit executor"
        )
    if shared_initial_shape:
        _check_draw_runtime()
    if type(overlap_initial_compile) is not bool or (
        overlap_initial_compile
        and not (
            binned_reweight is True
            and isinstance(walk_kernel, str)
            and walk_kernel.startswith("aligned_stage_cpu_fast_")
            and refit_executor is None
            and jax.default_backend() == "cpu"
        )
    ):
        raise ValueError(
            "overlap_initial_compile requires a fast CPU stage, binned "
            "reweighting and no refit executor"
        )
    if stage_clock is not None:
        if (
            not callable(stage_clock)
            or not binned_reweight
            or observer is not None
            or refit_executor is not None
        ):
            raise ValueError(
                "Stage clocks need binned runs without observers or a refit executor"
            )
        stage_clock("start")
    start = perf_counter()
    if type(device_draws) is not bool or (
        device_draws
        and not (
            binned_reweight
            and isinstance(walk_kernel, str)
            and walk_kernel.startswith(
                ("aligned_walk_cuda_fast_", "aligned_stage_cuda_fast_")
            )
        )
    ):
        raise ValueError("device_draws requires a fast CUDA walk and a boolean flag")
    if type(fixed_export_batch) is not bool or (
        fixed_export_batch
        and not (
            binned_reweight is True
            and isinstance(walk_kernel, str)
            and walk_kernel.startswith("aligned_stage_cpu_fast_")
            and jax.default_backend() == "cpu"
            and jax.config.x64_enabled
            and linear_free is False
            and final_phase_fit is False
        )
    ):
        raise ValueError(
            "fixed_export_batch requires fast CPU stages with chirp-only "
            "timing, fp64 and binned reweighting"
        )
    if type(fixed_prior_batch) is not bool or (
        fixed_prior_batch
        and not (binned_reweight is True and _fixed_prior_stage(walk_kernel))
    ):
        raise ValueError(
            "fixed_prior_batch requires x64 and a matching fast binned CPU or CUDA stage"
        )
    if isinstance(exact_kernel, str) and exact_kernel.startswith(
        "aligned_exact_shared_"
    ):
        raise ValueError("Shared calibration is for correction only")
    native._validate_reuse(correction_kernel, compact_calibration)
    counted = native.active_target(correction_kernel)
    if counted and correction_batch is not None:
        raise ValueError("Active correction capacity follows the draw count")
    shared = (
        counted
        or isinstance(correction_kernel, str)
        and correction_kernel.startswith(
            ("aligned_exact_shared_cuda_", "aligned_exact_shared_local_cuda_")
        )
    )
    if correction_batch is not None and not (
        shared and type(correction_batch) is int and 1 <= correction_batch <= 65535
    ):
        raise ValueError("Expected shared correction batch size in 1..65535")
    if correction_kernel is not None and not (
        binned_reweight
        and isinstance(exact_kernel, str)
        and isinstance(correction_kernel, str)
        and (
            (
                exact_kernel.startswith("aligned_exact_cuda_")
                and (
                    shared or correction_kernel.startswith("aligned_exact_power_cuda_")
                )
            )
            or (
                exact_kernel.startswith("aligned_exact_cpu_")
                and correction_kernel.startswith("aligned_exact_power_compact_cpu_")
            )
        )
    ):
        raise ValueError(
            "correction_kernel requires binned refits and a matching power-table scorer"
        )
    if correction_kernel is not None:
        _validate_correction(exact_kernel, correction_kernel)
        if shared:
            native._check_shared_backend()
    if type(final_lookahead) is not bool:
        raise TypeError("Expected boolean final_lookahead")
    if type(speculative) is not bool or (speculative and walk_kernel is None):
        raise ValueError(
            "Speculative walks require a native walk kernel and a boolean flag"
        )
    if type(banded) is not bool or (banded and walk_kernel is None):
        raise ValueError(
            "A boolean banded selection requires native walks when enabled"
        )
    if trace_walkers and observer is None:
        raise ValueError("An observer is required to retain walker traces")
    if type(transformed) is not bool:
        raise ValueError("Expected a boolean coordinate flag")
    if type(allow_shift_fallback) is not bool:
        raise ValueError("Expected boolean shift policy")
    if type(binned_reweight) is not bool:
        raise TypeError("Expected a boolean binned reweighting flag")
    if type(reuse_bin_geometry) is not bool or (
        reuse_bin_geometry
        and not (
            binned_reweight is True
            and isinstance(walk_kernel, str)
            and native.is_fast_target(walk_kernel)
        )
    ):
        raise ValueError(
            "reuse_bin_geometry requires a boolean flag and a fast binned walk"
        )
    if type(compiled_fiducial) is not bool or (
        compiled_fiducial and not binned_reweight
    ):
        raise ValueError(
            "A compiled fiducial requires boolean selection and binned reweighting"
        )
    if type(reuse_refit_batch) is not bool or (
        reuse_refit_batch and not binned_reweight
    ):
        raise ValueError(
            "Sharing the refit batch requires a boolean flag and binned reweighting"
        )
    if refit_executor is not None and (
        not isinstance(refit_executor, ThreadPoolExecutor) or not reuse_refit_batch
    ):
        raise ValueError(
            "A refit executor requires a thread pool and shared refit batch"
        )
    if exact_kernel is not None and (
        reuse_refit_batch or allow_shift_fallback or product_kernel is not None
    ):
        raise ValueError(
            "Native exact scores exclude JAX batch reuse, shift fallback and product overrides"
        )
    if waveform_kernel is not None and not (
        isinstance(bin_kernel, str) and bin_kernel.startswith("projected_moments_")
    ):
        raise ValueError("Native waveform requires projected bins")
    if density_kernels is not None and (
        not binned_reweight or not isinstance(density_kernels, native.Kernels)
    ):
        raise ValueError(
            "Native density requires registered kernels and binned reweighting"
        )
    if walk_kernel is not None and (
        density_kernels is None
        or waveform_kernel is None
        or transition_kernel is not None
    ):
        raise ValueError(
            "Native walk requires native waveform and density, and no separate transition"
        )
    if walk_kernel is not None:
        native.validate_walk(walk_kernel, waveform_kernel, bin_kernel, density_kernels)
        if (native_search or final_lookahead) and exact_kernel is not None:
            exact_lib = fused.registered_library(exact_kernel)
            if exact_lib is None or (
                exact_lib._handle != fused.registered_library(walk_kernel)._handle
            ):
                raise ValueError(
                    "native_search and final_lookahead require the same binary for refits"
                )
    if transition_kernel is not None and not binned_reweight:
        raise ValueError("Native transitions require binned reweighting")
    if bin_kernel is not None and not binned_reweight:
        raise ValueError("Native bins require binned reweighting")
    if binned_reweight:
        if (
            product_kernel is not None
            or pilot_factory is not None
            or allow_shift_fallback
        ):
            raise ValueError("Incompatible overrides for binned reweighting")
        mixed_search = transformed = True
    if type(detector_frame) is not bool or type(linear_free) is not bool:
        raise TypeError("Expected boolean coordinate options")
    if type(final_phase_fit) is not bool:
        raise TypeError("Expected boolean final phase fit")
    if final_phase_fit and linear_free:
        raise ValueError("Choose either all-stage or final-only phase fit")
    if (detector_frame or linear_free or final_phase_fit) and not transformed:
        raise ValueError("Coordinate options require transformed sampling")
    if final_lookahead:
        if (
            speculative
            or not (final_phase_fit or final_edge_fit)
            or not banded
            or not isinstance(walk_kernel, str)
            or not walk_kernel.startswith("aligned_stage_cuda_fast_")
            or not _fixed_prior_stage(walk_kernel)
        ):
            raise ValueError(
                "final_lookahead requires a banded CUDA final phase or edge fit only"
            )
        native._check_paired_walk(walk_kernel, settings, full=True)
        lib = fused.registered_library(walk_kernel)
        if not (
            callable(getattr(lib, "aligned_parallel_phase_nodes", None))
            and callable(getattr(lib, "aligned_parallel_pair_nodes", None))
        ):
            raise ValueError("final_lookahead requires the paired parallel stage")
    if speculative and final_phase_fit:
        # The first parallel fitter advertised only the total attachment
        # counter. Catch it before an incompatible request starts the pilots.
        lib = fused.registered_library(walk_kernel)
        if hasattr(lib, "aligned_parallel_phase_nodes") or hasattr(
            lib, "aligned_parallel_pair_nodes"
        ):
            raise ValueError("Use final_lookahead for paired parallel phase fits")
    if speculative and native.is_fast_target(walk_kernel):
        if linear_free or not banded:
            raise ValueError("Fast lookahead requires banded tables and chirp pilots")
        native._check_paired_walk(walk_kernel, settings, full=final_phase_fit)
    if detector_frame and settings["lambda_max"] is not None:
        raise ValueError("Detector coordinates cannot replace a fixed sky")
    model = likelihood.from_band(
        settings,
        frequencies,
        data,
        psd,
        product_kernel=product_kernel,
        waveform_kernel=waveform_kernel,
        fixed_geometry=fixed_geometry,
        reuse_calibration_basis=reuse_calibration_basis,
        allow_shift_fallback=allow_shift_fallback,
    )
    signature = None
    if reuse_stage_inputs:
        signature = binning._detector_signature(model)
    if binned_reweight:
        calibration = model.calibration
        if calibration is None:
            raise ValueError("Missing dense calibration")
        model = replace(model, likelihood=lambda p: calibration(p).phase_fallback())
    exact = (
        native.exact_likelihood(model, exact_kernel, phase_fallback=binned_reweight)
        if exact_kernel is not None
        else jax.jit(jax.vmap(model.log_likelihood))
    )
    # Validate the actual tabulated values before starting an expensive walk.
    packed = (
        _correction_scorer(
            model,
            exact,
            exact_kernel,
            correction_kernel,
            compact_calibration=compact_calibration,
        )
        if shared
        else None
    )
    pending = None
    if refit_executor is not None and exact_kernel is None:
        pending = _prepare_refit(exact, len(model.bounds), refit_executor)
    tidal = settings["waveform"] == "IMRPhenomD_NRTidalv2"
    if tidal != (settings["lambda_max"] is not None):
        raise ValueError("Inconsistent tidal settings")
    if final is None:
        final = Schedule(2048, 1024 if tidal else 512, 112)
    if final_edge_fit:
        check_schedule(
            final.live,
            final.delete,
            final.steps,
            max_iter,
            cuda=jax.default_backend() == "gpu",
        )
    plans = [pilot] * (1 if tidal else 2) + [final]
    prepared = {}
    prepared_prior = None
    if stage_clock is not None:
        stage_clock("search")
    t = perf_counter()
    try:
        search_kernel = waveform_kernel if native_search else None

        def concurrent_search(*args, **kwargs):
            return _search_with_setup(partial(search.search, *args, **kwargs), model)

        find_trigger = partial(
            concurrent_search if overlap_cpu_setup else search.search,
            settings,
            frequencies,
            data,
            psd,
            mixed=mixed_search,
            windowed_power=windowed_power,
            waveform_kernel=search_kernel,
            checked_bank=checked_bank,
        )
        if cuda_setup is not None:
            stage_setup = (
                partial(_prepare_cuda_stages, model, waveform_kernel, signature)
                if setup_stages
                else None
            )
            trigger, prepared, prepared_prior = _search_with_programs(
                find_trigger,
                plans if cuda_setup in ("draws", "both") else (),
                len(model.bounds),
                model if cuda_setup in ("prior", "both") else None,
                stage_setup=stage_setup,
            )
        elif shared_initial_shape:
            trigger, prepared = _shared_initial_draws(
                find_trigger, plans, len(model.bounds), overlap_initial_compile
            )
        elif overlap_initial_compile:
            trigger, prepared = _search_and_compile(
                find_trigger, plans, len(model.bounds)
            )
        else:
            trigger = find_trigger()
    finally:
        search_seconds = perf_counter() - t
        if stage_clock is not None:
            stage_clock("search_end")
    prepare_bins = None
    walk_inputs = None
    if setup_stages:
        trigger, (chart_at, prepare_bins, walk_inputs) = trigger
    elif overlap_cpu_setup:
        trigger, (chart_at, prepared_prior) = trigger
    else:
        chart_at = partial(proposals.sampling_chart, model)
    fid = search_fiducial(trigger, tidal=tidal)
    records = []
    is_fast_walk = walk_kernel is not None and native.is_fast_target(walk_kernel)
    prior = model.batch_prior if is_fast_walk else jax.jit(jax.vmap(model.log_prior))
    if overlap_cpu_setup or cuda_setup in ("prior", "both"):
        prior = prepared_prior
    elif fixed_prior_batch:
        prior = model.fixed_batch_prior
    for index, plan in enumerate(plans):
        if stage_clock is not None:
            stage_clock("prepare")
        t = perf_counter()
        last = index == len(plans) - 1
        use_edges = last and final_edge_fit
        density = model.log_density
        walk_tables = []
        grid = None
        fast_meta = None
        score = None
        bins = None
        if is_fast_walk:
            if reuse_bin_geometry:
                if prepare_bins is None:
                    if reuse_stage_inputs:
                        if not overlap_cpu_setup:
                            chart_at = proposals._prepare_sampling_chart(model)
                        prepare_bins = binning._bind_fast_pilot(
                            model,
                            waveform_kernel,
                            reuse_stage_inputs=True,
                            signature=signature,
                        )
                    else:
                        prepare_bins = binning._bind_fast_pilot(model, waveform_kernel)
                grid, fast_meta = prepare_bins(fid)
                if last:
                    prepare_bins = None
            else:
                grid, fast_meta = binning.fast_pilot(model, fid, waveform_kernel)
            walk_tables.append(grid)
            bins = len(grid) - 1
        elif binned_reweight or (not last and pilot_factory is not None):
            if binned_reweight:
                options = {} if bin_kernel is None else {"bin_kernel": bin_kernel}
                if compiled_fiducial:
                    options["compiled_fiducial"] = True
                if density_kernels is not None:
                    options["density_kernels"] = density_kernels
                if walk_kernel is not None:
                    options["walk_tables"] = walk_tables
                edges, score = binning.pilot_tables(
                    model, fid, phase_fallback=True, **options
                )
                if score is None:
                    raise ValueError("No usable binned likelihood")
                bins = len(edges) - 1
            else:
                assert pilot_factory is not None
                score = pilot_factory(model, fid)

            def density(x, score=score):
                lp = model.log_prior(x)
                return jax.numpy.where(
                    jax.numpy.isneginf(lp), -jax.numpy.inf, lp + score(x)
                )

        bounds = model.bounds
        chart = None
        if transformed:
            chart, bounds = chart_at(fid.intrinsic["M_c"])
            if use_edges:
                # The native stage applies the one fitted shift after the
                # intrinsic calculation and before testing time support.
                chart = replace(chart, shift=replace(chart.shift, factor=0.0))
            elif linear_free or (last and final_phase_fit):
                chart = replace(
                    chart, shift=proposals.linear_free_shift(model, fid.intrinsic)
                )
            if detector_frame:
                chart, bounds = coordinates.detector_chart(chart, bounds)
            if is_fast_walk:
                # The fast walk owns both initialization and replacement scores.
                def density(c):
                    raise RuntimeError("Fast walk requires native scoring")
            elif density_kernels is None:
                density = partial(chart.pullback, physical=density)
            else:
                assert score is not None
                inverse = native.transform(chart, density_kernels, with_beams=True)

                def density(c, inverse=inverse, score=score):
                    x, lp, beams = inverse(c)
                    return jax.numpy.where(
                        jax.numpy.isneginf(lp), -jax.numpy.inf, lp + score(x, beams)
                    )

        def observe(name, state, index=index):
            if observer is not None:
                observer(index, name, state)

        transition = transition_kernel
        walk_layout = None
        if walk_kernel is not None:
            if reuse_walk_inputs and walk_inputs is None:
                walk_inputs = native._bind_fast_inputs(model, grid)
            transition = native.prepare_walk(
                walk_kernel,
                plan.steps,
                chart,
                bounds,
                *walk_tables,
                banded=banded,
                speculative=speculative or (last and final_lookahead),
                fast_meta=fast_meta,
                reuse_response=overlap_cpu_setup or reuse_stage_inputs,
                **({"_walk_inputs": walk_inputs} if reuse_walk_inputs else {}),
            )
            walk_layout = (transition.banded, transition.candidates)
            if final_lookahead and walk_layout != (True, 3 if last else 1):
                raise ValueError("Unexpected final_lookahead walk layout")
        fitted = selected = None
        execute = _Execution(
            bin_kernel if binned_reweight else product_kernel,
            observe if observer is not None else None,
            waveform_kernel=waveform_kernel,
            transition_kernel=transition_kernel,
            density_kernels=density_kernels,
            walk_kernel=walk_kernel,
            stage_clock=stage_clock,
        )
        if use_edges:
            fitted = edge_stage._bind(
                chart, bounds, transition, grid, fast_meta, exact_kernel
            )
            transition, selected = edge_stage.driver(
                fitted, plan.live, plan.delete, max_iter
            )
            execute = edge_stage.Execute(
                stage_clock, observe if observer is not None else None, walk_kernel
            )
        key = seed + 1000 * index
        sampler = (
            partial(reweight.unit_walk, nested.sample)
            if binned_reweight
            else nested.sample
        )
        if stage_clock is not None:
            # The fast pack has separate arrays for the chart, prior,
            # configuration, and packed moments. Charge them to preparation.
            buffers = transition.buffers if isinstance(transition, native.Walk) else ()
            jax.block_until_ready((walk_tables, buffers))
            stage_clock("prepared")
        result = sampler(
            density,
            bounds,
            seed=key,
            n_live=plan.live,
            n_delete=plan.delete,
            stages=(nested.Stage(0, plan.steps),),
            dlogz=dlogz,
            max_iter=max_iter,
            chunk_size=chunk_size,
            execute=execute,
            trace_walkers=trace_walkers,
            transition_kernel=transition,
            device_draws=device_draws,
            stage_clock=stage_clock,
            _initial_draw=(
                prepared[plan.live]
                if overlap_initial_compile
                or shared_initial_shape
                or cuda_setup in ("draws", "both")
                else None
            ),
        )
        levels = None
        if chart is not None:
            levels = result.log_density
            if use_edges:
                result = edge_stage.export(fitted, result, selected).posterior
            elif fixed_export_batch:
                result = _physical(chart, result, fast=True, fixed_export_batch=True)
            else:
                result = _physical(chart, result, fast=is_fast_walk)
        indices = scores = ()
        refit_seconds = 0.0
        current = fid
        if not last:
            if stage_clock is not None:
                stage_clock("refit")
            before = perf_counter()
            if pending is not None:
                exact = pending.result()
                pending = None
            if compiled_refit_delays:
                fid, indices, scores = _refit(
                    model, result, exact, prior, compiled_delays=True
                )
            else:
                fid, indices, scores = _refit(model, result, exact, prior)
            refit_seconds = perf_counter() - before
            if stage_clock is not None:
                stage_clock("refit_end")
        records.append(
            Record(
                key,
                plan,
                current,
                result,
                execute.compile_seconds,
                execute.execute_seconds,
                perf_counter() - t,
                indices,
                scores,
                refit_seconds,
                bounds,
                levels,
                bins,
                walk_layout,
                execute.dispatch(result)
                if isinstance(execute, edge_stage.Execute)
                else None,
            )
        )
        if stage_clock is not None:
            stage_clock("stage_end")
    correction = None
    correction_seconds = 0.0
    if binned_reweight:
        if stage_clock is not None:
            jax.effects_barrier()
            stage_clock("correction")
        before = perf_counter()
        if exact_kernel is not None:
            batch = 250 if exact_kernel.startswith("aligned_exact_cpu_") else 256
        else:
            batch = _REFIT_SIZE if reuse_refit_batch else (4 if tidal else 32)
        if packed is not None:
            _validate_correction(exact_kernel, correction_kernel)
            correction_exact = packed
            if counted:
                batch = "draws"
            elif correction_batch is not None:
                batch = correction_batch
        else:
            correction_exact = _correction_scorer(
                model, exact, exact_kernel, correction_kernel
            )
        correction = reweight.correct(
            records[-1].posterior, prior, correction_exact, seed=seed, batch=batch
        )
        correction_seconds = perf_counter() - before
        if stage_clock is not None:
            jax.effects_barrier()
            stage_clock("done")
    return Result(
        trigger,
        tuple(records),
        search_seconds,
        perf_counter() - start,
        product_kernel,
        allow_shift_fallback,
        mixed_search,
        transformed,
        correction,
        correction_seconds,
        detector_frame,
        linear_free,
        bin_kernel,
        waveform_kernel,
        transition_kernel,
        density_kernels,
        walk_kernel,
        final_phase_fit,
        exact_kernel,
        correction_kernel,
        device_draws,
        search_kernel,
        compiled_refit_delays,
        final_edge_fit,
    )
