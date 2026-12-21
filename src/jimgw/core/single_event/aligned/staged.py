"""Staged aligned inference with dense or explicitly reweighted binned sampling."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from time import perf_counter

import jax
import numpy as np

from jimgw.core import nested
from jimgw.core.constants import EARTH_ROTATION_RATE
from jimgw.core.single_event import search
from jimgw.core.single_event.aligned import (
    binning,
    coordinates,
    likelihood,
    native,
    proposals,
    reweight,
)
from jimgw.core.single_event.aligned.sites import response_geometry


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
    ):
        self.walk_kernel = walk_kernel
        self.density_kernels = density_kernels
        self.transition_kernel = transition_kernel
        self.waveform_kernel = waveform_kernel
        self.observer = observer
        self.target = target
        self.compiled = {}
        self.compile_seconds = self.execute_seconds = 0.0

    def __call__(self, name, fn, *args):
        if isinstance(fn, native.WalkProgram):
            # Lower the shared method with explicit buffers, not a bound method
            # that captures this event's tables as constants.
            args = (fn, *args)
            fn = native.WalkProgram.__call__
        if name not in self.compiled:
            start = perf_counter()
            executable = fn.lower(*args).compile()
            self.compile_seconds += perf_counter() - start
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
        start = perf_counter()
        result = jax.block_until_ready(self.compiled[name](*args))
        self.execute_seconds += perf_counter() - start
        if self.observer is not None:
            self.observer(name, result)
        return result


_REFIT_SIZE = 8


def _compile_refit(lowered):
    """Compile on a worker without passing a live JAX tracer across threads."""
    return lowered.compile()


def _prepare_refit(exact, dimension, executor):
    """Lower once on the caller and start compiling before search."""
    spec = jax.ShapeDtypeStruct((_REFIT_SIZE, dimension), np.float64)
    return executor.submit(_compile_refit, exact.lower(spec))


def _refit(model, posterior, exact, prior):
    # The sampler stores log density. Rank by likelihood, without the prior.
    scores = posterior.log_density - np.asarray(prior(posterior.points))
    if len(scores) < _REFIT_SIZE or not np.isfinite(scores).all():
        raise ValueError("Need eight finite refit candidates")
    indices = np.argsort(scores)[-_REFIT_SIZE:]
    candidates = posterior.points[indices]
    values = np.asarray(exact(candidates))
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite exact refit likelihood")
    best = point_fiducial(model, candidates[values.argmax()])
    return best, tuple(indices.tolist()), tuple(values.tolist())


def point_fiducial(model, x):
    """Project a physical refit row into a pilot reference."""
    point = model.point(x)
    s = model.settings
    intrinsic = {
        k: float(point[k])
        for k in ("M_c", "q", "chi_1", "chi_2", "lambda_1", "lambda_2")
        if k in point
    }
    detectors, gmst = response_geometry(model)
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


def _physical(chart, result, *, fast=False):
    # The Jacobian belongs in the sampled ordinate, never in the ranking
    # likelihood. Preserve the weights and evidence from that quadrature.
    if fast:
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
    transformed=False,
    product_kernel=None,
    allow_shift_fallback=False,
    pilot_factory=None,
    observer=None,
    trace_walkers=False,
    binned_reweight=False,
    detector_frame=False,
    linear_free=False,
    final_phase_fit=False,
    bin_kernel=None,
    waveform_kernel=None,
    transition_kernel=None,
    density_kernels=None,
    walk_kernel=None,
    banded=False,
    speculative=False,
    reuse_refit_batch=False,
    compiled_fiducial=False,
    fixed_geometry=False,
    refit_executor: ThreadPoolExecutor | None = None,
    exact_kernel=None,
):
    """Search, pilot, refit and sample one conditioned aligned event.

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
    Use speculative=True for two-move BBH lookahead on grouped CUDA or CPU.
    Tidal walks retain one candidate.
    Use banded=True to request local spline solves in native walks.
    Incompatible moments or priors retain the dense node solver.
    Register with stage=True to include live-set evolution and stopping.
    Use final_phase_fit=True for chirp-only pilots and a full-phase final walk.
    With reuse_refit_batch=True, a caller-owned refit_executor can
    compile the dense likelihood during search and the first pilot.
    Tracing and lowering stay on this thread. Use a separate pool
    with a free worker and shut it down when the run ends.
    With fixed_geometry=True prepare immutable sites and the trigger angle
    once for projections, refits and proposal coordinates.
    With compiled_fiducial=True compile the full face-on ripple
    evaluation for each binned grid shape. Masses and spins remain
    dynamic across stages. Detector arrival factors remain on the host.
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
    Dense refits and corrections remain fp64. An exact_kernel runs these
    natively with 250 CPU or 256 GPU rows per correction batch.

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
    start = perf_counter()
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
        allow_shift_fallback=allow_shift_fallback,
    )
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
    pending = None
    if refit_executor is not None and exact_kernel is None:
        pending = _prepare_refit(exact, len(model.bounds), refit_executor)
    t = perf_counter()
    trigger = search.search(settings, frequencies, data, psd, mixed=mixed_search)
    search_seconds = perf_counter() - t
    tidal = settings["waveform"] == "IMRPhenomD_NRTidalv2"
    if tidal != (settings["lambda_max"] is not None):
        raise ValueError("Inconsistent tidal settings")
    fid = search_fiducial(trigger, tidal=tidal)
    if final is None:
        final = Schedule(2048, 1024 if tidal else 512, 112)
    plans = [pilot] * (1 if tidal else 2) + [final]
    records = []
    is_fast_walk = walk_kernel is not None and native.is_fast_target(walk_kernel)
    prior = model.batch_prior if is_fast_walk else jax.jit(jax.vmap(model.log_prior))
    for index, plan in enumerate(plans):
        t = perf_counter()
        last = index == len(plans) - 1
        density = model.log_density
        walk_tables = []
        fast_meta = None
        score = None
        bins = None
        if is_fast_walk:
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
            chart, bounds = proposals.sampling_chart(model, fid.intrinsic["M_c"])
            if linear_free or (last and final_phase_fit):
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
            transition = native.prepare_walk(
                walk_kernel,
                plan.steps,
                chart,
                bounds,
                *walk_tables,
                banded=banded,
                speculative=speculative,
                fast_meta=fast_meta,
            )
            walk_layout = (transition.banded, transition.candidates)
        execute = _Execution(
            bin_kernel if binned_reweight else product_kernel,
            observe if observer is not None else None,
            waveform_kernel=waveform_kernel,
            transition_kernel=transition_kernel,
            density_kernels=density_kernels,
            walk_kernel=walk_kernel,
        )
        key = seed + 1000 * index
        sampler = (
            partial(reweight.unit_walk, nested.sample)
            if binned_reweight
            else nested.sample
        )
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
        )
        levels = None
        if chart is not None:
            levels = result.log_density
            result = _physical(chart, result, fast=is_fast_walk)
        indices = scores = ()
        refit_seconds = 0.0
        current = fid
        if not last:
            before = perf_counter()
            if pending is not None:
                exact = pending.result()
                pending = None
            fid, indices, scores = _refit(model, result, exact, prior)
            refit_seconds = perf_counter() - before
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
            )
        )
    correction = None
    correction_seconds = 0.0
    if binned_reweight:
        before = perf_counter()
        if exact_kernel is not None:
            batch = 250 if exact_kernel.startswith("aligned_exact_cpu_") else 256
        else:
            batch = _REFIT_SIZE if reuse_refit_batch else (4 if tidal else 32)
        correction = reweight.correct(
            records[-1].posterior, prior, exact, seed=seed, batch=batch
        )
        correction_seconds = perf_counter() - before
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
    )
