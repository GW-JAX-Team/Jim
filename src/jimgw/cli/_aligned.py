"""Configuration and input checks for the opt-in aligned event pipeline."""

import json
import logging
import math
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Annotated, Literal
from zipfile import BadZipFile

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, model_validator

from jimgw.cli._calibration import (
    CALIBRATION_NODES,
    CalibrationCorrection,
    check_coverage,
    read_envelope,
)
from jimgw.cli._config import FileDataConfig, GWOSCDataConfig, LightningSamplerType
from jimgw.core.single_event.aligned.limits import (
    check_schedule,
    has_single_precision_interior,
)
from jimgw.core.single_event.detector import native_detector_names

logger = logging.getLogger(__name__)


# The native walk needs positive calibration widths. This one has no visible effect.
_IDENTITY_WIDTH = 1e-5
# Far outside this range the single-precision determinant is not finite on CUDA.
_WIDTH_RANGE = (_IDENTITY_WIDTH, 1e3)


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class _Band(_Section):
    type: Literal["conditioned"]
    path: Path
    detectors: list[str]
    trigger_time: float = Field(gt=0, strict=True)
    start_time: float = Field(gt=0, strict=True)


class _OpenData(GWOSCDataConfig):
    f_min: float = Field(gt=0, strict=True)
    f_max: float = Field(gt=0, strict=True)
    calibration: Literal["identity"]


class _FileData(FileDataConfig):
    f_min: float = Field(gt=0, strict=True)
    f_max: float = Field(gt=0, strict=True)
    calibration: Literal["identity"] | None = None
    calibration_files: dict[str, Path] | None = None
    calibration_correction: CalibrationCorrection | None = None

    @model_validator(mode="after")
    def _check_calibration(self) -> "_FileData":
        if (self.calibration is None) == (self.calibration_files is None):
            raise ValueError(
                'Set exactly one of data.calibration = "identity" and data.calibration_files'
            )
        if (self.calibration_files is None) != (self.calibration_correction is None):
            raise ValueError(
                'Set data.calibration_correction to "data" or "template" with data.calibration_files only'
            )
        if self.calibration_files is not None and set(self.calibration_files) != set(
            self.detectors
        ):
            raise ValueError(
                f"data.calibration_files must name exactly the detectors {self.detectors}"
            )
        return self

    def resolve(self, base: Path) -> "_FileData":
        """Return a copy with input paths relative to the configuration file."""
        fields = ("strain_files", "psd_files", "asd_files", "calibration_files")
        return self.model_copy(
            update={
                key: {d: base / path for d, path in files.items()}
                for key in fields
                if (files := getattr(self, key)) is not None
            }
        )


NativeApproximant = Literal["IMRPhenomD", "IMRPhenomD_NRTidalv2"]
NativeBackend = Literal["cpu", "cuda"]
NATIVE_NETWORK_SIZES: dict[NativeBackend, tuple[int, ...]] = {
    "cpu": (2, 3),
    "cuda": (2, 3),
}


def native_network_options() -> str:
    """Describe the network sizes accepted by each compiled backend."""
    return ", ".join(
        f"{backend} ({' or '.join(map(str, sizes))} detectors)"
        for backend, sizes in NATIVE_NETWORK_SIZES.items()
    )


class _Waveform(_Section):
    approximant: NativeApproximant
    f_ref: float = Field(gt=0, strict=True)


class _Prior(_Section):
    M_c: tuple[StrictFloat, StrictFloat]
    q_min: float = Field(gt=0, lt=1, strict=True)
    a_max: float = Field(gt=0, le=1, strict=True)
    d_L: tuple[StrictFloat, StrictFloat]
    t_c: tuple[StrictFloat, StrictFloat]
    lambda_max: float | None = Field(default=None, gt=0, strict=True)
    ra: float | None = Field(default=None, ge=0, lt=2 * math.pi, strict=True)
    dec: float | None = Field(
        default=None, ge=-math.pi / 2, le=math.pi / 2, strict=True
    )


class _Stage(_Section):
    live: int = Field(strict=True, ge=5, lt=2**31)
    delete: int = Field(strict=True, ge=1, le=65535)
    steps: int = Field(strict=True, ge=1, le=2**24)

    @model_validator(mode="after")
    def _sizes(self):
        survivors = self.live - self.delete
        if survivors < 4 or survivors % 2:
            raise ValueError("live - delete must be even and at least four")
        if self.delete * self.steps >= 2**31:
            raise ValueError("delete * steps exceeds the native stage limit")
        return self


_CPU_OPTIONS = (
    "native_search",
    "overlap_cpu_setup",
    "overlap_initial_compile",
    "shared_initial_shape",
    "reuse_bin_geometry",
    "compiled_refit_delays",
    "fixed_export_batch",
)


_CUDA_OPTIONS = ("device_draws", "final_lookahead")


class _Options(_Section):
    final_edge_fit: bool = Field(default=False, strict=True)
    final_lookahead: bool = Field(default=False, strict=True)
    correction_tables: bool = Field(default=False, strict=True)
    fixed_prior_batch: bool = Field(default=False, strict=True)
    device_draws: bool = Field(default=False, strict=True)
    native_search: bool = Field(default=False, strict=True)
    overlap_cpu_setup: bool = Field(default=False, strict=True)
    overlap_initial_compile: bool = Field(default=False, strict=True)
    shared_initial_shape: bool = Field(default=False, strict=True)
    reuse_bin_geometry: bool = Field(default=False, strict=True)
    compiled_refit_delays: bool = Field(default=False, strict=True)
    fixed_export_batch: bool = Field(default=False, strict=True)

    @model_validator(mode="after")
    def _pairs(self):
        if self.overlap_cpu_setup and not self.fixed_prior_batch:
            raise ValueError("overlap_cpu_setup requires fixed_prior_batch = true")
        if self.fixed_export_batch and self.final_edge_fit:
            raise ValueError("fixed_export_batch excludes final_edge_fit")
        if self.final_lookahead and not self.final_edge_fit:
            raise ValueError("final_lookahead requires final_edge_fit = true")
        return self

    def check_backend(self, backend: NativeBackend) -> None:
        """Refuse switches that the selected backend does not implement."""
        names = _CPU_OPTIONS if backend == "cuda" else _CUDA_OPTIONS
        wrong = [name for name in names if getattr(self, name)]
        if wrong:
            raise ValueError(
                f"sampler.options does not support {', '.join(wrong)} on {backend}"
            )


class _Sampler(_Section):
    type: LightningSamplerType
    backend: NativeBackend
    pilot: _Stage
    final: _Stage
    dlogz: float = Field(default=0.1, gt=0, strict=True)
    max_iter: int = Field(default=1000, gt=0, lt=2**31, strict=True)
    chunk_size: Annotated[int, Field(gt=0, strict=True)] | Literal["all"] = 128
    options: _Options = Field(default_factory=_Options)


class _Output(_Section):
    dir: Path


class AlignedConfig(_Section):
    """TOML settings for one aligned-spin analysis."""

    seed: int = Field(strict=True, ge=0, lt=2**32 - 2001)
    data: Annotated[_Band | _OpenData | _FileData, Field(discriminator="type")]
    waveform: _Waveform
    prior: _Prior
    sampler: _Sampler
    output: _Output

    @model_validator(mode="after")
    def _consistent(self):
        names = self.data.detectors
        allowed = native_detector_names()
        unsupported = [d for d in names if d not in allowed]
        if unsupported:
            raise ValueError(
                f"Unsupported native detector(s) {unsupported}. Supported sites: {allowed}"
            )
        if len(set(names)) != len(names):
            raise ValueError("data.detectors must contain distinct sites")
        if len(names) not in NATIVE_NETWORK_SIZES[self.sampler.backend]:
            raise ValueError(
                f"Invalid number of detectors for {self.sampler.backend}: {len(names)}. "
                f"Supported networks: {native_network_options()}."
            )
        if self.sampler.pilot.live < 8:
            raise ValueError(
                "The pilot needs at least eight live points for dense refits"
            )
        p = self.prior
        for key, bounds in (("M_c", p.M_c), ("d_L", p.d_L), ("t_c", p.t_c)):
            if not bounds[0] < bounds[1] or (key != "t_c" and bounds[0] <= 0):
                raise ValueError(f"Invalid prior.{key} bounds")
        tidal = self.waveform.approximant == "IMRPhenomD_NRTidalv2"
        if any((value is not None) != tidal for value in (p.ra, p.dec, p.lambda_max)):
            raise ValueError(
                "Set prior.ra, dec and lambda_max together for IMRPhenomD_NRTidalv2 only"
            )
        if tidal and p.q_min > 0.9:
            raise ValueError("The tidal search needs prior.q_min <= 0.9")
        options = self.sampler.options
        options.check_backend(self.sampler.backend)
        if options.final_edge_fit and (tidal or len(names) != 2):
            raise ValueError(
                "sampler.options.final_edge_fit requires IMRPhenomD and two detectors"
            )
        chunk = self.sampler.chunk_size
        if chunk == "all":
            if self.sampler.backend != "cuda":
                raise ValueError('sampler.chunk_size = "all" requires backend = "cuda"')
            chunk = 1
        for stage in (self.sampler.pilot, self.sampler.final):
            if stage.delete % chunk or (4 * stage.live) % chunk:
                raise ValueError(
                    "sampler.chunk_size must divide delete and 4 * live in both stages"
                )
        lives = (self.sampler.pilot.live, self.sampler.final.live)
        if options.shared_initial_shape and (
            max(lives) > 65536 or max(lives) > 2 * min(lives)
        ):
            raise ValueError(
                "sampler.options.shared_initial_shape requires at most 65536 live points "
                "and stages whose live points differ by at most a factor of two"
            )
        if options.final_edge_fit:
            final = self.sampler.final
            check_schedule(
                final.live,
                final.delete,
                final.steps,
                self.sampler.max_iter,
                cuda=self.sampler.backend == "cuda",
            )
            if self.sampler.backend == "cuda":
                for key, (low, high) in (("M_c", p.M_c), ("d_L", p.d_L)):
                    if not has_single_precision_interior(low, high):
                        raise ValueError(
                            f"prior.{key} is too narrow for final_edge_fit on cuda"
                        )
        if isinstance(self.data, _OpenData | _FileData):
            if self.data.f_min >= self.data.f_max:
                raise ValueError("Require data.f_min < data.f_max")
            if self.data.earth_rotation or self.data.finite_arm_length:
                raise ValueError(
                    "The native backends do not support earth_rotation or finite_arm_length"
                )
        if isinstance(self.data, _OpenData):
            if self.data.psd_duration < self.data.duration:
                raise ValueError("Require data.psd_duration >= data.duration")
            self.check_epoch(
                self.data.duration - self.data.post_trigger_duration, self.data.duration
            )
        return self

    @property
    def identity_calibration(self) -> bool:
        """Whether the strain calibration is treated as exact."""
        return not isinstance(self.data, _Band) and self.data.calibration == "identity"

    def check_epoch(self, offset: float, duration: float) -> None:
        """Check that the requested time prior fits inside the data segment."""
        lo, hi = self.prior.t_c
        if not (0 < offset < duration and 0 <= offset + lo < offset + hi <= duration):
            raise ValueError("Trigger and prior.t_c must lie inside the data segment")


def _load_band(path: Path, names: Sequence[str]):
    fields = ("f", "mu_A", "mu_phi", "sigma_A", "sigma_phi")
    keys = {"grid"} | {f"{d}_{k}" for d in names for k in ("strain", "psd", *fields)}
    try:
        with np.load(path, allow_pickle=False) as archive:
            diff = keys.symmetric_difference(archive.files)
            if diff or len(archive.files) != len(keys):
                raise ValueError(
                    f"Check missing, extra or duplicate arrays: {sorted(diff)}"
                )
            return (
                archive["grid"],
                {d: archive[f"{d}_strain"] for d in names},
                {d: archive[f"{d}_psd"] for d in names},
                {d: {k: archive[f"{d}_{k}"] for k in fields} for d in names},
            )
    except (OSError, ValueError, BadZipFile, TypeError, EOFError) as exc:
        raise ValueError(f"Cannot read conditioned data from {path}: {exc}") from exc


def _identity_calibration(f_min: float, f_max: float) -> dict[str, np.ndarray]:
    n = CALIBRATION_NODES
    return {
        "f": np.geomspace(f_min, f_max, n),
        **{k: np.zeros(n) for k in ("mu_A", "mu_phi")},
        **{k: np.full(n, _IDENTITY_WIDTH) for k in ("sigma_A", "sigma_phi")},
    }


def _standard_data(cfg: _OpenData | _FileData):
    """Load data through Jim's standard readers and keep the analysis band."""
    from jimgw.cli._data import build_data, read_psd

    if isinstance(cfg, _FileData):
        # Loading a detector extends its PSD at constant value beyond the file.
        for name in cfg.detectors:
            source = read_psd(cfg, name)
            assert source is not None
            check_coverage(
                np.asarray(source.frequencies), cfg.f_min, cfg.f_max, f"{name} PSD"
            )
    detectors = build_data(cfg, cfg.f_min, cfg.f_max)
    start = float(detectors[0].data.start_time)
    f = np.asarray(detectors[0].data.frequencies, dtype=float)
    if f[-1] < cfg.f_max:
        raise ValueError("data.f_max exceeds the available frequency range")
    mask = (f >= cfg.f_min) & (f <= cfg.f_max)
    files = cfg.calibration_files if isinstance(cfg, _FileData) else None
    strain, psd, cal = {}, {}, {}
    for det in detectors:
        name = det.name
        if det.data.start_time != start or not np.array_equal(f, det.data.frequencies):
            raise ValueError(f"Inconsistent start time or frequencies for {name}")
        strain[name] = np.asarray(det.data.fd, dtype=complex)[mask]
        psd[name] = np.asarray(
            det.psd.interpolate(det.data.frequencies).values, dtype=float
        )[mask]
        if files is None:
            cal[name] = _identity_calibration(cfg.f_min, cfg.f_max)
        else:
            assert isinstance(cfg, _FileData)
            assert cfg.calibration_correction is not None
            cal[name] = read_envelope(
                files[name],
                cfg.f_min,
                cfg.f_max,
                cfg.calibration_correction,
                min_width=_IDENTITY_WIDTH,
            )
    return start, f[mask], strain, psd, cal


def prepare(cfg: AlignedConfig, base: Path):
    """Read and validate the event before compiling any native code."""
    from jimgw.core.single_event.aligned.likelihood import calibration_curve

    data = cfg.data
    if isinstance(data, _Band):
        start = data.start_time
        f, strain, psd, cal = _load_band(base / data.path, data.detectors)
    else:
        if isinstance(data, _FileData):
            data = data.resolve(base)
        start, f, strain, psd, cal = _standard_data(data)
    if (
        f.ndim != 1
        or len(f) < 2
        or f.dtype != np.float64
        or not np.isfinite(f).all()
        or f[0] <= 0
    ):
        raise ValueError("grid must be a positive finite float64 frequency vector")
    df = float(f[1] - f[0])
    if df <= 0 or not np.allclose(np.diff(f), df, rtol=1e-10, atol=0.0):
        raise ValueError("grid must be uniformly spaced and increasing")
    cfg.check_epoch(data.trigger_time - start, 1 / df)
    usable = (
        f <= 1024 if cfg.prior.lambda_max is not None else np.ones(f.size, dtype=bool)
    )
    if usable.sum() < 2:
        raise ValueError("Insufficient bins for the tidal search below 1024 Hz")
    for d in data.detectors:
        h, n = strain[d], psd[d]
        if h.shape != f.shape or h.dtype != np.complex128 or not np.isfinite(h).all():
            raise ValueError(f"{d}_strain must be finite complex128 on grid")
        if (
            n.shape != f.shape
            or n.dtype != np.float64
            or not (n > 0).all()
            or not np.isfinite(n[usable]).any()
            or np.any(np.isfinite(n[:-1]) & ~np.isfinite(n[1:]))
        ):
            raise ValueError(
                f"{d}_psd must be positive float64 with only a low-frequency infinity mask"
            )
        if any(v.shape != (10,) or v.dtype.kind != "f" for v in cal[d].values()):
            raise ValueError(
                f"{d} calibration arrays must each have ten floating-point entries"
            )
        low, high = _WIDTH_RANGE
        widths = (cal[d]["sigma_A"], cal[d]["sigma_phi"])
        if not all(((w >= low) & (w <= high)).all() for w in widths):
            raise ValueError(
                f"{d} calibration standard deviations must be from {low:g} to {high:g}"
            )
        calibration_curve(f, cal[d])
    p = cfg.prior
    settings = {
        "waveform": cfg.waveform.approximant,
        "detectors": data.detectors,
        "gps": data.trigger_time,
        "start": start,
        "phase_c": 0.0,
        "f_ref": cfg.waveform.f_ref,
        "df": df,
        "calibration": cal,
        "bounds": p.model_dump(exclude={"lambda_max", "ra", "dec"}, mode="json"),
        "truth": {} if p.lambda_max is None else {"ra": p.ra, "dec": p.dec},
        "lambda_max": p.lambda_max,
    }
    return settings, f, strain, psd


def _sample(cfg: AlignedConfig, band, directory):
    import jax

    try:
        from ripplegw.waveforms.cbc import native as waveform
    except ImportError as exc:
        raise ImportError(
            "Install ripple with native aligned waveform support before running this sampler."
        ) from exc

    from jimgw.core.single_event import fused
    from jimgw.core.single_event.aligned import edge_stage, native, staged
    from jimgw.core.single_event.native_cache import NativeCache

    opt = cfg.sampler
    backend = opt.backend
    device = jax.devices()[0]
    expected = "gpu" if backend == "cuda" else "cpu"
    if device.platform != expected:
        raise ValueError(
            f"Requested {backend}, but JAX selected {device.platform}. Set JAX_PLATFORMS={backend} and check the installation."
        )
    arch = (
        str(device.compute_capability).replace(".", "") if backend == "cuda" else None
    )
    logger.info("Preparing native %s kernels for %s", backend, device.device_kind)
    cache = NativeCache()
    switches = opt.options.model_dump()
    tables = switches.pop("correction_tables")
    builder = cache
    if backend == "cpu" and switches["final_edge_fit"]:
        builder = edge_stage.StageAdapter(cache)
    start = perf_counter()
    lib = fused.compile_native(
        directory, backend, architecture=arch, waveform=True, fast=True, cache=builder
    )
    bindings = {
        "bin_kernel": fused.register_bins(lib, backend, project=True),
        "waveform_kernel": waveform.register(lib, backend),
        "density_kernels": native.register(lib, backend),
        "walk_kernel": native.register_walk(lib, backend, stage=True),
        "exact_kernel": native.register_exact(lib, backend),
    }
    if tables:
        bindings["correction_kernel"] = native.register_exact(
            lib, backend, precompute_powers=True, compact=backend == "cpu"
        )
    build = perf_counter() - start
    logger.info("Native library cache: %s", cache.status)
    logger.info("Running search, pilots, final sampling and dense reweighting")
    result = staged.run(
        *band,
        seed=cfg.seed,
        pilot=staged.Schedule(**opt.pilot.model_dump()),
        final=staged.Schedule(**opt.final.model_dump()),
        chunk_size=None if opt.chunk_size == "all" else opt.chunk_size,
        dlogz=opt.dlogz,
        max_iter=opt.max_iter,
        binned_reweight=True,
        fixed_geometry=True,
        banded=True,
        **switches,
        **bindings,
    )
    jax.effects_barrier()
    return result, build, device.device_kind, cache.status


def _write_results(
    out: Path, cfg: AlignedConfig, band, result, build, device, cache_status
):
    from jimgw.core.single_event.aligned.likelihood import intervals

    correction = result.correction
    if correction is None:
        raise ValueError("Missing dense correction")
    settings, f, _, _ = band
    names = list(intervals(settings))
    stages = [
        {
            "seed": stage.seed,
            "schedule": asdict(stage.schedule),
            "bins": stage.bins,
            "sampler_compile_s": stage.compile_seconds,
            "sampling_s": stage.execute_seconds,
            "refit_s": stage.refit_seconds,
            "wall_s": stage.wall_seconds,
        }
        for stage in result.stages
    ]
    summary = {
        "data_source": cfg.data.type,
        "calibration": "identity" if cfg.identity_calibration else "from file",
        "trigger_time": cfg.data.trigger_time,
        "device": device,
        "backend": cfg.sampler.backend,
        "detectors": cfg.data.detectors,
        "waveform": cfg.waveform.approximant,
        "seed": cfg.seed,
        "options": cfg.sampler.options.model_dump(),
        "parameters": names,
        "start_time": settings["start"],
        "df": settings["df"],
        "f_min": float(f[0]),
        "f_max": float(f[-1]),
        "dense_draws": int(correction.count.sum()),
        "distinct_draws": len(correction.points),
        "log_evidence": float(correction.log_evidence),
        "log_evidence_error": float(correction.error),
        "ess_fraction": float(correction.ess_fraction),
        "stages": stages,
        "native_cache": cache_status,
        "timing": {
            "native_build_s": build,
            "search_s": result.search_seconds,
            "sampling_s": sum(stage.execute_seconds for stage in result.stages),
            "correction_s": result.correction_seconds,
            "analysis_including_correction_s": result.total_seconds,
        },
        "invalid_calibration": "phase-only",
    }
    payload = json.dumps(summary, indent=2, allow_nan=False)
    np.savez(out / "posterior.npz", **asdict(correction), parameters=np.array(names))
    (out / "summary.json").write_text(payload + "\n")
    logger.info(
        "Corrected log evidence %.4f +/- %.4f, ESS retained %.2f%%",
        correction.log_evidence,
        correction.error,
        100 * correction.ess_fraction,
    )


def run_aligned(cfg: AlignedConfig, config: Path, text: bytes, *, check: bool) -> str:
    """Check local data or run the fast sampler and save corrected draws.

    Args:
        cfg: Validated settings.
        config: Path of the configuration file, which relative paths refer to.
        text: Content of the configuration file from which cfg was read.
        check: Whether to stop after the input checks.

    Returns:
        A message for the user.
    """
    base = config.absolute().parent
    dest = base / cfg.output.dir
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(
            f"Output directory already exists: {dest}. Choose a new output.dir."
        )
    label = (
        f"{cfg.sampler.type} with {cfg.waveform.approximant} "
        f"on {', '.join(cfg.data.detectors)} ({cfg.sampler.backend})"
    )
    if isinstance(cfg.data, _OpenData):
        label += " using GWOSC with identity calibration"
        if check:
            return f"Valid configuration for {label}. No data downloaded."
    import jax

    jax.config.update("jax_enable_x64", True)
    logger.info("%s", label)
    if not check and cfg.identity_calibration:
        logger.info("Using identity calibration without calibration uncertainty")
    band = prepare(cfg, base)
    if check:
        return (
            f"Validated {label}, {len(band[1])} frequency bins. No sampling performed."
        )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        folder = Path(tmp)
        output = folder / "results"
        output.mkdir()
        (output / "config.toml").write_bytes(text)
        result, build, device, cache_status = _sample(cfg, band, folder)
        _write_results(output, cfg, band, result, build, device, cache_status)
        try:
            # Claim the name first, because a rename replaces an empty directory.
            dest.mkdir()
        except FileExistsError as exc:
            raise FileExistsError(
                f"Output directory appeared during the run: {dest}"
            ) from exc
        try:
            output.rename(dest)
        except OSError:
            with suppress(OSError):
                dest.rmdir()
            raise
    return f"Saved summary.json, posterior.npz and config.toml in {dest}"
