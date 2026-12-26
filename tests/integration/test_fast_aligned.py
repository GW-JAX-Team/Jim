"""Unit and integration checks for fast fp32 walks and fused fp64 exact likelihood."""

import ctypes
import subprocess
from pathlib import Path

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)


for _module in ("aligned", "native"):
    pytest.importorskip(
        f"ripplegw.waveforms.cbc.{_module}",
        reason="Install ripple with aligned waveform support to test the fast sampler.",
        exc_type=ModuleNotFoundError,
    )

from ripplegw.waveforms.cbc import native as ripple_native

from jimgw.core.single_event import fused
from jimgw.core.single_event.aligned import (
    binning,
    coordinates,
    likelihood,
    native,
    proposals,
    staged,
)

BACKEND = "cuda" if jax.default_backend() == "gpu" else "cpu"


def _detector_band(*, tidal=False, sites=2, offset=2.0):
    if tidal:
        f = np.arange(30.0, 512.0, 0.5, dtype=np.float64)
        df = 0.5
        nodes = np.geomspace(20.0, 2048.0, 10)
    else:
        f = np.arange(20.0, 512.0, 0.25, dtype=np.float64)
        df = 0.25
        nodes = np.geomspace(20.0, 1024.0, 10)

    def make_cal(seed):
        rng = np.random.default_rng(seed)
        return {
            "f": nodes,
            "mu_A": rng.normal(0.0, 0.01, 10),
            "mu_phi": rng.normal(0.0, 0.01, 10),
            "sigma_A": np.full(10, 0.02),
            "sigma_phi": np.full(10, 0.02),
        }

    names = ["H1", "L1", "V1"][:sites]
    settings = {
        "detectors": names,
        "calibration": {d: make_cal(i) for i, d in enumerate(names, 1)},
        "gps": 1126259462.4,
        "start": 1126259462.4 - offset,
        "waveform": "IMRPhenomD_NRTidalv2" if tidal else "IMRPhenomD",
        "f_ref": 30.0 if tidal else 20.0,
        "phase_c": 0.0,
        "df": df,
        "truth": {"ra": 3.44616, "dec": -0.408084},
        "lambda_max": 3000.0 if tidal else None,
        "bounds": {
            "M_c": [1.196, 1.199] if tidal else [27.0, 32.0],
            "q_min": 0.5 if tidal else 0.3,
            "a_max": 0.05 if tidal else 0.8,
            "d_L": [20.0, 100.0] if tidal else [200.0, 1000.0],
            "t_c": [-0.1, 0.1],
        },
    }
    psd_val = np.full_like(f, 1e-46 if tidal else 1e-45)
    psd = {d: psd_val.copy() for d in names}
    psd["H1"][0] = np.inf

    # Inject a clean signal so log-likelihoods are realistic O(100-200).
    base_data = {d: np.zeros_like(f, dtype=np.complex128) for d in names}
    tmp_model = likelihood.from_band(settings, f, base_data, psd, fixed_geometry=True)
    if tidal:
        truth = np.array(
            [1.1975, 0.85, 0.01, -0.01, 45.0, 2.4, 0.7, 0.01, 350.0, 500.0]
        )
    else:
        truth = np.array([29.5, 0.8, 0.1, -0.1, 500.0, 0.8, 1.1, 0.01, 1.9, -0.7])
    signals = tmp_model.band.project(tmp_model.point(truth), tmp_model.band.grid)
    data = {d: np.asarray(h) for d, h in zip(names, signals, strict=True)}
    return settings, f, data, psd, truth


@pytest.mark.skipif(BACKEND != "cpu", reason="CPU table decoder")
def test_cpu_clamped_basis(tmp_path):
    """The actual decoded cubic basis must sum to one up to and past the last node."""
    p = tmp_path
    src = Path(fused.__file__).parent
    (p / "ripple_coefficients.inc").write_text(ripple_native.coefficient_source())
    (p / "ripple_fast_tables.inc").write_text(ripple_native.fast_table_source())
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-fPIC",
            "-shared",
            "-DJIM_FAST_WALKS",
            "-DRIPPLE_ALIGNED",
            "-I" + str(p),
            "-I" + str(src),
            "-I" + str(Path(ripple_native.__file__).parent),
            "-I" + jax.ffi.include_dir(),
            str(Path(__file__).with_name("clamped_basis.cc")),
            "-o",
            str(p / "endpoint.so"),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(p / "endpoint.so"))
    lib.decode.argtypes = [ctypes.c_void_p] * 2
    lib.decode.restype = ctypes.c_float
    s = {
        "gps": 2.0,
        "start": 0.0,
        "detectors": ["H1", "L1"],
        "calibration": {d: {"f": np.geomspace(20, 100, 10)} for d in ["H1", "L1"]},
    }
    for f in (99, 100, 101):
        meta = (
            np.full(3, 1e-22),
            np.zeros(3),
            np.ones(2),
            [np.ones((2, 4))] * 2,
            [np.ones((2, 3))] * 2,
            [np.log([22.0, f])] * 2,
        )
        grid, data = map(
            np.ascontiguousarray,
            native._fast_pack(np.array([20.0, 50.0, 160.0]), meta, s),
        )
        assert lib.decode(grid.ctypes.data, data.ctypes.data) == pytest.approx(
            1.0, abs=1e-7, rel=0
        )


@pytest.fixture(scope="module")
def fast_lib(tmp_path_factory):
    """Compile the fast native shared library once per module."""
    out = tmp_path_factory.mktemp("fast_" + BACKEND)
    arch = (
        str(jax.devices()[0].compute_capability).replace(".", "")
        if BACKEND == "cuda"
        else None
    )
    path = fused.compile_native(
        out, BACKEND, architecture=arch, waveform=True, fast=True
    )
    assert Path(path).exists()
    return path


@pytest.mark.parametrize("tidal", [False, True])
def test_exact_likelihood_matches_jax(fast_lib, tidal):
    """Check fused fp64 exact likelihood matches JAX fp64 on BBH and BNS."""
    settings, f, data, psd, truth = _detector_band(tidal=tidal)
    model = likelihood.from_band(settings, f, data, psd, fixed_geometry=True)
    exact_target = native.register_exact(fast_lib, BACKEND)
    exact_fn = native.exact_likelihood(model, exact_target, phase_fallback=True)

    rng = np.random.default_rng(42 + int(tidal))
    lo, hi = model.bounds.T
    pts = np.vstack([truth, lo + (hi - lo) * rng.uniform(0.15, 0.85, size=(7, 10))])

    native_scores = np.asarray(exact_fn(pts))
    jax_scores = np.array(
        [float(model.calibration(model.point(x)).phase_fallback()) for x in pts]
    )
    assert np.all(np.isfinite(native_scores))
    max_diff = float(np.max(np.abs(native_scores - jax_scores)))
    assert max_diff < 1e-8, (
        f"max_diff={max_diff}, native={native_scores}, jax={jax_scores}"
    )


def test_exact_reuses_program_across_events(fast_lib):
    """Same layout and target can reuse code, even when the strain changes."""
    settings, f, data, psd, truth = _detector_band()
    quiet = {name: np.zeros_like(h) for name, h in data.items()}
    first = likelihood.from_band(settings, f, data, psd, fixed_geometry=True)
    second = likelihood.from_band(settings, f, quiet, psd, fixed_geometry=True)
    target = native.register_exact(fast_lib, BACKEND)
    other_target = native.register_exact(fast_lib, BACKEND)
    points = truth[None, :]

    original = native.exact_likelihood(first, target)
    changed = native.exact_likelihood(second, target)
    fresh = native.exact_likelihood(second, other_target)
    score = np.asarray(original(points))
    expected = np.asarray(fresh(points))
    assert score.dtype == expected.dtype == np.float64
    assert np.isfinite([score, expected]).all()
    assert score[0] != expected[0]
    with jax.no_tracing():
        np.testing.assert_array_equal(changed(points), expected)
        np.testing.assert_array_equal(original(points), score)

    for fn, handler in ((changed, target), (fresh, other_target)):
        lowered = fn.lower(points)
        assert handler in lowered.as_text()
        np.testing.assert_array_equal(lowered.compile()(points), expected)
    pair = np.repeat(points, 2, axis=0)
    np.testing.assert_array_equal(changed(pair), np.repeat(expected, 2))
    for bad in (truth, pair[:, :-1], pair[:0]):
        with pytest.raises(ValueError, match="physical coordinate array"):
            changed(bad)


def test_exact_strict_invalid_shift(fast_lib):
    """Distinguish a failed strict expansion from explicit phase fallback."""
    settings, f, data, psd, truth = _detector_band(tidal=True)
    model = likelihood.from_band(settings, f, data, psd, fixed_geometry=True)
    target = native.register_exact(fast_lib, BACKEND)
    truth[4], truth[7] = 20.1, 0.05
    assert np.isnan(model.log_likelihood(truth))
    strict = native.exact_likelihood(model, target)
    assert np.isnan(strict(truth[None, :])[0])
    fallback = native.exact_likelihood(model, target, phase_fallback=True)
    expected = model.calibration(model.point(truth)).phase_fallback()
    assert np.isfinite(expected)
    with jax.no_tracing():
        np.testing.assert_allclose(
            fallback(truth[None, :]), expected, rtol=0, atol=1e-8
        )
        assert np.isnan(np.asarray(strict(truth[None, :]))[0])
    model.settings["waveform"] = "IMRPhenomD"
    with pytest.raises(ValueError, match="waveform"):
        native.exact_likelihood(model, target)


@pytest.mark.parametrize(("tidal", "sites"), [(False, 2), (True, 2), (True, 3)])
def test_fast_walk_and_stage(fast_lib, tidal, sites, monkeypatch):
    """Check fast native walk scoring and end-to-end staged.run convergence."""
    settings, f, data, psd, truth = _detector_band(tidal=tidal, sites=sites)
    wf_target = ripple_native.register(fast_lib, BACKEND)
    bin_target = fused.register_bins(fast_lib, BACKEND, project=True)
    density_targets = native.register(fast_lib, BACKEND)
    walk_target = native.register_walk(fast_lib, BACKEND, stage=False)
    stage_target = native.register_walk(fast_lib, BACKEND, stage=True)
    exact_target = native.register_exact(fast_lib, BACKEND)

    model = likelihood.from_band(
        settings, f, data, psd, waveform_kernel=wf_target, fixed_geometry=True
    )
    fid = staged.point_fiducial(model, truth)
    walk_tables = []
    fast_tables = []
    _edges, score_fn = binning.pilot_tables(
        model,
        fid,
        phase_fallback=True,
        bin_kernel=bin_target,
        density_kernels=density_targets,
        walk_tables=walk_tables,
        waveform_kernel=wf_target,
        fast_tables=fast_tables,
    )
    assert score_fn is not None
    assert len(fast_tables) == 1

    chart, bounds = proposals.sampling_chart(model, fid.intrinsic["M_c"])
    if not tidal:
        chart, bounds = coordinates.detector_chart(chart, bounds)

    walk = native.prepare_walk(
        walk_target,
        4,
        chart,
        bounds,
        *walk_tables,
        banded=True,
        fast_meta=fast_tables[0],
    )
    assert walk.banded

    def zero(points):
        return lambda _: (
            np.zeros_like(points),
            np.ones_like(points[:, :1]),
            np.zeros_like(points),
            np.ones_like(points),
        )

    # Check single-step proposal evaluation agrees with fp64 binned density.
    rng = np.random.default_rng(123 + int(tidal))
    lo, hi = np.asarray(bounds, dtype=float).T
    width = hi - lo
    vol = float(np.log(width).sum())
    c_truth = np.asarray(chart.forward(jax.numpy.asarray(truth)), dtype=np.float64)
    u_truth = (c_truth - lo) / width
    u0 = np.clip(
        u_truth[None, :] + rng.uniform(-0.02, 0.02, size=(8, 10)), 1e-4, 1.0 - 1e-4
    ).astype(np.float32)
    u0[0] = u_truth.astype(np.float32)

    # Send the same points through different physical support tables. A
    # fresh direct evaluation provides the reference for each set of bounds.
    narrow = walk._replace(config=walk.config.at[9].set(truth[4] / 2))
    expected = [np.asarray(w.initial_scores(u0)) for w in (walk, narrow)]
    assert np.isfinite(expected[0][0]) and np.isneginf(expected[1][0])
    np.testing.assert_array_equal(walk.initial_program(4)(u0), expected[0])
    with jax.no_tracing():
        np.testing.assert_array_equal(narrow.initial_program(4)(u0), expected[1])
        np.testing.assert_array_equal(walk.initial_program(4)(u0), expected[0])

    # Mismatched packed layout must fail before reading detector rows.
    corrupted = walk._replace(
        grid=walk.grid.at[-2, 3].set(1),
        data=jax.numpy.zeros(
            (sites, 12 * ((len(walk.grid) - 2) // 3) + 10, 4), dtype="f"
        ),
    )
    with pytest.raises(Exception, match="fast walk grid metadata"):
        jax.block_until_ready(
            corrupted.run(u0, np.zeros(8, dtype="f"), np.float32(0), zero(u0), True)
        )

    def run_stage(tables):
        stage = tables._replace(target=stage_target).stage(8, 2, 1, 0.1, False)
        result = stage(
            jax.random.key(42), u0, np.zeros(8, dtype="f"), None, np.ones(1, dtype="f")
        )
        jax.block_until_ready(result)

    run_stage(walk)
    with pytest.raises(Exception, match="fast stage grid metadata"):
        run_stage(walk._replace(grid=walk.grid.at[-1, 1].set(0)))
    run_stage(walk)
    with pytest.raises(Exception, match="fast stage grid metadata"):
        run_stage(corrupted)

    # Check the native handlers directly, bypassing Python table preparation.
    for count in (1, 5 - sites):
        idx = np.arange(count) % sites
        # A two-site table cannot be padded to three, or vice versa.
        bad_tag = count != 1
        wrong_sites = walk._replace(
            data=walk.data[idx],
            sigma=walk.sigma[idx],
            config=jax.numpy.concatenate(
                [walk.config[:44], walk.config[44:].reshape(sites, 13)[idx].ravel()]
            ),
        )
        mismatch = "fast walk grid metadata" if bad_tag else "Inconsistent walk buffers"
        with pytest.raises(Exception, match=mismatch):
            jax.block_until_ready(
                wrong_sites.run(
                    u0, np.zeros(8, dtype="f"), np.float32(0), zero(u0), True
                )
            )
        mismatch = (
            "fast stage grid metadata"
            if bad_tag
            else "Inconsistent native stage buffers"
        )
        with pytest.raises(Exception, match=mismatch):
            run_stage(wrong_sites)
    if sites == 3:
        # Corrupt only Virgo's last metadata block, leaving the LIGO rows intact.
        row = -32 if walk.grid[-2, 3] else -10
        invalid = walk._replace(data=walk.data.at[2, row, 0].set(-1))
        with pytest.raises(Exception, match="fast walk grid metadata"):
            jax.block_until_ready(
                invalid.run(u0, np.zeros(8, dtype="f"), np.float32(0), zero(u0), True)
            )
        with pytest.raises(Exception, match="fast stage grid metadata"):
            run_stage(invalid)

    _pts, scores, acc, bad = walk.run(
        u0,
        np.full(8, -1e9, dtype=np.float32),
        np.float32(-1e9),
        zero(u0),
        trace=False,
    )
    assert not bool(bad)
    assert int(acc) > 0
    scores_np = np.asarray(scores, dtype=float)

    inverse = native.transform(chart, density_targets, with_beams=True)
    for i in range(8):
        _, lp, _ = inverse(lo + width * u0[i].astype(np.float64))
        assert (scores_np[i] > -1e8) == bool(np.isfinite(lp))
        if scores_np[i] > -1e8:
            c = lo + width * u0[i].astype(np.float64)
            x, lp, beams = inverse(c)
            ref = float(lp) + float(score_fn(x, beams)) + vol
            # fp32 waveform + per-bin midpoint spline tolerance vs fp64 integrated moments
            assert abs(scores_np[i] - ref) < max(0.5, 5e-3 * abs(ref)), (
                f"row {i}: fast={scores_np[i]} ref={ref}"
            )

    if tidal:
        edge = np.tile(u_truth, (10, 1)).astype("f")
        edge[:, 0] = [0, 1e-5, 1e-4, 5e-4, 0.5, 1 - 5e-4, 1 - 1e-4, 1 - 1e-5, 0.8, 1]
        _, values, accepted, bad = walk.run(
            edge,
            np.full(len(edge), -np.inf, dtype="f"),
            np.float32(-np.inf),
            zero(edge),
            True,
        )
        assert not bool(bad)
        expected = np.array([False] + [True] * 8 + [False])
        np.testing.assert_array_equal(np.isfinite(values), expected)
        np.testing.assert_array_equal(accepted, walk.steps * expected)

    # Intercept the actual sampler's initial draws and replay a zero move
    # with a separately registered replacement kernel at each fiducial.
    prepare = native.prepare_walk
    execute = staged._Execution.__call__
    seen = []

    def capture(*args, **kwargs):
        kernel = prepare(*args, **kwargs)
        seen.append(kernel._replace(target=walk_target, steps=1))
        return kernel

    def audit(self, name, fn, *args):
        result = execute(self, name, fn, *args)
        if name == "initial":
            pts = np.asarray(args[0])
            _, replay, _, bad = seen[-1].run(
                pts,
                np.full(len(pts), -np.inf, dtype="f"),
                np.float32(-np.inf),
                zero(pts),
                True,
            )
            assert not bool(bad)
            np.testing.assert_array_equal(result, replay)
        return result

    def unexpected_moments(*args, **kwargs):
        pytest.fail("Fast sampling constructed general calibration moments")

    monkeypatch.setattr(binning, "moments", unexpected_moments)
    monkeypatch.setattr(native, "prepare_walk", capture)
    monkeypatch.setattr(staged._Execution, "__call__", audit)
    # End-to-end staged.run using fast stage + fused exact likelihood.
    plan = staged.Schedule(24, 6, 8)
    result = staged.run(
        settings,
        f,
        data,
        psd,
        seed=5,
        pilot=plan,
        final=plan,
        dlogz=2.0,
        max_iter=300,
        binned_reweight=True,
        detector_frame=not tidal,
        fixed_geometry=True,
        bin_kernel=bin_target,
        waveform_kernel=wf_target,
        density_kernels=density_targets,
        walk_kernel=stage_target,
        exact_kernel=exact_target,
        banded=True,
    )
    assert result.exact_kernel == exact_target
    assert result.correction is not None
    assert np.isfinite(result.correction.log_evidence)
    assert result.correction.ess_fraction > 0.90
    assert len(seen) >= 2

    grid, meta = binning.fast_pilot(model, fid, wf_target)
    direct = native.prepare_walk(
        walk_target, 4, chart, bounds, grid, banded=True, fast_meta=meta
    )
    for new, old in zip(direct.buffers, walk.buffers, strict=True):
        assert new.dtype == old.dtype
        np.testing.assert_array_equal(new, old)
    with pytest.raises(ValueError, match="banded fast walk"):
        native.prepare_walk(walk_target, 4, chart, bounds, grid, fast_meta=meta)


@pytest.mark.parametrize("wide", ["sigma_A", "sigma_phi"])
def test_fast_walk_with_one_narrow_width(fast_lib, wide):
    """Keep the wide calibration term when the widths of the other are close to zero."""
    settings, f, data, psd, truth = _detector_band()
    for cal in settings["calibration"].values():
        cal["sigma_A"] = np.full(10, 1e-5)
        cal["sigma_phi"] = np.full(10, 1e-5)
        cal[wide] = np.full(10, 0.1)
    psd = {name: noise / 30 for name, noise in psd.items()}
    wf = ripple_native.register(fast_lib, BACKEND)
    density = native.register(fast_lib, BACKEND)
    model = likelihood.from_band(
        settings, f, data, psd, waveform_kernel=wf, fixed_geometry=True
    )
    fid = staged.point_fiducial(model, truth)
    chart, bounds = proposals.sampling_chart(model, fid.intrinsic["M_c"])
    chart, bounds = coordinates.detector_chart(chart, bounds)
    grid, meta = binning.fast_pilot(model, fid, wf)
    walk = native.prepare_walk(
        native.register_walk(fast_lib, BACKEND, stage=False),
        4,
        chart,
        bounds,
        grid,
        banded=True,
        fast_meta=meta,
    )
    lo, hi = np.asarray(bounds, dtype=float).T
    u = (np.asarray(chart.forward(jax.numpy.asarray(truth))) - lo) / (hi - lo)
    u = u[None].astype(np.float32)
    x, log_prior, _ = native.transform(chart, density, with_beams=True)(
        lo + (hi - lo) * u[0].astype(float)
    )
    exact = model.calibration(model.point(x))
    offset = float(log_prior) + float(np.log(hi - lo).sum())
    score = float(np.asarray(walk.initial_scores(u))[0]) - offset
    assert bool(exact.valid)
    assert abs(float(exact.correction)) > 1.0
    assert abs(score - float(exact.value)) < 0.1 * abs(float(exact.correction))


@pytest.mark.parametrize("edges", [64, 566, 1024])
def test_three_site_tables(edges):
    """Cover both compact and windowed grids, including the third arrival."""
    names = ["H1", "L1", "V1"]
    f = np.geomspace(20, 2000, edges)
    settings = {
        "gps": 2.0,
        "start": 0.0,
        "detectors": names,
        "calibration": {d: {"f": np.geomspace(20, 2000, 10)} for d in names},
    }
    meta = (
        np.full(edges, 1e-22),
        np.zeros(edges),
        np.array([2.0, 2.01, 1.98]),
        [np.full((edges - 1, 4), i) for i in [1, 2, 3]],
        [np.full((edges - 1, 3), i) for i in [4, 5, 6]],
        [np.log(f[:-1])] * 3,
    )
    grid, data = map(np.asarray, native._fast_pack(f, meta, settings))
    places = 32 * ((edges + 31) // 32)
    assert grid.shape == (3 * places + 2, 4)
    np.testing.assert_array_equal(grid[-1], np.float32([0, edges, -0.02, 3]))
    assert bool(grid[-2, 3]) == (edges > 64)
    assert data.shape[0] == 3
    np.testing.assert_array_equal(data[:, 0, 0], [1, 2, 3])
    np.testing.assert_array_equal(data[:, places, 0], [4, 5, 6])
    with pytest.raises(ValueError, match="detector"):
        native._fast_pack(f, (*meta[:2], meta[2][:2], *meta[3:]), settings)
    with pytest.raises(ValueError, match="detector"):
        native._fast_pack(f, (*meta[:3], meta[3][:2], *meta[4:]), settings)
    with pytest.raises(ValueError, match="detector"):
        native._fast_pack(f, meta, dict(settings, detectors=["H1", "L1", "L1"]))
    with pytest.raises(ValueError, match="edge grid"):
        native._fast_pack(np.geomspace(20, 2000, 1025), meta, settings)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("sampler_type", "tidal", "optimized"),
    [
        ("lightning", False, False),
        ("aligned", False, False),
        ("lightning", False, True),
        ("lightning", True, True),
    ],
)
def test_aligned_cli_posterior(tmp_path, sampler_type, tidal, optimized, monkeypatch):
    """Run a complete small event from TOML through the native sampler."""
    import json
    import tomllib

    import tomli_w
    from typer.testing import CliRunner

    from jimgw.cli import app

    settings, f, data, psd, _ = _detector_band(
        tidal=tidal, sites=3 if tidal else 2, offset=1.0
    )
    monkeypatch.setenv("JIM_NATIVE_CACHE_DIR", str(tmp_path / "cache"))
    builds = []
    run = subprocess.run

    def track(command, *args, **kwargs):
        if "-shared" in command and "-o" in command:
            builds.append(command)
        return run(command, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", track)
    config = tmp_path / "event.toml"
    runner = CliRunner()
    init = runner.invoke(
        app,
        ["--init", str(config), "--profile", f"aligned-{'bns' if tidal else 'bbh'}"],
    )
    assert init.exit_code == 0, init.output
    raw = tomllib.loads(config.read_text())
    raw["sampler"]["type"] = sampler_type
    raw["data"].update(trigger_time=settings["gps"], start_time=settings["start"])
    raw["prior"] = settings["bounds"]
    if tidal:
        raw["prior"].update(settings["truth"], lambda_max=settings["lambda_max"])
    raw["seed"] = 5
    stage = {"live": 24, "delete": 6, "steps": 8}
    raw["sampler"].update(
        backend=BACKEND, pilot=stage, final=stage, dlogz=2.0, max_iter=300, chunk_size=6
    )
    options = {"correction_tables", "fixed_prior_batch"} if optimized else set()
    if optimized and not tidal:
        options |= {"final_edge_fit"}
    if optimized and BACKEND == "cuda":
        options |= {"device_draws"} | (set() if tidal else {"final_lookahead"})
    elif optimized:
        options |= {
            "native_search",
            "overlap_cpu_setup",
            "overlap_initial_compile",
            "shared_initial_shape",
            "reuse_bin_geometry",
            "compiled_refit_delays",
        }
        options |= {"fixed_export_batch"} if tidal else set()
    raw["sampler"]["options"] = dict.fromkeys(sorted(options), True)
    config.write_text(tomli_w.dumps(raw))
    arrays = {"grid": f}
    for d in settings["detectors"]:
        arrays[d + "_strain"] = data[d]
        arrays[d + "_psd"] = psd[d]
        for k, v in settings["calibration"][d].items():
            arrays[d + "_" + k] = v
    np.savez(tmp_path / raw["data"]["path"], **arrays)
    response = runner.invoke(app, [str(config)], catch_exceptions=False)
    assert response.exit_code == 0, response.output
    out = tmp_path / raw["output"]["dir"]
    report = json.loads((out / "summary.json").read_text())
    assert report["backend"] == BACKEND
    assert report["dense_draws"] == 5000
    assert {name for name, value in report["options"].items() if value} == options
    assert [s["schedule"] for s in report["stages"]] == [stage] * (2 if tidal else 3)
    assert (out / "config.toml").read_bytes() == config.read_bytes()
    with np.load(out / "posterior.npz", allow_pickle=False) as rows:
        assert rows["count"].sum() == 5000
        assert rows["points"].shape == (report["distinct_draws"], 10)
        assert rows["parameters"].tolist() == report["parameters"]
        assert rows["weights"].sum() == pytest.approx(1.0)
        assert np.isfinite(rows["dense"]).all()
        assert rows["log_evidence"] == report["log_evidence"]
        assert rows["error"] == report["log_evidence_error"]
    again = runner.invoke(app, [str(config)])
    assert again.exit_code == 2 and "already exists" in again.output

    jax.clear_caches()
    raw["output"]["dir"] = "repeat"
    config.write_text(tomli_w.dumps(raw))
    repeat = runner.invoke(app, [str(config)], catch_exceptions=False)
    assert repeat.exit_code == 0, repeat.output
    other = tmp_path / "repeat"
    summary = json.loads((other / "summary.json").read_text())
    assert len(builds) == 1
    assert report["native_cache"] == "miss"
    assert summary["native_cache"] == "hit"
    with np.load(out / "posterior.npz") as a, np.load(other / "posterior.npz") as b:
        assert set(a.files) == set(b.files)
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])


def test_fast_three_site_prior():
    """Compare local prior packing and compact inputs without launching a walk."""
    from dataclasses import replace

    from jimgw.core.single_event.aligned import local_spline

    settings, f, data, psd, truth = _detector_band(tidal=True, sites=3)
    for i, detector in enumerate(settings["detectors"], 1):
        settings["calibration"][detector]["sigma_A"] *= i
    model = likelihood.from_band(settings, f, data, psd, fixed_geometry=True)
    band = model.band
    fid = staged.point_fiducial(model, truth)
    tables, summaries = [], []
    binning.pilot_tables(model, fid, walk_tables=tables, fast_tables=summaries)
    prior = local_spline.convert(tables[2], band.sigmas)[1]
    direct = local_spline.fast_prior(band)
    assert direct.shape == (3, 20, 10)
    np.testing.assert_array_equal(direct, prior.astype(np.float32))
    grid, meta = binning.fast_pilot(model, fid, None)
    a = native._fast_pack(grid, meta, settings)
    b = native._fast_pack(tables[0], summaries[0], settings)
    for new, old in zip(a, b, strict=True):
        np.testing.assert_array_equal(new, old)
    for sigmas in (
        band.sigmas[:-1],
        band.sigmas.at[20].set(0),
        band.sigmas.at[-1].set(np.nan),
    ):
        with pytest.raises(ValueError, match="ten-node"):
            local_spline.fast_prior(band._replace(sigmas=sigmas))
    with pytest.raises(ValueError, match="ten-node"):
        local_spline.fast_prior(
            band._replace(basis=(*band.basis[:2], band.basis[2][:, :-1]))
        )
    invalid = band._replace(weights=(band.weights[0].at[-1].set(0), *band.weights[1:]))
    with pytest.raises(ValueError, match="Invalid adaptive bin"):
        binning.fast_pilot(replace(model, band=invalid), fid, None)


@pytest.mark.parametrize("tidal", [False, True])
def test_fast_coordinates_across_events(tidal):
    """Match scalar transforms after changing the reference, sky and prior."""
    settings, f, data, psd, truth = _detector_band(tidal=tidal)
    changed = {
        **settings,
        "gps": settings["gps"] + 600.0,
        "start": settings["start"] + 600.0,
        "detectors": settings["detectors"][::-1],
        "truth": {"ra": 2.4, "dec": 0.1},
        "bounds": {**settings["bounds"], "d_L": [truth[4] / 2, truth[4] * 1.3]},
    }
    models, charts = [], []
    for config, mass in ((settings, truth[0]), (changed, truth[0] * 1.0001)):
        model = likelihood.from_band(config, f, data, psd, fixed_geometry=True)
        chart, bounds = proposals.sampling_chart(model, mass)
        if not tidal:
            chart, _ = coordinates.detector_chart(chart, bounds)
        models.append(model)
        charts.append(chart)

    x = jax.numpy.asarray(np.stack([truth, truth])).at[1, 4].multiply(1.5)
    c = jax.vmap(charts[0].forward)(x)
    expected = [jax.vmap(chart.inverse)(c) for chart in charts]
    priors = [jax.vmap(model.log_prior)(x) for model in models]
    assert expected[0][0][0, 4] != expected[1][0][0, 4]
    assert expected[0][0][0, 7] != expected[1][0][0, 7]
    assert priors[0][0] != priors[1][0]
    assert np.isfinite(priors[0]).all() and np.isneginf(priors[1][1])
    coordinates.batch_inverse(charts[0], c)
    models[0].batch_prior(x)
    for i in (1, 0):
        with jax.no_tracing():
            actual = coordinates.batch_inverse(charts[i], c)
            prior = models[i].batch_prior(x)
        for a, b in zip(actual, expected[i], strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-13, atol=1e-14)
        np.testing.assert_allclose(prior, priors[i], rtol=1e-13, atol=1e-14)


def test_single_precision_chart(tmp_path):
    """The single-precision chart accepts no point that the double chart rejects."""
    settings, f, data, psd, truth = _detector_band()
    model = likelihood.from_band(settings, f, data, psd, fixed_geometry=True)
    chart, bounds = coordinates.detector_chart(
        *proposals.sampling_chart(model, truth[0])
    )
    config = np.asarray(native._configuration(chart))
    source = tmp_path / "chart.cpp"
    source.write_text("""
#include <cmath>
#include <cstdint>
using namespace std;
#define LOCAL inline
#include "aligned_chart.h"
extern "C" void charts(const double* cfg, const double* c, const float* cf,
                       int64_t rows, double* x, float* xf) {
  const float gmst = float(fmod(cfg[25], 6.28318530717958647693));
  for (int64_t i = 0; i < rows; ++i, c += 11, cf += 11, x += 11, xf += 11) {
    const double span = chart_intrinsic(c, cfg, x);
    chart_response(c, cfg, 2, x, span, true, false);
    const float narrow = chart_intrinsic(cf, cfg, xf);
    chart_response(cf, cfg, 2, xf, narrow, gmst, true, false);
  }
}
""")
    library = tmp_path / "chart.so"
    include = Path(fused.__file__).parent
    subprocess.run(
        ["c++", "-O2", "-std=c++17", "-shared", "-fPIC", f"-I{include}"]
        + [str(source), "-o", str(library)],
        check=True,
    )
    charts = ctypes.CDLL(str(library)).charts

    low, high = np.asarray(bounds).T
    width = high - low

    def evaluate(u):
        # Form both sets of coordinates from the same single-precision proposal.
        u = u.astype(np.float32)
        wide = np.pad(low + width * u.astype(np.float64), ((0, 0), (0, 1)))
        c = low.astype(np.float32) + width.astype(np.float32) * u
        c = np.pad(c, ((0, 0), (0, 1)))
        x, xf = np.zeros_like(wide), np.zeros_like(c)
        charts(
            config.ctypes.data_as(ctypes.c_void_p),
            wide.ctypes.data_as(ctypes.c_void_p),
            c.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_int64(len(u)),
            x.ctypes.data_as(ctypes.c_void_p),
            xf.ctypes.data_as(ctypes.c_void_p),
        )
        return x, xf

    rng = np.random.default_rng(3)
    u = rng.uniform(size=(200_000, 10))
    x, xf = evaluate(u)
    inside, accepted = np.isfinite(x[:, 10]), np.isfinite(xf[:, 10])
    assert inside.sum() > 10_000
    assert not np.any(accepted & ~inside)
    # The margin may lose only points next to a bound.
    assert np.mean(inside & ~accepted) < 1e-3
    both = inside & accepted
    np.testing.assert_allclose(xf[both, 4], x[both, 4], rtol=1e-5, atol=0.0)
    np.testing.assert_allclose(xf[both, 10], x[both, 10], rtol=0.0, atol=0.02)

    # Random points rarely test the bounds, so place the distance next to each of them.
    for bound in settings["bounds"]["d_L"]:
        near = u.copy()
        target = bound * (1 + rng.uniform(-1e-6, 1e-6, len(u)))
        c = (low[4] + width[4] * u[:, 4]) * target / x[:, 4]
        near[:, 4] = (c - low[4]) / width[4]
        y, yf = evaluate(near[inside])
        assert np.any(np.isfinite(y[:, 10])) and np.any(np.isneginf(y[:, 10]))
        assert not np.any(np.isfinite(yf[:, 10]) & np.isneginf(y[:, 10]))


@pytest.mark.parametrize("tidal", [False, True])
def test_fast_repeat(fast_lib, tidal):
    """Reuse the library, rebuild every model and check the whole second call."""
    from dataclasses import fields

    from jax import monitoring

    band = _detector_band(tidal=tidal)[:4]
    plan = staged.Schedule(24, 6, 8)
    options = {
        "seed": 5,
        "pilot": plan,
        "final": plan,
        "chunk_size": 6,
        "dlogz": 2.0,
        "max_iter": 300,
        "binned_reweight": True,
        "detector_frame": not tidal,
        "fixed_geometry": True,
        "bin_kernel": fused.register_bins(fast_lib, BACKEND, project=True),
        "waveform_kernel": ripple_native.register(fast_lib, BACKEND),
        "density_kernels": native.register(fast_lib, BACKEND),
        "walk_kernel": native.register_walk(fast_lib, BACKEND, stage=True),
        "exact_kernel": native.register_exact(fast_lib, BACKEND),
        "banded": True,
    }
    events = []

    def record(event, start, end, **metadata):
        if event.startswith("/jax/core/compile/"):
            events.append((event.rsplit("/", 1)[-1], metadata.get("fun_name")))

    monitoring.register_event_time_span_listener(record)
    try:
        first = staged.run(*band, **options)
        jax.effects_barrier()
        assert any(kind == "backend_compile_duration" for kind, _ in events)
        events.clear()
        second = staged.run(*band, **options)
        jax.effects_barrier()
    finally:
        monitoring.unregister_event_time_span_listener(record)
    assert not events, events
    for a, b in zip(first.stages, second.stages, strict=True):
        assert a.refit_indices == b.refit_indices
        assert a.refit_scores == b.refit_scores
        np.testing.assert_array_equal(a.sampling_log_density, b.sampling_log_density)
        for key in fields(a.posterior):
            np.testing.assert_array_equal(
                getattr(a.posterior, key.name), getattr(b.posterior, key.name)
            )
    assert np.isfinite(first.correction.log_evidence)
    for key in fields(first.correction):
        np.testing.assert_array_equal(
            getattr(first.correction, key.name), getattr(second.correction, key.name)
        )
