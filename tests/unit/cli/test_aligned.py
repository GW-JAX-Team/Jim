"""User-facing checks for aligned configuration and file handling."""

import tomllib

import numpy as np
import pytest
import tomli_w
from typer.testing import CliRunner

from jimgw.cli import app


def template(folder, profile="aligned-bbh"):
    path = folder / "event.toml"
    response = CliRunner().invoke(app, ["--init", str(path), "--profile", profile])
    assert response.exit_code == 0, response.output
    return path, tomllib.loads(path.read_text())


def band(settings):
    nodes = np.geomspace(20, 1024, 10)
    f = np.arange(
        20.0, 80.0, 1.0 / 128 if len(settings["data"]["detectors"]) == 3 else 0.25
    )
    arrays = {"grid": f}
    for d in settings["data"]["detectors"]:
        arrays[d + "_strain"] = np.ones(f.size, dtype="complex128") * 1e-23
        arrays[d + "_psd"] = np.full(f.size, 1e-46)
        arrays[d + "_f"] = nodes
        for key in ("mu_A", "mu_phi", "sigma_A", "sigma_phi"):
            arrays[d + "_" + key] = np.full(10, 0.01)
    return arrays


@pytest.mark.parametrize(
    "profile", ["aligned-bbh", "aligned-bns", "aligned-gwosc", "aligned-file"]
)
def test_lightning_templates(tmp_path, profile):
    _, raw = template(tmp_path, profile)
    assert raw["sampler"]["type"] == "lightning"


@pytest.mark.parametrize("profile", ["aligned-bbh", "aligned-bns"])
def test_check_band(tmp_path, profile):
    path, raw = template(tmp_path, profile)
    data = band(raw)
    dest = tmp_path / raw["data"]["path"]
    np.savez(dest, **data)
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 0, result.output
    assert raw["waveform"]["approximant"] in result.output
    assert all(d in result.output for d in raw["data"]["detectors"])
    assert not (tmp_path / raw["output"]["dir"]).exists()
    data.pop("L1_psd")
    np.savez(dest, **data)
    failed = CliRunner().invoke(app, [str(path), "--check"])
    assert failed.exit_code == 2
    assert "L1_psd" in failed.output


@pytest.mark.parametrize("backend", ["cpu", "cuda"])
def test_reject_single_site(tmp_path, backend):
    path, raw = template(tmp_path)
    raw["sampler"]["backend"] = backend
    raw["data"]["detectors"] = ["H1"]
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert f"{backend} (2 or 3 detectors)" in result.output


CPU = {
    "correction_tables": True,
    "fixed_prior_batch": True,
    "native_search": True,
    "overlap_cpu_setup": True,
    "overlap_initial_compile": True,
    "shared_initial_shape": True,
    "reuse_bin_geometry": True,
    "compiled_refit_delays": True,
}
CUDA = {"correction_tables": True, "fixed_prior_batch": True, "device_draws": True}
SETUPS = [
    ("aligned-bbh", "cpu", {**CPU, "final_edge_fit": True}),
    ("aligned-bbh", "cuda", {**CUDA, "final_edge_fit": True}),
    (
        "aligned-bbh",
        "cuda",
        {**CUDA, "final_edge_fit": True, "final_lookahead": True},
    ),
    ("aligned-bns", "cpu", {**CPU, "fixed_export_batch": True}),
    ("aligned-bns", "cuda", CUDA),
]


def configure(raw, backend, options):
    raw["sampler"]["backend"] = backend
    raw["sampler"]["options"] = options
    if backend == "cuda":
        raw["sampler"]["chunk_size"] = "all"


@pytest.mark.parametrize(("profile", "backend", "options"), SETUPS)
def test_options_reach_sampler(tmp_path, monkeypatch, profile, backend, options):
    """Load each file and record what the staged sampler receives."""
    import jax
    from ripplegw.waveforms.cbc import native as waveform

    from jimgw.cli import _aligned
    from jimgw.core.single_event import fused
    from jimgw.core.single_event.aligned import edge_stage, native, staged

    path, raw = template(tmp_path, profile)
    configure(raw, backend, options)
    path.write_text(tomli_w.dumps(raw))
    np.savez(tmp_path / raw["data"]["path"], **band(raw))
    checked = CliRunner().invoke(app, [str(path), "--check"])
    assert checked.exit_code == 0, checked.output
    cfg = _aligned.AlignedConfig.model_validate(tomllib.loads(path.read_text()))
    seen = {}

    class Device:
        platform = "gpu" if backend == "cuda" else "cpu"
        device_kind = "test"
        compute_capability = "8.0"

    def build(*args, cache, **kwargs):
        seen["cache"] = cache
        return tmp_path / "library.so"

    def scorer(lib, target, **kwargs):
        return tuple(sorted(kwargs.items()))

    def record(*args, **kwargs):
        seen.update(kwargs)

    monkeypatch.setattr(jax, "devices", lambda: [Device()])
    monkeypatch.setattr(fused, "compile_native", build)
    monkeypatch.setattr(fused, "register_bins", scorer)
    monkeypatch.setattr(waveform, "register", scorer)
    monkeypatch.setattr(native, "register", scorer)
    monkeypatch.setattr(native, "register_walk", scorer)
    monkeypatch.setattr(native, "register_exact", scorer)
    monkeypatch.setattr(staged, "run", record)
    _aligned._sample(cfg, ({}, None, None, None), tmp_path)
    fields = set(_aligned._Options.model_fields) - {"correction_tables"}
    assert {name for name in fields if seen[name]} == set(options) - {
        "correction_tables"
    }
    assert dict(seen["correction_kernel"]) == {
        "precompute_powers": True,
        "compact": backend == "cpu",
    }
    assert seen["exact_kernel"] == ()
    assert seen["chunk_size"] == (None if backend == "cuda" else 128)
    edge = backend == "cpu" and "final_edge_fit" in options
    assert isinstance(seen["cache"], edge_stage.StageAdapter) is edge


def test_options_default_off(tmp_path):
    from jimgw.cli._aligned import AlignedConfig

    _, raw = template(tmp_path)
    cfg = AlignedConfig.model_validate(raw)
    assert not any(cfg.sampler.options.model_dump().values())
    assert cfg.sampler.chunk_size == 128


@pytest.mark.parametrize(
    ("profile", "backend", "options", "name"),
    [
        ("aligned-bns", "cuda", {"final_edge_fit": True}, "final_edge_fit"),
        ("aligned-bbh", "cpu", {"device_draws": True}, "device_draws"),
        ("aligned-bbh", "cuda", {"native_search": True}, "native_search"),
        ("aligned-bbh", "cpu", {"overlap_cpu_setup": True}, "fixed_prior_batch"),
        (
            "aligned-bbh",
            "cpu",
            {"fixed_export_batch": True, "final_edge_fit": True},
            "fixed_export_batch",
        ),
        ("aligned-bbh", "cuda", {"final_lookahead": True}, "final_edge_fit"),
        (
            "aligned-bbh",
            "cpu",
            {"final_edge_fit": True, "final_lookahead": True},
            "final_lookahead",
        ),
        ("aligned-bbh", "cpu", {"typo": True}, "typo"),
        ("aligned-bbh", "cpu", {"native_search": 1}, "native_search"),
    ],
)
def test_refused_options(tmp_path, profile, backend, options, name):
    path, raw = template(tmp_path, profile)
    configure(raw, backend, options)
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert name in result.output


@pytest.mark.parametrize(
    ("backend", "options", "section", "changes", "message"),
    [
        (
            "cpu",
            {"shared_initial_shape": True},
            "sampler",
            {"final": {"live": 4096, "delete": 512, "steps": 8}},
            "shared_initial_shape",
        ),
        (
            "cuda",
            {"final_edge_fit": True},
            "sampler",
            {"final": {"live": 4096, "delete": 2048, "steps": 1}, "max_iter": 128},
            "1024",
        ),
        (
            "cuda",
            {"final_edge_fit": True},
            "prior",
            {"M_c": [30.0, 30.000001]},
            "prior.M_c",
        ),
    ],
)
def test_check_refuses_what_the_run_refuses(
    tmp_path, backend, options, section, changes, message
):
    path, raw = template(tmp_path)
    configure(raw, backend, options)
    raw[section].update(changes)
    path.write_text(tomli_w.dumps(raw))
    np.savez(tmp_path / raw["data"]["path"], **band(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("fault", [False, True])
def test_saved_files(tmp_path, monkeypatch, fault):
    """Save the settings that were validated, and all files at once or none."""
    from pathlib import Path

    from jimgw.cli import _aligned

    path, raw = template(tmp_path)
    np.savez(tmp_path / raw["data"]["path"], **band(raw))
    original = path.read_bytes()
    dest = tmp_path / raw["output"]["dir"]
    prepare = _aligned.prepare

    def edit_during_check(*args):
        path.write_text("seed = 0")
        return prepare(*args)

    def write(out, *args):
        for name in ("posterior.npz", "summary.json"):
            (out / name).touch()

    def fail(*args):
        raise OSError("The disk is full")

    monkeypatch.setattr(_aligned, "prepare", edit_during_check)
    monkeypatch.setattr(_aligned, "_sample", lambda *_: (None, 0.0, "device", "hit"))
    monkeypatch.setattr(_aligned, "_write_results", write)
    if fault:
        monkeypatch.setattr(Path, "rename", fail)
    result = CliRunner().invoke(app, [str(path)])
    if fault:
        assert result.exit_code != 0
        assert not dest.exists()
        return
    assert result.exit_code == 0, result.output
    names = {"config.toml", "posterior.npz", "summary.json"}
    assert {p.name for p in dest.iterdir()} == names
    assert (dest / "config.toml").read_bytes() == original


@pytest.mark.parametrize("moment", ["sampling", "publishing"])
def test_another_run_cannot_share_the_output(tmp_path, monkeypatch, moment):
    """Refuse a directory that appears during the run, and hold the name while publishing."""
    from pathlib import Path

    from jimgw.cli import _aligned

    path, raw = template(tmp_path)
    np.savez(tmp_path / raw["data"]["path"], **band(raw))
    dest = tmp_path / raw["output"]["dir"]
    rename = Path.rename

    def sample(*args):
        if moment == "sampling":
            dest.mkdir()
        return None, 0.0, "device", "hit"

    def publish(source, target):
        with pytest.raises(FileExistsError):
            dest.mkdir()
        return rename(source, target)

    monkeypatch.setattr(_aligned, "_sample", sample)
    monkeypatch.setattr(_aligned, "_write_results", lambda *_: None)
    monkeypatch.setattr(Path, "rename", publish)
    result = CliRunner().invoke(app, [str(path)])
    if moment == "sampling":
        assert result.exit_code != 0
        assert not any(dest.iterdir())
    else:
        assert result.exit_code == 0, result.output
        assert (dest / "config.toml").exists()


def test_refused_full_batch(tmp_path):
    path, raw = template(tmp_path)
    raw["sampler"]["chunk_size"] = "all"
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert "chunk_size" in result.output


@pytest.mark.parametrize("sampler", ["lightning", "aligned"])
def test_gwosc_check_offline(tmp_path, sampler):
    path, raw = template(tmp_path, "aligned-gwosc")
    raw["sampler"]["type"] = sampler
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 0, result.output
    assert sampler in result.output
    assert "GWOSC" in result.output
    assert "identity" in result.output


def test_unknown_sampler_rejected(tmp_path):
    path, raw = template(tmp_path, "aligned-gwosc")
    raw["sampler"]["type"] = "lightning-typo"
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert "lightning-typo" in result.output


def test_standard_template(tmp_path):
    path = tmp_path / "standard.toml"
    runner = CliRunner()
    assert runner.invoke(app, ["--init", str(path)]).exit_code == 0
    assert tomllib.loads(path.read_text())["sampler"]["type"] == "flowmc"
    result = runner.invoke(app, [str(path), "--check"])
    assert result.exit_code == 0, result.output
    assert "flowmc" in result.output


def test_open_data_band(tmp_path, monkeypatch):
    from jimgw.cli._aligned import AlignedConfig, prepare
    from jimgw.core.single_event.aligned.likelihood import from_band
    from jimgw.core.single_event.aligned.local_spline import fast_prior
    from jimgw.core.single_event.data import Data

    _, raw = template(tmp_path, "aligned-gwosc")
    raw["data"]["psd_duration"] = 8.0
    calls = []

    def mock_strain(ifo, start, end, *, trigger_time=None):
        calls.append((ifo, trigger_time))
        rate = 2048
        values = np.random.default_rng(len(calls)).normal(
            size=round((end - start) * rate)
        )
        return Data.from_td(
            values,
            1 / rate,
            start_time=np.floor(start * rate) / rate,
            trigger_time=trigger_time,
        )

    monkeypatch.setattr(Data, "from_gwosc", staticmethod(mock_strain))
    s, f, strain, psd = prepare(AlignedConfig.model_validate(raw), tmp_path)
    assert calls == [(d, t) for d in ("H1", "L1") for t in (s["gps"], None)]
    assert s["df"] == 0.25
    assert (f[0], f[-1]) == (20.0, 896.0)
    for d in ("H1", "L1"):
        assert not np.any(s["calibration"][d]["mu_A"])
        assert strain[d].shape == psd[d].shape == f.shape
    # The native walk accepts only positive calibration widths.
    packed = fast_prior(from_band(s, f, strain, psd).band)
    assert packed.shape == (2, 20, 10)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("sampler", "chunk_size", 3, "chunk_size"),
        ("sampler", "backend", "automatic", "backend"),
        ("prior", "M_c", [15.0, 11.0], "M_c"),
        ("prior", "q_min", 0.0, "q_min"),
        ("prior", "ra", 1.0, "lambda_max"),
        ("data", "detectors", ["H1", "H1"], "distinct"),
        ("sampler", "final", {"live": 64, "delete": 31, "steps": 4}, "even"),
        ("sampler", "typo", 1, "typo"),
    ],
)
def test_config_errors_precede_loading(tmp_path, section, key, value, message):
    path, raw = template(tmp_path)
    raw[section][key] = value
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("fault", ["extra", "empty", "shape", "psd", "grid", "nodes"])
def test_band_errors(tmp_path, fault):
    path, raw = template(tmp_path)
    arrays = band(raw)
    if fault == "extra":
        arrays["V1_strain"] = arrays["L1_strain"]
    elif fault == "empty":
        arrays["grid"] = np.array([])
    elif fault == "shape":
        arrays["H1_strain"] = np.zeros(1)
    elif fault == "psd":
        arrays["L1_psd"][10] = np.inf
    elif fault == "grid":
        arrays["grid"][3] += 0.01
    else:
        arrays["H1_f"] = np.ones(9)
    np.savez(tmp_path / raw["data"]["path"], **arrays)
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert "Aligned analysis error" in result.output


@pytest.mark.parametrize("key", ["sigma_A", "sigma_phi"])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("width", "accepted"),
    [(0.0, False), (1e-8, False), (1e-5, True), (1e3, True), (1e9, False)],
)
def test_calibration_width_range(tmp_path, key, dtype, width, accepted):
    path, raw = template(tmp_path)
    arrays = band(raw)
    arrays[f"H1_{key}"] = arrays[f"H1_{key}"].astype(dtype)
    arrays[f"H1_{key}"][2] = width
    np.savez(tmp_path / raw["data"]["path"], **arrays)
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == (0 if accepted else 2), result.output
    assert ("standard deviations must be from" in result.output) is not accepted


def test_template_cannot_overwrite(tmp_path):
    path, _ = template(tmp_path)
    original = path.read_bytes()
    result = CliRunner().invoke(app, ["--init", str(path), "--profile", "aligned-bns"])
    assert result.exit_code == 2
    assert path.read_bytes() == original
