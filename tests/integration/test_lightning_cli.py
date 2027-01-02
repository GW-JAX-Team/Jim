"""Portable Lightning uses the standard Jim configuration and waveform builder."""

import tomllib
from pathlib import Path

import pytest
import tomli_w
from typer.testing import CliRunner

from jimgw.cli import app

FIXTURE = Path(__file__).parents[1] / "fixtures" / "GW150914_test.toml"


def standard():
    raw = tomllib.loads(FIXTURE.read_text())
    raw["sampler"] = {
        "type": "lightning",
        "backend": "jax",
        "n_live": 32,
        "n_delete": 4,
        "steps": 8,
        "chunk_size": 2,
    }
    raw["waveform"]["approximant"] = "IMRPhenomPv2"
    for name in ("s1_x", "s1_y", "s2_x", "s2_y", "s1_z", "s2_z"):
        raw["prior"][name] = {"type": "uniform", "min": -0.5, "max": 0.5}
    raw["sampling"] = {"detector_frame_time": False, "detector_frame_sky": False}
    return raw


def check(tmp_path, raw):
    path = tmp_path / "event.toml"
    path.write_text(tomli_w.dumps(raw))
    return CliRunner().invoke(app, [str(path), "--check"])


def test_generic_validation(tmp_path):
    result = check(tmp_path, standard())
    assert result.exit_code == 0, result.output
    assert "lightning" in result.output


def test_replacing_full_sampler_table_preserves_time_prior_check(tmp_path):
    raw = tomllib.loads(FIXTURE.read_text())
    raw["sampler"] = {"type": "lightning"}
    rejected = check(tmp_path, raw)
    assert rejected.exit_code == 2 and "detector_frame_time = false" in rejected.output
    raw["sampling"] = {"detector_frame_time": False}
    result = check(tmp_path, raw)
    assert result.exit_code == 0, result.output
    assert "lightning" in result.output and "(jax)" in result.output


@pytest.mark.parametrize("name", ["lightning", "aligned"])
def test_profile_mismatch(tmp_path, name):
    raw = tomllib.loads(FIXTURE.read_text())
    raw["sampler"]["type"] = name
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert name in result.output and "standard" in result.output
    assert "validation errors for" not in result.output
    assert 'backend = "jax"' in result.output
    if name == "lightning":
        assert "n_chains" in result.output and "[sampler]" in result.output
    else:
        assert "native" in result.output.lower()


def test_invalid_lightning_value_preserves_field_error(tmp_path):
    raw = standard()
    raw["sampler"]["steps"] = 0
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert "sampler.lightning.steps" in result.output
    assert "greater than or equal to 1" in result.output
    assert "other samplers" not in result.output
    raw["sampler"]["n_chains"] = 2
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert "n_chains" in result.output and "sampler.lightning.steps" in result.output
    assert "greater than or equal to 1" in result.output


@pytest.mark.parametrize("name", ["flowmc", "unknown-name"])
def test_native_profile_with_wrong_sampler(tmp_path, name):
    path = tmp_path / "conditioned.toml"
    runner = CliRunner()
    result = runner.invoke(app, ["--init", str(path), "--profile", "aligned-bbh"])
    assert result.exit_code == 0
    raw = tomllib.loads(path.read_text())
    raw["sampler"]["type"] = name
    path.write_text(tomli_w.dumps(raw))
    for args in (["--check"], []):
        result = runner.invoke(app, [str(path), *args])
        assert result.exit_code == 2
        assert name in result.output and "native" in result.output.lower()
        assert 'type = "lightning"' in result.output
        assert "validation errors for" not in result.output
        assert raw["data"]["path"] not in result.output


def test_unknown_backend_on_native_alias(tmp_path):
    raw = standard()
    raw["sampler"].update(type="aligned", backend="metal")
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert "aligned" in result.output and "metal" in result.output
    assert "cpu" in result.output and "cuda" in result.output
    assert "jax" not in result.output.lower()


def test_native_model_mismatch(tmp_path):
    path = tmp_path / "native.toml"
    assert (
        CliRunner()
        .invoke(app, ["--init", str(path), "--profile", "aligned-gwosc"])
        .exit_code
        == 0
    )
    raw = tomllib.loads(path.read_text())
    raw["sampler"]["type"] = "unknown-name"
    unknown = check(tmp_path, raw)
    assert unknown.exit_code == 2 and "unknown-name" in unknown.output
    raw["sampler"]["type"] = "lightning"
    raw["waveform"]["approximant"] = "IMRPhenomPv2"
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert "IMRPhenomPv2" in result.output and "jax" in result.output
    raw["sampler"]["backend"] = "jax"
    mismatch = check(tmp_path, raw)
    assert mismatch.exit_code == 2 and "standard" in mismatch.output


def test_preserve_geocentric_time(tmp_path):
    raw = standard()
    raw["sampling"]["detector_frame_time"] = True
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert "t_c" in result.output and "detector_frame_time = false" in result.output


def test_standard_pipeline(tmp_path, monkeypatch):
    """Use Jim transforms and the standard writer with a cheap spin likelihood."""
    import json

    import numpy as np

    from jimgw.cli import _likelihood

    class SpinLikelihood:
        def evaluate(self, params):
            return params["s1_x"] + params["s2_y"]

    def build(cfg, ifos, waveform, **kwargs):
        assert {"s1_x", "s2_y"} <= set(waveform.parameter_names)
        return SpinLikelihood()

    monkeypatch.setattr(_likelihood, "build_likelihood", build)
    raw = standard()
    raw["sampler"].update(dlogz=1.0, max_iter=40)
    out = tmp_path / "output"
    raw["output"] = {"dir": str(out), "save_corner": False}
    path = tmp_path / "run.toml"
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    config = tomllib.loads((out / "config.final.toml").read_text())
    assert config["prior"]["t_c"] == raw["prior"]["t_c"]
    assert config["sampler"]["type"] == "lightning"
    assert config["waveform"]["approximant"] == "IMRPhenomPv2"
    assert "checkpoint_dir" not in config["sampler"]
    diagnostics = json.loads((out / "diagnostics.json").read_text())
    assert np.isfinite(diagnostics["log_Z"])
    with np.load(out / "samples.npz") as samples:
        assert len(samples["s1_x"]) > 0
        np.testing.assert_allclose(
            samples["s1_x"] + samples["s2_y"], samples["log_likelihood"], atol=1e-14
        )


def test_registered_waveform_and_requested_sites(tmp_path, monkeypatch):
    """The CLI honors a newly registered frequency-domain CBC and detector order."""
    import ripplegw

    from jimgw.cli._config import PipelineConfig
    from jimgw.cli._waveform import build_waveform

    cls = ripplegw.WAVEFORM_REGISTRY["IMRPhenomPv2"]
    monkeypatch.setitem(ripplegw.WAVEFORM_REGISTRY, "ExamplePrecessing", cls)
    raw = standard()
    raw["waveform"].update(approximant="ExamplePrecessing", f_ref=23.0)
    raw["data"]["detectors"] = ["L1", "H1"]
    result = check(tmp_path, raw)
    assert result.exit_code == 0, result.output
    assert "ExamplePrecessing" in result.output and "L1, H1" in result.output
    cfg = PipelineConfig.model_validate(raw)
    model = build_waveform(cfg.waveform)
    assert isinstance(model, cls)
    assert model.f_ref == 23.0


def test_discover_lightning_options():
    import ripplegw

    result = CliRunner().invoke(app, ["--lightning-options"])
    assert result.exit_code == 0, result.output
    for name in ripplegw.list_waveforms(source_type="cbc", domain="FD"):
        assert name in result.output
    assert "SineGaussian" not in result.output
    for label in ("jax", "cpu", "cuda", "H1", "L1", "V1", "ET", "ET_2L", "CE"):
        assert label in result.output


@pytest.mark.parametrize("backend", ["metal", "JAX", "gpu", ""])
def test_backend_error_names_bad_value(tmp_path, backend):
    raw = standard()
    raw["sampler"]["backend"] = backend
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert repr(backend) in result.output and "backend" in result.output
    assert "jax" in result.output and "cpu" in result.output and "cuda" in result.output


@pytest.mark.parametrize("name", ["SineGaussian", "NoSuchModel", ""])
def test_unsupported_model(tmp_path, name):
    raw = standard()
    raw["waveform"]["approximant"] = name
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert repr(name) in result.output and "frequency-domain" in result.output


@pytest.mark.parametrize("names", [[], ["H1", "K9"], ["H1", "H1"]])
def test_bad_names(tmp_path, names):
    raw = standard()
    raw["data"]["detectors"] = names
    result = check(tmp_path, raw)
    assert result.exit_code == 2 and "detector" in result.output.lower()


def test_missing_spin_detected_before_loading(tmp_path):
    raw = standard()
    del raw["prior"]["s2_y"]
    raw["data"]["strain_files"]["L1"] = "missing.npz"
    for args in (["--check"], []):
        path = tmp_path / "event.toml"
        path.write_text(tomli_w.dumps(raw))
        result = CliRunner().invoke(app, [str(path), *args])
        assert result.exit_code == 2, result.output
        assert "IMRPhenomPv2" in result.output and "s2_y" in result.output
        assert "missing.npz" not in result.output


def test_native_rejects_site_before_file_read(tmp_path):
    path = tmp_path / "native.toml"
    assert (
        CliRunner()
        .invoke(app, ["--init", str(path), "--profile", "aligned-bbh"])
        .exit_code
        == 0
    )
    raw = tomllib.loads(path.read_text())
    raw["data"]["detectors"] = ["V1", "CE"]
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert "CE" in result.output and "native" in result.output.lower()
    assert "H1" in result.output and "L1" in result.output and "V1" in result.output


@pytest.mark.parametrize("model", ["IMRPhenomXPHM", "IMRPhenomPv2"])
def test_extended_network(tmp_path, model):
    raw = standard()
    raw["waveform"]["approximant"] = model
    raw["data"]["detectors"] = ["CE", "ET"]
    for field in ("strain_files", "psd_files"):
        raw["data"][field] = {d: f"{d}.npz" for d in ("CE", "ET1", "ET2", "ET3")}
    result = check(tmp_path, raw)
    assert result.exit_code == 0, result.output
    assert "CE, ET1, ET2, ET3" in result.output and model in result.output


def test_native_site_order(tmp_path):
    from jimgw.core.single_event.aligned.likelihood import network

    path = tmp_path / "native.toml"
    assert (
        CliRunner()
        .invoke(app, ["--init", str(path), "--profile", "aligned-gwosc"])
        .exit_code
        == 0
    )
    raw = tomllib.loads(path.read_text())
    raw["data"]["detectors"] = ["V1", "L1"]
    result = check(tmp_path, raw)
    assert result.exit_code == 0, result.output
    assert "V1, L1" in result.output
    assert [d.name for d in network(["V1", "L1"], fixed_geometry=True)] == ["V1", "L1"]
    with pytest.raises(ValueError, match="CE"):
        network(["V1", "CE"])


def test_lightning_fixed_input_and_marginalization(tmp_path):
    raw = standard()
    del raw["prior"]["d_L"]
    raw["likelihood"]["fixed_parameters"] = {"d_L": 430.0}
    raw["data"]["detectors"] = ["H1"]
    for key in ("strain_files", "psd_files"):
        del raw["data"][key]["L1"]
    result = check(tmp_path, raw)
    assert result.exit_code == 0, result.output
    raw["waveform"]["approximant"] = "IMRPhenomD"
    for name in ("s1_x", "s1_y", "s2_x", "s2_y", "phase_c"):
        del raw["prior"][name]
    raw["likelihood"]["phase_marginalization"] = True
    result = check(tmp_path, raw)
    assert result.exit_code == 0, result.output
