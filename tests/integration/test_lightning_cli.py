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


@pytest.mark.parametrize("name", ["lightning", "aligned"])
def test_profile_mismatch(tmp_path, name):
    raw = tomllib.loads(FIXTURE.read_text())
    raw["sampler"]["type"] = name
    result = check(tmp_path, raw)
    assert result.exit_code == 2
    assert name in result.output and "standard" in result.output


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
