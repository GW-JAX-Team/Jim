"""Exercise a precessing waveform through Jim's regular likelihood and output."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from typer.testing import CliRunner

from jimgw.cli import app


@pytest.mark.slow
def test_precessing_waveform_walk(tmp_path):
    """Run one batch on a narrow band of local data, without estimating convergence."""
    path = tmp_path / "precessing.toml"
    runner = CliRunner()
    init = runner.invoke(
        app, ["--init", str(path), "--profile", "lightning-precessing"]
    )
    assert init.exit_code == 0, init.output
    assert runner.invoke(app, [str(path), "--check"]).exit_code == 0
    raw = tomllib.loads(path.read_text())
    fixture = Path(__file__).parents[1] / "fixtures" / "GW150914_test.toml"
    raw["data"] = tomllib.loads(fixture.read_text())["data"]
    raw["sampler"].update(
        n_live=8, n_delete=2, steps=8, chunk_size=2, dlogz=1e6, max_iter=4
    )
    raw["likelihood"]["f_max"] = 28.0
    out = tmp_path / "output"
    raw["output"]["dir"] = str(out)
    path.write_text(tomli_w.dumps(raw))
    result = runner.invoke(app, [str(path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    config = tomllib.loads((out / "config.final.toml").read_text())
    assert config["waveform"]["approximant"] == "IMRPhenomPv2"
    assert config["sampler"]["backend"] == "jax"
    assert config["prior"] == raw["prior"]
    diagnostics = json.loads((out / "diagnostics.json").read_text())
    assert diagnostics["n_iterations"] == 1
    assert diagnostics["n_likelihood_evaluations"] == 8 + 2 * 8
    assert np.isfinite(diagnostics["log_Z"])
    with np.load(out / "samples.npz") as samples:
        for name in ("s1_x", "s1_y", "s2_x", "s2_y", "s1_z", "s2_z"):
            assert samples[name].shape == (10,)
            assert np.all(np.abs(samples[name]) <= 0.5)
        assert np.ptp(samples["log_likelihood"]) > 0
