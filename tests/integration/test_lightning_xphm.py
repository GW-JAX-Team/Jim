"""Run IMRPhenomXPHM with mode-by-mode binning from a configuration file."""

import json
import re
import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest
import tomli_w
from typer.testing import CliRunner

import jimgw.cli
from jimgw.cli import app

TEMPLATES = Path(jimgw.cli.__file__).parent / "templates"


def test_the_guide_shows_the_template():
    guide = Path(__file__).parents[2] / "docs" / "guides" / "cli.md"
    blocks = re.findall(r"```toml\n(.*?)```", guide.read_text(), re.DOTALL)
    assert (TEMPLATES / "lightning-xphm.toml").read_text() in blocks


def test_check_accepts_the_template(tmp_path):
    path = tmp_path / "xphm.toml"
    runner = CliRunner()
    init = runner.invoke(app, ["--init", str(path), "--profile", "lightning-xphm"])
    assert init.exit_code == 0, init.output
    result = runner.invoke(app, [str(path), "--check"])
    assert result.exit_code == 0, result.output
    assert "Valid configuration" in result.output


def test_check_needs_a_compiler_for_the_kernel_only(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)
    raw = tomllib.loads((TEMPLATES / "lightning-xphm.toml").read_text())
    path = tmp_path / "xphm.toml"
    for compiled, code in ((True, 2), (False, 0)):
        raw["likelihood"]["mode_binning"]["compiled"] = compiled
        path.write_text(tomli_w.dumps(raw))
        result = CliRunner().invoke(app, [str(path), "--check"])
        assert result.exit_code == code, result.output
        assert ("'c++'" in result.output) == compiled


@pytest.mark.slow
def test_a_short_run_writes_samples(tmp_path):
    """Run one batch with the kernel, without estimating convergence."""
    raw = tomllib.loads((TEMPLATES / "lightning-xphm.toml").read_text())
    raw["sampler"].update(n_live=8, n_delete=2, steps=8, dlogz=1e6, max_iter=4)
    raw["output"]["dir"] = str(tmp_path / "output")
    path = tmp_path / "xphm.toml"
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path)], catch_exceptions=False)
    assert result.exit_code == 0, result.output
    diagnostics = json.loads((tmp_path / "output" / "diagnostics.json").read_text())
    assert diagnostics["n_likelihood_evaluations"] == 8 + 2 * 8
    assert np.isfinite(diagnostics["log_Z"])
    assert diagnostics["binning_largest_difference"] >= 0
    with np.load(tmp_path / "output" / "samples.npz") as samples:
        assert set(raw["prior"]) <= set(samples)
        assert "phase_c" not in samples
        assert np.isfinite(samples["log_likelihood"]).all()
