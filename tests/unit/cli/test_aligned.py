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


@pytest.mark.parametrize("profile", ["aligned-bbh", "aligned-bns", "aligned-gwosc"])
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


def test_reject_cpu_three_sites(tmp_path):
    path, raw = template(tmp_path, "aligned-bns")
    raw["sampler"]["backend"] = "cpu"
    path.write_text(tomli_w.dumps(raw))
    result = CliRunner().invoke(app, [str(path), "--check"])
    assert result.exit_code == 2
    assert (
        "cpu (2 detectors)" in result.output
        and "cuda (2 or 3 detectors)" in result.output
    )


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
        assert not np.any(s["calibration"][d]["sigma_A"])
        assert strain[d].shape == psd[d].shape == f.shape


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


def test_template_cannot_overwrite(tmp_path):
    path, _ = template(tmp_path)
    original = path.read_bytes()
    result = CliRunner().invoke(app, ["--init", str(path), "--profile", "aligned-bns"])
    assert result.exit_code == 2
    assert path.read_bytes() == original
