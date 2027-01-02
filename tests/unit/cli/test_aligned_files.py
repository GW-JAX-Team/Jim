"""Local strain, spectrum and calibration files on the aligned path."""

import tomllib

import numpy as np
import pytest
import tomli_w
from typer.testing import CliRunner

from jimgw.cli import app
from jimgw.cli._aligned import AlignedConfig, prepare
from jimgw.cli._calibration import read_envelope
from jimgw.core.single_event.data import Data, PowerSpectrum

START = 1126259460.0


def envelope(path, correction="template"):
    x = np.linspace(0, 1, 25)
    amp = 1 + 0.03 * np.sin(3 * x)
    phase = 0.02 * np.cos(2 * x)
    width_a, width_p = 0.01 + 0.02 * x, 0.015 + 0.01 * x**2
    low, high = amp - width_a, amp + 1.5 * width_a
    columns = [amp, phase, low, phase - width_p, high, phase + width_p]
    if correction == "data":
        # The inverse correction swaps the lower and upper bounds.
        columns = [1 / amp, -phase, 1 / high, -columns[5], 1 / low, -columns[3]]
    np.savetxt(path, np.column_stack([10 * 200**x, *columns]), fmt="%.14e")


@pytest.fixture
def event(tmp_path):
    """Write inputs in a folder that is not the working directory."""
    path = tmp_path / "event.toml"
    response = CliRunner().invoke(
        app, ["--init", str(path), "--profile", "aligned-file"]
    )
    assert response.exit_code == 0, response.output
    raw = tomllib.loads(path.read_text())
    raw["data"].pop("strain_channels")
    raw["data"]["strain_files"] = {"H1": "H1.npz", "L1": "L1.npz"}
    rng = np.random.default_rng(3)
    f = np.arange(0, 1601, 0.5)
    for i, d in enumerate(("H1", "L1")):
        np.savez(
            tmp_path / f"{d}.npz",
            td=1e-21 * rng.normal(size=4 * 2048),
            dt=1 / 2048,
            start_time=START,
        )
        values = 1e-46 * (1 + i + (50 / np.maximum(f, 5)) ** 4)
        np.savetxt(tmp_path / f"{d}_psd.txt", np.column_stack([f, values]))
        envelope(tmp_path / f"{d}_calibration.txt")
    return path, raw


def check(path, raw):
    path.write_text(tomli_w.dumps(raw))
    return CliRunner().invoke(app, [str(path), "--check"])


@pytest.mark.parametrize("asd", [False, True])
def test_matches_standard_loader(event, asd):
    path, raw = event
    folder = path.parent
    if asd:
        raw["data"]["asd_files"] = raw["data"].pop("psd_files")
    s, f, strain, psd = prepare(AlignedConfig.model_validate(raw), folder)
    assert s["start"] == START
    assert s["df"] == 0.25
    assert (f[0], f[-1]) == (20.0, 896.0)
    for d in ("H1", "L1"):
        data = Data.from_file(str(folder / f"{d}.npz"))
        noise = PowerSpectrum.from_file(str(folder / f"{d}_psd.txt"), is_asd=asd)
        mask = (data.frequencies >= 20) & (data.frequencies <= 896)
        np.testing.assert_array_equal(f, data.frequencies[mask])
        np.testing.assert_array_equal(strain[d], data.fd[mask])
        np.testing.assert_array_equal(
            psd[d], noise.interpolate(data.frequencies).values[mask]
        )
        expected = read_envelope(
            folder / f"{d}_calibration.txt", 20, 896, "template", min_width=1e-5
        )
        for key, value in expected.items():
            np.testing.assert_array_equal(s["calibration"][d][key], value)


def test_check_reports_band(event):
    result = check(*event)
    assert result.exit_code == 0, result.output
    assert "3505 frequency bins" in result.output


# Nodes 0, 4 and 9 from CalibrationPriorDict.from_envelope_file in bilby 2.8.3.
BILBY = {
    "data": {
        "mu_A": [-0.0113440428862, -0.0284349200836, -0.0165670486974],
        "sigma_A": [0.0153228372924, 0.0222194059542, 0.0322103443322],
        "mu_phi": [-0.0193192988247, -0.0124394437674, 0.00251537857551],
        "sigma_phi": [0.0151711492437, 0.0170229190908, 0.0221986674605],
    },
    "template": {
        "mu_A": [0.0114742079491, 0.0292671273756, 0.0168461419323],
        "sigma_A": [0.0157706005334, 0.0237442182317, 0.0337112403223],
        "mu_phi": [0.0193192988247, 0.0124394437674, -0.00251537857551],
        "sigma_phi": [0.0151711492437, 0.0170229190908, 0.0221986674605],
    },
}


@pytest.mark.parametrize("correction", ["data", "template"])
def test_envelope_matches_bilby(tmp_path, correction):
    envelope(tmp_path / "e.txt")
    prior = read_envelope(tmp_path / "e.txt", 20, 896, correction, min_width=1e-5)
    np.testing.assert_allclose(prior["f"], np.geomspace(20, 896, 10), rtol=1e-14)
    # Bilby gives the width of the total amplitude, not of the part after the mean.
    prior["sigma_A"] = prior["sigma_A"] * (1 + prior["mu_A"])
    for key, value in BILBY[correction].items():
        np.testing.assert_allclose(prior[key][[0, 4, 9]], value, rtol=1e-8)


def test_envelope_conventions_agree(tmp_path):
    envelope(tmp_path / "template.txt")
    envelope(tmp_path / "data.txt", "data")
    a = read_envelope(tmp_path / "template.txt", 20, 896, "template", min_width=1e-5)
    b = read_envelope(tmp_path / "data.txt", 20, 896, "data", min_width=1e-5)
    for key in a:
        np.testing.assert_allclose(a[key], b[key], rtol=1e-10)


def test_zero_width_gets_the_floor(tmp_path):
    row = np.array([1.0, 0, 1, 0, 1, 0])
    table = np.column_stack([np.geomspace(10, 2000, 6), np.tile(row, (6, 1))])
    np.savetxt(tmp_path / "e.txt", table)
    prior = read_envelope(tmp_path / "e.txt", 20, 896, "data", min_width=1e-5)
    np.testing.assert_array_equal(prior["sigma_A"], 1e-5)
    np.testing.assert_array_equal(prior["sigma_phi"], 1e-5)


@pytest.mark.parametrize("quantity", ["amplitude", "phase"])
def test_negative_interpolated_width(tmp_path, quantity):
    """All widths in the file are positive, but the cubic between them is not."""
    width = np.array([0.3, 0.001, 0.001, 0.001, 0.3, 0.3])
    table = np.column_stack([np.geomspace(20, 896, 6), np.tile([1.0, 0] * 3, (6, 1))])
    first = 3 if quantity == "amplitude" else 4
    table[:, first] -= width
    table[:, first + 2] += width
    np.savetxt(tmp_path / "e.txt", table)
    with pytest.raises(ValueError, match="negative interpolated width"):
        read_envelope(tmp_path / "e.txt", 20, 896, "template", min_width=1e-5)


@pytest.mark.parametrize("fault", ["columns", "order", "amplitude", "nan", "overshoot"])
def test_bad_envelope(tmp_path, fault):
    path = tmp_path / "e.txt"
    envelope(path)
    table = np.loadtxt(path)
    if fault == "columns":
        table = table[:, :5]
    elif fault == "order":
        table = table[::-1]
    elif fault == "amplitude":
        table[3, 3] = 0
    elif fault == "overshoot":
        # The amplitudes are positive, but the cubic between them is not.
        table = np.ones((4, 7))
        table[:, 0] = np.geomspace(20, 896, 4)
        table[1:3, 1] = 0.01
        table[:, 3], table[:, 5] = 0.005, 2
        table[:, [2, 4, 6]] = 0
    else:
        table[3, 2] = np.nan
    np.savetxt(path, table)
    correction = "template" if fault == "overshoot" else "data"
    with pytest.raises(ValueError, match="Calibration envelope"):
        read_envelope(path, 20, 896, correction, min_width=1e-5)


@pytest.mark.parametrize(
    ("name", "label"),
    [("L1_psd.txt", "L1 PSD"), ("L1_calibration.txt", "Calibration envelope")],
)
@pytest.mark.parametrize("side", ["low", "high"])
def test_band_must_be_covered(event, name, label, side):
    path, raw = event
    file = path.parent / name
    table = np.loadtxt(file)
    keep = table[:, 0] > 30 if side == "low" else table[:, 0] < 800
    np.savetxt(file, table[keep])
    result = check(path, raw)
    assert result.exit_code == 2
    assert label in result.output
    assert "not the band 20 to 896 Hz" in result.output


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"strain_files": {"H1": "H1.npz"}}, "strain_files missing"),
        ({"psd_files": {"H1": "H1_psd.txt"}}, "psd_files missing"),
        ({"calibration_files": {"H1": "x.txt"}}, "calibration_files must name"),
        ({"calibration": "identity"}, "exactly one of data.calibration"),
        ({"calibration_files": None}, "exactly one of data.calibration"),
        ({"calibration_correction": None}, "calibration_correction"),
        ({"calibration_correction": "strain"}, "calibration_correction"),
        ({"f_min": 900.0}, "f_min < data.f_max"),
        ({"f_max": 1500.0}, "f_max exceeds"),
        ({"trigger_time": START + 9}, "inside the data segment"),
    ],
)
def test_settings_errors(event, changes, message):
    path, raw = event
    raw["data"] |= changes
    raw["data"] = {k: v for k, v in raw["data"].items() if v is not None}
    result = check(path, raw)
    assert result.exit_code == 2
    assert message in result.output


@pytest.mark.parametrize("profile", ["aligned-file", "aligned-gwosc"])
@pytest.mark.parametrize("option", ["earth_rotation", "finite_arm_length"])
def test_ignored_response_options_are_refused(tmp_path, profile, option):
    path = tmp_path / "event.toml"
    CliRunner().invoke(app, ["--init", str(path), "--profile", profile])
    raw = tomllib.loads(path.read_text())
    raw["data"][option] = True
    result = check(path, raw)
    assert result.exit_code == 2
    assert option in result.output


def test_missing_file_is_named(event):
    path, raw = event
    (path.parent / "L1.npz").unlink()
    result = check(path, raw)
    assert result.exit_code == 2
    assert "L1.npz" in result.output


def test_different_segments_are_refused(event):
    path, raw = event
    with np.load(path.parent / "L1.npz") as archive:
        arrays = dict(archive)
    arrays["start_time"] = START + 1
    np.savez(path.parent / "L1.npz", **arrays)
    result = check(path, raw)
    assert result.exit_code == 2
    assert "Inconsistent start time" in result.output


def test_identity_calibration(event):
    path, raw = event
    del raw["data"]["calibration_files"], raw["data"]["calibration_correction"]
    raw["data"]["calibration"] = "identity"
    cfg = AlignedConfig.model_validate(raw)
    assert cfg.identity_calibration
    s, *_ = prepare(cfg, path.parent)
    assert not np.any(s["calibration"]["L1"]["mu_A"])
    np.testing.assert_array_equal(s["calibration"]["L1"]["sigma_phi"], 1e-5)
