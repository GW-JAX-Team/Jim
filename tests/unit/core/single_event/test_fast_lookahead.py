"""CPU checks for two-move scheduling, packed layouts and initialization."""

import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from jimgw.core.single_event.aligned import native, staged


def test_serial_oracle(tmp_path):
    """Run the same proposal and consumption helpers against a serial walk."""
    root = Path(native.__file__).resolve().parents[1]
    fixture = Path(__file__).with_name("fast_lookahead.cpp")
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Requires a C++17 compiler")
    exe = tmp_path / "lookahead"
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(root), str(fixture), "-o", str(exe)],
        check=True,
    )
    subprocess.run([str(exe)], check=True)


@pytest.mark.parametrize("kind", ["walk", "stage"])
def test_fast_layout(kind, monkeypatch):
    """Validate opt-in, boundaries, three output scratch columns and single initialization."""
    target = f"aligned_{kind}_cuda_fast_1"
    settings = {"detectors": ("L1", "H1"), "lambda_max": None, "waveform": "IMRPhenomD"}
    lib = SimpleNamespace(aligned_cuda_two_move_v1=object())
    monkeypatch.setattr(native.fused, "registered_library", lambda _: lib)
    for size in (33, 64):
        assert native._fast_candidates(target, settings, size, True) == 3
    for size in (2, 32, 65, 320):
        with pytest.raises(ValueError, match="lookahead"):
            native._fast_candidates(target, settings, size, True)
    for change in (
        {"detectors": ("L1",)},
        {"detectors": ("L1", "H1", "V1")},
        {"lambda_max": 5000.0},
        {"waveform": "other"},
    ):
        with pytest.raises(ValueError, match="lookahead"):
            native._fast_candidates(target, {**settings, **change}, 64, True)
        assert native._fast_candidates(target, {**settings, **change}, 64, False) == 1
    with pytest.raises(ValueError, match="lookahead"):
        native._fast_candidates(target.replace("cuda", "cpu"), settings, 64, True)

    walk = native.Walk(target, 7, None, None, None, None, None, 3)
    assert walk.stride == 3
    assert walk._replace(candidates=1).stride == 1
    assert walk.stage(12, 4, 20, 0.1, False).candidates == 3
    assert walk.initial_program(None).candidates == 1
    with patch.object(native.Walk, "run", autospec=True) as launch:
        launch.return_value = (None, np.zeros(2), 0, False)
        walk.initial_scores(np.zeros((2, 10)))
        single = launch.call_args.args[0]
        assert single.target == "aligned_walk_cuda_fast_1"
        assert single.stride == single.steps == 1


@pytest.mark.parametrize("kind", ["walk", "stage"])
def test_candidate_dispatch(monkeypatch, kind):
    """The actual packer must transmit the layout to the FFI scratch shape."""
    from jimgw.core.single_event.aligned import local_spline

    settings = {
        "detectors": ["H1", "L1"],
        "lambda_max": None,
        "waveform": "IMRPhenomD",
        "phase_c": 0.0,
        "f_ref": 20.0,
        "df": 0.25,
    }
    band = SimpleNamespace(sigmas=np.full(40, 0.1))
    model = SimpleNamespace(band=band, settings=settings)
    chart = SimpleNamespace(model=model, shift=native.proposals.ChirpShift(1.0, 20.0))
    lib = SimpleNamespace()
    monkeypatch.setattr(native.fused, "registered_library", lambda _: lib)
    monkeypatch.setattr(local_spline, "fast_prior", lambda b: np.zeros((2, 20, 10)))

    def configuration(current, *, reuse_response):
        assert current is chart
        assert reuse_response is False

    monkeypatch.setattr(native, "_configuration", configuration)
    monkeypatch.setattr(native, "_fast_pack", lambda *args: (None, None))
    args = (f"aligned_{kind}_cuda_fast_1", 112, chart, [(0, 1)] * 10, np.arange(64))
    options = {"banded": True, "fast_meta": ()}
    assert native.prepare_walk(*args, **options).stride == 1
    with pytest.raises(ValueError, match="paired library"):
        native.prepare_walk(*args, **options, speculative=True)
    lib.aligned_cuda_two_move_v1 = object()
    assert native.prepare_walk(*args, **options, speculative=True).stride == 3
    with pytest.raises(ValueError, match="banded"):
        native.prepare_walk(*args, fast_meta=(), speculative=True)
    settings["lambda_max"] = 5000.0
    with pytest.raises(ValueError, match="lookahead"):
        native.prepare_walk(*args, **options, speculative=True)


@pytest.mark.parametrize("kind", ["walk", "stage"])
@pytest.mark.parametrize("given", ["nothing", "tables", "prepared inputs"])
@pytest.mark.parametrize("width", [0.1, 1e-9, 0.0, 1.01e3, np.nan])
def test_fast_walk_checks_the_widths_of_each_input(monkeypatch, kind, given, width):
    """A width outside the range is refused, also if the caller has the tables or the packed inputs."""
    settings = {"detectors": ["H1", "L1"], "lambda_max": None}
    settings |= {"waveform": "IMRPhenomD", "phase_c": 0.0, "f_ref": 20.0, "df": 0.25}
    sigmas = np.full(40, 0.1)
    sigmas[7] = width
    f = np.geomspace(20.0, 1024.0, 64)
    band = SimpleNamespace(grid=f, basis=(np.ones((64, 10)),) * 2, sigmas=sigmas)
    model = SimpleNamespace(band=band, settings=settings)
    chart = SimpleNamespace(model=model, shift=native.proposals.ChirpShift(1.0, 20.0))
    monkeypatch.setattr(native.fused, "registered_library", lambda _: object())
    monkeypatch.setattr(native, "_configuration", lambda *args, **options: None)
    monkeypatch.setattr(native, "_fast_pack", lambda *args: (None, None))
    options = {}
    if given == "tables":
        # Without data, all products of the calibration columns are zero.
        columns = 11 * 12 // 2
        table = (np.zeros((64, 11)), np.zeros((64, columns)), np.zeros((64, columns)))
        options = {"references": (), "tables": [table] * 2}
    if given == "prepared inputs":
        options = {"_walk_inputs": lambda *args: (None, None, np.zeros((2, 20, 10)))}

    def prepare():
        target = f"aligned_{kind}_cuda_fast_1"
        bounds = [(0, 1)] * 10
        return native.prepare_walk(
            target, 112, chart, bounds, f, banded=True, fast_meta=(), **options
        )

    if width == 0.1:
        assert prepare().stride == 1
    else:
        with pytest.raises(ValueError, match="standard deviations from 1e-05 to 1000"):
            prepare()


@pytest.mark.parametrize(
    "change",
    ["final_phase_fit", "linear_free", "missing_library", "dense", "three", "cpu"],
)
def test_before_search(monkeypatch, change):
    """An incompatible final walk must fail before model construction or the first pilot."""
    target = "aligned_stage_cuda_fast_1"
    if change == "cpu":
        target = target.replace("cuda", "cpu")
    settings = {"detectors": ("A", "B"), "lambda_max": None, "waveform": "IMRPhenomD"}
    if change == "three":
        settings["detectors"] += ("C",)
    lib = SimpleNamespace()
    if change != "missing_library":
        lib.aligned_cuda_two_move_v1 = object()
    monkeypatch.setattr(native.fused, "registered_library", lambda _: lib)
    monkeypatch.setattr(native, "validate_walk", lambda *args: None)
    monkeypatch.setattr(
        staged.likelihood,
        "from_band",
        lambda *a, **k: pytest.fail("reached model setup"),
    )
    with pytest.raises(ValueError, match="Fast lookahead"):
        staged.run(
            settings,
            None,
            None,
            None,
            seed=1,
            binned_reweight=True,
            speculative=True,
            banded=change != "dense",
            final_phase_fit=change == "final_phase_fit",
            linear_free=change == "linear_free",
            walk_kernel=target,
            waveform_kernel="wave",
            bin_kernel="projected_moments_cuda_1",
            density_kernels=native.Kernels("chart", "calibration"),
        )
