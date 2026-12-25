"""Dense CPU and CUDA power-table registration and shape checks with CPU fixtures."""

from types import SimpleNamespace
from unittest.mock import Mock

import jax
import numpy as np
import pytest

from jimgw.core.single_event.aligned import native


def test_registration(monkeypatch):
    """Distinguish regular and power-table targets on both backends."""
    library = SimpleNamespace(aligned_exact=object(), aligned_exact_power=object())
    register = Mock()
    monkeypatch.setattr(native.ctypes, "CDLL", lambda _: library)
    monkeypatch.setattr(jax.ffi, "register_ffi_target", register)
    monkeypatch.setattr(jax.ffi, "pycapsule", lambda entry: entry)
    monkeypatch.setattr(native.fused, "retain_library", Mock())
    regular = native.register_exact("lib", "cuda")
    register.assert_called_with(regular, library.aligned_exact, platform="CUDA")
    alternate = native.register_exact("lib", "cuda", precompute_powers=True)
    register.assert_called_with(alternate, library.aligned_exact_power, platform="CUDA")
    assert regular != alternate
    cpu = native.register_exact("lib", "cpu")
    register.assert_called_with(cpu, library.aligned_exact, platform="cpu")
    cpu_power = native.register_exact("lib", "cpu", precompute_powers=True)
    register.assert_called_with(cpu_power, library.aligned_exact_power, platform="cpu")
    assert len({regular, alternate, cpu, cpu_power}) == 4
    with pytest.raises(TypeError, match="boolean"):
        native.register_exact("lib", "cuda", precompute_powers=1)
    del library.aligned_exact_power
    for backend in ("cpu", "cuda"):
        with pytest.raises(ValueError, match="Rebuild"):
            native.register_exact("lib", backend, precompute_powers=True)
    assert register.call_count == 4


def test_dense_operands(monkeypatch):
    """Only the frequency operand changes. Validate shape and precision before dispatch."""
    from ripplegw.waveforms.cbc import native as ripple

    grid = np.array([20.0, 30.0, 50.0])
    band = SimpleNamespace(
        grid=grid,
        data=[np.ones(3)],
        weights=[np.ones(3)],
        basis=[np.ones((3, 10))],
        sigmas=np.ones((2, 10)),
    )
    settings = {
        "lambda_max": None,
        "waveform": "IMRPhenomD",
        "gps": 1.0,
        "start": 0.0,
        "f_ref": 20.0,
        "df": 1.0,
        "phase_c": 0.0,
    }
    model = SimpleNamespace(settings=settings, band=band, bounds=np.ones((10, 2)))
    site = SimpleNamespace(tensor=np.eye(3), vertex=np.zeros(3))
    monkeypatch.setattr(native.fused, "registered_library", lambda _: object())
    monkeypatch.setattr(
        native.proposals, "response_data", lambda _: ([site], 0.0, [1.0], None)
    )
    monkeypatch.setattr(native.likelihood, "prior_normalization", lambda _: 1.0)
    target = "aligned_exact_power_cuda_test"
    with jax.enable_x64(False), pytest.raises(ValueError, match="x64"):
        native.exact_likelihood(model, target)
    with jax.enable_x64(True):
        regular = native.exact_likelihood(model, "aligned_exact_cuda_test")
        factored = native.exact_likelihood(model, target)
        assert factored.target == target
        np.testing.assert_array_equal(regular.operands[2], grid)
        for k, (a, b) in enumerate(
            zip(regular.operands, factored.operands, strict=True)
        ):
            np.testing.assert_array_equal(
                b, ripple.frequency_powers(grid) if k == 2 else a
            )
        band.grid = grid[::-1]
        with pytest.raises(ValueError, match="increasing"):
            native.exact_likelihood(model, target)
        band.grid = grid
        # Keep the first row equal to the grid when testing the other guards.
        valid = ripple.frequency_powers(grid)
        nonfinite = valid.copy()
        nonfinite[-1, -1] = np.nan
        wrong_grid = valid.copy()
        wrong_grid[0, 0] += 1.0
        for bad in (
            valid.astype(np.float32),
            valid[:-1],
            nonfinite,
            wrong_grid,
        ):
            monkeypatch.setattr(ripple, "frequency_powers", lambda _, bad=bad: bad)
            with pytest.raises(ValueError, match="power table"):
                native.exact_likelihood(model, target)
