"""Compiled CPU kernel of the mode-by-mode binned likelihood of IMRPhenomXPHM."""

import ctypes
import itertools
import os
import shutil
import sys
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float
from ripplegw.waveforms.cbc.IMRPhenomX import lane_source, slow_angles

from jimgw.core.single_event.native_cache import NativeCache
from jimgw.typing import FloatScalar

# The registered functions need their libraries for the rest of the process.
_LIBRARIES: dict[str, ctypes.CDLL] = {}
_NUMBERS = itertools.count()


def check_platform() -> None:
    """Refuse a platform that cannot run the kernel."""
    if jax.default_backend() != "cpu":
        raise ValueError(
            "The compiled kernel of ModeBinnedTransientLikelihoodFD needs the CPU backend "
            f"of JAX, not '{jax.default_backend()}'."
        )
    if not jax.config.jax_enable_x64:
        raise ValueError(
            "The compiled kernel of ModeBinnedTransientLikelihoodFD needs double precision. "
            "Set the option jax_enable_x64."
        )
    if shutil.which("c++") is None:
        raise ValueError(
            "The compiled kernel of ModeBinnedTransientLikelihoodFD needs the C++ compiler "
            "'c++', which was not found."
        )


def build(strain: Callable, binary: Callable, size: int, f_ref: float) -> str:
    """Generate and compile the kernel, and register it with JAX.

    Args:
        strain: Function of a vector of parameters, one frequency and the precession angles
            for ripple. It returns the real and the imaginary part of each mode in each
            detector.
        binary: Function of the vector of parameters that returns the masses, the spins, the
            reference phase and the inclination.
        size: Number of parameters.
        f_ref: Reference frequency in Hz.

    Returns:
        str: Name of the registered function.
    """
    check_platform()
    code = slow_angles.source(strain, binary, size, f_ref)
    source = Path(__file__).with_name("mode_binning.cc")
    with TemporaryDirectory() as folder:
        include = Path(folder).resolve()
        (include / "mode_binning_wave.inc").write_text(code)
        output = include / "mode_binning.so"
        flags = ["c++", "-std=c++17", "-shared", "-fPIC", "-O3", "-march=native"]
        flags += ["-fno-math-errno", "-fno-trapping-math"]
        flags += ["-fopenmp"] if sys.platform == "linux" else []
        flags += [f"-I{include}", f"-I{Path(lane_source.__file__).parent}"]
        # As a system folder, its headers give no warnings.
        flags += [f"-isystem{jax.ffi.include_dir()}"]
        NativeCache().build(flags, source, include, output)
        library = ctypes.CDLL(os.fspath(output))
    name = f"mode_binning_{next(_NUMBERS)}"
    jax.ffi.register_ffi_target(
        name, jax.ffi.pycapsule(library.mode_binning_call), platform="cpu"
    )
    _LIBRARIES[name] = library
    return name


def _parts(values: np.ndarray) -> np.ndarray:
    """Return the real and imaginary parts of the last axis next to each other."""
    parts = np.stack([values.real, values.imag], axis=-1)
    return np.ascontiguousarray(parts.reshape(*values.shape[:-1], -1), dtype=float)


def tables(
    frequencies: Float[Array, " n_edges"],
    summaries: tuple[tuple[Complex[Array, "..."], ...], ...],
    turns: Complex[Array, "n_harmonics n_phases"],
) -> tuple[np.ndarray, ...]:
    """Put the edges, the reference, the sums of the bins and the phases in the order of the kernel."""
    inverse, sums = [], []
    for reference, linear, quadratic in summaries:
        inverse.append(1 / np.asarray(reference))
        for values in (linear, quadratic):
            # The kernel reads all sums of one mode or pair of modes together.
            values = np.swapaxes(np.asarray(values), 0, 1)
            sums.append(values.reshape(-1, values.shape[-1]))
    return (
        np.asarray(frequencies, dtype=float),
        _parts(np.concatenate(inverse).T),
        _parts(np.concatenate(sums).T),
        _parts(np.asarray(turns).T),
    )


def evaluate(
    name: str, point: Float[Array, " n_parameters"], *arrays: np.ndarray | Array
) -> FloatScalar:
    """Return the log likelihood of one point. ``vmap`` passes the whole batch in one call."""
    call = jax.ffi.ffi_call(
        name, jax.ShapeDtypeStruct((), jnp.float64), vmap_method="expand_dims"
    )
    return call(point, *arrays)
