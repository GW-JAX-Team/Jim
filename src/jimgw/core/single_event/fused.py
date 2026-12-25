"""Optional CPU and CUDA reductions for dense and binned aligned inference."""

import ctypes
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import jax
import jax.numpy as jnp

_LIBRARIES = {}


def registered_library(target):
    """Return the loaded library for a registered target, or None."""
    return _LIBRARIES.get(target)


def retain_library(target, library):
    """Keep the native library alive for the lifetime of its FFI target."""
    _LIBRARIES[target] = library


def compile_native(
    directory,
    backend,
    *,
    architecture=None,
    waveform=False,
    grouped=False,
    compact=False,
    shared_ratios=False,
    grouped_variant=None,
    fast=False,
    fit_powers=False,
    native_arch=True,
    cache=None,
):
    """Build the selected FFI handler explicitly outside the package.

    The split variant specializes grouped CUDA walks for banded tables
    with ten calibration nodes. The pipeline variant additionally requires two
    detectors, at most 320 grid edges, a chirp shift and one proposal per
    step. It uses mixed precision inside walks only. The windowed variant
    also requires the ten-node splines of each detector to fit local
    windows of five nodes. The factored variant adds precomputed
    frequency and mass powers to this same windowed layout. The
    concurrent variant overlaps the detector chart with the two
    distance-independent parts of this factored waveform setup. The fast
    variant enables end-to-end float32 walks with out-of-cube skipping,
    coalesced per-bin B-spline contractions, -use_fast_math on CUDA and
    SIMD vectorization on CPU, alongside the fused fp64 exact likelihood.
    With fast=True, fit_powers=True selects an experimental fp64
    factorization only for full phase fits in the native walk. This
    changes rounding and requires the extended fit packet.
    Pass a NativeCache to reuse a compatible build across processes.
    """
    source = Path(__file__).with_suffix(".cc")
    output = Path(directory).resolve() / f"aligned_{backend}.so"
    if type(fast) is not bool or type(native_arch) is not bool:
        raise ValueError("Expected boolean fast and native_arch flags")
    if type(fit_powers) is not bool or (fit_powers and not fast):
        raise ValueError("fit_powers requires a boolean flag and fast=True")
    if fast:
        if not waveform:
            raise ValueError("fast build requires waveform=True")
        if grouped_variant is not None and grouped_variant != "fast":
            raise ValueError("fast cannot be combined with another grouped_variant")
        if backend == "cuda":
            grouped = True
            grouped_variant = "fast"
    if backend == "cpu":
        args = ["c++", "-fPIC"]
        if sys.platform == "linux":
            args.append("-fopenmp")
        if fast:
            if native_arch:
                args.append("-march=native")
            args.extend(["-fno-math-errno", "-fno-trapping-math", "-DJIM_FAST_WALKS"])
    elif backend == "cuda" and architecture and architecture.isdigit():
        args = ["nvcc", "-x", "cu", "-Xcompiler=-fPIC", f"-arch=sm_{architecture}"]
    else:
        raise ValueError("Expected cpu or cuda with a numeric architecture")
    if type(grouped) is not bool or (grouped and backend != "cuda"):
        raise ValueError("grouped requires a CUDA build and a boolean flag")
    if type(compact) is not bool or (compact and not grouped):
        raise ValueError("compact requires grouped CUDA and a boolean flag")
    if type(shared_ratios) is not bool or (
        shared_ratios and not (grouped and waveform)
    ):
        raise ValueError("Shared ratios require grouped CUDA waveforms")
    if grouped_variant is not None:
        if (
            grouped_variant
            not in (
                "pair",
                "packed",
                "split",
                "pipeline",
                "windowed",
                "factored",
                "concurrent",
                "fast",
            )
            or not (grouped and waveform)
            or shared_ratios
            or compact
        ):
            raise ValueError("Expected an isolated grouped walk variant")
        flags = {
            "pair": "-DJIM_PAIR_WALKS",
            "packed": "-DJIM_PACKED_SOLVES",
            "split": "-DJIM_SPLIT_COLUMNS",
            "pipeline": "-DJIM_PIPELINED_WALKS",
            "windowed": "-DJIM_WINDOWED_WALKS",
            "factored": "-DJIM_FACTORED_WALKS",
            "concurrent": "-DJIM_CONCURRENT_WALKS",
            "fast": "-DJIM_FAST_WALKS",
        }
        args.append(flags[grouped_variant])
        if grouped_variant == "fast":
            args.append("-use_fast_math")
        if grouped_variant == "concurrent":
            args.append(flags["factored"])
        if grouped_variant in ("factored", "concurrent"):
            args.append(flags["windowed"])
        if grouped_variant in ("windowed", "factored", "concurrent"):
            args.append(flags["pipeline"])
    if shared_ratios:
        args.append("-DJIM_SHARED_RATIOS")
    if compact:
        args.append("-DJIM_COMPACT_WALKS")
    if grouped:
        args.append("-DJIM_GROUPED_WALKS")
    with TemporaryDirectory(dir=output.parent) as include:
        if waveform:
            from ripplegw.waveforms.cbc import native

            Path(include, "ripple_coefficients.inc").write_text(
                native.coefficient_source(factored=True)
                if grouped_variant in ("factored", "concurrent")
                else native.coefficient_source()
            )
            if fast or grouped_variant == "fast":
                Path(include, "ripple_fast_tables.inc").write_text(
                    native.fast_table_source()
                )
            args.extend(
                [
                    "-DRIPPLE_ALIGNED",
                    f"-I{include}",
                    f"-I{Path(native.__file__).parent}",
                ]
            )
            output = output.with_name(f"waveform_{backend}.so")
        if grouped:
            output = output.with_name("grouped_" + output.name)
        if compact:
            output = output.with_name("compact_" + output.name)
        if grouped_variant is not None:
            output = output.with_name(grouped_variant + "_" + output.name)
        elif fast:
            output = output.with_name("fast_" + output.name)
        if shared_ratios:
            output = output.with_name("shared_" + output.name)
        if fit_powers:
            args.append("-DJIM_FACTORED_FIT")
            output = output.with_name("fit_powers_" + output.name)
        args.extend(["-O3", "-std=c++17", "-shared", f"-I{jax.ffi.include_dir()}"])
        if cache is None:
            subprocess.run([*args, str(source), "-o", str(output)], check=True)
        else:
            cache.build(args, source, Path(include), output)
    return output


def register_native(path, backend):
    """Register a locally built shared library for this process and platform."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    target = f"aligned_{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        target,
        jax.ffi.pycapsule(lib.aligned_reduce),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    _LIBRARIES[target] = lib
    return target


def portable(wave, network, beam, ratio):
    """Compute the same first-order outputs with differentiable JAX operations."""
    f, a, phase, da, dp = wave
    re, im, w = jnp.moveaxis(network, 1, 0)
    phasor = (beam[:, 0] + 1j * beam[:, 1])[:, None] * jnp.exp(
        1j * (phase - 2 * jnp.pi * f * beam[:, 2, None])
    )
    h = a * phasor
    observed = re + 1j * im
    score = w * jnp.conj(observed - h)
    return jnp.stack(
        [
            jnp.sum(w * ((jnp.conj(observed) - 0.5 * jnp.conj(h)) * h).real),
            jnp.sum((score * (da + 1j * a * dp) * phasor).real),
            jnp.sum((score * (-2j * jnp.pi * f) * h).real),
            jnp.sum((score * (-h / ratio)).real),
        ]
    )


def fused(wave, network, beam, ratio, *, kernel=None):
    """Return log likelihood ratio and chirp-shift, time and distance-ratio slopes.

    Pass rows of Hz, signed amplitude, phase, amplitude and phase chirp
    derivatives. Per detector supply data real, imaginary and 4 df/PSD rows
    and a triple of complex beam components and total delay in seconds.
    Inputs must be finite fp64 arrays with positive distance ratio. Supply
    a registered native target for this device or omit it for portable JAX.
    """
    args = (wave, network, beam, ratio)
    if any(x.dtype != jnp.float64 for x in args):
        raise TypeError("Expected fp64 arrays")
    if (
        wave.ndim != 2
        or wave.shape[0] != 5
        or not wave.shape[1]
        or network.ndim != 3
        or not network.shape[0]
        or network.shape[1:] != (3, wave.shape[1])
        or beam.shape != (network.shape[0], 3)
        or ratio.shape != ()
    ):
        raise ValueError("Inconsistent aligned likelihood dimensions")
    if kernel is None:
        return portable(*args)
    if kernel not in _LIBRARIES:
        raise ValueError("Unknown native target")
    shape = jax.ShapeDtypeStruct(((wave.shape[1] + 255) // 256, 4), jnp.float64)
    call = jax.ffi.ffi_call(kernel, shape, vmap_method="sequential")

    @jax.custom_jvp
    def native(*xs):
        return call(*xs).sum(axis=0)

    @native.defjvp
    def derivative(primals, tangents):
        return native(*primals), jax.jvp(portable, primals, tangents)[1]

    return native(*args)


def register_products(
    path, backend, *, batched=False, direct=False, graph=False, reduced=False
):
    """Register the calibrated product kernel independently of the scalar reduction."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    variants = sum((direct, graph, reduced))
    if variants > 1 or (variants and not batched) or (graph and backend != "cuda"):
        raise ValueError("Choose one batched variant. Graph capture requires CUDA")
    lib = ctypes.CDLL(os.fspath(path))
    prefix = "batched_" if batched else ""
    if reduced:
        prefix = "reduced_"
    elif direct:
        prefix = "direct_"
    elif graph:
        prefix = "graph_"
    target = f"detector_products_{prefix}{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        target,
        jax.ffi.pycapsule(getattr(lib, prefix + "detector_products")),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    _LIBRARIES[target] = lib
    return target


def weighted_products(wave, data, weight, *, kernel):
    """Return per-frequency complex overlap and power for calibration.

    Reduced targets also return the complex overlap sum and power sum.
    """
    if kernel not in _LIBRARIES or not kernel.startswith("detector_products_"):
        raise ValueError("Unknown product target")
    if (
        wave.ndim != 1
        or not wave.size
        or wave.shape != data.shape
        or wave.shape != weight.shape
    ):
        raise ValueError("Expected matching nonempty vectors")
    if (
        wave.dtype != jnp.complex128
        or data.dtype != jnp.complex128
        or weight.dtype != jnp.float64
    ):
        raise TypeError("Expected double precision")
    reduced = kernel.startswith("detector_products_reduced_")
    direct = reduced or kernel.startswith("detector_products_direct_")
    mapped = direct or kernel.startswith(
        ("detector_products_batched_", "detector_products_graph_")
    )
    if direct:
        result = (
            jax.ShapeDtypeStruct(wave.shape, wave.dtype),
            jax.ShapeDtypeStruct(weight.shape, weight.dtype),
        )
        if reduced:
            result = (
                *result,
                jax.ShapeDtypeStruct(((wave.size + 255) // 256, 3), weight.dtype),
            )
    else:
        result = jax.ShapeDtypeStruct((3, wave.size), jnp.float64)
    call = jax.ffi.ffi_call(
        kernel, result, vmap_method="expand_dims" if mapped else "sequential"
    )

    @jax.custom_jvp
    def native(h, d, w):
        if reduced:
            z, power, partials = call(h, d, w)
            re, im, total = partials.sum(axis=0)
            return z, power, re + 1j * im, total
        if direct:
            return tuple(call(h, d, w))
        rows = call(jnp.stack([h.real, h.imag]), jnp.stack([d.real, d.imag, w]))
        return rows[0] + 1j * rows[1], rows[2]

    @native.defjvp
    def derivative(primals, tangents):
        def algebra(h, d, w):
            z, power = w * d.conj() * h, w * (h.real**2 + h.imag**2)
            return (z, power, z.sum(), power.sum()) if reduced else (z, power)

        return native(*primals), jax.jvp(algebra, primals, tangents)[1]

    return native(wave, data, weight)


def register_bins(path, backend, *, project=False):
    """Register a relative-bin contraction, optionally fusing strain and projection."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    symbol = "projected_moments" if project else "binned_moments"
    target = f"{symbol}_{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        target,
        jax.ffi.pycapsule(getattr(lib, symbol)),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    _LIBRARIES[target] = lib
    return target


def register_transition(path, backend):
    """Register a single-precision walker update for the selected device."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Unknown backend")
    lib = ctypes.CDLL(os.fspath(path))
    target = f"de_transition_{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        target,
        jax.ffi.pycapsule(lib.de_transition),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    _LIBRARIES[target] = lib
    return target


def transition(
    points,
    values,
    trial,
    levels,
    inside,
    threshold,
    diff,
    gamma,
    jitter,
    active,
    *,
    kernel,
):
    """Accept scored rows and apply a fresh DE displacement to the selected rows."""
    if (
        not isinstance(kernel, str)
        or not kernel.startswith("de_transition_")
        or kernel not in _LIBRARIES
    ):
        raise ValueError("Expected registered transition kernel")
    if (
        points.ndim != 2
        or not points.size
        or trial.shape != points.shape
        or diff.shape != points.shape
        or jitter.shape != points.shape
        or active.shape != points.shape
        or gamma.shape != (points.shape[0], 1)
    ):
        raise ValueError("Expected nonempty walker matrices of equal shape")
    if (
        not values.shape == levels.shape == inside.shape == (points.shape[0],)
        or threshold.shape != ()
    ):
        raise ValueError("Expected one score per walker and a scalar threshold")
    if (
        active.dtype != jnp.bool_
        or inside.dtype != jnp.bool_
        or any(
            x.dtype != jnp.float32
            for x in (points, values, trial, levels, threshold, diff, gamma, jitter)
        )
    ):
        raise TypeError("Expected float32 walker state and boolean mask")
    matrix = jax.ShapeDtypeStruct(points.shape, points.dtype)
    vector = jax.ShapeDtypeStruct(values.shape, values.dtype)
    mask = jax.ShapeDtypeStruct(inside.shape, inside.dtype)
    call = jax.ffi.ffi_call(kernel, (matrix, vector, matrix, mask, mask, mask))
    return tuple(
        call(
            points,
            values,
            trial,
            levels,
            inside,
            threshold,
            diff,
            gamma[:, 0],
            jitter,
            active,
        )
    )
