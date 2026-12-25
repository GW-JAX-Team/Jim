"""Fit the arrival time from the likelihood edges of a two-detector CPU walk."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np


def edge_weights(grid, sparse, uv):
    """Project the weighted midpoint fit onto the exact likelihood-edge layout.

    Each bin's three moments integrate (1-u)^2, u^2 and 2u(1-u).
    Their sum is its signal power. A waveform-only edge subdivides one
    bin, whose powers must be added before computing the fit centres.
    """
    full, fit, raw = map(np.asarray, (grid, sparse, uv))
    for f in (full, fit):
        if (
            f.ndim != 1
            or not 3 <= len(f) <= 320
            or f.dtype != np.float64
            or not np.isfinite(f).all()
            or f[0] <= 0
            or not (np.diff(f) > 0).all()
        ):
            raise ValueError("Invalid frequency grid")
    if (
        raw.shape != (2, len(full) - 1, 3)
        or raw.dtype != np.float64
        or not np.isfinite(raw).all()
        or (raw < 0).any()
    ):
        raise ValueError("Invalid detector moments")
    keep = np.arange(len(full))
    if len(full) == len(fit) + 1:
        keep = np.delete(keep, 1)
    if not np.array_equal(fit, full[keep]):
        raise ValueError(
            "Fit edges must match the likelihood except for its optional second edge"
        )
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            power = np.add.reduceat(raw.sum(axis=(0, 2)), keep[:-1])
            if np.count_nonzero(power) < 2:
                raise ValueError("Degenerate fit weights")
            centre = (fit[:-1] + fit[1:]) / 2
            w = power / power.sum()
            x = centre - np.sum(w * centre)
            per_bin = w * x / np.sum(w * x**2)
            weights = np.zeros(len(full))
            weights[keep[:-1]] += per_bin / 2
            weights[keep[1:]] += per_bin / 2
            values = weights.astype(np.float32)
        except FloatingPointError as exc:
            raise ValueError("Unrepresentable fit weights") from exc
    if not (np.min(values) < 0 < np.max(values)):
        raise ValueError("Unrepresentable fit weights")
    return values


class Adapter:
    """Build the CPU edge loop and detector scorer with a time output.

    Pass a NativeCache to reuse a compatible build across processes.
    """

    translation = Path(__file__).with_suffix(".cpp")

    def __init__(self, cache=None):
        self.cache = cache

    def build(self, args, source, include, output):
        """Compile the edge row from the waveform and detector loops of the CPU walk."""
        body = (source.parent / "aligned_cpu_fast.h").read_text()
        start = body.index("    ripple_fast::PhaseWaveF32 pw;")
        after = body.index("    const float ra = tidal ?", start)
        end = body.index("    if (!std::isfinite(score)", after)
        edges = body[start:after]
        if edges.count("ripple_fast::eval_edge_f32(") != 1:
            raise ValueError("Unexpected waveform loop")
        (include / "proposal_edges.inc").write_text(edges)
        (include / "proposal_score.inc").write_text(body[after:end])
        flags = [*args, f"-I{source.parent}"]
        if self.cache is None:
            subprocess.run(
                [*flags, str(self.translation), "-o", str(output)], check=True
            )
        else:
            self.cache.build(flags, self.translation, include, output)


def shift(library, weights, delta):
    """Return the clipped time shift fitted from edge phases."""
    from jimgw.core.single_event.aligned.proposals import SHIFT_MAX

    a, b = map(np.asarray, (weights, delta))
    if (
        a.ndim != 1
        or len(a) < 3
        or a.shape != b.shape
        or a.dtype != np.float32
        or b.dtype != np.float32
    ):
        raise ValueError("Invalid phase rows")
    call = ctypes.CDLL(str(library)).probe_shift
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    call.argtypes = [fp, fp, ctypes.c_int, ctypes.c_float]
    call.restype = ctypes.c_float
    value = call(np.ascontiguousarray(a), np.ascontiguousarray(b), len(a), SHIFT_MAX)
    if not np.isfinite(value):
        raise ValueError("Nonfinite phase reduction")
    return value


def observe(library, walk, weights, rows):
    """Return the physical channels and edge residuals of each row."""
    return _evaluate(library, walk, weights, rows, compact=False)


def initial(library, walk, weights, rows):
    """Retain just the physical time and likelihood level of each initial row."""
    return _evaluate(library, walk, weights, rows, compact=True)


def _evaluate(library, walk, weights, rows, *, compact):
    from ripplegw.waveforms.cbc import aligned

    from jimgw.core.single_event.aligned.proposals import SHIFT_MAX

    cfg, box, grid, data, sigma = map(np.asarray, walk.buffers)
    weights, rows = map(np.asarray, (weights, rows))
    n = weights.size
    places = ((n + 31) // 32) * 32
    if (
        cfg.shape != (70,)
        or cfg[22] != 0
        or cfg[39] != 0
        or box.shape != (24,)
        or weights.shape != (n,)
        or not 33 <= n <= 64
        or not weights.min() < 0 < weights.max()
        or grid.shape != (3 * places + 2, 4)
        or grid[-1, 1] != n
        or grid[-2, 3] != 0
        or data.shape != (2, 12 * places + 10, 4)
        or sigma.shape != (2, 20, 10)
        or rows.ndim != 2
        or not 1 <= len(rows) <= (32768 if compact else 1024)
        or rows.shape[1] != 10
    ):
        raise ValueError(
            "Expected a two-detector IMRPhenomD grid and an unshifted chart"
        )
    buffers = [cfg, box, grid, data, sigma, weights, rows]
    for i, buf in enumerate(buffers):
        if (
            buf.dtype != (np.float64 if i < 2 else np.float32)
            or not np.isfinite(buf).all()
        ):
            raise ValueError("Invalid edge observation buffer")
    rd, damp = [
        np.ascontiguousarray(a, dtype=np.float32)
        for a in (aligned.tables.QNMData_fRD, aligned.tables.QNMData_fdamp)
    ]
    if rd.shape != damp.shape or rd.ndim != 1:
        raise ValueError("Invalid QNM tables")
    lib = ctypes.CDLL(str(library))
    if compact:
        result = np.empty(len(rows))
        residual = np.empty(len(rows), dtype=np.float32)
        call = lib.selected_initial
    else:
        result = np.full((len(rows), 15), np.nan)
        residual = np.full((len(rows), n), np.nan, dtype=np.float32)
        call = lib.probe_row
    fp = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
    dp = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    call.argtypes = [
        dp,
        dp,
        *([fp] * 7),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_float,
        dp,
        fp,
    ]
    call.restype = ctypes.c_int
    code = call(
        *map(np.ascontiguousarray, buffers),
        rd,
        damp,
        n,
        len(rows),
        rd.size,
        SHIFT_MAX,
        result,
        residual,
    )
    if code:
        raise ValueError("Native edge evaluation failed")
    return result, residual
