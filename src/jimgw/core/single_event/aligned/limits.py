"""Limits of the native final stage that can be checked before any sampling."""

import numpy as np

# The native check kernel handles one replaced point per thread.
_CUDA_DELETE_LIMIT = 1024
# Calibration widths of the fast walk. Far outside this range, the single-precision determinant is not finite on CUDA.
WIDTH_RANGE = (1e-5, 1e3)


def check_schedule(
    n_live: int, n_delete: int, steps: int, max_iter: int, *, cuda: bool
) -> None:
    """Refuse a final schedule that the native walk cannot run.

    Args:
        n_live: Number of live points.
        n_delete: Number of points replaced in each batch.
        steps: Number of walk steps.
        max_iter: Largest number of batches.
        cuda: Whether the stage runs on CUDA.

    Raises:
        ValueError: If a count is outside the supported range.
    """
    if (
        any(type(n) is not int for n in (n_live, n_delete, steps, max_iter))
        or not 1 <= n_delete <= n_live - 4
        or (n_live - n_delete) % 2
        or n_live > 8192
        or not 1 <= steps <= 1024
        or not 1 <= max_iter <= 65536
        or max_iter * n_delete > 2**20
    ):
        raise ValueError(
            "Invalid edge stage size: final_edge_fit supports at most 8192 live points, "
            "1024 steps, 65536 batches and 1048576 replaced points in total"
        )
    if cuda and n_delete > _CUDA_DELETE_LIMIT:
        raise ValueError(
            f"Invalid edge stage size: final_edge_fit on cuda replaces at most "
            f"{_CUDA_DELETE_LIMIT} points at once"
        )


def widths_in_range(widths: np.ndarray) -> bool:
    """Whether the fast walk supports all calibration widths, allowing for limits in single precision."""
    low, high = WIDTH_RANGE
    return bool(np.all((widths >= low * (1 - 1e-7)) & (widths <= high * (1 + 1e-7))))


def has_single_precision_interior(low: float, high: float) -> bool:
    """Whether the single-precision chart has a point strictly inside an interval.

    The chart moves both bounds inwards by 1e-5 of the width before the comparison.
    """
    a, b = np.float32(low), np.float32(high)
    margin = np.float32(1e-5) * (b - a)
    return bool(np.nextafter(a + margin, np.float32(np.inf)) < b - margin)
