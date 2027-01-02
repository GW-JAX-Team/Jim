"""Calibration uncertainty envelopes for the aligned event pipeline."""

from pathlib import Path
from typing import Literal

import numpy as np

CalibrationCorrection = Literal["data", "template"]
CALIBRATION_NODES = 10


def read_envelope(
    path: Path,
    f_min: float,
    f_max: float,
    correction: CalibrationCorrection,
    *,
    min_width: float,
) -> dict[str, np.ndarray]:
    """Convert a calibration envelope to Gaussian priors on spline nodes.

    The file has the seven columns of the LIGO-Virgo-KAGRA envelopes: frequency,
    median amplitude, median phase, lower amplitude, lower phase, upper amplitude
    and upper phase, with phases in radians. The conversion follows
    ``CalibrationPriorDict.from_envelope_file`` in bilby (MIT, see NOTICE.md).

    Args:
        path: Text file with the envelope of one detector.
        f_min: Frequency of the first node in Hz.
        f_max: Frequency of the last node in Hz.
        correction: ``"data"`` if the envelope corrects the data, ``"template"`` if
            it corrects the waveform.
        min_width: Smallest standard deviation returned at a node.

    Returns:
        Node frequencies ``f``, means ``mu_A`` and ``mu_phi`` and standard
        deviations ``sigma_A`` and ``sigma_phi``.

    Raises:
        ValueError: If the file is malformed, does not cover the analysis band, or has
            an amplitude that is not positive or a negative width after interpolation.
    """
    from scipy.interpolate import InterpolatedUnivariateSpline

    try:
        table = np.loadtxt(path, dtype=float, ndmin=2)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read calibration envelope {path}: {exc}") from exc
    if table.shape[1:] != (7,) or len(table) < 4 or not np.isfinite(table).all():
        raise ValueError(
            f"Calibration envelope {path} needs seven finite columns and at least four rows"
        )
    f, amp, phase, amp_low, phase_low, amp_high, phase_high = table.T
    if f[0] <= 0 or np.any(np.diff(f) <= 0):
        raise ValueError(
            f"Calibration envelope {path} needs positive increasing frequencies"
        )
    if min(amp.min(), amp_low.min(), amp_high.min()) <= 0:
        raise ValueError(f"Calibration envelope {path} needs positive amplitudes")
    check_coverage(f, f_min, f_max, f"Calibration envelope {path}")
    if correction == "data":
        amp, amp_low, amp_high = 1 / amp, 1 / amp_low, 1 / amp_high
        phase = -phase
    nodes = np.geomspace(f_min, f_max, CALIBRATION_NODES)

    def at_nodes(values):
        return InterpolatedUnivariateSpline(np.log(f), values)(np.log(nodes))

    mean = at_nodes(amp - 1)
    if np.any(mean <= -1):
        raise ValueError(
            f"Calibration envelope {path} has an interpolated amplitude that is not positive"
        )
    # The likelihood varies the amplitude after the mean correction.
    sigma_A = at_nodes(np.abs(amp_high - amp_low) / 2) / (1 + mean)
    sigma_phi = at_nodes(np.abs(phase_high - phase_low) / 2)
    if min(sigma_A.min(), sigma_phi.min()) < -min_width:
        raise ValueError(
            f"Calibration envelope {path} has a negative interpolated width. "
            "It needs more rows where its width changes quickly"
        )
    return {
        "f": nodes,
        "mu_A": mean,
        "mu_phi": at_nodes(phase),
        "sigma_A": np.maximum(sigma_A, min_width),
        "sigma_phi": np.maximum(sigma_phi, min_width),
    }


def check_coverage(
    frequencies: np.ndarray, f_min: float, f_max: float, label: str
) -> None:
    """Require tabulated frequencies to cover the band, allowing for rounded values."""
    lo, hi = float(np.min(frequencies)), float(np.max(frequencies))
    if lo > f_min * (1 + 1e-6) or hi < f_max * (1 - 1e-6):
        raise ValueError(
            f"{label} covers {lo:g} to {hi:g} Hz, not the band {f_min:g} to {f_max:g} Hz"
        )
