"""Matched-filter initialization for aligned signals with a known prior.

The search uses a face-on PhenomD bank even for the tidal model. It
maximizes over phase and arrival time independently in each detector.
This is a fiducial estimate, not a coherent posterior or a sky solution.
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

_BBH = "IMRPhenomD"
_BNS = "IMRPhenomD_NRTidalv2"


class Trigger(NamedTuple):
    """Loudest bank row and per-detector arrival seconds from segment start."""

    chirp_mass: float
    q: float
    chi: float
    arrival: dict[str, float]
    snr_squared: dict[str, float]
    n_templates: int


def template_bank(waveform, mass_bounds, q_min):
    """Return rows of chirp mass in solar masses, mass ratio and equal spin."""
    limits = np.asarray(mass_bounds)
    if (
        limits.shape != (2,)
        or limits.dtype.kind not in "iuf"
        or not np.isfinite(limits).all()
        or not 0 < limits[0] < limits[1]
        or not 0 < q_min <= 1
    ):
        raise ValueError("Invalid search bounds")
    if waveform == _BBH:
        step, ratios, spins = 0.01, (1.0, 0.5, 0.25), (-0.2, 0.15, 0.5)
    elif waveform == _BNS:
        step, ratios, spins = 1e-4, (0.9,), (0.0,)
    else:
        raise ValueError("Unsupported search waveform")
    ratios = [q for q in ratios if q >= q_min]
    if not ratios:
        raise ValueError("No templates inside mass ratio bounds")
    masses = np.clip(np.exp(np.arange(*np.log(limits), step)), *limits)
    if not masses.size:
        raise ValueError("Empty mass grid")
    return np.stack(np.meshgrid(masses, ratios, spins, indexing="ij"), axis=-1).reshape(
        -1, 3
    )


@partial(jax.jit, static_argnames=("n_fft", "batch_size"))
def _filter(bank, f, reference, weight, weighted_data, mask, *, n_fft, batch_size):
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    def one(row):
        mc, q, chi = row
        params = jnp.array([mc, q / (1 + q) ** 2, chi, chi, 1.0, 0.0, 0.0])
        amplitude, phase = aligned_parts(f, params, reference)
        h = amplitude * jnp.exp(1j * phase)
        peak = jnp.max(jnp.abs(h))
        h = (h / jnp.where(peak == 0, 1.0, peak)).astype(weighted_data.dtype)
        norm = jnp.sum(weight * jnp.abs(h) ** 2, axis=-1)
        # Omitting the grid's starting frequency rotates the complex
        # correlation by a unit phasor and leaves its magnitude unchanged.
        corr = n_fft * jnp.fft.ifft(weighted_data * h.conj(), n=n_fft, axis=-1)
        power = jnp.abs(corr) ** 2 / jnp.where(norm == 0, 1.0, norm)[:, None]
        selected = jnp.where(mask, power, -1.0)
        return jnp.max(selected, axis=1), jnp.argmax(selected, axis=1)

    return jax.lax.map(one, bank, batch_size=batch_size)


def search(
    settings, frequencies, data, psd, *, mixed=False, batch_size=None, window=0.15
):
    """Find a fiducial on the original uniform band using raw detector arrays.

    Set mixed=True for float32 filtering. Unlike an all-float32 search,
    ripple generates the normalized template in float64 before conversion.
    Return clock positions in float64 even for mixed filtering. The tidal
    search stops at 1024 Hz. Supply GPS trigger and segment start in seconds.
    A prefix of positive infinite PSD bins has zero weight, allowing a different low
    frequency cutoff for each detector. Each detector needs usable bins.
    """
    if not jax.config.x64_enabled:
        raise ValueError("Enable double precision before importing ripple")
    if type(mixed) is not bool:
        raise ValueError("Expected a boolean precision flag")
    if not np.isfinite(settings["f_ref"]) or settings["f_ref"] <= 0:
        raise ValueError("Invalid reference frequency")
    names = settings["detectors"]
    if (
        not names
        or len(set(names)) != len(names)
        or any(set(x) != set(names) for x in (data, psd))
    ):
        raise ValueError("Invalid detector network")
    f = np.asarray(frequencies)
    df = settings["df"]
    if (
        f.ndim != 1
        or f.size < 2
        or f.dtype != np.float64
        or f[0] <= 0
        or not np.isfinite(f).all()
        or not np.isfinite(df)
        or df <= 0
        or not np.allclose(np.diff(f), df, rtol=1e-10, atol=0)
    ):
        raise ValueError("Invalid frequency grid")
    strain = np.stack([data[d] for d in names])
    noise = np.stack([psd[d] for d in names])
    if (
        strain.shape != (len(names), len(f))
        or noise.shape != strain.shape
        or strain.dtype != np.complex128
        or noise.dtype != np.float64
        or not np.isfinite(strain).all()
        or not (noise > 0).all()
    ):
        raise ValueError("Invalid strain or PSD")
    finite = np.isfinite(noise)
    if (finite[:, :-1] & ~finite[:, 1:]).any():
        raise ValueError("PSD masks must form a low-frequency prefix")
    model = settings["waveform"]
    bounds = settings["bounds"]
    bank = template_bank(model, bounds["M_c"], bounds["q_min"])
    if model == _BNS:
        f = f[f <= 1024]
        if len(f) < 2:
            raise ValueError("Insufficient tidal search band")
    n_fft = 1 << (len(f) - 1).bit_length()
    times = np.arange(n_fft) / (n_fft * df)
    trigger = settings["gps"] - settings["start"]
    period = 1 / df
    offsets = (times - trigger + period / 2) % period - period / 2
    mask = np.abs(offsets) <= window
    if not np.isfinite(window) or not mask.any():
        raise ValueError("Empty or invalid arrival window")
    if batch_size is None:
        batch_size = 32 if model == _BNS else max(1, 2**31 // (32 * len(names) * n_fft))
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Expected a positive batch size")
    # Normalize first in double precision. Inverse strain PSDs exceed
    # float32 range. The scale cancels from the squared matched filter.
    if not np.isfinite(noise[:, : len(f)]).any(axis=1).all():
        raise ValueError("No usable PSD bins for a detector")
    weights = 4 * df / noise[:, : len(f)]
    scale = weights.max()
    weighted = strain[:, : len(f)] * weights / np.sqrt(scale)
    weights = weights / scale
    if mixed:
        weights = weights.astype(np.float32)
        weighted = weighted.astype(np.complex64)
    size = max(256, 1 << (len(bank) - 1).bit_length())
    padded = np.pad(bank, ((0, size - len(bank)), (0, 0)), mode="edge")
    scores, indices = _filter(
        padded,
        f,
        settings["f_ref"],
        weights,
        weighted,
        mask,
        n_fft=n_fft,
        batch_size=min(size, batch_size),
    )
    scores = np.asarray(scores[: len(bank)], dtype=float)
    total = scores.sum(axis=1)
    if not np.isfinite(total).all() or not total.max() > 0:
        raise ValueError("No finite positive network peak")
    best = int(total.argmax())
    arrival = times[np.asarray(indices[best])]
    return Trigger(
        *map(float, bank[best]),
        dict(zip(names, arrival.tolist(), strict=True)),
        dict(zip(names, scores[best].tolist(), strict=True)),
        len(bank),
    )
