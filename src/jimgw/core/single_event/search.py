"""Matched-filter initialization for aligned signals with a known prior.

The search uses a face-on PhenomD bank even for the tidal model. It
maximizes over phase and arrival time independently in each detector.
This is a fiducial estimate, not a coherent posterior or a sky solution.
"""

from functools import partial
from hashlib import sha256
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


@partial(
    jax.jit,
    static_argnames=("n_fft", "batch_size", "native_template", "inspiral_phase"),
)
def _filter(
    bank,
    f,
    reference,
    weight,
    weighted_data,
    mask,
    *,
    n_fft,
    batch_size,
    native_template=None,
    arrival_indices=None,
    inspiral_phase=False,
):
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    def one(row):
        mc, q, chi = row
        params = jnp.array([mc, q / (1 + q) ** 2, chi, chi, 1.0, 0.0, 0.0])
        if inspiral_phase:
            from ripplegw.waveforms.cbc.aligned import _inspiral_search_parts

            amplitude, phase = _inspiral_search_parts(f, params, reference)
        elif native_template is None:
            amplitude, phase = aligned_parts(f, params, reference)
        else:
            from ripplegw.waveforms.cbc import native

            kernel, spacing = native_template
            amplitude, phase = native.aligned_parts(
                f, params, reference, delta_f=spacing, kernel=kernel
            )
        h = amplitude * jnp.exp(1j * phase)
        peak = jnp.max(jnp.abs(h))
        h = (h / jnp.where(peak == 0, 1.0, peak)).astype(weighted_data.dtype)
        norm = jnp.sum(weight * jnp.abs(h) ** 2, axis=-1)
        # Omitting the grid's starting frequency rotates the complex
        # correlation by a unit phasor and leaves its magnitude unchanged.
        corr = jnp.fft.ifft(weighted_data * h.conj(), n=n_fft, axis=-1)
        if arrival_indices is not None:
            corr = jnp.take(corr, arrival_indices, axis=-1, mode="clip")
        corr = n_fft * corr
        power = jnp.abs(corr) ** 2 / jnp.where(norm == 0, 1.0, norm)[:, None]
        if arrival_indices is not None:
            best = jnp.argmax(power, axis=1)
            return jnp.max(power, axis=1), arrival_indices[best]
        selected = jnp.where(mask, power, -1.0)
        return jnp.max(selected, axis=1), jnp.argmax(selected, axis=1)

    return jax.lax.map(one, bank, batch_size=batch_size)


def _cpu_execution():
    """Require the CPU backend and respect an explicit JAX device override."""
    device = jax.config.jax_default_device
    return jax.default_backend() == "cpu" and getattr(device, "platform", device) in (
        None,
        "cpu",
    )


def _template_backend(target):
    """Match the registered waveform and current execution backend."""
    from ripplegw.waveforms.cbc import native

    lib = native.registered_library(target) if isinstance(target, str) else None
    if lib is not None:
        if _cpu_execution() and target == f"ripple_aligned_cpu_{id(lib)}":
            return "cpu"
        if (
            jax.default_backend() == "gpu"
            and target == f"ripple_aligned_cuda_{id(lib)}"
        ):
            try:
                devices = jax.devices("cuda")
            except RuntimeError:
                devices = []
            device = jax.config.jax_default_device
            if devices and (device is None or device in devices or device == "cuda"):
                return "cuda"
    raise ValueError(
        "native_search requires a registered CPU or CUDA ripple waveform target "
        "for the current device"
    )


def _check_windowed_power(enabled):
    """Keep the optional arrival gather on the CPU."""
    if type(enabled) is not bool:
        raise ValueError("windowed_power must be a boolean")
    if enabled and not _cpu_execution():
        raise ValueError("windowed_power requires CPU execution")


class CheckedBank(NamedTuple):
    """Immutable preflight of a single mixed CPU search. No retained data arrays."""

    context: tuple
    rows: tuple
    winner: tuple
    inspiral_phase: bool = False


_PREFLIGHT = object()
_INSPIRAL_PREFLIGHT = object()


def prepare_checked_bank(
    settings,
    frequencies,
    data,
    psd,
    *,
    batch_size=None,
    window=0.15,
    inspiral_phase=False,
):
    """Check both shapes. Optionally restrict phase only on the shorter tidal bank."""
    if type(inspiral_phase) is not bool:
        raise ValueError("inspiral_phase must be a boolean")
    return search(
        settings,
        frequencies,
        data,
        psd,
        mixed=True,
        batch_size=batch_size,
        window=window,
        checked_bank=_INSPIRAL_PREFLIGHT if inspiral_phase else _PREFLIGHT,
    )


def _fingerprint(value):
    array = np.asarray(value)
    if array.dtype.hasobject or not array.size:
        raise ValueError("Invalid checked bank input")
    return (
        array.dtype.str,
        array.shape,
        sha256(memoryview(np.ascontiguousarray(array)).cast("B")).digest(),
    )


def _winner(trigger):
    # Compare the sign of a zero as well as the detector order.
    return (
        _fingerprint(trigger[:3]),
        trigger.n_templates,
        tuple(trigger.arrival),
        _fingerprint(tuple(trigger.arrival.values())),
        tuple(trigger.snr_squared),
        _fingerprint(tuple(trigger.snr_squared.values())),
    )


def _select(bank, names, times, scores, indices):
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


def _checked_rows(scores, indices, shape, count, mask):
    if scores.shape != shape or indices.shape != shape:
        raise ValueError("Invalid checked bank shape")
    scores, indices = np.asarray(scores[:count]), np.asarray(indices[:count])
    if (
        scores.dtype != np.float32
        or indices.dtype.kind != "i"
        or not np.isfinite(scores).all()
        or np.any(scores < 0)
        or np.any(indices < 0)
        or np.any(indices >= len(mask))
        or not mask[indices].all()
    ):
        raise FloatingPointError("Invalid real scores or arrival indices")
    # Keep real rows in full, before the host score cast.
    return tuple((x.dtype.str, x.shape, x.tobytes()) for x in (scores, indices))


def search(
    settings,
    frequencies,
    data,
    psd,
    *,
    mixed=False,
    batch_size=None,
    window=0.15,
    waveform_kernel=None,
    windowed_power=False,
    padding="power_of_two",
    checked_bank=None,
):
    """Find a fiducial on the original uniform band using raw detector arrays.

    Set mixed=True for float32 filtering. Unlike an all-float32 search,
    ripple generates the normalized template in float64 before conversion.
    Return clock positions in float64 even for mixed filtering. The tidal
    search stops at 1024 Hz. Supply GPS trigger and segment start in seconds.
    A prefix of positive infinite PSD bins has zero weight, allowing a different low
    frequency cutoff for each detector. Each detector needs usable bins.

    An optional registered CPU or CUDA ripple waveform_kernel replaces the
    fp64 PhenomD template calculation, including for the tidal bank.
    The two backends can round differently. Verify the trigger before
    using a new target for inference.

    With windowed_power=True on CPU, gather admissible arrivals from
    the full inverse FFT before computing power. Indices remain relative
    to the start of the segment, including when the window wraps.

    The private batch diagnostic compares both padded shapes before
    network selection. Use batch_once only for exact, prechecked inputs.
    Supply a checked_bank from prepare_checked_bank for a single evaluation
    that refuses changes to any original row, arrival index or trigger.
    """
    preparing = checked_bank is _PREFLIGHT or checked_bank is _INSPIRAL_PREFLIGHT
    if checked_bank is not None and (
        (type(checked_bank) is not CheckedBank and not preparing)
        or mixed is not True
        or padding != "power_of_two"
        or windowed_power is not False
        or waveform_kernel is not None
        or not _cpu_execution()
    ):
        raise ValueError("A checked bank requires the mixed portable CPU search")
    inspiral = checked_bank is _INSPIRAL_PREFLIGHT
    if type(checked_bank) is CheckedBank:
        inspiral = checked_bank.inspiral_phase
    if type(inspiral) is not bool or (inspiral and settings["waveform"] != _BNS):
        raise ValueError("Inspiral phase requires the tidal search bank")
    if not isinstance(padding, str) or padding not in (
        "power_of_two",
        "batch",
        "batch_once",
    ):
        raise ValueError("Unexpected padding mode")
    if padding != "power_of_two" and (waveform_kernel is not None or windowed_power):
        raise ValueError("Batch padding requires the full portable search")
    _check_windowed_power(windowed_power)
    if not jax.config.x64_enabled:
        raise ValueError("Enable double precision before importing ripple")
    if waveform_kernel is not None:
        _template_backend(waveform_kernel)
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
    # Initialize the QNM interpolation tables outside the first JAX trace,
    # after checking x64 and validating the band.
    from ripplegw.waveforms.cbc import aligned  # noqa: F401

    native_template = None
    if waveform_kernel is not None:
        if min(size, batch_size) > 65535:
            raise ValueError("Native search batches support at most 65535 rows")
        # Match the spacing used by aligned_parts for the amplitude cutoff.
        native_template = (waveform_kernel, float(f[1] - f[0]))
    arrival_indices = None
    if windowed_power:
        # Keep absolute order for ties across the segment boundary.
        # Repeat only the last valid time to share an executable between
        # nearby window sizes. It cannot change the first winning index.
        valid = np.flatnonzero(mask)
        width = 1 << (len(valid) - 1).bit_length()
        arrival_indices = np.pad(valid, (0, width - len(valid)), mode="edge")

    count = len(bank)

    def evaluate(size, width, *, inspiral_phase=False):
        padded = (
            np.pad(bank, ((0, size - count), (0, 0)), mode="edge")
            if size > count
            else bank
        )
        return _filter(
            padded,
            f,
            settings["f_ref"],
            weights,
            weighted,
            None if windowed_power else mask,
            n_fft=n_fft,
            batch_size=width,
            native_template=native_template,
            arrival_indices=arrival_indices,
            inspiral_phase=inspiral_phase,
        )

    control = (size, min(size, batch_size))
    width = min(count, batch_size)
    trial = (count + (-count) % width, width)
    if inspiral:
        # Keep the original map width. Narrowing it for a small bank
        # can round scores differently even with the original phase.
        width = control[1]
        trial = (min(size, count + (-count) % width), width)
    if checked_bank is not None:
        # Bind the original arrays too, including masked or truncated bins.
        context = (
            tuple(names),
            model,
            batch_size,
            control,
            trial,
            n_fft,
            inspiral,
            _fingerprint(bounds["M_c"]),
            *map(
                _fingerprint,
                (
                    bounds["q_min"],
                    df,
                    settings["f_ref"],
                    settings["gps"],
                    settings["start"],
                    window,
                    frequencies,
                    strain,
                    noise,
                    bank,
                    mask,
                ),
            ),
        )
        if preparing:
            scores, indices = evaluate(*control)
            rows = _checked_rows(scores, indices, (size, len(names)), count, mask)
            winner = _select(bank, names, times, scores, indices)
            reference = CheckedBank(context, rows, _winner(winner), inspiral)
        else:
            reference = checked_bank
            if context != reference.context:
                raise ValueError("Search inputs differ from preflight")
        scores, indices = evaluate(*trial, inspiral_phase=inspiral)
        rows = _checked_rows(scores, indices, (trial[0], len(names)), count, mask)
        if rows != reference.rows:
            raise FloatingPointError("A real score or arrival index changed")
        candidate = _select(bank, names, times, scores, indices)
        if _winner(candidate) != reference.winner:
            raise FloatingPointError("Search trigger changed")
        return reference if preparing else candidate

    scores, indices = evaluate(*(trial if padding == "batch_once" else control))
    if padding == "batch" and trial != control:
        trial_scores, trial_indices = evaluate(*trial)
        # Changing the mapped shape can change the reduction order.
        # Compare before casting scores or selecting a winning row.
        for field, a, b in (
            ("score", scores, trial_scores),
            ("arrival index", indices, trial_indices),
        ):
            old, new = np.asarray(a[:count]), np.asarray(b[:count])
            if (
                old.shape != (count, len(names))
                or old.shape != new.shape
                or old.dtype != new.dtype
                or old.tobytes() != new.tobytes()
            ):
                raise FloatingPointError(f"Bank padding changed a real {field}")
        scores, indices = trial_scores, trial_indices
    return _select(bank, names, times, scores, indices)
