"""Experimental, opt-in phase and calibration marginalized relative binning."""

from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np

from . import likelihood as dense


def edges(ratios):
    """Bisect where any training ratio differs from its chord by more than 5e-5."""
    r = np.asarray(ratios)
    if r.ndim != 2 or not r.size or r.shape[1] < 2 or not np.isfinite(r).all():
        raise ValueError("Invalid training ratios")
    # Keep the original df even when Ripple infers it from the first two frequencies.
    idx = np.unique([0, 1, r.shape[1] - 1])
    grid = np.arange(r.shape[1])
    while True:
        owner = np.searchsorted(idx[1:-1], grid, side="right")
        a, b = idx[owner], idx[owner + 1]
        u = (grid - a) / (b - a)
        error = abs(r - ((1 - u) * r[:, a] + u * r[:, b])).max(axis=0)
        split = (np.maximum.reduceat(error, idx[:-1]) > 5e-5) & (np.diff(idx) > 1)
        if not split.any():
            return idx
        idx = np.sort(np.r_[idx, ((idx[:-1] + idx[1:]) // 2)[split]])


def _usable(fid, weights, allow_cutoff):
    active = fid != 0
    if not active.all() and (not allow_cutoff or np.any(~active[:-1] & active[1:])):
        return False
    return np.any(active & (weights > 0))


def _moment_inputs(fid, weights, data, basis, idx, allow_cutoff):
    fid = np.asarray(fid)
    weights = np.asarray(weights)
    data = np.asarray(data)
    basis = np.asarray(basis)
    idx = np.asarray(idx)
    n = len(fid)
    if (
        fid.shape != (n,)
        or n < 2
        or data.shape != fid.shape
        or weights.shape != fid.shape
        or basis.ndim != 2
        or len(basis) != n
        or not basis.size
        or idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or idx.size < 2
        or idx[0] != 0
        or idx[1] != 1
        or idx[-1] != n - 1
        or np.any(idx[1:] <= idx[:-1])
        or np.any(weights < 0)
        or weights[-1] <= 0
        or np.any((weights[:-1] > 0) & (weights[1:] == 0))
        or not np.isfinite([fid, weights, data]).all()
        or not np.isfinite(basis).all()
        or not _usable(fid, weights, allow_cutoff)
    ):
        raise ValueError("Invalid adaptive bin inputs")
    return fid, weights, data, basis, idx


def moments(fid, weights, data, basis, idx, *, allow_cutoff=False):
    """Integrate the nodal interpolation functions and all pairwise calibration products."""
    fid, weights, data, basis, idx = _moment_inputs(
        fid, weights, data, basis, idx, allow_cutoff
    )
    n = len(fid)
    grid = np.arange(n)
    owner = np.searchsorted(idx[1:-1], grid, side="right")
    u = (grid - idx[owner]) / np.diff(idx)[owner]
    b = np.column_stack([np.ones(n), basis])

    def diagonal(y, exponent):
        left = np.add.reduceat(y * (1 - u)[:, None] ** exponent, idx[:-1], axis=0)
        right = np.add.reduceat(y * u[:, None] ** exponent, idx[:-1], axis=0)
        return np.pad(left, ((0, 1), (0, 0))) + np.pad(right, ((1, 0), (0, 0)))

    match = diagonal((weights * data.conj() * fid)[:, None] * b, 1)
    # Pack only the upper triangle of the symmetric calibration Gram matrix.
    i, j = np.triu_indices(b.shape[1])
    power = (weights * abs(fid) ** 2)[:, None] * b[:, i] * b[:, j]
    cross = np.add.reduceat(power * (2 * u * (1 - u))[:, None], idx[:-1], axis=0)
    return tuple(map(jnp.asarray, (match, diagonal(power, 2), cross)))


def _terms(ratio, match, diag, cross):
    z = ratio @ match
    upper = (ratio.conj() * ratio).real @ diag + (
        ratio[:-1].conj() * ratio[1:]
    ).real @ cross
    return z, upper


def _native_terms(kernel, ratio, match, diag, cross, *, projection=None):
    from jimgw.core.single_event import fused

    prefix = "binned_moments_" if projection is None else "projected_moments_"
    if (
        not isinstance(kernel, str)
        or not kernel.startswith(prefix)
        or fused.registered_library(kernel) is None
    ):
        raise ValueError("Expected registered binned kernel")
    if ratio.ndim != 1 or ratio.size < 2 or match.ndim != 2 or not match.shape[1]:
        raise ValueError("Expected nonempty bin arrays")
    n, k = match.shape
    packed = k * (k + 1) // 2
    if ratio.size != n or diag.shape != (n, packed) or cross.shape != (n - 1, packed):
        raise ValueError("Inconsistent bin tables")
    if (
        ratio.dtype != jnp.complex128
        or match.dtype != jnp.complex128
        or diag.dtype != jnp.float64
        or cross.dtype != jnp.float64
    ):
        raise TypeError("Expected fp64 bin tables and ratios")
    call = jax.ffi.ffi_call(
        kernel,
        (
            jax.ShapeDtypeStruct((k,), match.dtype),
            jax.ShapeDtypeStruct((packed,), diag.dtype),
        ),
        vmap_method="expand_dims",
    )

    algebra = _terms if projection is None else _projected_terms

    @jax.custom_jvp
    def native(*args):
        return tuple(call(*args))

    @native.defjvp
    def derivative(primals, tangents):
        return native(*primals), jax.jvp(algebra, primals, tangents)[1]

    if projection is None:
        return native(ratio, match, diag, cross)
    grid, amp, phase, beam = projection
    return native(grid, ratio, amp, phase, beam, match, diag, cross)


def _projected_terms(grid, ref, amp, phase, beam, match, diag, cross):
    h = (
        amp
        * (beam[0] + 1j * beam[1])
        * jnp.exp(1j * (phase - 2 * jnp.pi * grid * beam[2]))
    )
    return _terms(_ratio(h, ref), match, diag, cross)


def projected_contract(table, grid, ref, amp, phase, beam, *, kernel):
    """Synthesize the aligned mode, project, normalize and contract in one call.

    Supply signed amplitudes, phases in radians and the detector's real and
    imaginary response and arrival time in seconds. Grid (Hz), reference
    strain and interpolation tables are shared across the walker axis.
    """
    if any(v.dtype != jnp.float64 for v in (grid, amp, phase, beam)):
        raise TypeError("Expected fp64 mode inputs")
    if beam.shape != (3,) or not grid.shape == ref.shape == amp.shape == phase.shape:
        raise ValueError("Inconsistent projection inputs")
    return _unpack(
        *_native_terms(kernel, ref, *table, projection=(grid, amp, phase, beam))
    )


def contract(table, ratio, *, kernel=None):
    """Return matched filter, norm and calibration derivatives of the interpolant.

    The native option supports one mapped ratio axis with shared detector tables.
    """
    z, upper = (
        _terms(ratio, *table)
        if kernel is None
        else _native_terms(kernel, ratio, *table)
    )
    return _unpack(z, upper)


def _unpack(z, upper):
    gram = jnp.zeros((len(z), len(z)))
    i, j = np.triu_indices(len(z))
    gram = gram.at[i, j].set(upper).at[j, i].set(upper)
    return z[0], gram[0, 0], z[1:], gram[0, 1:], gram[1:, 1:]


def safe_likelihood(strict, raw, *, qualified=False):
    """Keep disabled, singular or failed approximations on strict dense evaluation."""
    if raw is None or qualified is not True:
        return strict

    def evaluate(x):
        value = raw(x)
        return jax.lax.cond(jnp.isfinite(value), raw, strict, x)

    return evaluate


def build(model, fiducial, training):
    """Fit a fixed edge set offline. Return a diagnostic score, never silently enable it.

    A zero in either detector's fiducial makes ratios undefined. A full
    grid saves no waveform evaluations. Neither is usable compression.
    """
    if not jax.config.x64_enabled or model.band is None or not len(training):
        raise ValueError("Require fp64 candidate data and at least one training point")
    band = model.band
    lo, hi = model.bounds.T
    project = jax.jit(band.project)

    def strain(x):
        if not np.all((x > lo) & (x < hi)):
            raise ValueError("Point outside physical bounds")
        return np.asarray(project(model.point(x), band.grid))

    fid = strain(fiducial)
    if not np.isfinite(fid).all() or np.any(fid == 0):
        return None, None
    ratios = np.concatenate([strain(x) / fid for x in training])
    if not np.isfinite(ratios).all():
        return None, None
    idx = edges(ratios)
    if len(idx) == len(band.grid):
        return idx, None
    return idx, _summarize(model, fid, idx)


def _ratio(h, ref):
    active = ref != 0
    return jnp.where(active, h / jnp.where(active, ref, 1.0), 0.0)


def _summarize(
    model,
    fid,
    idx,
    *,
    allow_cutoff=False,
    phase_fallback=False,
    bin_kernel=None,
    density_kernels=None,
    walk_tables=None,
):
    band = model.band
    lo, hi = model.bounds.T
    tables = [
        moments(h, w, d, b, idx, allow_cutoff=allow_cutoff)
        for h, w, d, b in zip(fid, band.weights, band.data, band.basis, strict=True)
    ]
    grid = band.grid[idx]
    references = jnp.asarray(fid[:, idx])

    def raw(x, beams=None):
        point = model.point(x)
        if isinstance(bin_kernel, str) and bin_kernel.startswith("projected_moments_"):
            if model.mode_inputs is None:
                raise ValueError("Missing aligned mode inputs")
            amp, phase, beams = (
                model.mode_inputs(point, grid, beams)
                if beams is not None
                else model.mode_inputs(point, grid)
            )
            sums = [
                projected_contract(
                    table, grid, ref, amp, phase, beam, kernel=bin_kernel
                )
                for table, beam, ref in zip(tables, beams, references, strict=True)
            ]
        else:
            hs = band.project(point, grid)
            sums = [
                contract(table, _ratio(h, ref), kernel=bin_kernel)
                for table, h, ref in zip(tables, hs, references, strict=True)
            ]
        if density_kernels is None:
            result = dense.from_sums(sums, band.sigmas)
        else:
            from .native import calibration

            result = calibration(sums, band.sigmas, density_kernels)
        inside = jnp.all((x > lo) & (x < hi))
        if phase_fallback:
            return jnp.where(inside, result.phase_fallback(), jnp.nan)
        return jnp.where(inside & result.valid, result.value, jnp.nan)

    jax.block_until_ready((tables, grid, references))
    if walk_tables is not None:
        walk_tables.extend((grid, references, tables))
    return raw


def phase_edges(frequencies, *, tidal, keep_second=True):
    """Bound phase drift with five PN powers and subdivide wide tidal bins.

    By default keep the second sample for waveform code that infers the original
    grid spacing. Frequencies must be a uniform positive grid in Hz.
    """
    f = np.asarray(frequencies, dtype=float)
    if (
        f.ndim != 1
        or len(f) < 2
        or not np.isfinite(f).all()
        or f[0] <= 0
        or f[1] <= f[0]
        or not np.allclose(np.diff(f), f[1] - f[0], rtol=1e-10, atol=0)
    ):
        raise ValueError("Invalid uniform frequency grid")
    powers = np.array([-5 / 3, -2 / 3, 1.0, 5 / 3, 7 / 3])
    anchor = np.where(powers < 0, f[0], f[-1])
    phase = ((f[:, None] / anchor) ** powers) @ (2 * np.pi * np.sign(powers))
    phase -= phase[0]
    count = max(1, int(np.ceil(phase[-1] / (0.3 if tidal else 0.5))))
    bins = np.unique(
        np.r_[
            0, np.searchsorted(phase, np.linspace(0, phase[-1], count + 1)), len(f) - 1
        ]
    )
    if tidal:
        refined = [0]
        for left, right in pairwise(bins):
            count = min(right - left, int(np.ceil((f[right] - f[left]) / 4.0)))
            refined.extend(np.rint(np.linspace(left, right, count + 1)[1:]).astype(int))
        bins = np.array(refined)
    return np.unique(np.r_[bins, 1]) if keep_second else bins


@jax.jit
def _fiducial_parts(grid, theta, f_ref):
    """Compile the full ripple evaluation once per grid and parameter shape."""
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    return aligned_parts(grid, theta, f_ref)


def detector_fiducials(
    model,
    fiducial,
    *,
    compiled_fiducial=False,
    waveform_kernel=None,
    return_parts=False,
):
    """Face-on ripple mode at unit distance with each detector's own arrival."""
    from ripplegw.waveforms.cbc.aligned import aligned_parts

    s = model.settings
    names = s["detectors"]
    if set(fiducial.arrival) != set(names):
        raise ValueError("Missing or unexpected fiducial arrival")
    times = np.asarray([fiducial.arrival[name] for name in names], dtype=float)
    p = fiducial.intrinsic
    q = p["q"]
    if not 0 < q <= 1 or not p["M_c"] > 0:
        raise ValueError("Invalid fiducial masses")
    params = [p["M_c"], q / (1 + q) ** 2, p["chi_1"], p["chi_2"]]
    if s["lambda_max"] is not None:
        # Keep the binning denominator alive above the physical tidal taper.
        # The candidate projection still uses both sampled deformabilities.
        params.extend([0.0, 0.0])
    if not np.isfinite(params).all() or not np.isfinite(times).all():
        raise ValueError("Nonfinite fiducial")
    grid = model.band.grid
    theta = jnp.asarray([*params, 1.0, 0.0, 0.0], dtype=jnp.float64)
    if type(compiled_fiducial) is not bool:
        raise ValueError("Expected boolean compiled fiducial selection")
    if waveform_kernel is not None:
        from ripplegw.waveforms.cbc import native as ripple_native

        amplitude, angle = ripple_native.aligned_parts(
            grid, theta, s["f_ref"], delta_f=s["df"], kernel=waveform_kernel
        )
    else:
        evaluate = _fiducial_parts if compiled_fiducial else aligned_parts
        amplitude, angle = evaluate(grid, theta, s["f_ref"])
    amp_np = np.asarray(amplitude)
    angle_np = np.asarray(angle)
    face = amp_np * np.exp(1j * angle_np)
    fid = face * np.exp(-2j * np.pi * times[:, None] * np.asarray(grid))
    if return_parts:
        return fid, amp_np, angle_np, times
    return fid


def _fast_bin_summaries(model, fid, amp_full, phase_full, times, idx):
    """Build compact per-bin relative-binning summaries and effective log-frequencies."""
    band = model.band
    f_full = np.asarray(band.grid, dtype=np.float64)
    n_full = len(f_full)
    grid = np.arange(n_full)
    owner = np.searchsorted(idx[1:-1], grid, side="right")
    u = (grid - idx[owner]) / np.diff(idx)[owner]
    om = 1.0 - u
    log_f_full = np.log(f_full)
    log_f_mid = 0.5 * (log_f_full[idx[:-1]] + log_f_full[idx[1:]])
    bins_ab = []
    bins_uv = []
    log_f_eff = []
    for h, w, d, basis in zip(fid, band.weights, band.data, band.basis, strict=True):
        _, w_np, d_np, _, _ = _moment_inputs(
            h, w, d, basis, idx, model.settings["lambda_max"] is None
        )
        m = w_np * np.conj(d_np) * h
        alpha = np.add.reduceat(m * om, idx[:-1])
        beta = np.add.reduceat(m * u, idx[:-1])
        bins_ab.append(np.column_stack([alpha.real, alpha.imag, beta.real, beta.imag]))
        p = w_np * (h.real**2 + h.imag**2)
        u_lo = np.add.reduceat(p * om * om, idx[:-1])
        u_hi = np.add.reduceat(p * u * u, idx[:-1])
        v_cr = np.add.reduceat(p * (2.0 * u * om), idx[:-1])
        bins_uv.append(np.column_stack([u_lo, u_hi, v_cr]))
        p_sum = np.add.reduceat(p, idx[:-1])
        p_log = np.add.reduceat(p * log_f_full, idx[:-1])
        log_f_eff.append(
            np.where(p_sum > 0, p_log / np.where(p_sum > 0, p_sum, 1.0), log_f_mid)
        )
    return (amp_full[idx], phase_full[idx], times, bins_ab, bins_uv, log_f_eff)


def _pilot_inputs(model, fiducial, compiled_fiducial, waveform_kernel, parts):
    if model.product_kernel is not None:
        raise ValueError("Binned pilots require portable dense products")
    idx = phase_edges(model.band.grid, tidal=model.settings["lambda_max"] is not None)
    if len(idx) == len(model.band.grid):
        return idx, None
    fid_kwargs = {}
    if compiled_fiducial:
        fid_kwargs["compiled_fiducial"] = True
    if waveform_kernel is not None:
        fid_kwargs["waveform_kernel"] = waveform_kernel
    if parts:
        fid, amp_full, phase_full, times = detector_fiducials(
            model, fiducial, return_parts=True, **fid_kwargs
        )
    else:
        fid = detector_fiducials(model, fiducial, **fid_kwargs)
        amp_full = phase_full = times = None
    if not np.isfinite(fid).all():
        return idx, None
    # A PhenomD reference can terminate inside the measured band.
    cutoff = bool(np.any(fid == 0))
    if cutoff and (
        model.settings["lambda_max"] is not None
        or not all(
            _usable(h, np.asarray(w), True)
            for h, w in zip(fid, model.band.weights, strict=True)
        )
    ):
        return idx, None
    summary = (
        _fast_bin_summaries(model, fid, amp_full, phase_full, times, idx)
        if parts
        else None
    )
    return idx, (fid, cutoff, summary)


def fast_pilot(model, fiducial, waveform_kernel):
    """Return the edge grid and compact summaries for a native fast walk."""
    idx, inputs = _pilot_inputs(model, fiducial, False, waveform_kernel, True)
    if inputs is None:
        raise ValueError("No usable binned likelihood")
    return model.band.grid[idx], inputs[2]


def pilot_tables(
    model,
    fiducial,
    *,
    phase_fallback=False,
    bin_kernel=None,
    density_kernels=None,
    walk_tables=None,
    compiled_fiducial=False,
    waveform_kernel=None,
    fast_tables=None,
):
    """Return edge indices and a diagnostic likelihood or None for dense fallback."""
    idx, inputs = _pilot_inputs(
        model, fiducial, compiled_fiducial, waveform_kernel, fast_tables is not None
    )
    if inputs is None:
        return idx, None
    fid, cutoff, summary = inputs
    if fast_tables is not None:
        fast_tables.append(summary)
    sum_kwargs = {}
    if phase_fallback:
        sum_kwargs["phase_fallback"] = True
    if bin_kernel is not None:
        sum_kwargs["bin_kernel"] = bin_kernel
    if density_kernels is not None:
        sum_kwargs["density_kernels"] = density_kernels
    if walk_tables is not None:
        sum_kwargs["walk_tables"] = walk_tables
    if cutoff:
        sum_kwargs["allow_cutoff"] = True
    return idx, _summarize(model, fid, idx, **sum_kwargs)


def pilot(model, fiducial):
    """Experimental staged.run pilot_factory with dense fallback.

    Supplying this explicitly enables approximate pilot scores. No
    accuracy qualification is implied. Degenerate tables and invalid
    scores revert to the model's dense likelihood. Use portable products.
    """
    _, raw = pilot_tables(model, fiducial)
    if raw is None:
        return model.log_likelihood

    def evaluate(x):
        score = raw(x)
        return jax.lax.cond(
            jnp.isfinite(score), lambda _: score, model.log_likelihood, x
        )

    return evaluate
