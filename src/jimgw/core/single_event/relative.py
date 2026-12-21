"""Opt-in relative binning for aligned, non-marginalized ground-based signals."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from ripplegw.waveforms.cbc.aligned import aligned_parts, relative_strain
from ripplegw.waveforms.cbc.IMRPhenom_NRTidal.IMRPhenomD_NRTidalv2 import (
    IMRPhenomD_NRTidalv2,
)
from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD import IMRPhenomD

from jimgw.core.base import LikelihoodBase
from jimgw.core.single_event.detector import GroundBased2G
from jimgw.core.single_event.likelihood import TransientLikelihoodFD
from jimgw.core.single_event.time_utils import cached_greenwich_mean_sidereal_time


def _grid(f):
    f = np.asarray(f, dtype=np.float64)
    if f.ndim != 1 or f.size < 2 or not np.isfinite(f).all() or f[0] <= 0:
        raise ValueError("Expected at least two positive finite frequencies")
    df = f[1] - f[0]
    if df <= 0 or not np.allclose(np.diff(f), df, rtol=1e-10, atol=0.0):
        raise ValueError("Expected an increasing uniform grid")
    return f, df


def bin_indices(f, epsilon, *, max_hz=None):
    """Split at phase-envelope increments in radians and an optional width cap.

    Each power law contributes at most one cycle across the band. If even
    one grid step exceeds the phase budget, retain both adjacent samples.
    A zero tolerance requests every sample.
    """
    f, df = _grid(f)
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("Invalid phase tolerance")
    if max_hz is not None and (not np.isfinite(max_hz) or max_hz < df):
        raise ValueError("Width must span at least a grid step")
    width = f.size if max_hz is None else int(max_hz / df)
    if epsilon == 0:
        return np.arange(f.size)
    envelope = np.zeros_like(f)
    for power in (-5 / 3, -2 / 3, 1.0, 5 / 3, 7 / 3):
        scale = f[0] if power < 0 else f[-1]
        envelope += np.sign(power) * (f / scale) ** power
    envelope *= 2 * np.pi
    edges = [0]
    while edges[-1] < len(f) - 1:
        start = edges[-1]
        last = (
            int(np.searchsorted(envelope, envelope[start] + epsilon, side="right")) - 1
        )
        edges.append(min(start + width, max(start + 1, last)))
    return np.asarray(edges)


class Moments(NamedTuple):
    """Data and norm moments in the local coordinate u in [0,1]."""

    a0: jax.Array
    a1: jax.Array
    b0: jax.Array
    b1: jax.Array
    b2: jax.Array


def moments(f, edges, data, fiducial, psd):
    """Summarize one detector in double precision, including the final sample."""
    f, df = _grid(f)
    idx = np.asarray(edges)
    if (
        idx.ndim != 1
        or idx.size < 2
        or idx.dtype.kind not in "iu"
        or idx[0] != 0
        or idx[-1] != len(f) - 1
        or np.any(idx[1:] <= idx[:-1])
    ):
        raise ValueError("Invalid bin edges")
    data = np.asarray(data, dtype=np.complex128)
    fiducial = np.asarray(fiducial, dtype=np.complex128)
    psd = np.asarray(psd, dtype=np.float64)
    if (
        any(x.shape != f.shape for x in (data, fiducial, psd))
        or not np.all(psd > 0)
        or not np.isfinite(psd).any()
        or not np.isfinite([data, fiducial]).all()
    ):
        raise ValueError("Invalid strain or PSD")
    if not jax.config.x64_enabled:
        raise RuntimeError("Enable JAX x64 before building moments")
    idx = idx.astype(np.intp)
    owner = np.searchsorted(idx[1:-1], np.arange(len(f)), side="right")
    u = (f - f[idx[owner]]) / (f[idx[owner + 1]] - f[idx[owner]])
    cross = 4 * df * data.conj() * fiducial / psd
    norm = 4 * df * np.abs(fiducial) ** 2 / psd
    return Moments(
        *(
            jnp.asarray(np.add.reduceat(x, idx[:-1]))
            for x in (cross, u * cross, norm, u * norm, u * u * norm)
        )
    )


def contract(summary, ratio, *, single_sum=False):
    """Integrate a complex linear interpolant including its quadratic norm.

    The optional precision switch rounds only the per-bin contributions
    and their reduction. Keep products with the moments in fp64.
    """
    a0, a1, b0, b1, b2 = summary
    ratio = jnp.asarray(ratio, dtype=jnp.complex128)
    if ratio.shape != (a0.size + 1,):
        raise ValueError("Expected one ratio per edge")
    left = ratio[:-1]
    slope = jnp.diff(ratio)
    cross = (a0 * left + a1 * slope).real
    norm = (
        b0 * (left * left.conj()).real
        + 2 * b1 * (left.conj() * slope).real
        + b2 * (slope * slope.conj()).real
    )
    return jnp.sum(cross - 0.5 * norm, dtype=jnp.float32 if single_sum else jnp.float64)


def _mode(f, p, waveform, df, *, reference=False):
    """Keep the original grid spacing even at nonuniform bin edges."""
    params = [p["M_c"], p["eta"], p["s1_z"], p["s2_z"]]
    if isinstance(waveform, IMRPhenomD_NRTidalv2):
        params.extend([0.0, 0.0] if reference else [p["lambda_1"], p["lambda_2"]])
    params.extend([p["d_L"], 0.0, p["phase_c"]])
    return aligned_parts(
        f, jnp.array(params, dtype=jnp.float64), waveform.f_ref, delta_f=df
    )


def _delay(det, p, gmst):
    return det.delay_from_geocenter(p["ra"], p["dec"], gmst) + p["t_c"]


class AlignedRelativeLikelihood(LikelihoodBase):
    """Relative alternative to an existing TransientLikelihoodFD.

    Supports common uniform grids, standard two-polarization 2G detectors,
    and PhenomD with optional component NRTidalv2 deformabilities. Pass the
    same parameter mappings as for the original likelihood. The reference
    is face-on with no antenna factor and zero tidal deformabilities.

    The default remains dense. Set enabled=True only for a binning and
    precision setting validated over the intended parameter region.
    Invalid fiducials or ratios revert to the original dense likelihood.
    """

    def __init__(
        self,
        dense,
        reference,
        *,
        epsilon,
        max_hz=None,
        mixed=False,
        single_sum=False,
        enabled=False,
    ):
        if not isinstance(dense, TransientLikelihoodFD) or any(
            (
                dense.phase_marginalization,
                dense.time_marginalization,
                dense.distance_marginalization,
            )
        ):
            raise ValueError("Expected a non-marginalized TransientLikelihoodFD")
        model = dense.waveform
        if type(model) not in (IMRPhenomD, IMRPhenomD_NRTidalv2) or (
            isinstance(model, IMRPhenomD_NRTidalv2)
            and (model.use_lambda_tildes or model.no_taper)
        ):
            raise ValueError(
                "Expected PhenomD or tapered NRTidalv2 with individual lambdas"
            )
        self.dense = dense
        self._model = model
        self._data = dense.detectors
        self.enabled = enabled
        self.mixed = mixed
        self.single_sum = single_sum
        self.df = float(dense.df)
        f = np.asarray(dense.frequencies)
        self.indices = bin_indices(f, epsilon, max_hz=max_hz)
        if not np.isclose(f[1] - f[0], self.df, rtol=1e-10, atol=0.0):
            raise ValueError("Unexpected grid spacing")
        self.edges = jnp.asarray(f[self.indices], dtype=jnp.float64)
        p = dense.prepare_parameters(reference)
        a, phi = _mode(
            jnp.asarray(f, dtype=jnp.float64), p, model, self.df, reference=True
        )
        self.fiducial = (a[self.indices], phi[self.indices])
        self.usable = bool(np.all(np.isfinite([a, phi])) and np.all(np.asarray(a) != 0))
        self.gmst = cached_greenwich_mean_sidereal_time(dense.trigger_time)
        self.detectors: list[GroundBased2G] = []
        self.delays = []
        self.summaries = []
        for i, det in enumerate(dense.detectors):
            if type(det) is not GroundBased2G or {
                m.name for m in det.polarization_mode
            } != {"p", "c"}:
                raise ValueError("Expected two-polarization 2G detectors")
            freq, data, psd = dense.detector_data_in_frequency_range(i)
            if not np.array_equal(freq, f):
                raise ValueError("Expected common frequency grid")
            if self.usable:
                delay = _delay(det, p, self.gmst)
                self.detectors.append(det)
                self.delays.append(delay)
                shift = det.data.trigger_time - det.data.start_time + delay
                h = np.asarray(
                    a * jnp.exp(1j * phi) * jnp.exp(-2j * jnp.pi * freq * shift)
                )
                self.summaries.append(moments(f, self.indices, data, h, psd))

    def ratios(self, p, *, mixed):
        """Return per-detector ratios and a validity flag for prepared parameters."""
        if not self.usable:
            raise ValueError("Singular reference requires dense likelihood")
        a, phi = _mode(self.edges, p, self.dense.waveform, self.df)
        ci = jnp.cos(p["iota"])
        ratios = []
        valid = jnp.array(True)
        for det, delay in zip(self.detectors, self.delays, strict=True):
            beam = det.antenna_pattern(p["ra"], p["dec"], p["psi"], self.gmst)
            response = 0.5 * (1 + ci**2) * beam["p"] - 1j * ci * beam["c"]
            offset = _delay(det, p, self.gmst) - delay
            phase = phi - 2 * jnp.pi * self.edges * offset
            z, ok = relative_strain((a, phase), self.fiducial, mixed=mixed)
            ratios.append(response.astype(z.dtype) * z)
            valid = valid & jnp.all(ok)
        return ratios, valid

    def reduce(self, ratios, *, single_sum):
        """Reduce detector contributions, keeping precision independent of phasors."""
        if not self.usable:
            raise ValueError("Singular reference requires dense likelihood")
        total = sum(
            contract(s, r, single_sum=single_sum)
            for s, r in zip(self.summaries, ratios, strict=True)
        )
        return total.astype(jnp.float64)

    def evaluate(self, params):
        """Evaluate the selected path with a dense fallback for invalid ratios."""
        if not self.enabled or not self.usable:
            return self.dense.evaluate(params)
        ratios, valid = self.ratios(
            self.dense.prepare_parameters(params), mixed=self.mixed
        )
        value = self.reduce(ratios, single_sum=self.single_sum)
        return jax.lax.cond(
            valid & jnp.isfinite(value),
            lambda: value,
            lambda: self.dense.evaluate(params),
        )
