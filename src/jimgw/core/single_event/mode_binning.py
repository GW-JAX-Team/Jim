"""Relative binning of IMRPhenomXPHM, one co-precessing mode at a time."""

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, Optional

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Complex, Float
from ripplegw.conversions import Mc_eta_to_ms
from ripplegw.interfaces import Waveform
from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    MODES,
    IMRPhenomXPHM,
    _all_precession_angles,
    _coprecessing_modes,
    _twist_modes,
    apply_polarization_rotation,
    msa_angles_fail,
)

from jimgw.core.single_event import mode_binning_native as native
from jimgw.core.single_event.detector import GroundBased2G
from jimgw.core.single_event.likelihood import (
    HeterodynedTransientLikelihoodFD,
    SingleEventLikelihood,
)
from jimgw.core.single_event.time_utils import cached_greenwich_mean_sidereal_time
from jimgw.core.single_event.utils import FixedParameters, apply_fixed_parameters
from jimgw.typing import FloatLike, FloatScalar

logger = logging.getLogger(__name__)

_ORDERS = np.array([m for _, m in MODES])
_FIRST, _SECOND = np.triu_indices(len(MODES))
# The binned ratios divide by the reference, so its magnitude is kept above these shares of its maximum.
_MODE_FLOOR, _TWIST_FLOOR = 1e-6, 0.02
# A reference mode below this share of the largest one is only rounding noise.
_SMALLEST_MODE = 1e-10
# Mass ratios of other references for a mode, and the number of signals that decide between them.
_OTHER_RATIOS, _TRIALS = (0.9, 0.8, 0.6), 24
_PARAMETERS = (
    *("M_c", "eta", "s1_x", "s1_y", "s1_z", "s2_x", "s2_y", "s2_z"),
    *("d_L", "phase_c", "iota", "ra", "dec", "psi", "t_c"),
)


_IN_PLANE = (("s1_x", "s1_y"), ("s2_x", "s2_y"))


def _fixed_in_plane_spin(fixed_parameters: FixedParameters) -> Optional[str]:
    """Return a fixed spin component that changes when the in-plane spins turn.

    A turn leaves a spin as it is only if both of its in-plane components are zero.
    """
    for pair in _IN_PLANE:
        values = [fixed_parameters.get(name) for name in pair]
        if values == [None, None]:
            continue
        for name, value in zip(pair, values, strict=True):
            if value is not None and (callable(value) or value != 0):
                return name
        if None in values:
            return pair[1 - values.index(None)]
    return None


def _turn_to_zero_phase(params: dict[str, FloatLike]) -> None:
    """Set the reference phase to zero and turn the in-plane spins with it.

    A spin without both in-plane components stays as it is. The class then refuses the
    reference, unless both components are fixed to zero.
    """
    turn = np.exp(1j * params.get("phase_c", 0.0))
    params["phase_c"] = 0.0
    for x, y in _IN_PLANE:
        if x in params and y in params:
            spin = turn * (params[x] + 1j * params[y])
            params[x], params[y] = float(spin.real), float(spin.imag)


class ModeWaveform(NamedTuple):
    """Co-precessing modes, and the plus and cross factors that twist them into the sky frame."""

    modes: Complex[Array, "n_modes n_freq"]
    plus: Complex[Array, "n_modes n_freq"]
    cross: Complex[Array, "n_modes n_freq"]


class _Summary(NamedTuple):
    """Reference strain at the bin edges, and the sums of each bin, of one detector."""

    reference: Complex[Array, "n_modes n_bins+1"]
    linear: Complex[Array, "2 n_modes n_bins"]
    quadratic: Complex[Array, "3 n_pairs n_bins"]


def _lift(
    values: np.ndarray, share: float, phase: np.ndarray | complex = 1.0
) -> np.ndarray:
    """Keep the magnitude of each row away from zero by a share of its maximum.

    A value of exactly zero, as above the cutoff of the waveform, takes the given phase.
    """
    size = np.abs(values)
    unit = np.where(size > 0, values / np.where(size > 0, size, 1.0), phase)
    return unit * (size + share * size.max(axis=1, keepdims=True))


def _mass_ratio(eta: float) -> float:
    """Return the mass ratio of at most one for a symmetric mass ratio."""
    root = np.sqrt(max(1 - 4 * eta, 0.0))
    return float((1 - root) / (1 + root))


def _other_references(params: Mapping[str, FloatLike]) -> list[dict[str, FloatLike]]:
    """Return the reference and variants of it with less equal masses or without spins."""
    own = _mass_ratio(float(params["eta"]))
    ratios = [own, *(q for q in _OTHER_RATIOS if q < own)]
    no_spins = {name: 0.0 for name in _PARAMETERS if name.startswith(("s1_", "s2_"))}
    return [
        {**params, **({} if q == own else {"eta": q / (1 + q) ** 2}), **spins}
        for spins in ({}, no_spins)
        for q in ratios
    ]


def _trial_signals(params: Mapping[str, FloatLike]) -> list[dict[str, FloatLike]]:
    """Return signals with the chirp mass and effective spin of the reference, but other masses and spins."""
    rng = np.random.default_rng(0)
    own = _mass_ratio(float(params["eta"]))
    chi = (float(params["s1_z"]) + own * float(params["s2_z"])) / (1 + own)
    signals = []
    for _ in range(_TRIALS):
        q = rng.uniform(0.4, 1.0)
        second = rng.uniform(-0.7, 0.7)
        first = np.clip(chi * (1 + q) - q * second, -0.85, 0.85)
        signal = {**params, "eta": q / (1 + q) ** 2}
        for i, along in ((1, first), (2, second)):
            size = np.sqrt(0.9**2 - along**2) * rng.uniform()
            angle = rng.uniform(0, 2 * np.pi)
            signal |= {
                f"s{i}_x": size * np.cos(angle),
                f"s{i}_y": size * np.sin(angle),
                f"s{i}_z": along,
            }
        signals.append(signal)
    return signals


class ModeBinnedTransientLikelihoodFD(SingleEventLikelihood):
    r"""Relative-binning likelihood of IMRPhenomXPHM that bins each co-precessing mode separately.

    The ratio of two precessing waveforms with higher modes is not smooth in frequency, but
    the ratio of each co-precessing mode in a detector is. The method follows
    Narola et al. (2023), arXiv:2308.12140.

    **Reference of each mode.** A mode of the reference can nearly vanish or pass through zero,
    for example the modes of odd order at nearly equal masses. The ratio to it is then not
    smooth. Each mode therefore takes its reference from the given parameters or from a variant
    with less equal masses or without spins, whichever gives the smallest interpolation error
    for a fixed set of signals with the same chirp mass and effective spin.

    **Binaries without precession angles.** For about 0.2% of binaries with isotropic spins, the
    angles of IMRPhenomXPHM have no usable solution. The likelihood is zero there. LALSimulation
    finds the same binaries and changes to other angles instead.

    **Average over the reference phase.** With ``phase_marginalization``, the likelihood is
    averaged over a uniform reference phase. Each co-precessing mode of order $m$ then turns by
    $e^{i m \phi}$, while the direction of the observer relative to the spins stays fixed.
    ``phase_c`` is not sampled, and the in-plane spins are those at ``phase_c = 0``.

    - With the spin angles ``theta_jn``, ``phi_jl``, ``tilt_1``, ``tilt_2`` and ``phi_12``, this
      is the average over ``phase_c`` for any prior on these angles, because their transform to
      Cartesian spins turns both spins by ``-phase_c``.
    - With Cartesian spins, it is the average over ``phase_c`` only if the prior does not change
      when both in-plane spins turn by the same angle. A box in ``s1_x`` and ``s1_y`` is not
      such a prior. The class cannot check this.
    - An in-plane spin component in ``fixed_parameters`` is refused, unless both components of
      that spin are fixed to zero.

    Args:
        detectors: Ground-based detectors with data and power spectral densities.
        waveform: The IMRPhenomXPHM waveform of ripple.
        reference_parameters: Parameters of the reference waveform, close to the best fit. All
            co-precessing modes must be present in it, so equal masses with equal spins along the
            orbital angular momentum are refused. With ``phase_marginalization``, a ``phase_c`` in
            it is brought to zero by turning the in-plane spins, which keeps the signal the same
            up to the averaged phase.
        fixed_parameters: Parameters held constant, as in
            [`TransientLikelihoodFD`][jimgw.core.single_event.likelihood.TransientLikelihoodFD].
        f_min: Minimum frequency, a number or one for each detector.
        f_max: Maximum frequency, a number or one for each detector.
        epsilon: Largest change of the phase bound over a bin in radians. Defaults to 0.05 if
            ``bin_edges`` is not given either.
        bin_edges: Frequencies of the bin edges in Hz, instead of ``epsilon``. Each is moved to
            the closest frequency of the data. The first and the last frequency are always edges.
        phase_marginalization: Whether to average over the reference phase.
        n_phases: Number of phases of the average.
        compiled: Whether to evaluate the likelihood with a compiled CPU kernel. It is generated
            from the same functions, except that it interpolates the slow parts of the precession
            angles. Points evaluated together share the choice of the nodes, so a value can
            change with the rest of its batch, by less than the error of the interpolation. The
            C++ compiler ``c++`` is needed, building takes about a minute, and the likelihood
            then has no gradient. The waveform cache does not use the kernel.
    """

    def __init__(
        self,
        detectors: Sequence[GroundBased2G],
        waveform: Waveform,
        *,
        reference_parameters: Mapping[str, FloatLike],
        fixed_parameters: Optional[FixedParameters] = None,
        f_min: Optional[float | dict[str, float]] = None,
        f_max: Optional[float | dict[str, float]] = None,
        epsilon: Optional[float] = None,
        bin_edges: Optional[Sequence[float]] = None,
        phase_marginalization: bool = False,
        n_phases: int = 1024,
        compiled: bool = False,
    ) -> None:
        if compiled:
            native.check_platform()
        if not isinstance(waveform, IMRPhenomXPHM):
            raise TypeError(
                f"ModeBinnedTransientLikelihoodFD needs IMRPhenomXPHM, got {waveform!r}."
            )
        for detector in detectors:
            for option in ("earth_rotation", "finite_arm_length"):
                if getattr(detector, option, False):
                    raise ValueError(
                        "ModeBinnedTransientLikelihoodFD needs a response that does not "
                        f"depend on the frequency, but detector '{detector.name}' has "
                        f"{option} switched on."
                    )
        if epsilon is not None and bin_edges is not None:
            raise ValueError("Specify at most one of 'epsilon' and 'bin_edges'.")
        if epsilon is not None and not (np.isfinite(epsilon) and epsilon > 0):
            raise ValueError(
                f"'epsilon' must be a finite positive number, got {epsilon!r}."
            )
        # A sum over fewer phases than this aliases the harmonics up to the fourth.
        if not isinstance(n_phases, (int, np.integer)) or n_phases < 16:
            raise ValueError(
                f"'n_phases' must be an integer of at least 16, got {n_phases!r}."
            )
        if phase_marginalization and "phase_c" in (fixed_parameters or {}):
            raise ValueError(
                "Cannot have phase_c fixed while marginalizing over phase_c"
            )
        if phase_marginalization:
            name = _fixed_in_plane_spin(fixed_parameters or {})
            if name is not None:
                raise ValueError(
                    f"Cannot have {name} fixed while marginalizing over phase_c, unless both "
                    "in-plane components of that spin are fixed to zero: the average over "
                    "the phase turns the in-plane spins."
                )
        self.reference_parameters = dict(reference_parameters)
        if phase_marginalization:
            _turn_to_zero_phase(self.reference_parameters)
        apply_fixed_parameters(self.reference_parameters, fixed_parameters or {})
        missing = [
            name for name in _PARAMETERS if name not in self.reference_parameters
        ]
        if missing:
            raise ValueError(f"The reference parameters {missing} are missing.")
        wrong = {
            name: self.reference_parameters[name]
            for name in _PARAMETERS
            if not np.isfinite(self.reference_parameters[name])
        }
        if wrong:
            raise ValueError(f"The reference parameters must be finite, got {wrong}.")
        self._epsilon, self._bin_edges = epsilon, bin_edges
        super().__init__(
            detectors,
            waveform,
            fixed_parameters=fixed_parameters,
            f_min=f_min,
            f_max=f_max,
        )
        self.phase_marginalization = phase_marginalization
        self._f_ref = float(waveform.f_ref)
        angles = 2 * np.pi * np.arange(n_phases) / n_phases
        self._turns = jnp.exp(1j * np.arange(1, _ORDERS.max() + 1)[:, None] * angles)
        self._sources = tuple(detectors)
        self._reference = self._choose_reference()
        self._summaries = self._summarize(self._edges)
        self._every_frequency: Optional[Callable[..., Array]] = None
        self._all_summaries: Optional[tuple[_Summary, ...]] = None
        self._kernel = self._build_kernel() if compiled else None
        logger.info("Built mode-by-mode binning with %d bins", self.n_bins)

    @property
    def marginalized_parameter_names(self) -> tuple[str, ...]:
        """Parameters that the likelihood is marginalized over."""
        return ("phase_c",) if self.phase_marginalization else ()

    def prepare_parameters(
        self, params: Mapping[str, FloatLike]
    ) -> dict[str, FloatLike]:
        """Add the reference value of a marginalized phase and the fixed parameters."""
        prepared = dict(params)
        if self.phase_marginalization:
            prepared["phase_c"] = 0.0
        apply_fixed_parameters(prepared, self.fixed_parameters)
        return prepared

    # ------------------------------------------------------------------
    # Construction of the bins
    # ------------------------------------------------------------------

    def _prepare_detector_frequency_selections(
        self,
        f_min: Optional[float | dict[str, float]],
        f_max: Optional[float | dict[str, float]],
    ) -> None:
        """Select the frequencies and place the bins, before the detectors are frozen."""
        super()._prepare_detector_frequency_selections(f_min, f_max)
        frequencies = np.unique(
            np.concatenate([np.asarray(f) for f in self.detector_frequencies])
        )
        self._edges = self._edge_indices(frequencies, self._epsilon, self._bin_edges)
        self.n_bins = len(self._edges) - 1
        self.frequencies = jnp.asarray(frequencies)
        self.freq_grid = self.frequencies[self._edges]

    @staticmethod
    def _edge_indices(
        frequencies: np.ndarray,
        epsilon: Optional[float],
        bin_edges: Optional[Sequence[float]],
    ) -> np.ndarray:
        """Return the indices of the frequencies at which the bins start and end."""
        last = len(frequencies) - 1
        if bin_edges is None:
            phase = np.asarray(
                HeterodynedTransientLikelihoodFD._max_phase_diff(
                    jnp.asarray(frequencies), frequencies[0], frequencies[-1]
                )
            )
            count = int(np.ceil(phase[-1] / (0.05 if epsilon is None else epsilon)))
            wanted = np.linspace(0.0, phase[-1], count + 1)[:-1]
            inner = np.searchsorted(phase, wanted)
        else:
            edges = np.asarray(bin_edges, dtype=float)
            if edges.ndim != 1 or len(edges) < 2 or not np.all(np.diff(edges) > 0):
                raise ValueError(
                    "'bin_edges' must hold at least two increasing frequencies."
                )
            if edges[0] < frequencies[0] or edges[-1] > frequencies[-1]:
                raise ValueError(
                    f"'bin_edges' must lie in the frequency range of the likelihood, "
                    f"[{frequencies[0]}, {frequencies[-1]}] Hz."
                )
            right = np.clip(np.searchsorted(frequencies, edges), 1, last)
            below = edges - frequencies[right - 1] < frequencies[right] - edges
            inner = np.concatenate([[0], right - below])
        indices = np.unique(np.append(inner, last))
        if len(indices) < 2:
            raise ValueError(
                "The frequency range of the likelihood holds fewer than two bin edges."
            )
        return indices

    def _detector_weight(self, index: int) -> np.ndarray:
        """Return four times the frequency step over the noise, and zero outside the range of a detector."""
        own, _, psd = self.detector_data_in_frequency_range(index)
        weight = np.zeros(len(self.frequencies))
        place = np.searchsorted(np.asarray(self.frequencies), np.asarray(own))
        weight[place] = 4 * float(self.df) / np.asarray(psd)
        return weight

    def _choose_reference(self) -> ModeWaveform:
        """Return the waveform of the reference, with a reference for each mode that does not vanish."""
        params = self.reference_parameters
        frequencies, edges = np.asarray(self.frequencies), self._edges
        compiled = jax.jit(self._mode_waveform)

        def waveform(signal: Mapping[str, FloatLike]) -> ModeWaveform:
            # Parameters of one type for all signals, so that it is compiled only once.
            point = {k: jnp.asarray(signal[k], dtype=float) for k in _PARAMETERS}
            return compiled(self.frequencies, point)

        reference = waveform(params)
        if not all(np.isfinite(np.asarray(x)).all() for x in reference):
            raise ValueError(
                "The waveform of the reference parameters is not finite in the frequency "
                f"range of the likelihood. Check the reference parameters {params}."
            )
        largest = np.abs(np.asarray(reference.modes)).max(axis=1)
        if largest.max() == 0:
            raise ValueError(
                "The waveform of the reference parameters is zero in the frequency range of "
                f"the likelihood. Check the reference parameters {params}."
            )
        missing = [
            mode
            for mode, size in zip(MODES, largest, strict=True)
            if size < _SMALLEST_MODE * largest.max()
        ]
        if missing:
            raise ValueError(
                f"The modes {missing} are missing in the waveform of the reference parameters, "
                "as for equal masses with equal aligned spins. Choose a reference with "
                f"slightly unequal masses, not {params}."
            )
        others = _other_references(params)
        modes = [np.asarray(reference.modes)]
        modes += [np.asarray(waveform(x).modes) for x in others[1:]]
        candidates = np.stack([_lift(x, _MODE_FLOOR) for x in modes])
        weight = sum(self._detector_weight(i) for i in range(len(self.detectors)))
        power = np.abs(candidates) ** 2 * weight
        owner = np.clip(
            np.searchsorted(edges, np.arange(len(frequencies)), side="right") - 1,
            0,
            len(edges) - 2,
        )
        offset = (frequencies - frequencies[edges[owner]]) / np.diff(
            frequencies[edges]
        )[owner]
        total, used = np.zeros(candidates.shape[:2]), 0
        for signal in _trial_signals(params):
            found = np.asarray(waveform(signal).modes)
            if not np.isfinite(found).all():
                continue
            ratio = found / candidates
            left, right = ratio[..., edges[owner]], ratio[..., edges[owner + 1]]
            error = np.abs(ratio - left - offset * (right - left)) ** 2 * power
            # The mean of the logarithm, so that no single signal decides.
            total += np.log(error.sum(axis=-1) + np.finfo(float).tiny)
            used += 1
        best = np.zeros(len(MODES), dtype=int)
        if used:
            total = np.where(np.isfinite(total), total, np.inf)
            best = np.argmin(total, axis=0)
        for mode, k in zip(MODES, best, strict=True):
            if k:
                logger.info(
                    "The reference of the mode %s has the mass ratio %.3f%s",
                    mode,
                    _mass_ratio(float(others[k]["eta"])),
                    " and no spins" if k >= len(others) // 2 else "",
                )
        return reference._replace(modes=candidates[best, np.arange(len(MODES))])

    def _summarize(self, edges: np.ndarray) -> tuple[_Summary, ...]:
        """Sum the products of the data and the reference modes over each bin."""
        params, reference = self.reference_parameters, self._reference
        frequencies, modes = np.asarray(self.frequencies), np.asarray(reference.modes)
        # The last sample belongs to the last bin.
        starts = edges[:-1]
        owner = np.clip(
            np.searchsorted(edges, np.arange(len(frequencies)), side="right") - 1,
            0,
            len(edges) - 2,
        )
        offset = (frequencies - frequencies[starts][owner]) / np.diff(
            frequencies[edges]
        )[owner]
        summaries = []
        for i, detector in enumerate(self._sources):
            own, strain, _ = (
                np.asarray(x) for x in self.detector_data_in_frequency_range(i)
            )
            place, weight = np.searchsorted(frequencies, own), self._detector_weight(i)
            weighted = np.zeros(len(frequencies), dtype=complex)
            weighted[place] = strain.conj() * weight[place]
            sky = {"p": reference.plus, "c": reference.cross}
            twist = np.asarray(detector.fd_response(self.frequencies, sky, params))
            gmst = cached_greenwich_mean_sidereal_time(detector.data.trigger_time)
            delay = detector.delay_from_geocenter(params["ra"], params["dec"], gmst)
            start = detector.data.trigger_time - detector.data.start_time
            arrival = float(start + params["t_c"] + delay)
            # The ratio stays smooth only if the reference has its arrival time everywhere.
            shift = np.exp(-2j * np.pi * frequencies * arrival)
            strain_modes = modes * _lift(twist, _TWIST_FLOOR, shift)
            linear = strain_modes * weighted
            square = strain_modes[_FIRST].conj() * strain_modes[_SECOND] * weight

            def bin_sums(values: np.ndarray, powers: int) -> Array:
                parts = [values * offset**k for k in range(powers)]
                return jnp.asarray(
                    [np.add.reduceat(x, starts, axis=1) for x in parts],
                )

            summaries.append(
                _Summary(
                    jnp.asarray(strain_modes[:, edges]),
                    bin_sums(linear, 2),
                    bin_sums(square, 3),
                )
            )
        return tuple(summaries)

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _build_kernel(self) -> Callable[[Mapping[str, FloatLike]], FloatScalar]:
        """Return the compiled version of the likelihood."""

        def named(point: Float[Array, " n_parameters"]) -> dict[str, FloatLike]:
            # The fixed parameters are already applied to the point.
            params: dict[str, FloatLike] = dict(zip(_PARAMETERS, point, strict=True))
            if self.phase_marginalization:
                params["phase_c"] = 0.0
            return params

        def binary(point: Float[Array, " n_parameters"]) -> tuple[FloatLike, ...]:
            params = named(point)
            return (*self._binary(params), params["phase_c"], params["iota"])

        def strain(
            point: Float[Array, " n_parameters"],
            frequency: FloatScalar,
            angles: Callable,
        ) -> tuple[Array, ...]:
            params, frequencies = named(point), frequency[None]
            waveform = self._mode_waveform(frequencies, params, angles)
            sky = {"p": waveform.plus, "c": waveform.cross}
            values = [
                waveform.modes * detector.fd_response(frequencies, sky, params)
                for detector in self.detectors
            ]
            return tuple(jnp.stack([x.real, x.imag], axis=1).ravel() for x in values)

        name = native.build(strain, binary, len(_PARAMETERS), self._f_ref)
        self._kernel_name = name
        tables = self._kernel_tables(self.freq_grid, self._summaries)

        def evaluate(params: Mapping[str, FloatLike]) -> FloatScalar:
            return native.evaluate(name, self._point(params), *tables)

        return evaluate

    @staticmethod
    def _point(params: Mapping[str, FloatLike]) -> Float[Array, " n_parameters"]:
        """Return the parameters in the order of the kernel."""
        return jnp.stack([jnp.asarray(params[k], float) for k in _PARAMETERS])

    def _kernel_tables(
        self, edges: Float[Array, " n_edges"], summaries: tuple[_Summary, ...]
    ) -> tuple[np.ndarray, ...]:
        """Return the tables of the kernel for the edges of the summarized bins."""
        # Without the average, the kernel takes the one phase that turns nothing.
        turns = self._turns if self.phase_marginalization else jnp.ones((4, 1), complex)
        return native.tables(edges, summaries, turns)

    @staticmethod
    def _binary(params: Mapping[str, FloatLike]) -> tuple[FloatLike, ...]:
        """Return the masses and the spin components in the order of ripple."""
        m1, m2 = Mc_eta_to_ms(jnp.array([params["M_c"], params["eta"]]))
        return (
            m1,
            m2,
            params["s1_x"],
            params["s1_y"],
            params["s1_z"],
            params["s2_x"],
            params["s2_y"],
            params["s2_z"],
        )

    def _mode_waveform(
        self,
        frequencies: Float[Array, " n_freq"],
        params: Mapping[str, FloatLike],
        precession_angles: Callable = _all_precession_angles,
    ) -> ModeWaveform:
        """Return the co-precessing modes and their twist into the sky frame."""
        binary = self._binary(params)
        mf, modes = _coprecessing_modes(
            *binary, params["d_L"], frequencies, self._f_ref
        )
        plus, cross, angle = _twist_modes(
            mf,
            *binary,
            params["phase_c"],
            params["iota"],
            self._f_ref,
            jnp.ones_like(modes),
            precession_angles,
        )
        plus, cross = apply_polarization_rotation(angle, plus, cross)
        return ModeWaveform(modes, plus.T, cross.T)

    def _evaluate(self, params: Mapping[str, FloatLike]) -> FloatScalar:
        if self._kernel is not None:
            return self._kernel(params)
        waveform = self._mode_waveform(self.freq_grid, params)
        return self._from_modes(params, waveform, self.freq_grid, self._summaries)

    def evaluate_every_frequency(self, params: Mapping[str, FloatLike]) -> FloatScalar:
        """Evaluate the likelihood without bins, to measure the error of the binned value.

        It is much slower than ``evaluate`` and does not use the compiled kernel.

        Args:
            params: Parameters as for ``evaluate``.

        Returns:
            FloatScalar: The log likelihood from the waveform at every frequency.
        """
        prepared = self._prepare_parameters(params)
        waveform = self._mode_waveform(self.frequencies, prepared)
        return self._from_modes(
            prepared, waveform, self.frequencies, self._summaries_without_bins()
        )

    def _summaries_without_bins(self) -> tuple[_Summary, ...]:
        """Return the sums for bins between neighbouring frequencies, where nothing is interpolated."""
        if self._all_summaries is None:
            # The sums must be numbers, also if this function is being traced.
            with jax.ensure_compile_time_eval():
                every = np.arange(len(self.frequencies))
                self._all_summaries = self._summarize(every)
        return self._all_summaries

    def evaluate_samples_every_frequency(
        self, samples: Mapping[str, Array]
    ) -> np.ndarray:
        """Evaluate the likelihood of many points without bins.

        It uses the compiled kernel if there is one.

        Args:
            samples: Parameters as for ``evaluate``, each an array with one value for each point.

        Returns:
            np.ndarray: The log likelihood of each point.
        """
        if self._every_frequency is None:
            one = self.evaluate_every_frequency
            self._every_frequency = jax.jit(lambda points: jax.lax.map(one, points))
            if self._kernel is not None:
                name = self._kernel_name
                # Given as arguments, the large tables do not become constants of the compiled function.
                tables = self._kernel_tables(
                    self.frequencies, self._summaries_without_bins()
                )

                def compiled(point: Mapping[str, Array], *given: Array) -> Array:
                    prepared = self._prepare_parameters(point)
                    return native.evaluate(name, self._point(prepared), *given)

                over = jax.jit(jax.vmap(compiled, in_axes=(0, *[None] * len(tables))))
                self._every_frequency = lambda points: over(points, *tables)
        return np.asarray(self._every_frequency(dict(samples)))

    def _generate_waveform(self, params: Mapping[str, FloatLike]) -> ModeWaveform:
        """Return the waveform at the bin edges, at a distance of 1 Mpc."""
        return self._mode_waveform(self.freq_grid, {**params, "d_L": 1.0})

    def _evaluate_from_waveform(
        self, params: Mapping[str, FloatLike], waveform_cache: ModeWaveform
    ) -> FloatScalar:
        modes = waveform_cache.modes / params["d_L"]
        waveform = waveform_cache._replace(modes=modes)
        return self._from_modes(params, waveform, self.freq_grid, self._summaries)

    def _from_modes(
        self,
        params: Mapping[str, FloatLike],
        waveform: ModeWaveform,
        edges: Float[Array, " n_edges"],
        summaries: tuple[_Summary, ...],
    ) -> FloatScalar:
        """Return the log likelihood of a waveform at the edges of the summarized bins."""
        matches = jnp.zeros(len(MODES), dtype=complex)
        products = jnp.zeros(len(_FIRST), dtype=complex)
        sky = {"p": waveform.plus, "c": waveform.cross}
        for detector, summary in zip(self.detectors, summaries, strict=True):
            strain = waveform.modes * detector.fd_response(edges, sky, params)
            ratio = strain / summary.reference
            # The ratio is a straight line over each bin.
            left, slope = ratio[:, :-1], jnp.diff(ratio, axis=1)
            matches += jnp.sum(
                summary.linear[0] * left + summary.linear[1] * slope, axis=1
            )
            zero, one, two = summary.quadratic
            products += jnp.sum(
                left[_FIRST].conj() * (zero * left[_SECOND] + one * slope[_SECOND])
                + slope[_FIRST].conj() * (one * left[_SECOND] + two * slope[_SECOND]),
                axis=1,
            )
        # Each pair of different modes occurs twice in the power of the signal.
        products = jnp.where(_FIRST == _SECOND, 0.5, 1.0) * products
        refused = msa_angles_fail(*self._binary(params), self._f_ref)
        if not self.phase_marginalization:
            value = jnp.sum(matches.real) - jnp.sum(products.real)
            return jnp.where(refused, -jnp.inf, value)
        # At a phase phi the log likelihood is a sum of the harmonics 0 to 4 of phi.
        step = _ORDERS[_SECOND] - _ORDERS[_FIRST]
        constant = -jnp.sum(jnp.where(step == 0, products.real, 0.0))
        harmonics = jnp.zeros(len(self._turns), dtype=complex)
        harmonics = harmonics.at[_ORDERS - 1].add(matches)
        harmonics = harmonics.at[step[step > 0] - 1].add(-products[step > 0])
        values = constant + (harmonics @ self._turns).real
        average = jax.scipy.special.logsumexp(values) - jnp.log(len(values))
        return jnp.where(refused, -jnp.inf, average)
