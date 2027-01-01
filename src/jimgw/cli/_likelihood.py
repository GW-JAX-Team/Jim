import logging
from typing import Optional, Union

import jax.numpy as jnp
from ripplegw.interfaces import Waveform

from jimgw.cli._config import (
    CLIInjectionRefParams,
    CLIOptimizerRefParams,
    CLIProvidedRefParams,
    DataConfig,
    InjectionDataConfig,
    LikelihoodConfig,
)
from jimgw.cli._prior import build_prior
from jimgw.core.constants import EARTH_RADIUS_LIGHT_S
from jimgw.core.prior import CombinePrior, UniformPrior
from jimgw.core.single_event.detector import GroundBased2G
from jimgw.core.single_event.helpers import to_likelihood_space
from jimgw.core.single_event.likelihood import (
    HeterodynedTransientLikelihoodFD,
    MultibandedTransientLikelihoodFD,
    TransientLikelihoodFD,
)
from jimgw.core.single_event.marginalization import (
    DistanceMarginalization,
    Marginalization,
    PhaseMarginalization,
    TimeMarginalization,
)
from jimgw.core.single_event.mode_binning import ModeBinnedTransientLikelihoodFD
from jimgw.core.transforms import NtoMTransform

logger = logging.getLogger(__name__)


def _injection_reference(
    data_cfg: DataConfig, ifos: list[GroundBased2G], waveform: Waveform
) -> dict[str, float]:
    """Return the injection parameters in likelihood space."""
    if not isinstance(data_cfg, InjectionDataConfig):
        raise TypeError(
            "reference_parameters.type='injection' requires data.type='injection'."
        )
    reference = to_likelihood_space(data_cfg.injection_parameters, ifos, waveform)
    logger.info("Using injection parameters as reference: %s", reference)
    return reference


def build_likelihood(
    cfg: LikelihoodConfig,
    ifos: list[GroundBased2G],
    waveform: Waveform,
    prior: CombinePrior,
    likelihood_transforms: list[NtoMTransform],
    data_cfg: DataConfig,
) -> Union[
    TransientLikelihoodFD,
    HeterodynedTransientLikelihoodFD,
    MultibandedTransientLikelihoodFD,
    ModeBinnedTransientLikelihoodFD,
]:
    """Build a likelihood from the validated likelihood config.

    Uses ``HeterodynedTransientLikelihoodFD`` when ``cfg.heterodyne`` is set,
    ``MultibandedTransientLikelihoodFD`` with ``cfg.multiband`` and
    ``ModeBinnedTransientLikelihoodFD`` with ``cfg.mode_binning``, otherwise falls
    back to ``TransientLikelihoodFD``.  ``prior`` and
    ``likelihood_transforms`` are required for the heterodyne case (the optimizer
    needs them to find reference parameters).

    ``data_cfg`` is only used when ``reference_parameters.type = "injection"`` in one
    of these tables — it must be an ``InjectionDataConfig`` in that case.
    """
    marginalizations: list[Marginalization] = []
    if cfg.phase_marginalization:
        marginalizations.append(PhaseMarginalization())
    if cfg.time_marginalization is not None:
        marginalizations.append(TimeMarginalization(cfg.time_marginalization.tc_range))
    if cfg.distance_marginalization is not None:
        dist_combined = build_prior(cfg.distance_marginalization.distance_prior)
        marginalizations.append(
            DistanceMarginalization(
                dist_combined.base_prior[0],
                n_dist_points=cfg.distance_marginalization.n_dist_points,
                ref_dist=cfg.distance_marginalization.ref_dist,
            )
        )

    fixed_params = cfg.fixed_parameters if cfg.fixed_parameters else None

    if cfg.heterodyne is not None:
        ref_cfg = cfg.heterodyne.reference_parameters
        reference_params: Optional[dict] = None
        optimizer_popsize = 500
        optimizer_n_steps = 1000
        optimizer_target: Optional[float] = None

        if isinstance(ref_cfg, CLIOptimizerRefParams):
            optimizer_popsize = ref_cfg.popsize
            optimizer_n_steps = ref_cfg.n_steps
            optimizer_target = ref_cfg.target
            # The optimizer also searches over the marginalized parameters, which
            # the prior of the sampler must not contain.
            if cfg.phase_marginalization and "phase_c" not in prior.parameter_names:
                prior = CombinePrior(
                    list(prior.base_prior)
                    + [UniformPrior(0.0, 2 * jnp.pi, ["phase_c"])]
                )
                logger.info(
                    "Added Uniform(0, 2π) prior on phase_c for optimizer reference parameter search"
                )
            if (
                cfg.distance_marginalization is not None
                and "d_L" not in prior.parameter_names
            ):
                distance_prior = build_prior(
                    cfg.distance_marginalization.distance_prior
                )
                prior = CombinePrior(
                    list(prior.base_prior) + list(distance_prior.base_prior)
                )
                logger.info(
                    "Added the distance prior for optimizer reference parameter search"
                )
        elif isinstance(ref_cfg, CLIProvidedRefParams):
            reference_params = ref_cfg.values
        elif isinstance(ref_cfg, CLIInjectionRefParams):
            reference_params = _injection_reference(data_cfg, ifos, waveform)

        likelihood = HeterodynedTransientLikelihoodFD(
            detectors=ifos,
            waveform=waveform,
            fixed_parameters=fixed_params,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            n_bins=cfg.heterodyne.n_bins,
            epsilon=cfg.heterodyne.epsilon,
            optimizer_popsize=optimizer_popsize,
            optimizer_n_steps=optimizer_n_steps,
            optimizer_target=optimizer_target,
            prior=prior,
            likelihood_transforms=likelihood_transforms,
            marginalizations=marginalizations,
            reference_parameters=reference_params,
        )
        logger.info(
            "Built heterodyne likelihood: f_min=%.1f, f_max=%.1f, n_bins=%d",
            cfg.f_min,
            cfg.f_max,
            likelihood.n_bins,
        )
        return likelihood

    if cfg.mode_binning is not None:
        binning = cfg.mode_binning
        given = binning.reference_parameters
        likelihood = ModeBinnedTransientLikelihoodFD(
            detectors=ifos,
            waveform=waveform,
            reference_parameters=given.values
            if isinstance(given, CLIProvidedRefParams)
            else _injection_reference(data_cfg, ifos, waveform),
            fixed_parameters=fixed_params,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            epsilon=binning.epsilon,
            phase_marginalization=cfg.phase_marginalization,
            n_phases=binning.n_phases,
            compiled=binning.compiled,
        )
        logger.info(
            "Built mode-by-mode likelihood: f_min=%.1f, f_max=%.1f, n_bins=%d, compiled=%s",
            cfg.f_min,
            cfg.f_max,
            likelihood.n_bins,
            binning.compiled,
        )
        return likelihood

    if cfg.multiband is not None:
        mb = cfg.multiband

        # MultibandedTransientLikelihoodFD._infer_time_offsets only searches for
        # t_c. When the NS AW sampler is used it renames t_c → t_det in the built
        # prior (same relative-offset bounds). Detect that here and compute
        # time_offset / delta_f_end explicitly so auto-inference works correctly.
        mb_time_offset = mb.time_offset
        mb_delta_f_end = mb.delta_f_end
        if (mb_time_offset is None or mb_delta_f_end is None) and (
            "t_c" not in prior.parameter_names and "t_det" in prior.parameter_names
        ):
            tdet_comp = next(
                (p for p in prior.base_prior if "t_det" in p.parameter_names),
                None,
            )
            tdet_bounds = tdet_comp.get_bounds() if tdet_comp is not None else None
            if tdet_bounds is not None:
                xmin, xmax = tdet_bounds
                ref_ifo = ifos[0]
                t_end = (
                    float(ref_ifo.data.start_time)
                    + float(ref_ifo.data.duration)
                    - ref_ifo.data.trigger_time
                )
                s = EARTH_RADIUS_LIGHT_S
                if mb_time_offset is None:
                    mb_time_offset = t_end - xmin + s
                    logger.info(
                        "time_offset inferred from t_det prior: %.4f s", mb_time_offset
                    )
                if mb_delta_f_end is None:
                    denom = t_end - xmax - s
                    if denom <= 0:
                        raise ValueError(
                            f"Cannot infer delta_f_end from t_det prior: "
                            f"t_end - xmax - s = {t_end:.4f} - {xmax:.4f} - {s:.6f} = {denom:.6f} <= 0. "
                            "Check that the t_det prior upper bound is well within the data segment."
                        )
                    mb_delta_f_end = 100.0 / denom
                    logger.info(
                        "delta_f_end inferred from t_det prior: %.4f Hz", mb_delta_f_end
                    )

        likelihood = MultibandedTransientLikelihoodFD(
            detectors=ifos,
            waveform=waveform,
            fixed_parameters=fixed_params,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            highest_mode=mb.highest_mode,
            accuracy_factor=mb.accuracy_factor,
            prior=prior,
            reference_chirp_mass=mb.reference_chirp_mass,
            time_offset=mb_time_offset,
            delta_f_end=mb_delta_f_end,
            max_banding_frequency=mb.max_banding_frequency,
            min_banding_duration=mb.min_banding_duration,
        )
        logger.info(
            "Built multiband likelihood: f_min=%.1f, f_max=%.1f, "
            "reference_chirp_mass=%.4f M_sun",
            cfg.f_min,
            cfg.f_max,
            likelihood.reference_chirp_mass,
        )
        return likelihood

    likelihood = TransientLikelihoodFD(
        detectors=ifos,
        waveform=waveform,
        fixed_parameters=fixed_params,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
        marginalizations=marginalizations,
    )
    logger.info(
        "Built likelihood: f_min=%.1f, f_max=%.1f, trigger_time=%.3f",
        cfg.f_min,
        cfg.f_max,
        likelihood.trigger_time,
    )
    return likelihood
