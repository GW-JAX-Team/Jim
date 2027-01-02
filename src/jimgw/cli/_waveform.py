"""Construct the configured waveform using ripple's registry."""

import logging

import ripplegw
from ripplegw.interfaces import FrequencyDomainWaveform

from jimgw.cli._config import WaveformConfig

logger = logging.getLogger(__name__)


def build_waveform(cfg: WaveformConfig) -> FrequencyDomainWaveform:
    """Build the selected frequency-domain compact binary waveform."""
    try:
        model = ripplegw.waveform(cfg.approximant, f_ref=cfg.f_ref)
        if not isinstance(model, FrequencyDomainWaveform):
            raise TypeError("expected a frequency-domain waveform")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Cannot build waveform {cfg.approximant!r} with f_ref={cfg.f_ref}: {exc}"
        ) from exc
    logger.info("Built waveform: %s(f_ref=%.1f)", cfg.approximant, cfg.f_ref)
    return model
