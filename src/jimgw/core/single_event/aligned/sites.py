"""Detector geometry shared by aligned proposal coordinates and refits."""

from jimgw.core.single_event.time_utils import cached_greenwich_mean_sidereal_time

from . import likelihood


def response_geometry(model):
    """Return the physical model's sites in order and the matching trigger angle."""
    settings = model.settings
    fixed = getattr(model, "fixed_sites", None)
    if fixed is None:
        return likelihood.network(
            settings["detectors"]
        ), cached_greenwich_mean_sidereal_time(settings["gps"])
    if (
        tuple(d.name for d in fixed.detectors) != tuple(settings["detectors"])
        or fixed.gps != settings["gps"]
    ):
        raise ValueError("Detector order or epoch changed after geometry preparation")
    return fixed.detectors, fixed.gmst
