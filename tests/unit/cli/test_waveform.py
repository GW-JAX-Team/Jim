"""Waveform discovery and construction from the installed ripple registry."""

from typing import ClassVar

import pytest
import ripplegw
from pydantic import ValidationError

from jimgw.cli._config import WaveformConfig
from jimgw.cli._waveform import build_waveform


@pytest.mark.parametrize(
    "approximant", ripplegw.list_waveforms(domain="FD", source_type="cbc")
)
def test_build_waveform_resolves_every_approximant(approximant):
    waveform = build_waveform(WaveformConfig(approximant=approximant, f_ref=17.0))
    assert isinstance(waveform, ripplegw.WAVEFORM_REGISTRY[approximant])
    assert waveform.f_ref == 17.0


@pytest.mark.parametrize("name", ["SineGaussian", "BinaryPulsarSignal", "NonExistent"])
def test_unsupported_approximant(name):
    with pytest.raises(ValidationError, match="approximant"):
        WaveformConfig(approximant=name)


def test_missing_frequency_domain_model(monkeypatch):
    monkeypatch.delitem(ripplegw.WAVEFORM_REGISTRY, "IMRPhenomPv2")
    with pytest.raises(ValidationError, match="IMRPhenomPv2"):
        WaveformConfig(approximant="IMRPhenomPv2")


def test_registration_with_inconsistent_domain(monkeypatch):
    class IncompatibleModel:
        waveform_metadata: ClassVar = {"domain": "FD", "source_type": "cbc"}

        def __init__(self, *, f_ref):
            self.f_ref = f_ref

    monkeypatch.setitem(ripplegw.WAVEFORM_REGISTRY, "Incompatible", IncompatibleModel)
    with pytest.raises(ValueError, match="Incompatible.*frequency-domain"):
        build_waveform(WaveformConfig(approximant="Incompatible"))
