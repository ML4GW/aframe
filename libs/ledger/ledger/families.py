from dataclasses import dataclass

from ledger.events import RecoveredInjectionSet, RingdownRecoveredInjectionSet
from ledger.injections import (
    InjectionParameterSet,
    InterferometerResponseSet,
    RingdownInjectionParameterSet,
    RingdownInterferometerResponseSet,
    RingdownWaveformPolarizationSet,
    RingdownWaveformSet,
    WaveformPolarizationSet,
    WaveformSet,
)


@dataclass(frozen=True)
class Family:
    """The ledger classes used to write and read one waveform family's
    files."""

    parameters: type
    polarizations: type
    waveforms: type
    responses: type
    recovered: type


FAMILIES: dict[str, Family] = {
    "cbc": Family(
        parameters=InjectionParameterSet,
        polarizations=WaveformPolarizationSet,
        waveforms=WaveformSet,
        responses=InterferometerResponseSet,
        recovered=RecoveredInjectionSet,
    ),
    "ringdown": Family(
        parameters=RingdownInjectionParameterSet,
        polarizations=RingdownWaveformPolarizationSet,
        waveforms=RingdownWaveformSet,
        responses=RingdownInterferometerResponseSet,
        recovered=RingdownRecoveredInjectionSet,
    ),
}
