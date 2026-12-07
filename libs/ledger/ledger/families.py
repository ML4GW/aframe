from dataclasses import dataclass

import h5py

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


def read_waveform_type(fname) -> str:
    """Return the waveform family stored in a waveform file: "cbc" or
    "ringdown". Files written before this attribute existed don't have
    it. Those files are CBC."""
    with h5py.File(fname, "r") as f:
        return f.attrs.get("waveform_type", "cbc")
