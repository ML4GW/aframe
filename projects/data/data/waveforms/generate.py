import numpy as np
from data.waveforms.ringdown import generate_ringdown
from ledger.injections import (
    BilbyParameterSet,
    RingdownWaveformPolarizationSet,
    WaveformPolarizationSet,
)


def _generate_cbc(
    params: dict[str, np.ndarray],
    minimum_frequency: float,
    reference_frequency: float,
    sample_rate: float,
    waveform_duration: float,
    waveform_approximant: str,
    right_pad: float,
) -> WaveformPolarizationSet:
    return WaveformPolarizationSet.from_parameters(
        BilbyParameterSet(**params),
        minimum_frequency,
        reference_frequency,
        sample_rate,
        waveform_duration,
        waveform_approximant,
        right_pad,
    )


def _generate_ringdown(
    params: dict[str, np.ndarray],
    minimum_frequency: float,
    reference_frequency: float,
    sample_rate: float,
    waveform_duration: float,
    waveform_approximant: str,
    right_pad: float,
) -> RingdownWaveformPolarizationSet:
    cross, plus = generate_ringdown(
        params,
        sample_rate=sample_rate,
        waveform_duration=waveform_duration,
        right_pad=right_pad,
    )
    return RingdownWaveformPolarizationSet(
        **params,
        cross=cross.detach().cpu().numpy(),
        plus=plus.detach().cpu().numpy(),
        sample_rate=sample_rate,
        duration=waveform_duration,
        right_pad=right_pad,
        num_injections=len(cross),
    )


GENERATORS = {"cbc": _generate_cbc, "ringdown": _generate_ringdown}


def generate_polarizations(
    waveform_type: str,
    params: dict[str, np.ndarray],
    minimum_frequency: float,
    reference_frequency: float,
    sample_rate: float,
    waveform_duration: float,
    waveform_approximant: str,
    right_pad: float,
) -> WaveformPolarizationSet | RingdownWaveformPolarizationSet:
    """Generate the plus and cross polarizations for `params`.

    `params` holds samples drawn from the prior of the `waveform_type`
    family. The result is that family's polarization set."""
    return GENERATORS[waveform_type](
        params,
        minimum_frequency,
        reference_frequency,
        sample_rate,
        waveform_duration,
        waveform_approximant,
        right_pad,
    )
