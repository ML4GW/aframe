import numpy as np
from data.waveforms.training import training_waveforms
from ledger.injections import (
    RingdownWaveformPolarizationSet,
)
from priors.priors import ringdown_prior


def generate_training_waveforms(
    sample_rate, waveform_duration, right_pad, **kwargs
):
    return training_waveforms(
        num_signals=4,
        sample_rate=sample_rate,
        waveform_duration=waveform_duration,
        prior=ringdown_prior,
        minimum_frequency=20,
        reference_frequency=50,
        waveform_approximant="IMRPhenomXPHM",
        right_pad=right_pad,
        waveform_type="ringdown",
        **kwargs,
    )


def test_generate_ringdown_training_waveforms(
    sample_rate, waveform_duration, right_pad
):
    waveforms = generate_training_waveforms(
        sample_rate, waveform_duration, right_pad
    )
    waveform_size = int(sample_rate * waveform_duration)
    onset = waveform_size - int(sample_rate * right_pad)

    assert isinstance(waveforms, RingdownWaveformPolarizationSet)
    assert len(waveforms) == waveforms.num_injections == 4
    assert waveforms.sample_rate == sample_rate
    assert waveforms.duration == waveform_duration
    assert waveforms.right_pad == right_pad
    assert waveforms.cross.shape == waveforms.plus.shape == (4, waveform_size)
    assert np.isfinite(waveforms.get_waveforms()).all()
    assert not waveforms.cross[:, :onset].any()
    assert not waveforms.plus[:, :onset].any()
