import numpy as np
import torch
from data.waveforms.rejection import rejection_sample
from ledger.injections import (
    RingdownInjectionParameterSet,
)
from priors.priors import ringdown_prior

NUM_SIGNALS = 4
SNR_THRESHOLD = 4.0


def sample_ringdown(ifos, sample_rate, waveform_duration, right_pad, psd):
    return rejection_sample(
        num_signals=NUM_SIGNALS,
        prior=ringdown_prior,
        ifos=ifos,
        minimum_frequency=20,
        reference_frequency=50,
        sample_rate=sample_rate,
        waveform_duration=waveform_duration,
        waveform_approximant="IMRPhenomXPHM",
        right_pad=right_pad,
        highpass=32,
        lowpass=None,
        snr_threshold=SNR_THRESHOLD,
        psd=psd,
        max_num_samples=32,
        waveform_type="ringdown",
    )


def test_ringdown_rejection_sample_returns_projected_strain(
    ifos, sample_rate, waveform_duration, right_pad, psd
):
    np.random.seed(0)
    torch.manual_seed(0)

    parameters, rejected = sample_ringdown(
        ifos, sample_rate, waveform_duration, right_pad, psd
    )

    waveform_size = int(sample_rate * waveform_duration)
    # validation waveforms are stored per interferometer, already projected
    for ifo in ifos:
        strain = parameters[ifo.lower()]
        assert strain.shape == (NUM_SIGNALS, waveform_size)
        assert np.isfinite(strain).all()
        assert strain.any()

    assert parameters["snr"].shape == (NUM_SIGNALS,)
    assert parameters["ifo_snrs"].shape == (NUM_SIGNALS, len(ifos))
    assert (parameters["snr"] >= SNR_THRESHOLD).all()

    assert parameters["sample_rate"] == sample_rate
    assert parameters["duration"] == waveform_duration
    assert parameters["right_pad"] == right_pad
    assert parameters["ifos"] == ifos
    assert parameters["num_injections"] >= NUM_SIGNALS

    # accepted parameters are the ones the ringdown prior drew
    for name in ("frequency", "quality", "epsilon", "inclination"):
        assert parameters[name].shape == (NUM_SIGNALS,)

    # rejected parameters use the ringdown ledger class, not the CBC one
    assert isinstance(rejected, RingdownInjectionParameterSet)
    assert "mass_1" not in rejected.__dataclass_fields__
