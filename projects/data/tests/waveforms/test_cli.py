"""The generation CLIs carry the waveform family into the files they write.

Every Snakemake rule calls one of these CLIs, so this is where the family
has to arrive.
"""

import pytest
from data.waveforms import cli
from data.waveforms.utils import write_psds
from ledger.injections import (
    RingdownWaveformPolarizationSet,
    RingdownWaveformSet,
    WaveformPolarizationSet,
    waveform_class_factory,
)


def _cbc_args():
    return [
        "--minimum_frequency",
        "20",
        "--reference_frequency",
        "50",
        "--waveform_approximant",
        "IMRPhenomPv2",
    ]


@pytest.mark.parametrize(
    "parser", [cli.training_parser, cli.testing_parser, cli.validation_parser]
)
def test_every_generation_cli_defaults_to_cbc(parser):
    assert parser.get_defaults().waveform_type == "cbc"


def test_training_cli_writes_ringdown_polarizations(
    tmp_path, sample_rate, waveform_duration, right_pad
):
    out = tmp_path / "training.hdf5"
    cli.training(
        [
            "--num_signals",
            "4",
            "--sample_rate",
            str(sample_rate),
            "--waveform_duration",
            str(waveform_duration),
            "--prior",
            "priors.priors.ringdown_prior",
            "--right_pad",
            str(right_pad),
            "--waveform_type",
            "ringdown",
            "--output_file",
            str(out),
            *_cbc_args(),
        ]
    )

    waveforms = RingdownWaveformPolarizationSet.read(out)
    assert len(waveforms) == 4
    assert waveforms.cross.shape == (4, sample_rate * waveform_duration)
    # the wrong family must fail to read rather than mislabel
    with pytest.raises(ValueError):
        WaveformPolarizationSet.read(out)


def test_validation_cli_writes_a_ringdown_waveform_set(
    tmp_path, ifos, sample_rate, waveform_duration, right_pad, psd
):
    psd_file = tmp_path / "psd.hdf5"
    write_psds(psd, psd_file, ifos, 1 / waveform_duration)

    out = tmp_path / "val.hdf5"
    cli.validation(
        [
            "--num_signals",
            "3",
            "--prior",
            "priors.priors.ringdown_prior",
            "--ifos",
            "[H1,L1]",
            "--sample_rate",
            str(sample_rate),
            "--waveform_duration",
            str(waveform_duration),
            "--right_pad",
            str(right_pad),
            "--highpass",
            "32",
            "--lowpass",
            "null",
            "--snr_threshold",
            "4",
            "--psd",
            str(psd_file),
            "--max_num_samples",
            "32",
            "--seed",
            "1122",
            "--waveform_type",
            "ringdown",
            "--output_file",
            str(out),
            *_cbc_args(),
        ]
    )

    cls = waveform_class_factory(ifos, RingdownWaveformSet, "IfoWaveformSet")
    waveforms = cls.read(out)
    assert len(waveforms) == 3
    assert ((waveforms.frequency >= 40) & (waveforms.frequency <= 1000)).all()
