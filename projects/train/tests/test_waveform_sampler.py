import numpy as np
from train.data.waveforms import WaveformSampler


def test_sampler_reads_validation_files_of_both_families(
    cbc_val_file, ringdown_val_file
):
    sampler = WaveformSampler(
        ifos=cbc_val_file.ifos,
        sample_rate=cbc_val_file.sample_rate,
        val_waveform_files=[cbc_val_file.path, ringdown_val_file.path],
    )

    assert sampler.right_pad == 0.25
    assert sampler.val_waveform_size == 8

    waveforms = sampler.get_val_waveforms(1, 0)
    assert waveforms.shape == (8, 2, 8)
    # one file after the other, with the detectors in order
    expected = np.r_[np.arange(4), np.arange(4)].astype(float)
    np.testing.assert_array_equal(waveforms[:, 0, 0].numpy(), expected)
    np.testing.assert_array_equal(waveforms[:, 1, 0].numpy(), 100 + expected)
