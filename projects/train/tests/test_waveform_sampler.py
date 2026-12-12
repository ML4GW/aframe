import pytest
from train.data.waveforms import WaveformSampler


def test_sampler_rejects_validation_files_of_different_types(
    cbc_val_file, ringdown_val_file
):
    with pytest.raises(ValueError, match="different waveform types"):
        WaveformSampler(
            ifos=cbc_val_file.ifos,
            sample_rate=cbc_val_file.sample_rate,
            val_waveform_files=[cbc_val_file.path, ringdown_val_file.path],
        )
