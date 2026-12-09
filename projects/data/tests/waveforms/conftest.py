import pytest
import torch


@pytest.fixture
def ifos():
    return ["H1", "L1"]


@pytest.fixture
def sample_rate():
    # ringdown_prior draws frequencies up to 1 kHz, so this keeps the
    # whole prior below the Nyquist frequency
    return 2048


@pytest.fixture
def waveform_duration():
    return 2


@pytest.fixture
def right_pad():
    return 1


@pytest.fixture
def psd(ifos, sample_rate, waveform_duration):
    """Flat PSD at roughly aLIGO's design amplitude, on the 1/duration grid.

    With a louder PSD, rejection sampling never reaches its quota.
    """
    num_freqs = int(sample_rate * waveform_duration) // 2 + 1
    return 1e-46 * torch.ones((len(ifos), num_freqs), dtype=torch.float64)
