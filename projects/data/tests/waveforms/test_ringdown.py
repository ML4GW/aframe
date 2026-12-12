import numpy as np
import pytest
import torch
from data.waveforms.ringdown import generate_ringdown
from ml4gw.waveforms.adhoc import Ringdown


@pytest.fixture
def samples():
    return {
        "frequency": np.array([200, 400]),
        "quality": np.array([10, 15]),
        "epsilon": np.array([0.01, 0.02]),
        "phase": np.array([0, np.pi / 4]),
        "inclination": np.array([np.pi / 3, np.pi / 2]),
        "distance": np.array([100, 200]),
        "ra": np.array([0.1, 0.2]),
        "dec": np.array([-0.1, 0.1]),
        "psi": np.array([0.3, 0.4]),
    }


def test_generate_ringdown_is_aligned_with_ml4gw(
    samples, sample_rate, waveform_duration, right_pad
):
    cross, plus = generate_ringdown(
        samples,
        sample_rate=sample_rate,
        waveform_duration=waveform_duration,
        right_pad=right_pad,
    )

    waveform_size = int(sample_rate * waveform_duration)
    ringdown_size = int(sample_rate * right_pad)
    onset = waveform_size - ringdown_size

    assert cross.shape == plus.shape == (2, waveform_size)
    assert cross.dtype == plus.dtype == torch.float64
    assert torch.isfinite(cross).all()
    assert torch.isfinite(plus).all()
    assert torch.count_nonzero(cross[:, :onset]) == 0
    assert torch.count_nonzero(plus[:, :onset]) == 0

    generator = Ringdown(sample_rate, right_pad)
    parameters = {
        name: torch.as_tensor(samples[name], dtype=torch.float64)
        for name in (
            "frequency",
            "quality",
            "epsilon",
            "phase",
            "inclination",
            "distance",
        )
    }
    expected_cross, expected_plus = generator(**parameters)

    torch.testing.assert_close(cross[:, onset:], expected_cross)
    torch.testing.assert_close(plus[:, onset:], expected_plus)


@pytest.mark.parametrize(
    ("parameter", "value", "error"),
    [
        ("frequency", np.array([0, 200]), "frequency must be positive"),
        (
            "frequency",
            np.array([1024, 200]),
            "frequency must be below the Nyquist frequency",
        ),
        ("quality", np.array([1, 10]), "quality must be above 1"),
        ("epsilon", np.array([-0.01, 0.02]), "epsilon must be nonnegative"),
        ("distance", np.array([0, 100]), "distance must be positive"),
        # a parameter that isn't finite passes the range checks
        ("phase", np.array([np.nan, 0]), "not finite"),
    ],
)
def test_generate_ringdown_rejects_invalid_parameters(
    samples, sample_rate, waveform_duration, right_pad, parameter, value, error
):
    samples[parameter] = value

    with pytest.raises(ValueError, match=error):
        generate_ringdown(
            samples,
            sample_rate=sample_rate,
            waveform_duration=waveform_duration,
            right_pad=right_pad,
        )


@pytest.mark.parametrize(
    ("sample_rate", "waveform_duration", "right_pad", "error"),
    [
        (2048, 1, 0, "right_pad"),
        (2048, 1, 2, "right_pad"),
    ],
)
def test_generate_ringdown_rejects_invalid_generation_settings(
    samples, sample_rate, waveform_duration, right_pad, error
):
    with pytest.raises(ValueError, match=error):
        generate_ringdown(
            samples,
            sample_rate=sample_rate,
            waveform_duration=waveform_duration,
            right_pad=right_pad,
        )


def test_ledger_constants_match_ml4gw():
    from ledger.injections import MSUN, C, G
    from ml4gw.constants import MSUN as ML4GW_MSUN
    from ml4gw.constants import C as ML4GW_C
    from ml4gw.constants import G as ML4GW_G

    assert C == ML4GW_C
    assert G == ML4GW_G
    assert MSUN == ML4GW_MSUN
