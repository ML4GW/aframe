from collections.abc import Callable
from typing import Literal

from data.waveforms.generate import generate_polarizations
from data.waveforms.utils import convert_to_detector_frame


def training_waveforms(
    num_signals: int,
    sample_rate: float,
    waveform_duration: float,
    prior: Callable,
    minimum_frequency: float,
    reference_frequency: float,
    waveform_approximant: str,
    right_pad: float,
    training_waveform_duration: float | None = None,
    waveform_type: Literal["cbc", "ringdown"] = "cbc",
):
    """
    Generates random training waveforms polarizations from a
    distribution over waveform parameters

    Args:
        num_signals:
            The number of signals to generate
        sample_rate:
            Sample rate of timeseries data, specified in Hz
        waveform_duration:
            Duration of waveform in seconds
        prior:
            A function that returns a Bilby PriorDict when called
        minimum_frequency:
            Minimum frequency of the gravitational wave. The part
            of the gravitational wave at lower frequencies will
            not be generated. Specified in Hz. Used only for CBC waveforms.
        reference_frequency:
            Frequency of the gravitational wave at the state of
            the merger that other quantities are defined with
            reference to. Used only for CBC waveforms.
        waveform_approximant:
            Name of the waveform approximant to use for CBC waveforms.
        right_pad:
            Location of the defining point of the signal within
            the generated waveform relative to the right edge
            of the waveform (in seconds).
        training_waveform_duration:
            If given, cut the waveforms to their last this many
            seconds once generated. They're generated
            `waveform_duration` long either way.
        waveform_type:
            Type of waveform to generate. Defaults to ``"cbc"``.

    Returns:
        A set of waveform polarizations and their sampled parameters.
    """
    prior, detector_frame_prior = prior()
    samples = prior.sample(num_signals)
    if not detector_frame_prior:
        samples = convert_to_detector_frame(samples)

    waveforms = generate_polarizations(
        waveform_type,
        samples,
        minimum_frequency,
        reference_frequency,
        sample_rate,
        waveform_duration,
        waveform_approximant,
        right_pad,
    )
    if training_waveform_duration is not None:
        waveforms.crop_waveforms(training_waveform_duration)
    return waveforms


def main(args):
    args_dict = {k: v for k, v in args.as_dict().items() if k != "config"}
    output_file = args_dict.pop("output_file")
    waveforms = training_waveforms(**args_dict)
    chunks = (
        min(64, args_dict["num_signals"]),
        waveforms.get_waveforms().shape[-1],
    )
    waveforms.write(output_file, chunks=chunks)
