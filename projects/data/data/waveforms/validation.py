from data.waveforms.rejection import rejection_sample
from ledger.families import FAMILIES
from ledger.injections import (
    waveform_class_factory,
)


def main(args):
    args_dict = {k: v for k, v in args.as_dict().items() if k != "config"}
    output_file = args_dict.pop("output_file")
    crop_duration = args_dict.pop("training_waveform_duration")

    base_cls = FAMILIES[args_dict["waveform_type"]].waveforms
    cls = waveform_class_factory(args_dict["ifos"], base_cls, "IfoWaveformSet")

    parameters, _ = rejection_sample(**args_dict)
    waveform_set = cls(**parameters)
    if crop_duration is not None:
        waveform_set.crop_waveforms(crop_duration)
    waveform_set.write(output_file)
