import argparse

import jsonargparse

from plots.main import sensitive_volume
from plots.ringdown import main as ringdown_sensitive_volume

FUNCTIONS = {
    "cbc": sensitive_volume,
    "ringdown": ringdown_sensitive_volume,
}


def main(args=None):
    # waveform_type picks the function, and the function decides which
    # other arguments there are, so read it before building the parser.
    type_parser = argparse.ArgumentParser(add_help=False)
    type_parser.add_argument(
        "--waveform_type", choices=list(FUNCTIONS), default="cbc"
    )
    known, args = type_parser.parse_known_args(args)
    function = FUNCTIONS[known.waveform_type]

    parser = jsonargparse.ArgumentParser()
    parser.add_function_arguments(function)
    cfg = parser.parse_args(args)
    function(**vars(cfg))


if __name__ == "__main__":
    main()
