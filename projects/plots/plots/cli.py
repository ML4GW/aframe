import jsonargparse

from plots.main import sensitive_volume, sensitive_volume_at_far


def main(args=None):
    parser = jsonargparse.ArgumentParser()
    parser.add_function_arguments(sensitive_volume)
    cfg = parser.parse_args(args)
    sensitive_volume(**vars(cfg))


def far_main(args=None):
    parser = jsonargparse.ArgumentParser()
    parser.add_function_arguments(sensitive_volume_at_far)
    cfg = parser.parse_args(args)
    sensitive_volume_at_far(**vars(cfg))


if __name__ == "__main__":
    main()
