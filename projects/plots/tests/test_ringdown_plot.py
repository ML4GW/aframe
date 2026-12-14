import numpy as np
import pytest


@pytest.fixture
def campaign(tmp_path):
    """A small, deterministic campaign written under tmp_path.

    Sized so the assertions stay meaningful: enough background ranks for
    a FAR grid.
    """
    from ledger.events import EventSet, RingdownRecoveredInjectionSet
    from ledger.injections import RingdownInjectionParameterSet

    rng = np.random.default_rng(17)
    n_fore, n_rej, n_back = 4000, 4000, 5000

    def draw(n):
        return {
            "frequency": np.exp(rng.uniform(np.log(40), np.log(1000), n)),
            "quality": rng.uniform(2, 20, n),
            "epsilon": rng.uniform(0, 0.1, n),
            "phase": rng.uniform(0, 2 * np.pi, n),
            "inclination": np.arccos(rng.uniform(-1, 1, n)),
            "distance": rng.uniform(100, 20000, n),
            "ra": rng.uniform(0, 2 * np.pi, n),
            "dec": np.arcsin(rng.uniform(-1, 1, n)),
            "psi": rng.uniform(0, np.pi, n),
            "snr": rng.uniform(4, 40, n),
            "ifo_snrs": rng.uniform(3, 30, (n, 2)),
        }

    # One year of background livetime, so the FAR grid has ranks to work
    # with at the default max_far.
    tb = 60 * 60 * 24 * 365.25
    background = EventSet(
        detection_statistic=rng.normal(0, 1, n_back),
        detection_time=rng.uniform(0, tb, n_back),
        shift=np.zeros((n_back, 2)),
        Tb=tb,
    )
    back_path = tmp_path / "background.hdf5"
    background.write(back_path)

    fore = draw(n_fore)
    foreground = RingdownRecoveredInjectionSet(
        detection_statistic=rng.normal(2, 1, n_fore),
        detection_time=rng.uniform(0, tb, n_fore),
        injection_time=rng.uniform(0, tb, n_fore),
        shift=np.zeros((n_fore, 2)),
        Tb=tb,
        ifos=["H1", "L1"],
        sample_rate=2048.0,
        duration=4.0,
        right_pad=2.0,
        num_injections=n_fore,
        **fore,
    )
    fore_path = tmp_path / "foreground.hdf5"
    foreground.write(fore_path)

    rej = draw(n_rej)
    rejected = RingdownInjectionParameterSet(ifos=["H1", "L1"], **rej)
    rej_path = tmp_path / "rejected-parameters.hdf5"
    rejected.write(rej_path)

    return back_path, fore_path, rej_path


def test_main_writes_volumes_and_assumptions(campaign, tmp_path):
    """Call main() and inspect what it wrote: the epsilon and Q
    assumptions on the figure."""
    import h5py
    from plots.ringdown import main
    from priors.priors import ringdown_prior

    back, fore, rej = campaign
    out = tmp_path / "out"
    main(
        back,
        fore,
        rej,
        ifos=["H1", "L1"],
        remnant_mass_combos=[40, 80, 120, 150],
        source_prior=ringdown_prior,
        output_file=out / "sensitive_volume.h5",
        plot_file=out / "sensitive_volume.html",
    )

    with h5py.File(out / "sensitive_volume.h5") as f:
        groups = [k for k in f if k not in ("fars", "thresholds")]
        # named as the pipeline names them, where the CLI parses the
        # targets as floats
        assert sorted(groups) == ["120.0", "150.0", "40.0", "80.0"]
        n = f["fars"].shape[0]
        assert n > 0 and f["thresholds"].shape[0] == n
        for key in groups:
            g = f[key]
            assert g["sv"].shape[0] == n and g["err"].shape[0] == n

    html = (out / "sensitive_volume.html").read_text()
    assert "epsilon ~ Uniform" in html
    assert "quality ~ Uniform" in html


def test_cli_writes_both_outputs(campaign, tmp_path):
    from plots.cli import main

    back, fore, rej = campaign
    out = tmp_path / "cli"
    main(
        [
            "--waveform_type",
            "ringdown",
            "--background",
            str(back),
            "--foreground",
            str(fore),
            "--rejected_params",
            str(rej),
            "--ifos",
            "[H1,L1]",
            "--remnant_mass_combos",
            "[40,80,120,150]",
            "--source_prior",
            "priors.priors.ringdown_prior",
            "--output_file",
            str(out / "sensitive_volume.hdf5"),
            "--plot_file",
            str(out / "sensitive_volume.html"),
        ]
    )
    import h5py

    with h5py.File(out / "sensitive_volume.hdf5") as f:
        groups = sorted(k for k in f if k not in ("fars", "thresholds"))
    assert groups == ["120.0", "150.0", "40.0", "80.0"]
