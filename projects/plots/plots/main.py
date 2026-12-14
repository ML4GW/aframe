import logging
from collections.abc import Callable
from pathlib import Path

from utils.cosmology import DEFAULT_COSMOLOGY
from utils.logging import configure_logging

from plots.core.constants import DEFAULT_NUM_FAR_POINTS
from plots.core.data import AnalysisData
from plots.core.gwtc3 import main as gwtc3_pipeline_sv
from plots.core.sv import (
    SensitiveVolumeAtFarPlot,
    SensitiveVolumePlot,
    comparisons_from_gwtc3_curves,
    compute_sensitive_volume,
)
from plots.vetos import VETO_CATEGORIES
from plots.vetos.masks import (
    apply_veto_masks,
    combine_masks,
    compute_veto_masks,
    load_or_fetch_segments,
    read_segments,
)

logging.getLogger("urllib3").setLevel(logging.WARNING)


def analysis_span(background) -> tuple[float, float]:
    """GPS span of the data behind `background`, including timeslides."""
    if not len(background):
        return 0.0, 0.0
    shifts = background.shift
    return (
        background.detection_time.min() + min(shifts.min(), 0),
        background.detection_time.max() + max(shifts.max(), 0),
    )


def _apply_vetos(
    data: AnalysisData,
    vetos,
    ifos,
    start,
    stop,
    veto_definer_file=None,
    veto_segments=None,
) -> AnalysisData:
    """Filter `data` through veto categories; see `apply_veto_masks`."""
    if veto_segments is None:
        segments = load_or_fetch_segments(
            vetos, ifos, start, stop, veto_definer_file=veto_definer_file
        )
    else:
        logging.info(f"Reading veto segments from {veto_segments}")
        segments = read_segments(veto_segments)
        missing = set(vetos) - set(segments)
        if missing:
            raise ValueError(
                f"{veto_segments} has no segments for {sorted(missing)}"
            )

    logging.info("Computing background veto masks")
    back_masks = compute_veto_masks(
        data.background.detection_time,
        data.background.shift,
        vetos,
        ifos,
        segments,
    )
    logging.info("Computing foreground veto masks")
    fore_masks = compute_veto_masks(
        data.foreground.injection_time,
        data.foreground.shift,
        vetos,
        ifos,
        segments,
    )

    return apply_veto_masks(
        data,
        combine_masks(back_masks, vetos),
        combine_masks(fore_masks, vetos),
    )


def sensitive_volume(
    background: Path,
    foreground: Path,
    rejected_params: Path,
    ifos: list[str],
    mass_combos: list[tuple],
    source_prior: Callable,
    output_file: Path,
    plot_file: Path,
    gwtc3_file: Path,
    log_file: Path | None = None,
    max_far: float = 365,
    num_far_points: int = DEFAULT_NUM_FAR_POINTS,
    sigma: float = 0.1,
    verbose: bool = False,
    vetos: list[VETO_CATEGORIES] | None = None,
    veto_definer_file: Path | None = None,
    veto_segments: Path | None = None,
    injection_file: Path | None = None,
):
    """
    Compute and plot the sensitive volume of an aframe analysis

    Args:
        background:
            Path to the background event set. Should be an HDF5 file
            readable by `ledger.events.EventSet.read`
        foreground:
            Path to the foreground event set. Should be an HDF5 file
            readable by `ledger.injections.RecoveredInjectionSet.read`
        rejected_params:
            Path to the rejected parameter set. Should be an HDF5 file
            readable by `ledger.injections.InjectionParameterSet.read`
        output_file:
            Path to write the sensitive volume data to
        plot_file:
            Path to write the sensitive volume plot to
        gwtc3_file:
            Path to write the GWTC-3 pipelines' sensitive volumes to
        log_file:
            Path to the log file. If not provided, will log to stdout
        max_far:
            The maximum FAR to compute the sensitive volume out to in
            units of years^-1
        num_far_points:
            Number of points in the FAR grid to compute the sensitive
            volume at
        sigma:
            The width of the log normal mass distribution to use
        verbose:
            If true, log at the debug level
        vetos:
            Veto categories to apply before computing the sensitive volume.
            Note that not every observing run defines every category: the
            O4 CBC definitions are CAT1 only.
        veto_definer_file:
            Path to a LIGO_LW veto definer to use instead of the definitions
            shipped for the observing run the data falls in.
        veto_segments:
            Path to segments written by
            `plots.vetos.masks.load_or_fetch_segments`, used as-is instead
            of querying the segment database. If not provided, segments
            are queried and cached under `~/.aframe/cache`.
        injection_file:
            Path to the LVK O3 sensitivity injection set used for the
            GWTC-3 comparison curves. If not provided, it is downloaded
            from Zenodo and cached under `~/.aframe/cache`.
    """
    configure_logging(log_file, verbose)
    data = AnalysisData.load(background, foreground, rejected_params)

    start, stop = analysis_span(data.background)
    logging.info(f"Loading in vetoes from {start} to {stop}")

    # optionally apply vetos if the user passed a list of veto categories
    if vetos is not None:
        data = _apply_vetos(
            data,
            vetos,
            ifos,
            start,
            stop,
            veto_definer_file=veto_definer_file,
            veto_segments=veto_segments,
        )

    source, _ = source_prior(DEFAULT_COSMOLOGY)
    result = compute_sensitive_volume(
        data,
        mass_combos=mass_combos,
        source_prior=source,
        max_far=max_far,
        num_far_points=num_far_points,
        sigma=sigma,
    )

    logging.info("Calculating SV vs FAR for GWTC-3 pipelines")
    gwtc3_sv, gwtc3_err = gwtc3_pipeline_sv(
        mass_combos=mass_combos,
        injection_file=injection_file,
        detection_criterion="far",
        detection_thresholds=result.fars,
        output_file=gwtc3_file,
    )
    comparisons = comparisons_from_gwtc3_curves(
        gwtc3_sv, gwtc3_err, mass_combos
    )
    SensitiveVolumePlot(result, comparisons).save(output_file, plot_file)


def sensitive_volume_at_far(
    background: Path,
    foreground: Path,
    rejected_params: Path,
    ifos: list[str],
    mass_combos: list[tuple],
    source_prior: Callable,
    far: float,
    output_file: Path,
    plot_file: Path,
    log_file: Path | None = None,
    sigma: float = 0.1,
    verbose: bool = False,
    vetos: list[VETO_CATEGORIES] | None = None,
    veto_definer_file: Path | None = None,
    veto_segments: Path | None = None,
):
    """
    Compute and plot the sensitive volume of an aframe analysis at one
    false alarm rate, as a bubble per mass combo

    The arguments are those of `sensitive_volume`, plus:

    Args:
        far:
            The false alarm rate to compute the sensitive volume at, in
            units of years^-1. It's rounded down to the nearest the
            background can give, `floor(far * Tb) / Tb`.
    """
    configure_logging(log_file, verbose)
    data = AnalysisData.load(background, foreground, rejected_params)

    start, stop = analysis_span(data.background)
    logging.info(f"Loading in vetoes from {start} to {stop}")

    # optionally apply vetos if the user passed a list of veto categories
    if vetos is not None:
        data = _apply_vetos(
            data,
            vetos,
            ifos,
            start,
            stop,
            veto_definer_file=veto_definer_file,
            veto_segments=veto_segments,
        )

    source, _ = source_prior(DEFAULT_COSMOLOGY)
    result = compute_sensitive_volume(
        data,
        mass_combos=mass_combos,
        source_prior=source,
        sigma=sigma,
        far=far,
    )
    SensitiveVolumeAtFarPlot(result).save(output_file, plot_file)
