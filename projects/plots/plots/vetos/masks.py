import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from astropy.config.paths import get_cache_dir
from ledger.events import veto_mask

from plots.core.data import AnalysisData
from plots.vetos import (
    DEFAULT_SEGMENT_SERVER,
    VETO_CATEGORIES,
    VetoParser,
    get_catalog_vetos,
    get_epoch,
)

DEFAULT_SEGMENTS_CACHE = Path(get_cache_dir("aframe")) / "veto_segments.json"


def combine_masks(
    masks: dict[str, np.ndarray], selected: Sequence[str]
) -> np.ndarray:
    """OR the masks for `selected` categories into one veto mask."""
    n = len(next(iter(masks.values()))) if masks else 0
    combined = np.zeros(n, dtype=bool)
    for cat in selected:
        if cat not in masks:
            raise KeyError(
                f"Unknown veto category {cat!r}, expected one of {list(masks)}"
            )
        combined |= masks[cat]
    return combined


def apply_veto_masks(
    data: AnalysisData,
    background_mask: np.ndarray,
    foreground_mask: np.ndarray,
) -> AnalysisData:
    """Drop vetoed events from `data` and scale its exposure to match.

    The background's livetime is reduced by the fraction of injections the
    same vetoes remove. Vetoing a time in one IFO removes a different set of
    coincidences in every timeslide, so that fraction, and not the fraction
    of background events removed, estimates the livetime lost. Rejected
    draws have no injection times, so the same fraction sets the data's
    `live_fraction`.
    """
    deadtime = foreground_mask.mean() if len(foreground_mask) else 0.0
    background = data.background[~background_mask]
    foreground = data.foreground[~foreground_mask]

    logging.info(
        f"Vetoes removed {100 * deadtime:.2f}% of injections; "
        f"scaling Tb from {background.Tb:.0f}s to "
        f"{background.Tb * (1 - deadtime):.0f}s"
    )
    background.Tb *= 1 - deadtime
    return AnalysisData(
        background, foreground, data.rejected, live_fraction=1 - deadtime
    )


def _segments_key(
    categories: Sequence[str],
    ifos: Sequence[str],
    start: float,
    stop: float,
    veto_definer_file: Path,
    gate_paths: dict[str, Path],
) -> str:
    """Cache key covering both the query and the source files it reads."""
    h = hashlib.sha256()
    for path in [veto_definer_file, *gate_paths.values()]:
        if path.exists():
            h.update(path.read_bytes())
    query = {
        "categories": sorted(categories),
        "ifos": sorted(ifos),
        "start": start,
        "stop": stop,
    }
    h.update(json.dumps(query, sort_keys=True).encode())
    return h.hexdigest()


def read_segments(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Read segments written by `load_or_fetch_segments`, ignoring its key.

    Returns:
        `{category: {ifo: (N, 2) array of [start, end) segment bounds}}`.
    """
    with open(path) as f:
        cached = json.load(f)
    return {
        cat: {ifo: np.asarray(segs) for ifo, segs in ifo_segs.items()}
        for cat, ifo_segs in cached["segments"].items()
    }


def load_or_fetch_segments(
    categories: Sequence[VETO_CATEGORIES],
    ifos: Sequence[str],
    start: float,
    stop: float,
    cache: Path = DEFAULT_SEGMENTS_CACHE,
    veto_definer_file: Path | None = None,
    gate_paths: dict[str, Path] | None = None,
    segment_server: str = DEFAULT_SEGMENT_SERVER,
) -> dict[str, dict[str, np.ndarray]]:
    """Segment lookup for `categories`, cached to `cache` on disk.

    Args:
        veto_definer_file: the LIGO_LW veto definer to read. Defaults to the
            shipped definitions for the observing run containing
            `[start, stop)`, which raises if no shipped epoch covers it.
        gate_paths: per-IFO gate files, needed only for the `GATES`
            category. Defaults alongside `veto_definer_file`.

    Returns:
        `{category: {ifo: (N, 2) array of [start, end) segment bounds}}`.
    """
    if veto_definer_file is None or gate_paths is None:
        epoch = get_epoch(start, stop)
        veto_definer_file = veto_definer_file or epoch.veto_definer_file
        gate_paths = epoch.gate_paths if gate_paths is None else gate_paths

    key = _segments_key(
        categories, ifos, start, stop, veto_definer_file, gate_paths
    )
    if cache.exists():
        with open(cache) as f:
            cached_key = json.load(f).get("key")
        if cached_key == key:
            logging.info(f"Using cached veto segments from {cache}")
            return read_segments(cache)

    segments: dict[str, dict[str, np.ndarray]] = {}
    parser_categories = [c for c in categories if c != "CATALOG"]
    if parser_categories:
        veto_parser = VetoParser(
            veto_definer_file, gate_paths, start, stop, ifos, segment_server
        )
        for cat in parser_categories:
            segments[cat] = veto_parser.get_vetos(cat)
    if "CATALOG" in categories:
        catalog = get_catalog_vetos(start, stop)
        segments["CATALOG"] = dict.fromkeys(ifos, catalog)

    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "w") as f:
        json.dump(
            {
                "key": key,
                "segments": {
                    cat: {
                        ifo: np.asarray(segs).tolist()
                        for ifo, segs in ifo_segs.items()
                    }
                    for cat, ifo_segs in segments.items()
                },
            },
            f,
        )
    return segments


def compute_veto_masks(
    times: np.ndarray,
    shifts: np.ndarray,
    categories: Sequence[VETO_CATEGORIES],
    ifos: Sequence[str],
    segments: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Compute a per-category veto mask against events at `times`.

    Args:
        times: the time of each event to mask, before shifting. Use the
            detection times of background events and the injection
            times of injections, because a non-recovered injection has
            a nan detection time.
        shifts: `(N, len(ifos))` shift of each event in each
            interferometer.
        categories: veto categories to compute masks for.
        ifos: interferometers to check; a category vetoes an event if
            it falls in a vetoed segment for *any* of them.
        segments: `{category: {ifo: (N, 2) array}}`, e.g. from
            `load_or_fetch_segments`.
    """
    masks = {}
    for cat in categories:
        mask = np.zeros(len(times), dtype=bool)
        for i, ifo in enumerate(ifos):
            ifo_segments = segments[cat][ifo]
            if len(ifo_segments):
                mask |= veto_mask(times + shifts[:, i], ifo_segments)
        logging.info(f"\t{mask.sum()} events removed for category {cat}")
        masks[cat] = mask
    return masks
