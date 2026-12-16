import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from bokeh import io
from bokeh.layouts import gridplot
from bokeh.models import ColumnDataSource
from ledger.injections import InjectionParameterSet
from utils.cosmology import (
    DEFAULT_COSMOLOGY,
    log_dNdz,
)

from plots.core import compute, style
from plots.core.constants import DEFAULT_NUM_FAR_POINTS, SECONDS_PER_YEAR
from plots.core.data import AnalysisData
from plots.core.gwtc3 import logprob_mass_lognorm


def _combo_key(combo) -> str:
    return "-".join(map(str, combo))


@dataclass
class SensitiveVolumeResult:
    """Sensitive volume vs. false alarm rate for each mass combination.

    Attributes:
        mass_combos: the `(m1, m2)` pairs the curves were computed for
        fars: false alarm rates, per year, ascending, shape `(T,)`
        thresholds: detection statistic at each FAR, descending, shape `(T,)`
        sv: sensitive volume in Gpc^3, shape `(n_combos, T)`
        err: standard error on `sv`, shape `(n_combos, T)`
    """

    mass_combos: list[tuple]
    fars: np.ndarray
    thresholds: np.ndarray
    sv: np.ndarray
    err: np.ndarray

    def write(self, path: Path) -> None:
        keys = [_combo_key(c) for c in self.mass_combos]
        path.parent.mkdir(exist_ok=True, parents=True)
        with h5py.File(path, "w") as f:
            f.create_dataset("thresholds", data=self.thresholds)
            f.create_dataset("fars", data=self.fars)
            # h5py iterates groups alphabetically, so the combo order has
            # to be recorded or `read` would permute the rows.
            f.attrs["mass_combos"] = keys
            for i, key in enumerate(keys):
                g = f.create_group(key)
                g.create_dataset("sv", data=self.sv[i])
                g.create_dataset("err", data=self.err[i])

    @classmethod
    def read(cls, path: Path) -> "SensitiveVolumeResult":
        """Read back a file written by `write`."""
        with h5py.File(path, "r") as f:
            keys = list(f.attrs.get("mass_combos"))
            return cls(
                mass_combos=[
                    tuple(float(m) for m in k.split("-")) for k in keys
                ],
                fars=f["fars"][:],
                thresholds=f["thresholds"][:],
                sv=np.stack([f[k]["sv"][:] for k in keys]),
                err=np.stack([f[k]["err"][:] for k in keys]),
            )


def _far_grid(background, max_far: float, num_far_points: int):
    """Build the FAR grid and the thresholds that produce it."""
    Tb = background.Tb / SECONDS_PER_YEAR
    max_events = min(int(max_far * Tb), len(background))
    if not max_events:
        return np.array([]), np.array([])
    counts = np.unique(np.round(np.geomspace(1, max_events, num_far_points)))
    counts = np.clip(counts, 1, max_events)
    fars = counts / Tb
    stats = background.detection_statistic
    thresholds = stats[len(stats) - counts.astype(int)]
    return fars, thresholds


def _draws(
    data: AnalysisData,
) -> tuple[InjectionParameterSet, np.ndarray]:
    """
    Combine data from the foreground and rejected ledgers into a
    single ledger.
    """
    draws = InjectionParameterSet()
    draws.append(data.foreground)
    draws.append(data.rejected)

    # Count rejected samples less based on the live fraction after vetos.
    # Foreground samples were already vetoed, and so count fully.
    live_fraction = data.live_fraction
    live_fractions = np.ones(len(data.foreground) + len(data.rejected))
    live_fractions[len(data.foreground) :] *= live_fraction

    return draws, live_fractions


def _log_redshift_weights(draws: InjectionParameterSet) -> np.ndarray:
    """
    Compute the log weights reweighting from the density each redshift was
    drawn with to the target.
    """
    log_target = log_dNdz(draws.redshift, DEFAULT_COSMOLOGY)
    log_source = draws.log_pdf_redshift
    return log_target - log_source


def _weights(
    draws: InjectionParameterSet,
    live_fractions: np.ndarray,
    num_foreground: int,
    mass_combos: list[tuple[float, float]],
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Importance weights reweighting injections to each target population.

    Args:
        draws: The combined foreground and rejected draws created by `_draws`,
            with foreground first.
        live_fractions:
            The live fraction weight to apply to each draw, returned by
            `_draws`. 1 for foreground and `live_fraction` for rejected.
        num_foreground:
            The number of foreground draws in `draws`
        mass_combos:
            List of (m1, m2) central source frame masses
        sigma:
            Width of each log-normal distribution, in natural-log mass

    Returns:
        Weights for each foreground event, with shape `(C, N)` and one
        row per mass combination, and the rejected draws' summed squared
        weights, with shape `(C,)`. Both are normalized over the foreground
        plus the live fraction of the rejected draws.
    """
    # The redshift part of the weights doesn't depend on the mass combo,
    # so it can be evaluated outside the loop.
    log_redshift_weights = _log_redshift_weights(draws)

    weights = np.zeros((len(mass_combos), num_foreground))
    rejected_w2 = np.zeros(len(mass_combos))
    for i, combo in enumerate(mass_combos):
        logging.info(f"Computing likelihoods under {combo} log normal")
        params = {
            "m1_mean": combo[0],
            "m2_mean": combo[1],
            "sig_lognorm_m1": sigma,
            "sig_lognorm_m2": sigma,
        }
        log_mass = logprob_mass_lognorm(
            draws.mass_1_source, draws.mass_2_source, params
        )
        weight = np.exp(
            log_mass - draws.log_pdf_mass_source + log_redshift_weights
        )

        norm = (weight * live_fractions).sum()
        if norm > 0:
            weight /= norm

        weights[i] = weight[:num_foreground]
        rejected_w2[i] = (
            live_fractions[num_foreground:] * (weight[num_foreground:] ** 2)
        ).sum()

    return weights, rejected_w2


def _injected_volume(
    draws: InjectionParameterSet, live_fractions: np.ndarray
) -> float:
    """
    Estimate the injected volume based on the mean of the weights
    of the redshifts.

    Each weight is (dVc/dz / (1 + z)) / p(z), so the expected value
    is the integral over w * p(z) dz, resulting in the injected
    volume.
    """
    log_redshift_weights = _log_redshift_weights(draws)
    return np.sum(np.exp(log_redshift_weights) * live_fractions) / np.sum(
        live_fractions
    )


def compute_sensitive_volume(
    data: AnalysisData,
    mass_combos: list[tuple],
    max_far: float = 365,
    num_far_points: int = DEFAULT_NUM_FAR_POINTS,
    sigma: float = 0.1,
) -> SensitiveVolumeResult:
    """Compute sensitive volume vs. false alarm rate.

    Args:
        data: the background, foreground and rejected ledgers
        mass_combos: `(m1, m2)` pairs to compute curves for
        max_far: largest false alarm rate to compute out to, per year
        num_far_points: number of points in the FAR grid
        sigma: width of the log normal mass distributions
    """
    draws, live_fractions = _draws(data)
    v0 = _injected_volume(draws, live_fractions)
    fars, thresholds = _far_grid(data.background, max_far, num_far_points)
    weights, rejected_w2 = _weights(
        draws, live_fractions, len(data.foreground), mass_combos, sigma
    )

    stats = data.foreground.detection_statistic
    logging.info("Computing sensitive volume at thresholds")
    sv, err = compute.sensitive_volume(
        stats, weights, thresholds, missed_w2=rejected_w2
    )
    return SensitiveVolumeResult(
        mass_combos=mass_combos,
        fars=fars,
        thresholds=thresholds,
        sv=sv * v0,
        err=err * v0,
    )


@dataclass
class Comparison:
    """One pipeline's SV-vs-FAR for every mass combo."""

    label: str
    sv: np.ndarray
    err: np.ndarray | None = None
    dash: str | tuple = "solid"


def comparisons_from_gwtc3_curves(
    gwtc3_sv: dict, gwtc3_err: dict, mass_combos: list[tuple]
) -> list[Comparison]:
    """Build `Comparison`s for the GWTC-3 pipelines."""
    keys = [_combo_key(c) for c in mass_combos]
    return [
        Comparison(
            label=pipeline,
            sv=np.stack([gwtc3_sv[pipeline][k] for k in keys]),
            err=np.stack([gwtc3_err[pipeline][k] for k in keys]),
        )
        for pipeline in gwtc3_sv
    ]


def _err_band_data(x: np.ndarray, y: np.ndarray, err: np.ndarray) -> dict:
    """Coordinates for the shaded error band `p.patch` draws."""
    return {
        "x": np.concatenate([x, x[::-1]]),
        "y": np.concatenate([y - err, (y + err)[::-1]]),
    }


class SensitiveVolumePlot:
    def __init__(
        self,
        result: SensitiveVolumeResult,
        comparisons: Sequence[Comparison] = (),
    ):
        self.comparisons = list(comparisons)
        self._sources: list[dict] = []
        self.result = result
        self.grid = self._build(result)

    def _build(self, result: SensitiveVolumeResult):
        figures = style.make_grid(result.mass_combos)
        self._sources = []
        color = style.palette[0]
        for i, p in enumerate(figures):
            line_source = ColumnDataSource(
                {"far": result.fars, "sv": result.sv[i]}
            )
            band_source = ColumnDataSource(
                _err_band_data(result.fars, result.sv[i], result.err[i])
            )
            kwargs = {"legend_label": "aframe"} if i == 0 else {}
            p.line(
                x="far",
                y="sv",
                source=line_source,
                line_width=1.5,
                line_color=color,
                **kwargs,
            )
            p.patch(
                x="x",
                y="y",
                source=band_source,
                line_color=color,
                line_width=0.8,
                fill_color=color,
                fill_alpha=0.4,
            )
            self._sources.append({"line": line_source, "band": band_source})
            self._add_comparisons(p, i, result.fars, first_panel=(i == 0))

        # panel 0 always has at least the "aframe" legend entry
        legend = figures[0].legend
        legend.ncols = 2
        legend.location = "top_left"
        legend.margin = 4
        legend.padding = 2
        legend.glyph_height = 6
        legend.label_text_font_size = "8pt"
        legend.label_height = 8

        return gridplot(figures, toolbar_location="right", ncols=2)

    def _add_comparisons(self, p, i, fars, first_panel: bool):
        for j, comp in enumerate(self.comparisons):
            # `style.palette[0]` is reserved for aframe
            color = style.palette[1 + j]

            kwargs = {"legend_label": comp.label} if first_panel else {}
            p.line(
                fars,
                comp.sv[i],
                line_width=1.5,
                line_color=color,
                line_dash=comp.dash,
                **kwargs,
            )
            if comp.err is not None:
                style.plot_err_bands(
                    p,
                    fars,
                    comp.sv[i],
                    comp.err[i],
                    line_color=color,
                    line_width=0.8,
                    fill_color=color,
                    fill_alpha=0.4,
                )

    def update(self, result: SensitiveVolumeResult) -> None:
        """Push a new result's curves into the existing figures."""
        self.result = result
        for i, sources in enumerate(self._sources):
            sources["line"].data = {"far": result.fars, "sv": result.sv[i]}
            sources["band"].data = _err_band_data(
                result.fars, result.sv[i], result.err[i]
            )

    def layout(self):
        return self.grid

    def save(self, data_file: Path, plot_file: Path) -> None:
        self.result.write(data_file)
        io.save(self.grid, filename=plot_file)
