import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import h5py
import numpy as np
from bokeh import io
from bokeh.layouts import gridplot
from bokeh.models import (
    ColorBar,
    ColumnDataSource,
    FixedTicker,
    HoverTool,
    LogColorMapper,
    LogTickFormatter,
)
from bokeh.palettes import Viridis256
from utils.cosmology import (
    DEFAULT_COSMOLOGY,
    get_astrophysical_volume,
    log_dNdz,
)

from plots.core import compute, style
from plots.core.constants import DEFAULT_NUM_FAR_POINTS, SECONDS_PER_YEAR
from plots.core.data import AnalysisData
from plots.core.gwtc3 import logprob_mass_lognorm

if TYPE_CHECKING:
    from bilby.core.prior import PriorDict


def get_prob(prior, ledger):
    """Evaluate a prior's source-frame masses and redshift on injections.

    Including redshift carries the `p_target(z) / p_source(z)` factor,
    which is proportional to `1/(1+z)` for the default comoving-volume
    source prior.
    """
    sample = {
        "mass_1": ledger.mass_1_source,
        "mass_2": ledger.mass_2_source,
        "redshift": ledger.redshift,
    }
    return prior.prob(sample, axis=0)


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


def _threshold_at_far(background, far: float):
    """The threshold for one FAR. The FAR is rounded down to the
    nearest the background can give, `floor(far * Tb) / Tb`, which
    is returned with the threshold.
    """
    Tb = background.Tb / SECONDS_PER_YEAR
    # the tolerance keeps a FAR of exactly count / Tb from rounding down
    count = min(int(far * Tb + 1e-9), len(background))
    if count < 1:
        raise ValueError(
            f"A background of {Tb:.3g} years can't reach a FAR of "
            f"{far}/yr; the lowest it can is {1 / Tb:.3g}/yr"
        )
    stats = background.detection_statistic
    return np.array([count / Tb]), stats[[len(stats) - count]]


def _weights(
    data: AnalysisData,
    mass_combos: list[tuple[float, float]],
    source_prior: "PriorDict",
    sigma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Importance weights reweighting injections to each target population.

    Args:
        data:
            AnalysisData object containing foreground and rejected ledgers,
            as well as the live fraction after vetoes
        mass_combos:
            List of (m1, m2) central source frame masses
        source_prior:
            The instantiated prior that injections were drawn from
        sigma:
            Width of each log-normal distribution, in natural-log mass

    Returns:
        Weights for each foreground event, with shape `(C, N)` and one
        row per mass combination, and the rejected draws' summed squared
        weights, with shape `(C,)`. Both are normalized over the foreground
        plus the live fraction of the rejected draws.
    """
    # The source density doesn't depend on the target so it can be
    # evaluated up front
    log_source = np.log(get_prob(source_prior, data.foreground))
    log_source_rejected = np.log(get_prob(source_prior, data.rejected))

    # Likewise, the redshift part of the target population is independent
    # of the mass combo, so it can be evaluated outside the loop.
    log_redshift = log_dNdz(data.foreground.redshift, DEFAULT_COSMOLOGY)
    log_redshift_rejected = log_dNdz(data.rejected.redshift, DEFAULT_COSMOLOGY)

    weights = np.zeros((len(mass_combos), len(log_source)))
    rejected_w2 = np.zeros(len(mass_combos))
    live = data.live_fraction
    for i, combo in enumerate(mass_combos):
        logging.info(f"Computing likelihoods under {combo} log normal")
        params = {
            "m1_mean": combo[0],
            "m2_mean": combo[1],
            "sig_lognorm_m1": sigma,
            "sig_lognorm_m2": sigma,
        }
        weight = np.exp(
            logprob_mass_lognorm(
                data.foreground.mass_1_source,
                data.foreground.mass_2_source,
                params,
            )
            + log_redshift
            - log_source
        )
        rejected_weights = np.exp(
            logprob_mass_lognorm(
                data.rejected.mass_1_source,
                data.rejected.mass_2_source,
                params,
            )
            + log_redshift_rejected
            - log_source_rejected
        )

        norm = weight.sum() + live * rejected_weights.sum()
        if norm > 0:
            weight /= norm
            rejected_weights /= norm

        weights[i] = weight
        rejected_w2[i] = live * (rejected_weights**2).sum()

    return weights, rejected_w2


def _astrophysical_volume(source_prior: "PriorDict") -> float:
    """Total volume the injections were drawn from, in Gpc^3."""
    logging.info("Computing maximum astrophysical volume")
    zprior = source_prior["redshift"]
    try:
        decprior = source_prior["dec"]
    except KeyError:
        decrange = None
    else:
        decrange = (decprior.minimum, decprior.maximum)
    v0 = get_astrophysical_volume(
        zprior.minimum, zprior.maximum, DEFAULT_COSMOLOGY, decrange
    )
    return v0 / 10**9


def compute_sensitive_volume(
    data: AnalysisData,
    mass_combos: list[tuple],
    source_prior: "PriorDict",
    max_far: float = 365,
    num_far_points: int = DEFAULT_NUM_FAR_POINTS,
    sigma: float = 0.1,
    far: float | None = None,
) -> SensitiveVolumeResult:
    """Compute sensitive volume vs. false alarm rate.

    Args:
        data: the background, foreground and rejected ledgers
        mass_combos: `(m1, m2)` pairs to compute curves for
        source_prior: the (already instantiated) prior the injections
            were drawn from
        max_far: largest false alarm rate to compute out to, per year
        num_far_points: number of points in the FAR grid
        sigma: width of the log normal mass distributions
        far: a single false alarm rate, per year, to compute at instead of
            the grid set by `max_far` and `num_far_points`
    """
    v0 = _astrophysical_volume(source_prior)
    if far is None:
        fars, thresholds = _far_grid(data.background, max_far, num_far_points)
    else:
        fars, thresholds = _threshold_at_far(data.background, far)
    weights, rejected_w2 = _weights(data, mass_combos, source_prior, sigma)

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


class SensitiveVolumeAtFarPlot:
    """Sensitive volume at one FAR: a bubble per mass combo at its
    (m1, m2), coloured by sensitive volume."""

    def __init__(self, result: SensitiveVolumeResult):
        self.result = result
        self.figure = self._build(result)

    def _build(self, result: SensitiveVolumeResult):
        masses = np.array(result.mass_combos, dtype=float)
        sv, err = result.sv[:, 0], result.err[:, 0]
        source = ColumnDataSource(
            {
                "m1": masses[:, 0],
                "m2": masses[:, 1],
                "sv": sv,
                "err": err,
                "label": [f"{v:.3g}" for v in sv],
            }
        )

        p = style.get_figure(
            title=f"Sensitive volume at FAR {result.fars[0]:.3g}/yr",
            width=600,
            height=550,
            tools="box_zoom,wheel_zoom,reset,save",
            x_axis_label=r"$$\text{Primary mass } m_1\ [M_\odot]$$",
            y_axis_label=r"$$\text{Secondary mass } m_2\ [M_\odot]$$",
        )
        p.x_range.range_padding = p.y_range.range_padding = 0.15

        # the colour bar runs between the powers of ten around the volumes
        positive = sv[sv > 0]
        if len(positive):
            lo = int(np.floor(np.log10(positive.min())))
            hi = max(int(np.ceil(np.log10(positive.max()))), lo + 1)
        else:
            lo, hi = -1, 0
        mapper = LogColorMapper(
            palette=Viridis256,
            low=10.0**lo,
            high=10.0**hi,
            low_color="lightgray",
        )

        bubbles = p.scatter(
            "m1",
            "m2",
            source=source,
            size=12,
            fill_color={"field": "sv", "transform": mapper},
            line_color="black",
            line_width=0.5,
        )

        p.text(
            "m1",
            "m2",
            text="label",
            source=source,
            y_offset=-9,
            text_align="center",
            text_baseline="bottom",
            text_font_size="8pt",
        )

        p.add_tools(
            HoverTool(
                renderers=[bubbles],
                tooltips=[
                    ("m1, m2", "@m1, @m2"),
                    ("SV", "@sv{0.000} ± @err{0.000}"),
                ],
            )
        )

        major = [10.0**k for k in range(lo, hi + 1)]
        minor = [m * 10.0**k for k in range(lo, hi) for m in range(2, 10)]
        p.add_layout(
            ColorBar(
                color_mapper=mapper,
                title=r"$$\text{Sensitive volume } [\text{Gpc}^3]$$",
                ticker=FixedTicker(ticks=major, minor_ticks=minor),
                formatter=LogTickFormatter(),
                major_tick_line_color="black",
                major_tick_in=0,
                major_tick_out=6,
                minor_tick_line_color="black",
                minor_tick_in=0,
                minor_tick_out=3,
            ),
            "right",
        )
        return p

    def save(self, data_file: Path, plot_file: Path) -> None:
        self.result.write(data_file)
        io.save(self.figure, filename=plot_file, title="Sensitive volume")
