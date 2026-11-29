r"""Do the cohorts actually differ, or does the by-subgroup table only look as though they do?

A by-subgroup table invites exactly one question and cannot answer it. Eight cohorts, each with a
mean, always produce a highest and a lowest; with eight headline metrics that is sixty-four
numbers, and *some* of them will look separated whether or not anything is there. This analysis is
the arithmetic that says which of those separations survive being asked properly.

**Three layers, in this order, and the order is the point.**

* **Kruskal-Wallis**, per metric, across the cohorts: is there any difference at all?
  Non-parametric, because these distributions are routinely skewed and heavy-tailed and a one-way
  ANOVA's normality assumption is not one this data supports.
* **Holm across the metrics**, which form one family. Eight tests at $\alpha = 0.05$ produce a
  false positive about a third of the time by construction. Holm rather than Bonferroni because
  it is uniformly more powerful at the same family-wise error rate.
* **Pairwise Mann-Whitney with Cliff's delta**, for the metrics that survived Holm **only**.
  Running $\binom{8}{2} = 28$ pairwise tests on a metric whose omnibus found nothing is the
  multiple-comparison problem with extra steps. The omnibus gate alone protects the pairs only at
  three cohorts, so the pairs of one metric are Holm-corrected again as their own family
  (``p_holm``); the raw $p$ travels beside it.

**Out of distribution, not discrimination.** A checkpoint trained on a healthy cohort has never
seen most of these subgroups, so a separation here says the model's readouts *behave* differently
on them -- it is not held-out clinical discrimination, and the cohort block's disjointness flag
says which of the two cohorts the checkpoint saw.

Cliff's delta comes back with every pair because a $p$-value is not an effect size. At the
eight-subgroup scale a difference of no clinical consequence reaches significance readily, and
$\delta$ -- the probability that a random member of one cohort exceeds a random member of the
other, rescaled to $[-1, 1]$ -- is what says whether the cohorts actually separate.

**Every vector tested holds one value per recording.** The sources are the *per-recording* tables
the other analyses wrote, not the per-sample table: one recording contributes up to thirty-seven
overlapping segments, so a test over segments is pseudo-replicated by that factor and its
$p$-values are anticonservative by an amount nothing in the output would show.

**This analysis needs no model, and no analysis needs to have run in this pass.** It reads CSVs
off disk, so it re-runs against a finished run directory in seconds:

.. code-block:: bash

    python -m teb_vae.lag_attn_cfs.eval.run --only cross_subgroup --output-dir <a finished run>

That is also why a source that is absent is **recorded** rather than raised: the dependency is on
files existing, not on analyses having run, and a run with ``--only`` selecting two analyses
legitimately leaves the rest of the sources missing.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from teb_vae.lag_attn_cfs.eval import cohort, figures_seam as figures
from teb_vae.lag_attn_cfs.eval._reuse import labels, stats as shared_stats
from teb_vae.lag_attn_cfs.eval.report_seam import json_safe

#: This analysis's own subdirectory inside the results directory.
ANALYSIS_DIRNAME = "cross_subgroup"

#: What it writes.
SIGNIFICANCE_FILENAME = "cross_subgroup_significance.csv"
PAIRWISE_FILENAME = "cross_subgroup_pairwise.csv"
RESULT_FILENAME = "cross_subgroup.json"

#: The figure stem.
HEATMAP_FIGURE = "subgroup_heatmap"

#: Family-wise error rate the Holm correction controls. Deliberately not an ``eval_config`` key:
#: an operator who could raise it could make any metric significant.
DEFAULT_ALPHA = 0.05

#: How many of the strongest comparisons the summary carries. The full set is on the pairwise CSV.
LARGEST_EFFECTS = 5


@dataclass(frozen=True)
class MetricSource:
    """Where one headline metric is read from.

    Attributes:
        analysis: The analysis subdirectory holding the CSV.
        filename: The CSV within it.
        column: The per-recording column to test.
        higher_is_better: Whether a larger value is a better result. Recorded rather than acted
            on, so a reader of a signed effect size knows which direction is good without going
            back to the analysis that produced the column.
    """

    analysis: str
    filename: str
    column: str
    higher_is_better: bool = False

    @property
    def name(self) -> str:
        """The metric's reported name, qualified by the analysis that produced it."""
        return f"{self.analysis}.{self.column}"

    def as_dict(self) -> Dict[str, Any]:
        """Return the source as a record -- the inference path behind every coefficient below."""
        return {
            "analysis": self.analysis,
            "file": f"{self.analysis}/{self.filename}",
            "column": self.column,
            "higher_is_better": self.higher_is_better,
        }


#: The metrics tested, one per question this pipeline answers. Deliberately a short explicit list
#: rather than every numeric column found on disk: the per-recording tables carry dozens between
#: them, and testing all of them would bury the real questions under a multiple-comparison
#: correction wide enough to answer none of them.
#:
#: Stated here rather than imported from each analysis, because an analysis may not import another
#: and because this is a different choice from the grouped variants: those are *drawn*, these are
#: **tested**.
METRIC_SOURCES: Tuple[MetricSource, ...] = (
    MetricSource("coupling", "coupling_per_recording.csv", "mc_pred_gap", higher_is_better=True),
    # The mean-decoded gap tested beside the marginalised one: a cohort difference that holds
    # under one estimator and not the other is a finding about the estimator, and only a table
    # carrying both can show it.
    MetricSource(
        "coupling", "coupling_per_recording.csv", "mean_pred_gap", higher_is_better=True,
    ),
    MetricSource(
        "coupling", "coupling_per_recording.csv", "source_conditioned_kl_raw",
        higher_is_better=True,
    ),
    MetricSource("forecast", "forecast_scores.csv", "sq_error_full"),
    MetricSource("forecast", "forecast_scores.csv", "nll_full_block"),
    MetricSource("latent", "latent_per_recording.csv", "logvar_prior_floor_frac"),
    MetricSource(
        "attention", "attention_per_recording.csv", "attention_entropy_nats",
        higher_is_better=True,
    ),
    MetricSource("residual", "residual_per_recording.csv", "forecast_difference_sq"),
    MetricSource(
        "calibration", "calibration_per_recording.csv", "mean_logvar_full"
    ),
    # --- This cell's own, and the reason each is worth a place in the family ------------------
    #
    # The three warm-up tertiles rather than one summary of them. They already recompose to
    # ``pred_gap``, which is registered above, so a cohort that differs in the *total* is visible
    # there; what only these three can show is a cohort that differs in **which channels** the gap
    # came from -- the slow ones the causal front end warms last, or the fast ones it warms first.
    # That is a statement about where a cohort's forecastability lives, and collapsing them would
    # remove exactly it.
    MetricSource(
        "warmup", "warmup_per_recording.csv", "pred_gap_warm_lo", higher_is_better=True
    ),
    MetricSource(
        "warmup", "warmup_per_recording.csv", "pred_gap_warm_mid", higher_is_better=True
    ),
    MetricSource(
        "warmup", "warmup_per_recording.csv", "pred_gap_warm_hi", higher_is_better=True
    ),
    # The availability-clock difference, and the one metric here no other cell in the grid has.
    # ``coupling_minus_clock`` rather than ``source_conditioned_kl_raw`` alone: the source
    # availability pattern is a deterministic function of $t$ and identical in every row, so a
    # cohort difference in the raw coupling can be a difference in how much *record* each cohort
    # has rather than in how much source information the model found. The difference is the part
    # attributable to source variation, and it is the one that answers the clinical question.
    MetricSource(
        "source_null", "source_null_per_recording.csv", "coupling_minus_clock",
        higher_is_better=True,
    ),
    # The band-resolved readout that replaces the sibling's frequency-domain pair. One band rather
    # than five, for the reason the list is short at all: every band added widens the Holm family
    # that every other metric here is corrected against. ``variability`` is the band chosen --
    # the largest by channel count and the one a fetal-monitoring reader asks about first -- and
    # ``test_the_band_named_here_is_a_real_clinical_band`` keeps the string honest against
    # :data:`~teb_vae.lag_attn.eval.band_partition.CLINICAL_BANDS`.
    #
    # A *gap* rather than a skill ratio, deliberately, and for the same reason the sibling
    # registered a residual rather than a spectral gain: this column has a direction a table can
    # publish, and the per-band skill ratio's own denominator moves with the cohort.
    MetricSource(
        "spectral_skill", "spectral_skill_per_recording.csv", "pred_gap_variability",
        higher_is_better=True,
    ),
    # The share of a recording's anchors whose KL clears the POOLED high threshold. One column
    # rather than the band's whole profile vocabulary, for the reason the list is short at all;
    # and this one rather than the centroid because it is the readout the selection defines
    # without a further reduction: a cohort with more high-KL anchors is a cohort the source
    # informed more often, whichever lags it informed at. The threshold is pooled over every
    # class, so no cohort chose its own.
    MetricSource(
        "lag_high_kl", "lag_high_kl_recordings.csv", "high_anchor_frac", higher_is_better=True
    ),
)

#: The band :data:`METRIC_SOURCES` registers its band-resolved entry in. Named here so the
#: constant is checkable against the shared band table rather than being a string only this
#: module and the analysis that writes the column agree on.
SPECTRAL_SKILL_BAND = "variability"

#: Written into every record, so a $p$-value here is readable without this module.
METHOD = (
    "Kruskal-Wallis across cohorts per metric over one value per recording; Holm step-down "
    "correction across the metrics in the family; pairwise two-sided Mann-Whitney U with Cliff's "
    "delta for the metrics significant after Holm only. Every pair is oriented from the more "
    "severe cohort to the less severe one, so a positive Cliff's delta means the more severe "
    "cohort's "
    "values run higher. Non-parametric throughout because these distributions are skewed and "
    "heavy-tailed. Cohorts with fewer than "
    f"{shared_stats.MIN_GROUP_SIZE} finite recordings are excluded and recorded rather than "
    "entered. The pairs of each surviving metric are Holm-corrected as their own family "
    "(p_holm); p_value is the raw Mann-Whitney p."
)

#: Written into every record beside the method: what a cohort difference here may be read as.
SCOPE = (
    "a cohort difference here is a difference in how the model's readouts behave on cohorts the "
    "checkpoint may never have trained on (see the cohort block's disjointness flag and unseen "
    "subgroups); it is an out-of-distribution comparison, not held-out clinical discrimination"
)

#: The pairwise table's columns, fixed so a run where no metric survived still writes a header.
PAIRWISE_COLUMNS = (
    "metric", "test", "left", "right", "n_left", "n_right", "u_statistic", "p_value", "p_holm",
    "significant", "cliffs_delta", "magnitude", "delta_orientation", "note",
)


# =============================================================================
# Reading a finished run
# =============================================================================
def load_metric_frames(
    output_dir: Any, sources: Sequence[MetricSource] = METRIC_SOURCES
) -> Tuple[Dict[str, pd.DataFrame], List[Dict[str, Any]]]:
    """Load the per-recording CSVs the requested metrics live in.

    Args:
        output_dir: The run's results directory.
        sources: The metrics to read.

    Returns:
        ``(frames, missing)`` -- the frames keyed by relative path, and one record per source
        whose file or column was absent. Absent is recorded, never raised: this analysis is built
        to run against a partial run directory, and a source missing because its analysis was
        skipped is information rather than an error.
    """
    root = Path(output_dir)
    frames: Dict[str, pd.DataFrame] = {}
    missing: List[Dict[str, Any]] = []
    for source in sources:
        key = f"{source.analysis}/{source.filename}"
        if key not in frames:
            path = root / source.analysis / source.filename
            if not path.is_file():
                missing.append({**source.as_dict(), "reason": f"{key} was not written"})
                continue
            frames[key] = pd.read_csv(path)
        if source.column not in frames[key].columns:
            missing.append(
                {**source.as_dict(), "reason": f"{key} carries no {source.column!r} column"}
            )
    return frames, missing


def usable_groups(
    frame: pd.DataFrame, column: str, group_column: str
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Split one column into its per-cohort finite recordings, dropping cohorts too small to test.

    Args:
        frame: A per-recording frame carrying the cohort column.
        column: The metric column.
        group_column: The cohort axis.

    Returns:
        ``(usable, excluded)`` -- the cohorts large enough to test, and the sizes of those that
        were not, both in the canonical cohort order so every table and figure downstream reads
        worst-first rather than alphabetically. That order is load-bearing rather than
        presentational: ``stats.pairwise_comparisons`` names each pair in the order it receives
        them, so handing it severity-descending cohorts is what makes every comparison read
        *more severe against less severe*. The exclusion is returned rather than discarded
        because "this subgroup had two recordings" is the explanation for a missing comparison,
        and a reader who cannot see it will assume the comparison was made.
    """
    usable: Dict[str, np.ndarray] = {}
    excluded: Dict[str, int] = {}
    if group_column not in frame.columns or column not in frame.columns:
        return usable, excluded
    for group in cohort.ordered_groups(
        labels.distinct_groups(list(frame[group_column])), group_column
    ):
        values = np.asarray(
            frame.loc[frame[group_column].astype(str) == group, column], dtype=np.float64
        )
        finite = values[np.isfinite(values)]
        if finite.size < shared_stats.MIN_GROUP_SIZE:
            excluded[group] = int(finite.size)
            continue
        usable[group] = finite
    return usable, excluded


def analyse_metrics(
    output_dir: Any,
    *,
    group_column: str = labels.SUBGROUP_COLUMN,
    alpha: float = DEFAULT_ALPHA,
    sources: Sequence[MetricSource] = METRIC_SOURCES,
) -> Dict[str, Any]:
    """Run the whole three-layer procedure over a finished run directory.

    Args:
        output_dir: The run's results directory.
        group_column: The cohort axis. The subgroup axis by default; the class axis works
            identically and is what a caller passes to run the same procedure over clinical class.
        alpha: Family-wise error rate.
        sources: The metrics to test.

    Returns:
        The complete record: the omnibus tests with their Holm-adjusted $p$-values, the pairwise
        comparisons for the metrics that survived, the sizes every test ran on, and the inference
        path behind every coefficient.
    """
    frames, missing = load_metric_frames(output_dir, sources)

    omnibus: List[Dict[str, Any]] = []
    samples_by_metric: Dict[str, Dict[str, np.ndarray]] = {}
    for source in sources:
        key = f"{source.analysis}/{source.filename}"
        frame = frames.get(key)
        if frame is None or source.column not in frame.columns:
            continue
        if group_column not in frame.columns:
            missing.append(
                {**source.as_dict(), "reason": f"{key} carries no {group_column!r} column"}
            )
            continue

        usable, excluded = usable_groups(frame, source.column, group_column)
        samples_by_metric[source.name] = usable
        record = shared_stats.kruskal_across_groups(usable)
        record.update(
            {
                "metric": source.name,
                "source": source.as_dict(),
                "groups_excluded_as_too_small": excluded,
                "min_group_size": shared_stats.MIN_GROUP_SIZE,
                # The unit, recorded beside every test: these are recordings, never segments.
                "unit": "recording",
            }
        )
        omnibus.append(record)

    adjusted = shared_stats.holm_adjust([record["p_value"] for record in omnibus])
    n_tested = sum(1 for record in omnibus if np.isfinite(record["p_value"]))
    for record, value in zip(omnibus, adjusted):
        record["p_holm"] = float(value)
        record["alpha"] = float(alpha)
        record["correction"] = "holm"
        record["n_tests_in_family"] = n_tested
        record["significant"] = bool(np.isfinite(value) and value < float(alpha))

    pairwise = {
        record["metric"]: _holm_within_metric(
            shared_stats.pairwise_comparisons(samples_by_metric[record["metric"]]), alpha
        )
        for record in omnibus
        if record["significant"]
    }
    return {
        "group_column": group_column,
        "alpha": float(alpha),
        "omnibus": omnibus,
        "pairwise": pairwise,
        "significant_metrics": [record["metric"] for record in omnibus if record["significant"]],
        "n_metrics_tested": n_tested,
        "missing_sources": missing,
        "method": METHOD,
        "scope": SCOPE,
    }


def _holm_within_metric(comparisons: List[Dict[str, Any]], alpha: float) -> List[Dict[str, Any]]:
    r"""Holm-correct one metric's pairs as their own family, in place, and return them.

    The omnibus gate protects the pairs only when there are three cohorts; at eight there are
    $\binom{8}{2}$ of them, and a raw $p < \alpha$ among those is expected by chance alone.

    Args:
        comparisons: :func:`~teb_vae.lag_attn.eval.stats.pairwise_comparisons` records.
        alpha: The family-wise error rate.

    Returns:
        The same records, each carrying ``p_holm`` and ``significant``.
    """
    adjusted = shared_stats.holm_adjust([item["p_value"] for item in comparisons])
    for item, value in zip(comparisons, adjusted):
        item["p_holm"] = float(value)
        item["significant"] = bool(np.isfinite(value) and value < float(alpha))
    return comparisons


# =============================================================================
# Emission
# =============================================================================
def significance_frame(record: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the omnibus results into one row per metric."""
    return pd.DataFrame(
        [
            {
                "metric": item["metric"],
                "analysis": item["source"]["analysis"],
                "column": item["source"]["column"],
                "file": item["source"]["file"],
                "higher_is_better": item["source"]["higher_is_better"],
                "unit": item["unit"],
                "n_groups": item["n_groups"],
                "n_recordings": sum(item["n_per_group"].values()),
                "statistic": item["statistic"],
                "p_value": item["p_value"],
                "p_holm": item.get("p_holm", float("nan")),
                "correction": item.get("correction", "holm"),
                "alpha": item.get("alpha", float("nan")),
                "significant": item.get("significant", False),
            }
            for item in record["omnibus"]
        ],
        columns=[
            "metric", "analysis", "column", "file", "higher_is_better", "unit", "n_groups",
            "n_recordings", "statistic", "p_value", "p_holm", "correction", "alpha",
            "significant",
        ],
    )


def pairwise_frame(record: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the pairwise comparisons into one row per (metric, pair)."""
    rows = [
        {"metric": metric, **item}
        for metric, comparisons in record["pairwise"].items()
        for item in comparisons
    ]
    return pd.DataFrame(rows).reindex(columns=list(PAIRWISE_COLUMNS))


def build_heatmap_figure(record: Dict[str, Any]) -> Any:
    r"""Draw the significance of every metric and the effect sizes that survived it.

    Two panels because the two questions are different and are routinely confused. The upper is
    $-\log_{10}$ of the Holm-adjusted $p$ per metric against the $\alpha$ line: *is there anything
    there*. The lower is Cliff's delta for every surviving pair: *does it matter*. A metric can
    clear the first and be negligible on the second, which at eight cohorts is the common case.

    Args:
        record: The analysis record.

    Returns:
        The figure; the caller renders and closes it.
    """
    figure, axes = figures.new_figure(2, height_per_row=3.2)
    table = significance_frame(record)
    axis = axes[0, 0]
    p_holm = table["p_holm"].to_numpy(dtype=np.float64) if len(table) else np.zeros(0)
    if np.isfinite(p_holm).any():
        # Every metric keeps its row, an untestable one included and labelled as such: dropping
        # it would make a metric that could not be tested look like one nobody registered.
        # Floored so a p of exactly zero -- which a rank test can return at large n -- does not
        # become an infinite bar that rescales the whole axis.
        heights = np.where(
            np.isfinite(p_holm), -np.log10(np.clip(p_holm, 1e-300, 1.0)), 0.0
        )
        threshold = -np.log10(float(record["alpha"]))
        positions = np.arange(len(table))
        bar_colors = [
            figures.COLOR_BLUE if (np.isfinite(p) and h > threshold) else figures.COLOR_LIGHT_GRAY
            for p, h in zip(p_holm, heights)
        ]
        axis.barh(
            positions, heights, color=bar_colors, alpha=0.9,
            edgecolor=figures.COLOR_BLACK, linewidth=figures.HISTOGRAM_EDGE_WIDTH,
        )
        for position in positions[~np.isfinite(p_holm)]:
            axis.text(
                0.0, position, " not testable", va="center", ha="left",
                fontsize=figures.FONT_TINY, color=figures.COLOR_GRAY,
            )
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [f"{row.metric} (n={int(row.n_recordings)})" for row in table.itertuples()],
            fontsize=figures.FONT_SMALL,
        )
        axis.axvline(
            threshold, color=figures.COLOR_VERMILLION,
            linestyle="--", linewidth=figures.LINE_REGULAR,
            label=f"$\\alpha$ = {float(record['alpha']):g}",
        )
        axis.legend(fontsize=figures.FONT_LABEL, loc="best")
        axis.invert_yaxis()
    else:
        axis.text(
            0.5, 0.5, figures.EMPTY_NOTE, transform=axis.transAxes,
            ha="center", va="center", fontsize=figures.FONT_NOTE, color=figures.COLOR_GRAY,
        )
    axis.set_title(f"Omnibus test by {str(record['group_column']).replace('_', ' ')}")
    axis.set_xlabel("$-\\log_{10}$ Holm-adjusted $p$")
    figures.style_axes(axis, grid="x")

    _draw_effect_heatmap(figure, axes[1, 0], record)
    return figure


def _ordered_pair_labels(pairs: pd.DataFrame, group_column: str) -> List[str]:
    """Return the ``'<left> vs <right>'`` column labels in canonical cohort order.

    Args:
        pairs: The flattened pairwise comparisons.
        group_column: The cohort axis, choosing the canonical order.

    Returns:
        Each distinct pair once, sorted by where its two cohorts fall in the canonical order. A
        cohort the order does not know sorts after every one it does, so an unrecognised shard
        stem lands at the right-hand end rather than in the middle.
    """
    present = {str(name) for name in pairs["left"]} | {str(name) for name in pairs["right"]}
    position = {
        group: index
        for index, group in enumerate(cohort.ordered_groups(sorted(present), group_column))
    }
    distinct = {
        f"{row.left} vs {row.right}": (
            position.get(str(row.left), len(position)),
            position.get(str(row.right), len(position)),
        )
        for row in pairs.itertuples()
    }
    return sorted(distinct, key=lambda label: distinct[label])


def _draw_effect_heatmap(figure: Any, ax: Any, record: Dict[str, Any]) -> None:
    """Draw Cliff's delta for every pair of every metric that survived Holm.

    The columns run in the canonical cohort order rather than alphabetically, so the pairs of one
    cohort sit together and the HIE pairs sit left. The orientation *inside* a column is that
    same order seen from the other side: ``usable_groups`` hands the cohorts to
    ``pairwise_comparisons`` severity-descending and that sweep names each pair in the order it
    receives, so a column reads more severe against less severe and its delta carries the sign
    convention every other column carries -- positive means the more severe cohort runs higher.
    Reorienting a pair here would still flip its sign against the number in
    ``cross_subgroup_pairwise.csv``, and nothing about the column order asks for it any more.

    Args:
        figure: The parent figure, for the colourbar.
        ax: Target axes.
        record: The analysis record.
    """
    pairs = pairwise_frame(record)
    # The omnibus panel's order rather than alphabetical, so a metric sits at the same rank on
    # both panels.
    metrics = [item["metric"] for item in record["omnibus"] if item["metric"] in record["pairwise"]]
    if not metrics or not len(pairs):
        figures.heatmap_with_colorbar(
            figure, ax, np.zeros((0, 0)),
            title="Effect size by pair",
            symmetric=True, colorbar_label="Cliff's delta",
        )
        # No field, so no axis to read: the unit-square ticks would suggest one.
        ax.set_xticks([])
        ax.set_yticks([])
        return

    labels_x = _ordered_pair_labels(pairs, record["group_column"])
    field = np.full((len(metrics), len(labels_x)), np.nan)
    for row in pairs.itertuples():
        field[metrics.index(row.metric), labels_x.index(f"{row.left} vs {row.right}")] = (
            row.cliffs_delta
        )
    figures.heatmap_with_colorbar(
        figure, ax, field, title="Effect size by pair",
        symmetric=True, colorbar_label="Cliff's delta", interpolation="none",
    )
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_yticklabels(metrics, fontsize=figures.FONT_SMALL)
    ax.set_xticks(np.arange(len(labels_x)))
    ax.set_xticklabels(labels_x, rotation=30, ha="right", fontsize=figures.FONT_TINY)


def largest_effects(pairs: pd.DataFrame, limit: int = LARGEST_EFFECTS) -> List[Dict[str, Any]]:
    r"""Return the pairs with the largest absolute effect size, for the summary.

    Ranked by $|\delta|$ rather than by $p$: at eight cohorts the smallest $p$ is usually the
    largest pair, not the largest difference.

    Args:
        pairs: The flattened pairwise table.
        limit: How many to report.

    Returns:
        The strongest comparisons, largest first.
    """
    if not len(pairs) or "cliffs_delta" not in pairs:
        return []
    finite = pairs[np.isfinite(pairs["cliffs_delta"])]
    if not len(finite):
        return []
    ordered = finite.reindex(finite["cliffs_delta"].abs().sort_values(ascending=False).index)
    return [
        {
            "metric": row.metric,
            "left": row.left,
            "right": row.right,
            "cliffs_delta": float(row.cliffs_delta),
            "magnitude": row.magnitude,
            "p_value": float(row.p_value),
            "p_holm": float(row.p_holm),
        }
        for row in ordered.head(int(limit)).itertuples()
    ]


def run_cross_subgroup_analysis(
    context: Any,
    *,
    eval_config: Dict[str, Any],
    output_dir: Any,
    probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Test the headline metrics across the cohorts, reading the tables the run already wrote.

    Args:
        context: The analysis context. Unused: every input is a CSV on disk, which is what makes
            an offline re-run against a finished directory work with no model at all.
        eval_config: The validated block. Unused: neither the significance level nor the minimum
            cohort size is configurable -- both are properties of the procedure, and an operator
            who could lower either could make any metric significant.
        output_dir: The run's results directory, holding the other analyses' per-recording CSVs.
        probe: The loader probe's record. Unused.

    Returns:
        The protocol's keys plus the omnibus outcome, the strongest surviving effects, and the
        sources that were absent. A recorded skip when no metric had two testable cohorts, which
        is the ordinary outcome on the single-cohort pretraining split.
    """
    # A binding whose registry differs passes its own sources on the context (``metric_sources``).
    record = analyse_metrics(output_dir, sources=getattr(context, "metric_sources", None) or METRIC_SOURCES)
    if record["n_metrics_tested"] == 0:
        reason = (
            f"no metric had two cohorts of at least {shared_stats.MIN_GROUP_SIZE} recordings on "
            f"the {record['group_column']!r} axis"
        )
        logger.warning(f"{ANALYSIS_DIRNAME}: skipped -- {reason}")
        return {
            "n_samples": None,
            "composition": {},
            "plan": {"capped": False},
            "skipped": True,
            "reason": reason,
            "group_column": record["group_column"],
            "missing_sources": record["missing_sources"],
            "files": [],
        }

    directory = Path(output_dir) / ANALYSIS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    significance = significance_frame(record)
    significance.to_csv(directory / SIGNIFICANCE_FILENAME, index=False)
    pairs = pairwise_frame(record)
    pairs.to_csv(directory / PAIRWISE_FILENAME, index=False)
    with open(directory / RESULT_FILENAME, "w", encoding="utf-8") as handle:
        json.dump(json_safe(record), handle, indent=2)
    figure_name = str(
        figures.render_figure(build_heatmap_figure(record), directory / HEATMAP_FIGURE).name
    )

    n_recordings = int(significance["n_recordings"].max()) if len(significance) else 0
    logger.info(
        f"{ANALYSIS_DIRNAME}: {len(record['significant_metrics'])} of "
        f"{record['n_metrics_tested']} metric(s) differ across {record['group_column']} after "
        f"Holm; {len(pairs)} pairwise comparison(s)"
    )
    return {
        # The population is recordings rather than segments, and the coverage block compares
        # sample counts -- so this analysis reports None and stays out of that comparison rather
        # than entering a recording count as though it were a segment count.
        "n_samples": None,
        "composition": {"n_recordings": n_recordings, "group_column": record["group_column"]},
        "plan": {"capped": False},
        "skipped": False,
        "group_column": record["group_column"],
        "alpha": float(record["alpha"]),
        "unit": "recording",
        "n_metrics_tested": record["n_metrics_tested"],
        "significant_metrics": record["significant_metrics"],
        "n_significant": len(record["significant_metrics"]),
        "n_pairwise_comparisons": int(len(pairs)),
        "largest_effects": largest_effects(pairs),
        "missing_sources": record["missing_sources"],
        "method": record["method"],
        "scope": record["scope"],
        "files": [SIGNIFICANCE_FILENAME, PAIRWISE_FILENAME, RESULT_FILENAME, figure_name],
    }
