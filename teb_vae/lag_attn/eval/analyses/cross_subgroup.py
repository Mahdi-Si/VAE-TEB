r"""Do the canonical subgroups actually differ, or does the by-subgroup table only look like they do?

A by-subgroup table invites exactly one question and cannot answer it. Eight cohorts, each with a
mean, will always produce a highest and a lowest; with nine headline metrics that is
seventy-two numbers, and *some* of them will look separated whether or not anything is there. This
analysis is the arithmetic that says which of those separations survive being asked properly.

Three layers, each answering what the one above it leaves open.

**Kruskal-Wallis**, per metric, across all subgroups: is there any difference at all? Non-parametric
because these distributions are routinely skewed and heavy-tailed -- a per-sample masked MSE has a
long right tail of poorly forecast recordings -- and a one-way ANOVA's normality assumption is not
one this data supports.

**Holm**, across metrics: nine tests at $\alpha = 0.05$ produce a false positive about a third of
the time by construction. Holm rather than Bonferroni because it is uniformly more powerful at the
same family-wise error rate, and uniformly more powerful for free is not a trade-off.

**Pairwise Mann-Whitney with Cliff's delta**, but *only for metrics that survived Holm*: this is
the ordering, not an implementation detail. Running $\binom{8}{2} = 28$ pairwise tests on a metric
whose omnibus test found nothing is the multiple-comparison problem with extra steps.

Cliff's delta comes back with every pair because a $p$-value is not an effect size. At the eight-
subgroup scale a difference of no clinical consequence reaches significance readily, and $\delta$
is the number that says whether the cohorts actually separate -- it is the probability that a
random member of one group exceeds a random member of the other, rescaled to $[-1, 1]$.

**This analysis needs no model.** It reads the per-sample CSVs the other analyses already wrote,
so it re-runs against a finished run directory in seconds:

.. code-block:: bash

    python -m teb_vae.lag_attn.eval.run --only cross_subgroup \
        --config teb_vae/lag_attn/eval/configs/eval.yaml \
        --checkpoint /path/to/ckpt --output-dir <an existing run directory>

That is also why it declares no dependency on the analyses that produce its inputs: the dependency
is on the *files*, not on the analyses having run in the same pass, and a source that is absent is
recorded as absent rather than failing the step.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from loguru import logger

from teb_vae.lag_attn.eval import figures, labels
# The rank statistics live one layer down, in ``eval/stats.py``, because the KLD-to-delivery
# analysis needs the same Holm / Kruskal-Wallis / pairwise machinery and an analysis may never
# import from a sibling. Re-imported here (rather than referenced through ``stats.``) so the names
# stay module attributes -- ``cross_subgroup.holm_adjust`` and the rest remain the tested surface.
from teb_vae.lag_attn.eval.stats import (  # noqa: F401 - re-exported for the module's public API
    DELTA_THRESHOLDS,
    MIN_GROUP_SIZE,
    cliffs_delta,
    delta_magnitude,
    holm_adjust,
    kruskal_across_groups,
    pairwise_comparisons,
)

#: Subdirectory of the run directory receiving this analysis's artifacts.
ANALYSIS_DIRNAME = "cross_subgroup"

#: Family-wise error rate the Holm correction controls.
DEFAULT_ALPHA = 0.05


@dataclass(frozen=True)
class MetricSource:
    """Where one headline metric is read from.

    Attributes:
        analysis: The analysis directory holding the CSV.
        filename: The CSV within it.
        column: The per-sample column to test.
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
        """Return the source as a record -- the inference path for every coefficient below."""
        return {
            "analysis": self.analysis,
            "file": f"{self.analysis}/{self.filename}",
            "column": self.column,
            "higher_is_better": self.higher_is_better,
        }


#: The headline metrics tested, one per question the pipeline answers. Deliberately a short,
#: explicit list rather than every numeric column found on disk: `forecast/per_sample.csv` alone
#: carries three hundred profile columns, and testing all of them would bury nine real questions
#: under a multiple-comparison correction wide enough to answer none of them.
#:
#: Stated here rather than imported from each analysis's ``GROUPED_METRICS``, because
#: ``analyses/__init__.py``'s rule is that analyses do not import one another -- and because this
#: is a different choice from that one: the grouped variants are drawn, these are *tested*.
METRIC_SOURCES: Tuple[MetricSource, ...] = (
    MetricSource("forecast", "per_sample.csv", "feat_mse_total"),
    MetricSource("forecast", "per_sample.csv", "feat_r2_total", higher_is_better=True),
    MetricSource("uplift", "per_sample.csv", "uplift_rel", higher_is_better=True),
    MetricSource("residual", "per_sample.csv", "residual_ratio", higher_is_better=True),
    MetricSource("latent", "per_sample.csv", "kld_mean", higher_is_better=True),
    MetricSource("calibration", "per_sample.csv", "crps"),
    MetricSource("attention", "per_sample.csv", "argmax_lag"),
    MetricSource("te_lag", "te_lag_mean_per_sample.csv", "kld_mean", higher_is_better=True),
    MetricSource("perm_control", "per_sample.csv", "shuffle_penalty", higher_is_better=True),
)

#: File written into the analysis directory.
RESULT_FILENAME = "cross_subgroup.json"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
# ``holm_adjust``, ``cliffs_delta``, ``delta_magnitude``, ``kruskal_across_groups`` and
# ``pairwise_comparisons`` are imported from ``eval/stats.py`` at the top of this module -- they
# are shared verbatim with the KLD-to-delivery analysis. Only the frame-to-groups helper below is
# specific to this analysis, so it stays here.
def _usable_groups(
    frame: pd.DataFrame, column: str, group_column: str
) -> Tuple[Dict[str, np.ndarray], Dict[str, int]]:
    """Split one column into its per-group finite samples, dropping groups that are too small.

    Args:
        frame: The per-sample frame.
        column: The metric column.
        group_column: The grouping column.

    Returns:
        ``(usable, excluded)`` -- the groups large enough to test, and the sizes of those that
        were not, both in the canonical **worst-first** cohort order. That order is load-bearing
        rather than presentational: :func:`~teb_vae.lag_attn.eval.stats.pairwise_comparisons` names
        each pair in the order it receives them, so handing it severity-descending cohorts is what
        makes every comparison read *more severe against less severe*. The exclusion is returned
        rather than discarded because "this subgroup had two recordings" is the explanation for a
        missing comparison, and a reader who cannot see it will assume the comparison was made.
    """
    usable: Dict[str, np.ndarray] = {}
    excluded: Dict[str, int] = {}
    for group in labels.ordered_groups(
        labels.distinct_groups(list(frame[group_column])), group_column
    ):
        values = np.asarray(
            frame.loc[frame[group_column].astype(str) == group, column], dtype=np.float64
        )
        finite = values[np.isfinite(values)]
        if finite.size < MIN_GROUP_SIZE:
            excluded[group] = int(finite.size)
            continue
        usable[group] = finite
    return usable, excluded


# ---------------------------------------------------------------------------
# Reading a finished run
# ---------------------------------------------------------------------------
def load_metric_frames(
    output_dir: Any, sources: Sequence[MetricSource] = METRIC_SOURCES
) -> Tuple[Dict[str, pd.DataFrame], List[Dict[str, Any]]]:
    """Load the per-sample CSVs the requested metrics live in.

    Args:
        output_dir: The run's results directory.
        sources: The metrics to read.

    Returns:
        ``(frames, missing)`` -- the loaded frames keyed by relative path, and a record per source
        whose file or column was absent. Absent is recorded, never raised: this analysis is
        designed to run against a partial run directory, and a source that is missing because its
        analysis was skipped is information rather than an error.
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
            missing.append({
                **source.as_dict(),
                "reason": f"{key} carries no {source.column!r} column",
            })
    return frames, missing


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
        group_column: The grouping column. Defaults to the subgroup axis; the class axis works
            identically and is what a caller passes to run the same procedure over clinical class.
        alpha: Family-wise error rate.
        sources: The metrics to test.

    Returns:
        The complete record: the omnibus tests with their Holm-adjusted $p$-values, the pairwise
        comparisons for the metrics that survived, and the inference path behind every coefficient.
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
            missing.append({
                **source.as_dict(),
                "reason": f"{key} carries no {group_column!r} column",
            })
            continue

        usable, excluded = _usable_groups(frame, source.column, group_column)
        samples_by_metric[source.name] = usable
        record = kruskal_across_groups(usable)
        record.update({
            "metric": source.name,
            "source": source.as_dict(),
            "groups_excluded_as_too_small": excluded,
            "min_group_size": MIN_GROUP_SIZE,
        })
        omnibus.append(record)

    adjusted = holm_adjust([record["p_value"] for record in omnibus])
    for record, value in zip(omnibus, adjusted):
        record["p_holm"] = float(value)
        record["alpha"] = float(alpha)
        record["correction"] = "holm"
        record["n_tests_in_family"] = sum(
            1 for item in omnibus if np.isfinite(item["p_value"])
        )
        record["significant"] = bool(np.isfinite(value) and value < float(alpha))

    pairwise: Dict[str, List[Dict[str, Any]]] = {}
    for record in omnibus:
        if not record["significant"]:
            continue
        pairwise[record["metric"]] = pairwise_comparisons(samples_by_metric[record["metric"]])

    significant = [record["metric"] for record in omnibus if record["significant"]]
    return {
        "group_column": group_column,
        "alpha": float(alpha),
        "omnibus": omnibus,
        "pairwise": pairwise,
        "significant_metrics": significant,
        "n_metrics_tested": sum(1 for record in omnibus if np.isfinite(record["p_value"])),
        "missing_sources": missing,
        "method": (
            "Kruskal-Wallis across groups per metric; Holm step-down correction across the "
            "metrics in the family; pairwise two-sided Mann-Whitney U with Cliff's delta for the "
            "metrics significant after Holm only. Non-parametric throughout because these "
            "distributions are skewed and heavy-tailed. Groups with fewer than "
            f"{MIN_GROUP_SIZE} finite values are excluded and recorded rather than entered."
        ),
    }


# ---------------------------------------------------------------------------
# Emission
# ---------------------------------------------------------------------------
def _significance_table(record: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the omnibus results into one row per metric."""
    return pd.DataFrame([
        {
            "metric": item["metric"],
            "analysis": item["source"]["analysis"],
            "column": item["source"]["column"],
            "file": item["source"]["file"],
            "n_groups": item["n_groups"],
            "n_total": sum(item["n_per_group"].values()),
            "statistic": item["statistic"],
            "p_value": item["p_value"],
            "p_holm": item.get("p_holm", float("nan")),
            "correction": item.get("correction", "holm"),
            "alpha": item.get("alpha", float("nan")),
            "significant": item.get("significant", False),
        }
        for item in record["omnibus"]
    ])


def _pairwise_table(record: Dict[str, Any]) -> pd.DataFrame:
    """Flatten the pairwise comparisons into one row per (metric, pair)."""
    rows: List[Dict[str, Any]] = []
    for metric, comparisons in record["pairwise"].items():
        for item in comparisons:
            rows.append({"metric": metric, **item})
    return pd.DataFrame(rows)


def _write_figure(record: Dict[str, Any], directory: Path) -> Optional[str]:
    r"""Emit the significance and effect-size overview.

    Two panels because the two questions are different and are routinely confused. The upper is
    $-\log_{10}$ of the Holm-adjusted $p$ per metric against the $\alpha$ line: *is there
    anything there*. The lower is the Cliff's delta of every surviving pair: *does it matter*.
    A metric can clear the first and be negligible on the second, which at eight subgroups is the
    common case rather than the exceptional one.

    Args:
        record: The analysis record.
        directory: The analysis directory.

    Returns:
        The path written.
    """
    table = _significance_table(record)
    pairs = _pairwise_table(record)

    figure, axes = figures.new_figure(2, height_per_row=3.2)
    try:
        finite = (
            table.loc[np.isfinite(table["p_holm"].to_numpy(dtype=np.float64))]
            if len(table) else table
        )
        if len(finite):
            # Floored so a p of exactly 0 -- which a permutation-free rank test can return at
            # large n -- does not become an infinite bar that rescales the whole axis.
            heights = -np.log10(np.clip(finite["p_holm"].to_numpy(dtype=np.float64), 1e-300, 1.0))
            threshold = -np.log10(float(record["alpha"]))
            positions = np.arange(len(finite))
            bar_colors = [
                figures.COLOR_BLUE if h > threshold else figures.COLOR_LIGHT_GRAY
                for h in heights
            ]
            axes[0, 0].barh(
                positions, heights, color=bar_colors, alpha=0.9,
                edgecolor=figures.COLOR_BLACK, linewidth=figures.HISTOGRAM_EDGE_WIDTH,
            )
            axes[0, 0].set_yticks(positions)
            axes[0, 0].set_yticklabels(list(finite["metric"]), fontsize=6)
            axes[0, 0].axvline(
                threshold, color=figures.COLOR_VERMILLION,
                linestyle="--", linewidth=1.2,
                label=f"$\\alpha$ = {float(record['alpha']):g}",
            )
            axes[0, 0].legend(fontsize=7, loc="best")
            axes[0, 0].invert_yaxis()
        else:
            axes[0, 0].text(
                0.5, 0.5, figures.EMPTY_NOTE, transform=axes[0, 0].transAxes,
                ha="center", va="center", fontsize=9, color=figures.COLOR_GRAY,
            )
        axes[0, 0].set_title(f"Significance by {str(record['group_column']).replace('_', ' ')}")
        axes[0, 0].set_xlabel("$-\\log_{10}$ Holm-adjusted $p$")
        figures.style_axes(axes[0, 0], grid="x")

        metrics = sorted(record["pairwise"])
        if metrics and len(pairs):
            pair_labels = sorted({f"{row.left} vs {row.right}" for row in pairs.itertuples()})
            field = np.full((len(metrics), len(pair_labels)), np.nan)
            for row in pairs.itertuples():
                field[
                    metrics.index(row.metric), pair_labels.index(f"{row.left} vs {row.right}")
                ] = row.cliffs_delta
            figures.heatmap_with_colorbar(
                figure, axes[1, 0], field,
                title="Pairwise effect size",
                xlabel="", ylabel="", symmetric=True, colorbar_label="Cliff's delta",
            )
            figures.label_rows(axes[1, 0], metrics)
            axes[1, 0].set_xticks(np.arange(len(pair_labels)))
            axes[1, 0].set_xticklabels(pair_labels, rotation=30, ha="right", fontsize=5)
        else:
            figures.heatmap_with_colorbar(
                figure, axes[1, 0], np.zeros((0, 0)),
                title="Pairwise effect size",
                symmetric=True, colorbar_label="Cliff's delta",
            )
        return str(figures.render_figure(figure, directory / "cross_subgroup"))
    finally:
        figures.plt.close(figure)


def run_cross_subgroup(
    output_dir: Any,
    *,
    group_column: str = labels.SUBGROUP_COLUMN,
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    """Run the analysis against a finished run directory, with no model and no loader.

    Args:
        output_dir: The run's results directory, holding the other analyses' per-sample CSVs.
        group_column: The grouping column.
        alpha: Family-wise error rate.

    Returns:
        The headline summary, or a ``skipped`` record when the run holds fewer than two testable
        groups -- which is the ordinary outcome on the single-file pretraining split.
    """
    directory = Path(output_dir) / ANALYSIS_DIRNAME
    record = analyse_metrics(output_dir, group_column=group_column, alpha=alpha)

    if record["n_metrics_tested"] == 0:
        # Below two groups, or no source produced a usable column. Either way there is nothing to
        # compare and an empty table would read as "no differences found", which is a claim this
        # run cannot make.
        reason = (
            "no metric had two groups of at least "
            f"{MIN_GROUP_SIZE} samples on the {group_column!r} axis"
        )
        logger.warning(f"cross_subgroup: skipped -- {reason}")
        return {
            "skipped": True,
            "reason": reason,
            "group_column": group_column,
            "missing_sources": record["missing_sources"],
        }

    directory.mkdir(parents=True, exist_ok=True)
    _significance_table(record).to_csv(directory / "significance.csv", index=False)
    pairwise = _pairwise_table(record)
    pairwise.to_csv(directory / "pairwise.csv", index=False)
    with open(directory / RESULT_FILENAME, "w", encoding="utf-8") as handle:
        json.dump(_json_safe(record), handle, indent=2)
    figure_path = _write_figure(record, directory)

    summary = {
        "skipped": False,
        "group_column": group_column,
        "alpha": float(alpha),
        "n_metrics_tested": record["n_metrics_tested"],
        "significant_metrics": record["significant_metrics"],
        "n_significant": len(record["significant_metrics"]),
        "n_pairwise_comparisons": int(len(pairwise)),
        "largest_effects": _largest_effects(pairwise),
        "missing_sources": record["missing_sources"],
        "method": record["method"],
        "figures": [figure_path] if figure_path else [],
    }
    logger.info(
        f"cross_subgroup: {summary['n_significant']} of {summary['n_metrics_tested']} metric(s) "
        f"differ across {group_column} after Holm; {summary['n_pairwise_comparisons']} pairwise "
        f"comparison(s)"
    )
    return summary


def run_cross_subgroup_analysis(
    runner: Any = None,
    loader: Any = None,
    *,
    eval_config: Optional[Dict[str, Any]] = None,
    output_dir: Any = None,
    probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Registry adapter, so the orchestrator can call this like any other analysis.

    ``runner`` and ``loader`` are accepted and **not used**. That is the point rather than an
    oversight: the analysis reads the CSVs the earlier steps wrote, so it re-runs against a
    finished run directory with ``--only cross_subgroup`` and no forward pass at all.

    Args:
        runner: Ignored.
        loader: Ignored.
        eval_config: Ignored. Nothing here is configurable: :data:`DEFAULT_ALPHA` and
            :data:`MIN_GROUP_SIZE` are properties of the statistical procedure, not of a run, and
            an operator who could lower either could make any metric significant.
        output_dir: The run's results directory.
        probe: Ignored.

    Returns:
        The headline summary for ``summary.json``.
    """
    return run_cross_subgroup(output_dir)


def _largest_effects(pairwise: pd.DataFrame, limit: int = 5) -> List[Dict[str, Any]]:
    """Return the pairs with the largest absolute effect size, for the summary.

    Args:
        pairwise: The flattened pairwise table.
        limit: How many to report.

    Returns:
        The strongest comparisons, largest first. Ranked by $|\\delta|$ rather than by $p$: at
        eight subgroups the smallest $p$ is usually the largest pair, not the largest difference.
    """
    if not len(pairwise) or "cliffs_delta" not in pairwise:
        return []
    finite = pairwise[np.isfinite(pairwise["cliffs_delta"])]
    if not len(finite):
        return []
    ordered = finite.reindex(
        finite["cliffs_delta"].abs().sort_values(ascending=False).index
    )
    return [
        {
            "metric": row.metric,
            "left": row.left,
            "right": row.right,
            "cliffs_delta": float(row.cliffs_delta),
            "magnitude": row.magnitude,
            "p_value": float(row.p_value),
        }
        for row in ordered.head(int(limit)).itertuples()
    ]


def _json_safe(value: Any) -> Any:
    """Convert the record for ``json.dump``, deferring to the report module's converter."""
    from teb_vae.lag_attn.eval.report import json_safe

    return json_safe(value)
