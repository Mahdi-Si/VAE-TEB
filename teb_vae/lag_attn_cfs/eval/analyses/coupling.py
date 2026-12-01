r"""What the source added, per recording, with the uncertainty on it.

Two numbers carry the whole claim of this architecture, and both are reported here on the unit the
question is asked in -- one recording, one observation.

**``pred_gap``** $= D_{\mathrm{base}} - D_{\mathrm{full}}$, in nats per anchor: how many nats the
source-conditioned forecast saves over the target-only one. It comes from three estimators and
they are never merged. The **gate's headline** is the Monte Carlo marginalised difference,
$D = -[\operatorname{logsumexp}_r(-D_r) - \log K]$, the log of the average likelihood over $K$
latent draws. The **mean-decoded** one decodes both branches at their latent mean, with no draw --
whether the mean forecast improved, independent of either branch's latent spread -- and is what
the figures foreground. The **training-path** column is the objective's own single-draw reduction
and sits beside them as the parity check. How far the three agree, recording by recording, is
reported as its own block (:func:`estimator_agreement`), because two estimators with the same
mean can still disagree in sign on most recordings.

**``source_conditioned_kl_raw``** $= \bar K$, the unfloored KL between the two latents. Unfloored
because only that value is a rate: ``source_conditioned_kl_train`` has free bits applied per
dimension per step before summing, so it exceeds the raw value by construction and hides a
collapsed source pathway. It is reported here as a *description*, not as evidence of coupling --
it is inflated by an arbitrary factor whenever the prior variance sits on its clamp, which is what
the latent analysis's own verdict exists to catch, and unlike ``pred_gap`` it says nothing about
whether the forecast improved.

**The denominator is visible everywhere.** ``np.nan > 0`` is ``False``, so a recording that scored
no anchors -- and therefore measured nothing at all -- would otherwise be counted silently as
evidence *against* a positive gap. Every fraction here carries the count it was computed over and
how many recordings were dropped for carrying no finite value.

**Uncertainty is on every comparison.** A ``pred_gap`` of $10^{-6}$ nats over three recordings and
one of fifty nats over two thousand are not the same finding, and a point estimate renders them
identically. So: a percentile bootstrap over *recordings*, and a paired signed-rank test on the
per-recording block scores, which is the paired form because each recording contributes both.

**The same answer as a percentage.** Nats are the objective's units and say nothing about
proportion: whether $3$ nats over an $H \cdot C_{\mathrm{keep}}$-coefficient block is a large improvement or a negligible
one is not readable off the number, and two checkpoints whose block scores differ in scale cannot be
compared on it at all. Three percentages are reported beside it, in the two spaces where a ratio
has a natural zero:

* ``pred_gap_rmse_pct`` $= 100\left(1 - \mathrm{RMSE}_{\mathrm{full}}/\mathrm{RMSE}_{\mathrm{base}}
  \right)$ -- the percentage of the point-forecast error the source removed. **Scale-free**, so the
  loader's per-channel $z$-scoring cancels out of it and it is the one readout here that two
  checkpoints normalised against different statistics can still be compared on.
* ``pred_gap_mse_pct`` $= 100\left(1 - \mathrm{MSE}_{\mathrm{full}}/\mathrm{MSE}_{\mathrm{base}}
  \right)$ -- the ``mse_skill`` convention the forecast analysis already reports against the
  trivial baselines, here applied source-versus-no-source.
* ``pred_gap_mc_likelihood_pct``
  $= 100\left(e^{\Delta/(H \cdot C_{\mathrm{keep}})} - 1\right)$ -- the percentage form of the
  headline nats themselves: how much more probability density the source-conditioned forecast puts
  on each observed **target coefficient**. **Under ``gaussian_nll`` only**: under ``mse`` a block
  score is a sum of squared errors rather than a log density, so its exponential is not a density
  ratio, and the column is omitted with its reason rather than emitted with a false unit.

**The likelihood percentage is budget-local, and the emitted record says so.** Its denominator is
$H \cdot C_{\mathrm{keep}}$, and $C_{\mathrm{keep}}$ is whatever the warm-up budget left standing --
a subset of the $c_y$ declared channels at the configured ``causal_warmup_budget_steps``, and a
different number under a different budget. So the *same model* re-evaluated under a looser budget would report
a different percentage from the same nats, and two runs' percentages are comparable only where their
block widths are. The nats are not budget-local in that sense and neither are the two error-space
percentages, which is why all three are reported rather than the percentage alone.

**No percentage is a ratio of the two block scores**, and that is a correctness boundary rather
than a stylistic choice. $D_{\mathrm{base}}$ is a negative log *density* summed over
$H \cdot C_{\mathrm{keep}}$ coefficients: it has no natural zero and is legitimately negative for a
sharp forecast, so $\Delta / D_{\mathrm{base}}$ changes sign with its own denominator and is
unbounded near it. The forecast analysis states the same rule for the same reason, which is why its
NLL-space column is a difference rather than $1 -$ a ratio.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from teb_vae.lag_attn_cfs.eval import figures_seam as figures
from teb_vae.lag_attn_cfs.eval._reuse import stats as shared_stats
from teb_vae.lag_attn_cfs.eval.frames import (
    describe,
    finite_column,
    grouped_frame_entry,
    per_recording_means,
    positive_fraction,
    scored_sample_count,
    skill_against,
)

#: This analysis's own subdirectory inside the results directory.
ANALYSIS_DIRNAME = "coupling"

#: What it writes.
PER_RECORDING_FILENAME = "coupling_per_recording.csv"
SUMMARY_FILENAME = "coupling_summary.csv"
AGREEMENT_FILENAME = "coupling_estimator_agreement.csv"

#: The figure stems.
DISTRIBUTION_FIGURE = "pred_gap_distribution"
PERCENT_FIGURE = "pred_gap_percent"

#: The two ``pred_gap`` estimators, each with the path it was computed on. The label travels with
#: the column into every row this analysis writes: the block score difference is the same
#: subtraction on two different estimators of the same quantity, and a table carrying both under
#: one name would be unreadable.
PRED_GAP_COLUMNS: Tuple[Tuple[str, str, str], ...] = (
    (
        "pred_gap_mc_nats",
        "mc_pred_gap",
        "Monte Carlo marginalised: D = -[logsumexp_r(-D_r) - log K], the log of the average "
        "likelihood over K latent draws",
    ),
    (
        "pred_gap_mean_nats",
        "mean_pred_gap",
        "mean-decoded: both branches decoded at their latent mean under the decoder's own "
        "variance, no draw -- whether the MEAN forecast improved, independent of either "
        "branch's latent spread",
    ),
    (
        "pred_gap_train_path_nats",
        "pred_gap",
        "training path: the objective's own reduction (base decoded at the prior mean under "
        "base_decode: mean, full at one sampled latent), reported as the parity column only",
    ),
)

#: The estimator the figures foreground and the extremes and the anchor-level analyses read.
#: The mean-decoded one: it is deterministic, it is the reading the objective itself optimised
#: for the base branch, and it does not reward a branch for the spread of its latent. The
#: marginalised column stays the gate's headline -- that is a pre-registered criterion and is not
#: this module's to move -- and every figure that draws one draws the other beside it.
PRIMARY_PRED_GAP = "pred_gap_mean_nats"

#: A short label per estimator, for legends and titles where the score path is too long.
ESTIMATOR_LABELS: Dict[str, str] = {
    "pred_gap_mc_nats": "Monte Carlo marginalised (K draws)",
    "pred_gap_mean_nats": "mean-decoded (no draw)",
    "pred_gap_train_path_nats": "training path (parity)",
}

#: Compact display labels for figure titles, axes, and violin tick marks.
ESTIMATOR_SHORT_LABELS: Dict[str, str] = {
    "pred_gap_mc_nats": "MC marginalised",
    "pred_gap_mean_nats": "Mean-decoded",
    "pred_gap_train_path_nats": "Training path",
}

#: Compact display labels for percentage readouts on figure axes and violin ticks.
PERCENT_SHORT_LABELS: Dict[str, str] = {
    "pred_gap_rmse_pct": "RMSE reduction",
    "pred_gap_mse_pct": "MSE reduction",
    "pred_gap_mc_likelihood_pct": "MC density\ngain",
    "pred_gap_mean_likelihood_pct": "Mean-decoded\ngain",
}

#: One colour per estimator, kept across every panel that draws more than one of them so a
#: reader who has learned the colour on the histograms reads the violins and the scatters
#: without the legend. Off the cohort palette on purpose: an estimator is not a cohort.
ESTIMATOR_COLORS: Dict[str, str] = {
    "pred_gap_mc_nats": figures.COLOR_BLUE,
    "pred_gap_mean_nats": figures.COLOR_PURPLE,
    "pred_gap_train_path_nats": figures.COLOR_GRAY,
}

#: The block scores whose difference each ``pred_gap`` is, for the paired test.
_PAIRED_SCORES: Dict[str, Tuple[str, str]] = {
    "pred_gap_mc_nats": ("mc_nll_base_block", "mc_nll_full_block"),
    "pred_gap_mean_nats": ("mean_nll_base_block", "mean_nll_full_block"),
    "pred_gap_train_path_nats": ("nll_base_block", "nll_full_block"),
}

#: The KL columns reported beside the gap: the matched pairing, and the negative control's.
KL_COLUMNS: Tuple[str, ...] = (
    "source_conditioned_kl_raw",
    "source_conditioned_kl_shuffled_raw",
)

#: The two branches' mean squared forecast error, per scored coefficient, base first. Reduced here
#: only because the error-space percentages are ratios of them; the forecast analysis reports the
#: errors themselves, and this one reports what the source did to them.
SQUARED_ERROR_COLUMNS: Tuple[str, str] = ("sq_error_base", "sq_error_full")

#: The likelihood the **likelihood-space** percentage is defined under, and only that one.
#:
#: Exponentiating a block score is meaningful only where the score is a log-density. Under
#: ``'mse'`` it is a plain sum of squared errors -- ``metrics.marginalise_block_scores`` says so and
#: marginalises by averaging rather than by ``logsumexp`` for the same reason -- so
#: $e^{\Delta/(H \cdot C_{\mathrm{keep}})}$ is not a density ratio, is not a probability of
#: anything, and is out by a factor of two even against the most charitable unit-variance reading.
#: The error-space percentages are unaffected: a squared error is a squared error under either
#: likelihood.
LIKELIHOOD_PERCENT_REQUIRES = "gaussian_nll"

#: Every per-sample column this analysis reduces per recording.
VALUE_COLUMNS: Tuple[str, ...] = (
    "mc_pred_gap",
    "mean_pred_gap",
    "pred_gap",
    "mc_nll_base_block",
    "mc_nll_full_block",
    "mean_nll_base_block",
    "mean_nll_full_block",
    "nll_base_block",
    "nll_full_block",
    *KL_COLUMNS,
    *SQUARED_ERROR_COLUMNS,
)

#: The percentage readouts, each with the space it is measured in. Derived per recording from the
#: columns above rather than accumulated in the collection pass, which is what keeps an offline
#: ``--only coupling`` re-run able to produce them from the tables alone.
#:
#: The arithmetic is written out in :func:`percent_columns` rather than tabled here as callables:
#: three explicit expressions can be checked against the documentation by reading them, and a
#: registry of lambdas cannot.
PERCENT_COLUMNS: Tuple[Tuple[str, str], ...] = (
    (
        "pred_gap_rmse_pct",
        "error space: 100 * (1 - RMSE_full / RMSE_base), the percentage of the point-forecast "
        "error the source removed. Scale-free, so the loader's per-channel z-scoring cancels",
    ),
    (
        "pred_gap_mse_pct",
        "error space: 100 * (1 - MSE_full / MSE_base), the mse_skill convention applied "
        "source-versus-no-source rather than model-versus-baseline",
    ),
    (
        "pred_gap_mc_likelihood_pct",
        "likelihood space: 100 * (exp(mc_pred_gap / n_cells) - 1), how much more probability "
        "density the source-conditioned forecast puts on each observed target coefficient, with "
        "n_cells the scored cells of one anchor's block (H*C_keep, fewer under a per-channel "
        "scored horizon). A fixed per-anchor count, so it understates the improvement on any "
        "anchor whose validity mask dropped forecast steps; and C_keep is whatever the warm-up "
        "budget left standing, so the percentage is budget-local and two runs' values are "
        "comparable only where their scored-cell counts are",
    ),
    (
        "pred_gap_mean_likelihood_pct",
        "likelihood space: 100 * (exp(mean_pred_gap / n_cells) - 1), the same per-coefficient "
        "density ratio on the mean-decoded gap, with the same scored-cell and budget-local "
        "caveats",
    ),
)

#: The two error-space percentages, and the two likelihood-space ones, named rather than
#: positional. The figure draws the first pair on one axis and the second pair on its own, and
#: the split is a statement about what shares a scale -- not something a reader should have to
#: infer from the registry's ordering.
ERROR_SPACE_PERCENTS: Tuple[str, str] = ("pred_gap_rmse_pct", "pred_gap_mse_pct")
LIKELIHOOD_SPACE_PERCENT = "pred_gap_mc_likelihood_pct"
MEAN_LIKELIHOOD_SPACE_PERCENT = "pred_gap_mean_likelihood_pct"
LIKELIHOOD_SPACE_PERCENTS: Tuple[str, str] = (
    LIKELIHOOD_SPACE_PERCENT, MEAN_LIKELIHOOD_SPACE_PERCENT,
)

#: The one promoted to the histogram and to the by-cohort fan-out. Root-mean-square rather than
#: mean-square for the same reason ``GROUPED_METRICS`` promotes it: the two are one ratio under a
#: root, and the rooted one is the figure a reader can state in a sentence about a trace.
HEADLINE_PERCENT = ERROR_SPACE_PERCENTS[0]

#: The subset worth resolving by cohort. Both ``pred_gap`` estimators and the KL beside them, not
#: the four block scores those two gaps are the differences of: a grouped figure with eight panels
#: is one nobody reads, and the block scores are dominated by how forecastable a recording is
#: rather than by what the source added to it.
#:
#: One percentage joins them, not three. ``pred_gap_mse_pct`` is a monotone restatement of
#: ``pred_gap_rmse_pct`` -- the same recordings in the same order -- so a second panel of it would
#: cost a reader's attention and tell them nothing the first did not.
#:
#: **Two fan-outs rather than one**, and the split is the same one the clinical clocks make: a gap
#: in nats and a KL in nats are not on the same scale -- the KL is multiplied by an arbitrary
#: factor whenever the prior variance sits on its clamp -- so a single page carrying both invites
#: reading one against the other's range. Each group gets its own ``<stem>_by_<axis>`` pair.
GROUPED_PRED_GAP_METRICS: Tuple[str, ...] = (
    "mc_pred_gap", "mean_pred_gap", "pred_gap", HEADLINE_PERCENT,
)
GROUPED_KL_METRICS: Tuple[str, ...] = KL_COLUMNS

#: The union, in the order the two pages are emitted. Kept as one name because "what this analysis
#: resolves by cohort" is a single question, and a reader counting panels across both pages should
#: not have to add two tuples together to answer it.
GROUPED_METRICS: Tuple[str, ...] = (*GROUPED_PRED_GAP_METRICS, *GROUPED_KL_METRICS)

#: The filename stems the two fan-outs are written under, yielding
#: ``coupling_pred_gap_by_clinical_class`` and ``coupling_kl_by_clinical_class`` and their subgroup
#: counterparts. Named rather than defaulted to the frame's own stem, which would give both the
#: same name and let one overwrite the other.
GROUPED_PRED_GAP_STEM = "coupling_pred_gap"
GROUPED_KL_STEM = "coupling_kl"


def build_gap_rows(
    per_guid: pd.DataFrame, *, resamples: int, seed: int
) -> List[Dict[str, Any]]:
    """Summarise each ``pred_gap`` estimator over the recordings, with its uncertainty.

    Args:
        per_guid: Per-recording means of the per-sample table.
        resamples: Bootstrap resamples, from ``eval_config.bootstrap_resamples``.
        seed: Bootstrap seed, from ``eval_config.seed``, so the interval is reproducible from the
            summary alone.

    Returns:
        One row per estimator, carrying the mean and its interval, the quartiles, the fraction of
        recordings on which the gap is positive **with its denominator**, and the paired
        signed-rank test on the two block scores the gap is the difference of.
    """
    rows: List[Dict[str, Any]] = []
    for name, column, path in PRED_GAP_COLUMNS:
        values = finite_column(per_guid, column)
        interval = shared_stats.bootstrap_ci(values, resamples=resamples, seed=seed)
        positive = positive_fraction(values)
        base_column, full_column = _PAIRED_SCORES[name]
        paired = shared_stats.wilcoxon_paired(
            finite_column(per_guid, base_column),
            finite_column(per_guid, full_column),
            label_left="target-only block score",
            label_right="source-conditioned block score",
        )
        rows.append(
            {
                "metric": name,
                "source_column": column,
                "score_path": path,
                **{key: value for key, value in describe(values).items() if key != "metric"},
                "ci_lo": interval["lo"],
                "ci_hi": interval["hi"],
                "ci_method": interval["method"],
                "bootstrap_resamples": int(interval["resamples"]),
                # The fraction and the count it came from, never one without the other.
                "positive_fraction": positive["fraction"],
                "n_positive": positive["n_positive"],
                "n_recordings_scored": positive["n"],
                "n_recordings_dropped_not_finite": positive["n_dropped_not_finite"],
                "wilcoxon_p_value": paired["p_value"],
                "wilcoxon_n_pairs": paired["n_pairs"],
                "wilcoxon_median_difference": paired["median_difference"],
            }
        )
    return rows


def coefficients_per_anchor(record: Dict[str, Any]) -> Optional[float]:
    r"""The coefficients one anchor's forecast block **scores**, or ``None``.

    $H \cdot C_{\mathrm{keep}}$ on a model that scores every cell, and $\sum_{\tau,c} m_{\tau,c}$
    under a per-channel scored horizon -- the cells the block log-density is a sum over, which is
    the ``scored_cells`` entry of the record's ``likelihood_structure`` block wherever the pass
    recorded one. Read off the collection record rather than assumed, because it is the
    denominator that turns a block score into a per-coefficient one and a wrong constant there
    would rescale the likelihood percentage silently. Read as a recorded count rather than
    multiplied out here for a sharper reason than convenience: $C_{\mathrm{keep}}$ is not a
    constant of the architecture but the count the warm-up budget left standing, so the only
    trustworthy source for it is the model the pass actually scored.

    Args:
        record: The collection record. An offline re-run against a directory whose record carries
            no geometry block passes an empty mapping.

    Returns:
        $H \cdot C_{\mathrm{keep}}$ as a float, or ``None`` when the geometry is absent or
        degenerate. ``None`` means the likelihood-space percentage is not computed at all --
        reported as a skip rather than as a number divided by a guess.
    """
    geometry = record.get("geometry") or {}
    structure = record.get("likelihood_structure") or {}
    block_width = structure.get("scored_cells", geometry.get("block_width"))
    if block_width is None:
        return None
    total = float(block_width)
    return total if total > 0.0 else None


def likelihood_percent_support(record: Dict[str, Any]) -> Dict[str, Any]:
    r"""Whether the likelihood-space percentage is defined for this run, and if not, why not.

    Two independent preconditions, reported separately because they fail for unrelated reasons and
    an operator reading a skip needs to know which one it was: the run must have been scored under
    a likelihood whose block score is a log-density, and the block width that score is divided by
    must be known.

    The record carries ``budget_local`` whether or not it skipped, because a reader who finds the
    percentage present needs the caveat more than one who finds it absent: the denominator is
    $H \cdot C_{\mathrm{keep}}$ and $C_{\mathrm{keep}}$ is a consequence of the warm-up budget, so
    the number is comparable across runs only where their block widths are.

    Args:
        record: The collection record, read for ``likelihood`` and ``geometry``.

    Returns:
        A skip record in this package's usual shape -- ``skipped`` with a ``reason`` beside it --
        carrying the resolved block width, which is ``None`` exactly when the percentage is
        skipped, and the budget-locality note.
    """
    likelihood = str(record.get("likelihood") or "")
    samples_per_anchor = coefficients_per_anchor(record)
    if not likelihood:
        # Unknown is a skip, not a pass. The record has carried this key since before the
        # percentage existed, so an absent one means something is wrong with the tables rather
        # than that the run is old -- and the failure mode this whole precondition exists to
        # prevent is emitting a number whose units nobody checked.
        reason = "the collection record does not say which likelihood the run was scored under"
    elif likelihood != LIKELIHOOD_PERCENT_REQUIRES:
        reason = (
            f"likelihood={likelihood!r}: a block score is a sum of squared errors rather than a "
            f"log-density, so exponentiating it does not yield a density ratio"
        )
    elif samples_per_anchor is None:
        reason = "the collection record carries no usable geometry, so H*C_keep is unknown"
    else:
        reason = ""
    return {
        "skipped": bool(reason),
        "reason": reason or None,
        "likelihood": likelihood or None,
        "coefficients_per_anchor": None if reason else samples_per_anchor,
        # Stated whether or not the percentage was computed, and stated as a sentence rather than
        # as a flag: what a reader has to do with it is compare two runs' block widths before
        # comparing their percentages, and a bare ``true`` does not say that.
        "budget_local": (
            "the denominator is H*C_keep (the scored cells under a per-channel scored horizon), "
            "and C_keep is the count of target channels the warm-up "
            "budget left standing rather than a constant of the architecture -- so this "
            "percentage is comparable across runs only where their block widths are. The nats it "
            "is derived from and the two error-space percentages carry no such restriction"
        ),
    }


def percent_columns(
    per_guid: pd.DataFrame, *, samples_per_anchor: Optional[float]
) -> Dict[str, np.ndarray]:
    r"""The three percentage readouts, one value per recording.

    Every one is computed **per recording and then averaged**, never as a ratio of two averages --
    the rule :func:`~teb_vae.lag_attn_cfs.eval.frames.skill_against` states and the rest of this
    pipeline's aggregation chain obeys. It is also what gives the bootstrap a per-recording
    quantity to resample.

    Args:
        per_guid: Per-recording means, carrying the two branches' squared error and the gap.
        samples_per_anchor: $H \cdot C_{\mathrm{keep}}$, or ``None`` to omit the likelihood-space
            percentage.

    Returns:
        Name to per-recording values, ``NaN`` wherever a recording measured nothing. The
        likelihood entry is **absent** rather than all-``NaN`` when ``samples_per_anchor`` is
        ``None``, so a reader can tell "not computed" from "computed and unmeasurable".
    """
    # ``skill_against`` guards the denominator at strictly positive and fails to NaN: a recording
    # whose target-only branch has zero error is degenerate, and an infinite percentage reported
    # as evidence is worse than an absent one.
    base_column, full_column = SQUARED_ERROR_COLUMNS
    mse_skill = skill_against(
        finite_column(per_guid, full_column), finite_column(per_guid, base_column)
    )
    # The RMSE ratio is $1 - \mathrm{skill}$ exactly, so taking the root of that rather than
    # dividing a second time means the two error-space percentages share one guard and cannot
    # disagree about the sign. The radicand is a ratio of two means of squares and so is never
    # negative; ``errstate`` is here for the NaNs the guard above introduces, not for that.
    with np.errstate(invalid="ignore"):
        rmse_ratio = np.sqrt(1.0 - mse_skill)
    rmse_name, mse_name = ERROR_SPACE_PERCENTS
    columns: Dict[str, np.ndarray] = {
        rmse_name: 100.0 * (1.0 - rmse_ratio),
        mse_name: 100.0 * mse_skill,
    }
    if samples_per_anchor is not None:
        # ``expm1`` rather than ``exp(x) - 1``: the exponent here is a per-anchor gap divided by
        # the block width -- over a thousand in this target domain -- so it is small, and the
        # subtraction would cancel away most of the significant digits of the answer.
        columns[LIKELIHOOD_SPACE_PERCENT] = 100.0 * np.expm1(
            finite_column(per_guid, "mc_pred_gap") / float(samples_per_anchor)
        )
        # The same ratio on the mean-decoded gap, so the two estimators can be read as
        # percentages beside each other exactly as they are read in nats.
        columns[MEAN_LIKELIHOOD_SPACE_PERCENT] = 100.0 * np.expm1(
            finite_column(per_guid, "mean_pred_gap") / float(samples_per_anchor)
        )
    return columns


def build_percent_rows(
    per_guid: pd.DataFrame, *, resamples: int, seed: int
) -> List[Dict[str, Any]]:
    """Summarise each percentage over the recordings, with its uncertainty and its denominator.

    Args:
        per_guid: Per-recording means, **after** :func:`percent_columns` has been written onto it.
        resamples: Bootstrap resamples, from ``eval_config.bootstrap_resamples``.
        seed: Bootstrap seed, from ``eval_config.seed``.

    Returns:
        One row per percentage present on the frame, carrying the mean and its interval, the
        quartiles, and the fraction of recordings the source helped **with its denominator**. A
        percentage the frame does not carry yields no row rather than a row of ``NaN``.
    """
    rows: List[Dict[str, Any]] = []
    for name, path in PERCENT_COLUMNS:
        if name not in per_guid.columns:
            continue
        values = finite_column(per_guid, name)
        interval = shared_stats.bootstrap_ci(values, resamples=resamples, seed=seed)
        positive = positive_fraction(values)
        rows.append(
            {
                "metric": name,
                "source_column": name,
                "score_path": path,
                **{key: value for key, value in describe(values).items() if key != "metric"},
                "ci_lo": interval["lo"],
                "ci_hi": interval["hi"],
                "ci_method": interval["method"],
                "bootstrap_resamples": int(interval["resamples"]),
                "positive_fraction": positive["fraction"],
                "n_positive": positive["n_positive"],
                "n_recordings_scored": positive["n"],
                "n_recordings_dropped_not_finite": positive["n_dropped_not_finite"],
            }
        )
    return rows


def percent_headline(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """The percentage point estimates, flattened for the headline registry.

    A name whose mean is not finite is **omitted** rather than carried as ``NaN``. The headline's
    own consistency check fails on a non-finite number and passes on an absent one, and the two
    say different things: ``None`` is "this run did not measure it", where ``NaN`` in a block of
    finite scalars reads as a broken readout.

    Args:
        rows: The percentage summary rows.

    Returns:
        Metric name to its mean over recordings, carrying only the finite ones.
    """
    return {
        str(row["metric"]): float(row["mean"])
        for row in rows
        if np.isfinite(row["mean"])
    }


def build_kl_rows(
    per_guid: pd.DataFrame, *, resamples: int, seed: int
) -> List[Dict[str, Any]]:
    """Summarise the KL readouts over the recordings, labelled for what they are.

    Args:
        per_guid: Per-recording means.
        resamples: Bootstrap resamples.
        seed: Bootstrap seed.

    Returns:
        One row per KL column, each carrying the note that the value is unfloored and that it is
        a description of the latent rather than evidence that the forecast improved.
    """
    rows: List[Dict[str, Any]] = []
    for column in KL_COLUMNS:
        values = finite_column(per_guid, column)
        interval = shared_stats.bootstrap_ci(values, resamples=resamples, seed=seed)
        rows.append(
            {
                "metric": column,
                "source_column": column,
                "score_path": (
                    "unfloored KL between the two latents; a rate only because free bits are not "
                    "applied to it"
                    if column == "source_conditioned_kl_raw"
                    else "unfloored KL against a *stranger's* source, the negative control"
                ),
                **{key: value for key, value in describe(values).items() if key != "metric"},
                "ci_lo": interval["lo"],
                "ci_hi": interval["hi"],
                "ci_method": interval["method"],
                "bootstrap_resamples": int(interval["resamples"]),
            }
        )
    return rows


def _shade_mean_interval(axis: Any, row: Dict[str, Any]) -> None:
    """Shade a summary row's bootstrap interval across a histogram, and label it as the mean's.

    Shared by the two figures this module draws rather than written twice, because they ship side
    by side: a divergence in the alpha, the colour or the label's wording would read as a
    difference between the two findings rather than as an editing accident.

    Shaded rather than drawn as a point range for the reason the label spells out -- an interval on
    the *mean* over a distribution of per-recording values is routinely far narrower than the data,
    and a point range invites reading it as the spread.

    Args:
        axis: The histogram panel to shade.
        row: A summary row carrying ``ci_lo`` and ``ci_hi``. A row missing either, or carrying a
            non-finite bound, is left undrawn rather than shaded over an invented range.
    """
    low, high = row.get("ci_lo"), row.get("ci_hi")
    if low is None or high is None or not np.isfinite(low) or not np.isfinite(high):
        return
    axis.axvspan(
        float(low), float(high), color=figures.COLOR_LIGHT_GRAY, alpha=0.55, zorder=0,
        label="95% CI of the mean",
    )
    figures.legend_strip(axis)


#: The estimator pairs whose per-recording agreement is reported, ``(x, y)``: the foregrounded
#: mean-decoded gap against the gate's marginalised one and against the training-path parity
#: column, and the gate's against the parity column.
AGREEMENT_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("pred_gap_mc_nats", PRIMARY_PRED_GAP),
    ("pred_gap_train_path_nats", PRIMARY_PRED_GAP),
    ("pred_gap_train_path_nats", "pred_gap_mc_nats"),
)


def pair_agreement(per_guid: pd.DataFrame, x_estimator: str, y_estimator: str) -> Dict[str, Any]:
    r"""How far two ``pred_gap`` estimators agree, recording by recording. Descriptive only.

    Spearman's $\rho$ over recordings, the share of recordings on which the two have the same
    sign, and the mean and median of the per-recording difference $y - x$ -- the last because
    two estimators can rank recordings identically while one sits a constant above the other.

    Args:
        per_guid: Per-recording means.
        x_estimator: A key of :data:`ESTIMATOR_LABELS`.
        y_estimator: Another.

    Returns:
        ``{x, y, n_recordings, spearman_rho, same_sign_share, mean_difference_nats,
        median_difference_nats}``; ``NaN`` where fewer than three recordings carry both (for
        $\rho$) or none do (for the rest).
    """
    columns = {name: column for name, column, _ in PRED_GAP_COLUMNS}
    x = finite_column(per_guid, columns[x_estimator])
    y = finite_column(per_guid, columns[y_estimator])
    both = np.isfinite(x) & np.isfinite(y)
    x, y = x[both], y[both]
    rho = float("nan")
    if x.size >= 3:
        # Lazily, as every SciPy use in this package is: a box without it loses one number.
        try:
            from scipy.stats import spearmanr

            rho = float(spearmanr(x, y)[0])
        except Exception:  # noqa: BLE001 - a missing SciPy must not lose the block
            rho = float("nan")
    difference = y - x
    return {
        "x": x_estimator,
        "y": y_estimator,
        "n_recordings": int(x.size),
        "spearman_rho": rho,
        "same_sign_share": float(np.mean(np.sign(x) == np.sign(y))) if x.size else float("nan"),
        "mean_difference_nats": float(difference.mean()) if x.size else float("nan"),
        "median_difference_nats": float(np.median(difference)) if x.size else float("nan"),
    }


def estimator_agreement(per_guid: pd.DataFrame) -> List[Dict[str, Any]]:
    """The agreement of every pair in :data:`AGREEMENT_PAIRS`, for the record and the CSV."""
    return [pair_agreement(per_guid, x, y) for x, y in AGREEMENT_PAIRS]


def _draw_agreement_panel(
    ax: Any,
    per_guid: pd.DataFrame,
    *,
    x_estimator: str,
    y_estimator: str,
) -> int:
    r"""Scatter two estimators of ``pred_gap`` against each other, one point per recording.

    The panel exists because the estimators can disagree in **sign** on the same recording, and
    a pair of histograms cannot show that: each histogram says how many recordings sit above zero
    under its own estimator, and nothing about whether they are the same recordings. Here the
    four quadrants are the finding. The title carries Spearman's $\rho$ over recordings; the share
    of recordings on which the two agree in sign is in the record (``same_sign_share``). Both are
    descriptive.

    Args:
        ax: Target axes.
        per_guid: Per-recording means.
        x_estimator: The estimator on the x axis, a key of :data:`ESTIMATOR_LABELS`.
        y_estimator: The estimator on the y axis, likewise.

    Returns:
        How many recordings carried a finite value under both estimators.
    """
    columns = {name: column for name, column, _ in PRED_GAP_COLUMNS}
    x = finite_column(per_guid, columns[x_estimator])
    y = finite_column(per_guid, columns[y_estimator])
    both = np.isfinite(x) & np.isfinite(y)
    title = "Estimator agreement"
    x_label = ESTIMATOR_SHORT_LABELS.get(x_estimator, x_estimator)
    y_label = ESTIMATOR_SHORT_LABELS.get(y_estimator, y_estimator)
    # Named before the empty test, so two empty panels still say which pair each one is.
    ax.set_xlabel(f"{x_label} (nats/anchor)")
    ax.set_ylabel(f"{y_label} (nats/anchor)")
    if not both.any():
        ax.text(
            0.5, 0.5, figures.EMPTY_NOTE, transform=ax.transAxes,
            ha="center", va="center", fontsize=figures.FONT_NOTE, color=figures.COLOR_GRAY,
        )
        ax.set_title(title)
        figures.style_axes(ax)
        return 0
    x, y = x[both], y[both]
    # Points ringed in the surface colour, so coincident recordings stay countable.
    ax.scatter(
        x, y, s=16, color=ESTIMATOR_COLORS.get(y_estimator, figures.COLOR_BLUE), alpha=0.75,
        edgecolors="white", linewidths=0.5, zorder=3,
    )
    # The identity and the two zero lines: the identity says whether one estimator is a shifted
    # copy of the other, the zeros cut the quadrants the sign agreement is counted in.
    limit_lo = float(min(x.min(), y.min()))
    limit_hi = float(max(x.max(), y.max()))
    ax.plot(
        [limit_lo, limit_hi], [limit_lo, limit_hi], color=figures.COLOR_LIGHT_GRAY,
        linestyle="--", linewidth=figures.LINE_THIN, zorder=1, label="identity",
    )
    ax.axhline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_THIN, zorder=1)
    ax.axvline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_THIN, zorder=1)
    # The same numbers the record and the summary CSV carry, from the one function that computes
    # them, so the panel title cannot quote a different agreement from the table beside it.
    agreement = pair_agreement(per_guid, x_estimator, y_estimator)
    ax.set_title(f"{title}, $\\rho$ = {agreement['spearman_rho']:.2f}")
    ax.legend(fontsize=figures.FONT_LABEL, loc="best")
    figures.style_axes(ax, grid="xy")
    return int(x.size)


def build_distribution_figure(
    per_guid: pd.DataFrame, gap_rows: Sequence[Dict[str, Any]]
) -> Any:
    r"""Draw the per-recording ``pred_gap`` under every estimator, and the estimators against
    each other.

    Three blocks. **One histogram per estimator**, each with zero marked and the bootstrap
    interval on its own mean shaded -- the sign is the finding, and a distribution straddling zero
    is a different result from one sitting above it, so every estimator gets that reading on its
    own axis rather than being squeezed onto the marginalised one's range. **The estimators side
    by side** as violins under their own names. And **the estimators against each other per
    recording**: the mean-decoded gap against the marginalised one and against the training-path
    one, with the identity and the zero lines drawn, so that a run whose marginalised gap is
    negative while its mean-decoded gap is positive shows *which recordings* flipped rather than
    two summary numbers that disagree.

    Args:
        per_guid: Per-recording means.
        gap_rows: The summary rows, read for each estimator's interval.

    Returns:
        The figure; the caller renders and closes it.
    """
    import matplotlib.pyplot as plt

    rows_by_metric = {str(row.get("metric")): row for row in gap_rows}
    n_estimators = len(PRED_GAP_COLUMNS)
    # Two rows: the estimators' histograms side by side on top, then the estimators against each
    # other -- the violin and the two agreement scatters -- underneath. Each histogram keeps its
    # own x axis, because the estimators can differ in scale by an order of magnitude.
    # Twelve grid columns, so the top row divides evenly for one to four estimators and the
    # bottom row into its three panels whatever the estimator count is.
    columns = 12
    span = columns // max(n_estimators, 1)
    figure = plt.figure(figsize=(figures.FIGURE_WIDTH * 1.25, 2 * figures.PANEL_HEIGHT + 0.4))
    grid = figure.add_gridspec(2, columns)

    for index, (name, column, _path) in enumerate(PRED_GAP_COLUMNS):
        axis = figure.add_subplot(grid[0, span * index:span * (index + 1)])
        row = rows_by_metric.get(name, {})
        figures.histogram_panel(
            axis,
            finite_column(per_guid, column),
            title=ESTIMATOR_SHORT_LABELS.get(name, name),
            xlabel="nats per anchor",
            color=ESTIMATOR_COLORS.get(name, figures.COLOR_BLUE),
            reference=0.0,
            reference_label="no improvement",
        )
        _shade_mean_interval(axis, row)

    violin_values = {
        ESTIMATOR_SHORT_LABELS.get(name, name): finite_column(per_guid, column)
        for name, column, _ in PRED_GAP_COLUMNS
    }
    violin_colors = {
        ESTIMATOR_SHORT_LABELS.get(name, name): ESTIMATOR_COLORS.get(name, figures.COLOR_BLUE)
        for name, _, _ in PRED_GAP_COLUMNS
    }
    figures.violin_panel(
        figure.add_subplot(grid[1, 0:4]),
        violin_values,
        title="Forecast gain by estimator",
        ylabel="nats per anchor",
        colors=violin_colors,
        reference=0.0,
        reference_label="no improvement",
    )
    _draw_agreement_panel(
        figure.add_subplot(grid[1, 4:8]), per_guid,
        x_estimator="pred_gap_mc_nats", y_estimator=PRIMARY_PRED_GAP,
    )
    _draw_agreement_panel(
        figure.add_subplot(grid[1, 8:12]), per_guid,
        x_estimator="pred_gap_train_path_nats", y_estimator=PRIMARY_PRED_GAP,
    )
    return figure


def build_percent_figure(
    per_guid: pd.DataFrame, percent_rows: Sequence[Dict[str, Any]]
) -> Any:
    """Draw the three percentages, with the two spaces kept on separate axes.

    Three panels rather than one, and the split is the content. The two error-space percentages
    share a panel because they are the same ratio under a root and are therefore the same order of
    magnitude. The likelihood-space one gets its own axis because it is *not*: a per-sample
    density ratio and an error reduction routinely differ by an order of magnitude, and one shared
    axis would flatten whichever is smaller into a line at zero and report it as nothing.

    Args:
        per_guid: Per-recording means carrying the percentage columns.
        percent_rows: The summary rows, read for the headline percentage's interval.

    Returns:
        The figure; the caller renders and closes it.
    """
    figure, axes = figures.new_figure(1, 3, height_per_row=figures.PANEL_HEIGHT + 0.2)
    headline = next(
        (row for row in percent_rows if row.get("metric") == HEADLINE_PERCENT), {}
    )

    axis = axes[0, 0]
    figures.histogram_panel(
        axis,
        finite_column(per_guid, HEADLINE_PERCENT),
        title=PERCENT_SHORT_LABELS.get(HEADLINE_PERCENT, HEADLINE_PERCENT),
        xlabel="error removed (%)",
        reference=0.0,
        reference_label="no improvement",
    )
    _shade_mean_interval(axis, headline)

    figures.violin_panel(
        axes[0, 1],
        {
            PERCENT_SHORT_LABELS.get(name, name): finite_column(per_guid, name)
            for name in ERROR_SPACE_PERCENTS
        },
        title="Error space",
        ylabel="error removed (%)",
        reference=0.0,
        reference_label="no improvement",
    )
    # A column the run did not produce reads back as all-NaN, which the panel draws as its empty
    # note -- so a run scored under 'mse', or one whose geometry was unavailable, says "not
    # measured" on the page rather than dropping a panel and changing the figure's shape. Both
    # likelihood-space percentages share the panel: same expression, two estimators.
    figures.violin_panel(
        axes[0, 2],
        {
            PERCENT_SHORT_LABELS.get(name, name): finite_column(per_guid, name)
            for name in LIKELIHOOD_SPACE_PERCENTS
        },
        title="Likelihood space",
        ylabel="extra density (%)",
        colors={
            PERCENT_SHORT_LABELS.get(LIKELIHOOD_SPACE_PERCENT, LIKELIHOOD_SPACE_PERCENT): (
                ESTIMATOR_COLORS["pred_gap_mc_nats"]
            ),
            PERCENT_SHORT_LABELS.get(
                MEAN_LIKELIHOOD_SPACE_PERCENT, MEAN_LIKELIHOOD_SPACE_PERCENT
            ): ESTIMATOR_COLORS["pred_gap_mean_nats"],
        },
        reference=0.0,
        reference_label="no improvement",
    )
    return figure


def run_coupling_analysis(
    context: Any,
    *,
    eval_config: Dict[str, Any],
    output_dir: Any,
    probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Report both coupling readouts per recording, with intervals and honest denominators.

    Args:
        context: The analysis context, read for the collected per-sample table and -- for the
            block size the likelihood percentage divides by -- the collection record.
        eval_config: The validated block, for the bootstrap settings.
        output_dir: The results directory; this analysis writes into its own subdirectory.
        probe: The loader probe's record. Unused: the population this analysis describes is the
            set of recordings that scored an anchor, which only the table knows.

    Returns:
        The protocol's keys, the gap rows in both estimators, the three percentage rows with the
        flat block the headline registry reads, the KL rows, and the paths written.
    """
    per_sample = context.collection.per_sample
    directory = Path(output_dir) / ANALYSIS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)

    per_guid = per_recording_means(per_sample, VALUE_COLUMNS)
    # The percentages are derived here and written onto the frame *before* it is saved, so the
    # per-recording table carries them beside the values they came from -- which is what lets the
    # runner's by-cohort fan-out resolve one of them without a second reduction.
    support = likelihood_percent_support(context.collection.record or {})
    for name, values in percent_columns(
        per_guid, samples_per_anchor=support["coefficients_per_anchor"]
    ).items():
        per_guid[name] = values
    per_guid.to_csv(directory / PER_RECORDING_FILENAME)

    resamples = int(eval_config.get("bootstrap_resamples", 2000))
    seed = int(eval_config.get("seed", 0))
    gap_rows = build_gap_rows(per_guid, resamples=resamples, seed=seed)
    percent_rows = build_percent_rows(per_guid, resamples=resamples, seed=seed)
    kl_rows = build_kl_rows(per_guid, resamples=resamples, seed=seed)
    pd.DataFrame(gap_rows + percent_rows + kl_rows).to_csv(
        directory / SUMMARY_FILENAME, index=False
    )
    agreement = estimator_agreement(per_guid)
    pd.DataFrame(agreement).to_csv(directory / AGREEMENT_FILENAME, index=False)

    figure_names = [
        str(
            figures.render_figure(
                build_distribution_figure(per_guid, gap_rows), directory / DISTRIBUTION_FIGURE
            ).name
        ),
        str(
            figures.render_figure(
                build_percent_figure(per_guid, percent_rows), directory / PERCENT_FIGURE
            ).name
        ),
    ]
    return {
        "n_samples": scored_sample_count(per_sample, "mc_pred_gap"),
        "composition": {"n_recordings": int(len(per_guid))},
        "plan": {"capped": False, "bootstrap_resamples": resamples, "seed": seed},
        "pred_gap": gap_rows,
        "pred_gap_percent": {
            "rows": percent_rows,
            # Flat, finite scalars only: this is what the headline registry digs into.
            "headline": percent_headline(percent_rows),
            # Why the likelihood-space percentage is absent, when it is. The two error-space ones
            # have no precondition beyond the columns they reduce, so they need no such record.
            "likelihood_space": support,
        },
        "kl": kl_rows,
        # How far the three estimators agree recording by recording -- descriptive, and the same
        # numbers the two agreement scatters carry in their titles.
        "estimator_agreement": agreement,
        # Declared, not emitted: the by-class and by-subgroup variants are the runner's fan-out
        # over this frame, which carries one row per recording and the cohort each belongs to.
        "grouped_frames": [
            grouped_frame_entry(
                ANALYSIS_DIRNAME, PER_RECORDING_FILENAME, GROUPED_PRED_GAP_METRICS,
                stem=GROUPED_PRED_GAP_STEM,
            ),
            grouped_frame_entry(
                ANALYSIS_DIRNAME, PER_RECORDING_FILENAME, GROUPED_KL_METRICS,
                stem=GROUPED_KL_STEM,
            ),
        ],
        "files": [PER_RECORDING_FILENAME, SUMMARY_FILENAME, AGREEMENT_FILENAME, *figure_names],
    }
