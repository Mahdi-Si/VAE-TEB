r"""The lag structure of the anchors that carry the coupling, selected by their own $K_t$.

Every lag readout in this pipeline averages a segment's anchors together before it reads a lag
position -- ``lag_kl`` pools them over a recording, ``lag_clocks`` and ``lag_kld_scaled`` per
segment before placing it on a clock. On this family that average is dominated by anchors whose
KL is the availability clock and little else: a large share of the coupling readout can sit in
a term that survives zeroing the source, spread over every anchor of every segment. The
anchors at which the source actually informed the future are the minority with a large $K_t$, and
their lag profile is what the pooled one dilutes.

**This analysis selects those anchors and reads their lag structure.** The selection is a
**quantile band of the pooled per-anchor KL** -- pooled over every scored anchor of every class in
the evaluated population, so one run has one threshold in nats and every segment, window and class
is cut by the same number. The shipped bands are

* ``high`` -- the anchors in the upper $30\%$ of the pooled $K_t$ distribution ($q \in [0.7, 1]$);
* ``rest`` -- its complement, so the two recompose to every anchor and a contrast is a contrast
  against everything that was not selected rather than against a second selection;
* ``top`` -- the upper $10\%$, the same question asked more sharply.

For every band, per segment: the **share of the segment's anchors** that fall in it, and the
**lag profile restricted to those anchors** -- the mean of the per-anchor KL attribution
$\widetilde K_{t,\ell} = \sum_m K^{(m)}_t \alpha^{(m)}_{t,\ell}$ over the selected anchors, and
the head-averaged attention over the same anchors -- reduced through the shared shape vocabulary
of :mod:`~teb_vae.lag_attn_cfs.eval.lag_shape`. Both are then resolved against the two clinical
clocks on the same $0.5$ h grid every other clock analysis uses, by class, and the two readouts
that state the hypothesis -- the high band's KL centroid and the high-anchor share -- are tested
per window with Holm across windows.

**Whether any of it is *useful* is asked directly, in forecast space.** A large $K_t$ says the
source moved the belief; it does not say the forecast got better. The per-anchor table carries the
forecast gain of the same anchor, $D_{\mathrm{base}} - D_{\mathrm{full}}$ in nats -- the
mean-decoded ``mean_pred_gap`` where the pass produced it, else the Monte Carlo ``mc_pred_gap``,
else the training-path ``pred_gap`` (:data:`GAIN_COLUMNS`) -- so every band's anchors are also
scored by what the source bought
there: ``<band>_pred_gap_nats`` per segment, the paired within-recording difference of the high
band's gain against the rest band's with a Wilcoxon signed-rank test over recordings, the gain
resolved by KL decile and by the anchor's argmax lag, a fourth band ``gain`` -- the anchors in the
upper $30\%$ of the pooled forecast gain -- with its own lag profile and its overlap with the high
band against the $30\%$ independence would give, a **gain-weighted** attention profile
$\sum_t \max(g_t, 0)\,\alpha_{t\ell} / \sum_t \max(g_t, 0)$ (where does the source look when it
helps), and -- when the interventional ``occlusion`` analysis has run -- a per-recording join of
each geometry band's attribution share against the forecast cost of removing that band. A model
whose high-KL anchors carry no forecast gain, whose gain anchors are not its high-KL anchors and
whose attribution share in a band does not track the cost of occluding it is a model whose lag
readout is not useful, however sharp its profile.

**Three further readings come from the same selection**, each cheap once the per-anchor table
and the sidecar are open:

* **Hot lags.** The lags whose *pooled* attribution -- each segment's mean over all its anchors,
  averaged over every segment of the population -- sits in the upper $30\%$ across the $L$ lags. A run-level set, recorded lag by lag, and the
  per-segment share of attribution landing on it is placed on both clocks beside the band
  readouts. This is the top-$K$-by-KL selection ``lag_kld_scaled`` declines for its own bands,
  and it is taken here deliberately, with the circularity stated on every artifact: the set is
  chosen from the same attribution it then summarises, so a share on it is a description of the
  run's own selection and must not be read as an independent test of it. The selection is pooled
  over every class, which is what keeps a *class contrast* on it honest -- no class chose its own
  lags.
* **Where the KL sits on the lag axis, by KL magnitude.** The per-anchor ``argmax_lag`` against
  the KL decile of the same anchor: whether the anchors with the most coupling peak at the same
  lags as the anchors with the least. A flat picture across deciles says the argmax is a property
  of the geometry rather than of the coupling; a picture that moves says which lags the coupling
  actually lives at.
* **Contraction enrichment.** Whether high-KL anchors are more common within
  ``event_lag_window_s`` of a detected contraction than outside it, per recording and then by
  class -- the coupling-magnitude counterpart of the ``events`` analysis, on the same per-anchor
  contraction age and with no extra pass.

**What is tested and what is not, stated rather than left to inference.** Two readouts on two
clocks: four Holm families, each within its own clock and readout, none joint -- the rule
``lag_clocks`` states and this analysis adopts -- plus **one** run-level paired test, the high
band's forecast gain against the rest band's within recording, which is its own family of one.
Everything else here is tabled and drawn, with no $p$-value: the ``rest``, ``top`` and ``gain``
bands' clock trajectories, the attention profiles, the hot-lag shares, the decile and argmax
tables, the occlusion join and the contraction enrichment. The record says so in ``method`` and
``untested_note``.

**The population is the recording, inside a window as well as across it**, on both clocks; the
second clock's is the subset that carries a second-stage onset, by the shared eligibility rule.

**The axis is stored-coefficient time.** Every lag-resolved record carries
:data:`~teb_vae.lag_attn_cfs.eval.lag_axis.GROUP_DELAY_CAVEAT` and every figure the one-line
:data:`~teb_vae.lag_attn_cfs.eval.lag_axis.GROUP_DELAY_NOTE`.

.. note::

    lean-limit: :data:`CLOCKS` is the third copy of the two-clock declaration (``lag_clocks`` and
    ``lag_kld_scaled`` carry the other two). The promotion those modules name -- into
    ``cohort.py`` -- is blocked by ``test_eval_sibling_agreement``, which pins that file as one
    import line from the sibling; replace the three copies with a layer-0 ``clocks`` module when
    the layering allow-list admits one.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from matplotlib.lines import Line2D

from teb_vae.lag_attn_cfs.eval import cohort
from teb_vae.lag_attn_cfs.eval import figures_seam as figures
from teb_vae.lag_attn_cfs.eval._reuse import labels, stats as shared_stats
from teb_vae.lag_attn_cfs.eval.frames import per_recording_labels, scored_sample_count
from teb_vae.lag_attn_cfs.eval.lag_axis import (
    GROUP_DELAY_CAVEAT,
    compensated_seconds_axis,
    read_lag_support,
)
from teb_vae.lag_attn_cfs.eval.lag_hist import (
    cell_distances,
    centroid_seconds,
    normalise,
    quantile_seconds,
)
from teb_vae.lag_attn_cfs.eval.lag_shape import (
    DEGENERATE_PEAK_TO_MEDIAN,
    DEGENERATE_ZERO_FRACTION,
    SECONDS_PER_LAG_STEP,
    STATISTIC_KEYS,
    profile_statistics,
)

#: This analysis's own subdirectory inside the results directory.
ANALYSIS_DIRNAME = "lag_high_kl"

#: What it writes. Every table names the clock on its rows where a clock applies, so the two
#: clocks are one file set and a comparison across them is a filter rather than a join.
THRESHOLDS_FILENAME = "lag_high_kl_thresholds.csv"
SELECTION_FILENAME = "lag_high_kl_selection.csv"
RECORDINGS_FILENAME = "lag_high_kl_recordings.csv"
PER_RECORDING_FILENAME = "lag_high_kl_per_recording.csv"
TRAJECTORY_FILENAME = "lag_high_kl_trajectory.csv"
PROFILE_FILENAME = "lag_high_kl_profile.csv"
SIGNIFICANCE_FILENAME = "lag_high_kl_significance.csv"
PAIRWISE_FILENAME = "lag_high_kl_pairwise.csv"
ARGMAX_FILENAME = "lag_high_kl_argmax_by_quantile.csv"
CONTRACTION_FILENAME = "lag_high_kl_contraction.csv"
GAIN_BY_QUANTILE_FILENAME = "lag_high_kl_gain_by_kl_quantile.csv"
GAIN_BY_ARGMAX_FILENAME = "lag_high_kl_gain_by_argmax.csv"
OCCLUSION_CONSISTENCY_FILENAME = "lag_high_kl_occlusion_consistency.csv"
#: The lag *distribution* of the selected anchors, its per-recording shape features and the
#: distances between cells. Long form on the band and the profile source, so the two selections and
#: the two readings are one file set and a comparison across them is a filter rather than a join.
HISTOGRAM_FILENAME = "lag_high_kl_histogram.csv"
HISTOGRAM_FEATURES_FILENAME = "lag_high_kl_histogram_features.csv"
HISTOGRAM_DISTANCE_FILENAME = "lag_high_kl_histogram_distance.csv"
#: The tested half of the histogram: the per-window class tests of the three shape features, their
#: surviving pairs, and the within-recording drift of the same features along each clock.
HISTOGRAM_SIGNIFICANCE_FILENAME = "lag_high_kl_histogram_significance.csv"
HISTOGRAM_PAIRWISE_FILENAME = "lag_high_kl_histogram_pairwise.csv"
HISTOGRAM_DRIFT_FILENAME = "lag_high_kl_histogram_drift.csv"
HISTOGRAM_DRIFT_SUMMARY_FILENAME = "lag_high_kl_histogram_drift_summary.csv"
#: The same lag distributions pooled over the **whole** evaluated population -- no clock, no
#: window -- by clinical class and by subgroup, so the eight-cohort question ("do the subgroups of
#: one class look at different lags?") is asked once, where every clock page cuts by class alone.
#: **Not** named ``*_by_subgroup``: that suffix is the runner's grouped-variant family, and a file
#: named into it is normalised out of the manifest and never documented.
COHORT_HISTOGRAM_FILENAME = "lag_high_kl_subgroup_histogram.csv"
SUBGROUP_HISTOGRAM_FIGURE = "lag_high_kl_subgroup_histogram"
SELECTION_FIGURE = "lag_high_kl_selection"
USEFULNESS_FIGURE = "lag_high_kl_usefulness"
#: Dedicated last-decile (pooled ``top`` >= 90th percentile KLD + per-segment ``seg_top`` companion)
#: significance, drift, and subgroup histogram outputs, emitted beside the ``high``-band ones
#: without altering the ``high``-band Holm families.
TOP_DECILE_SIGNIFICANCE_FILENAME = "lag_high_kl_top_decile_significance.csv"
TOP_DECILE_PAIRWISE_FILENAME = "lag_high_kl_top_decile_pairwise.csv"
TOP_DECILE_DRIFT_FILENAME = "lag_high_kl_top_decile_drift.csv"
TOP_DECILE_DRIFT_SUMMARY_FILENAME = "lag_high_kl_top_decile_drift_summary.csv"
TOP_DECILE_COHORT_HISTOGRAM_FILENAME = "lag_high_kl_top_decile_subgroup_histogram.csv"
TOP_DECILE_SUBGROUP_HISTOGRAM_FIGURE = "lag_high_kl_top_decile_subgroup_histogram"
#: Delivery-mode stratified (``no_cs`` vs ``cs``) class trajectories and within-mode class contrasts.
DELIVERY_MODE_TRAJECTORY_FILENAME = "lag_high_kl_delivery_mode_trajectory.csv"
DELIVERY_MODE_CONTRASTS_FILENAME = "lag_high_kl_delivery_mode_contrasts.csv"

#: The interventional analysis's per-recording table, read off disk when it exists. Named here
#: rather than imported: an analysis may not import another, and the dependency is on a FILE
#: existing -- which is what keeps ``--only lag_high_kl`` working against a finished directory.
OCCLUSION_PER_RECORDING = ("occlusion", "occlusion_per_recording.csv")
OCCLUSION_DELTA_PREFIX = "occlusion_delta_"
OCCLUSION_DELTA_SUFFIX = "_nats"

#: The per-anchor vector sidecar's two maps and the per-anchor table's columns this analysis reads.
#: Named here rather than imported from ``collect``: an analysis may not import the collection
#: module, and the names are part of the sidecar's on-disk contract either way.
KL_MAP_KEY = "kl_lag_map"
ATTENTION_MAP_KEY = "attention_lag_map"
KL_COLUMN = "kld_per_t"
#: The per-anchor forecast gain, $D_{\mathrm{base}} - D_{\mathrm{full}}$ in nats, in order of
#: preference: the **mean-decoded** one where the pass produced it -- deterministic, and the one
#: that does not reward a branch for the spread of its latent -- else the Monte Carlo marginalised
#: one, else the single-draw training-path one. The record names which was used.
GAIN_COLUMNS: Tuple[str, ...] = ("mean_pred_gap", "mc_pred_gap", "pred_gap")
ARGMAX_COLUMN = "argmax_lag"
SAMPLE_INDEX_COLUMN = "sample_index"
CONTRACTION_AGE_COLUMN = "seconds_since_contraction"

#: Family-wise error rate each (clock, readout) family's Holm correction controls. Not an
#: ``eval_config`` key, for the reason no significance level in this pipeline is one.
DEFAULT_ALPHA = 0.05

#: Window width in hours, bound from the layer below so a window here is the same duration as a
#: window on every other clock page of the run.
TRAJECTORY_BIN_HOURS = cohort.TRAJECTORY_BIN_HOURS

#: A positional index onto the per-sample row order, attached to the frame this analysis works on
#: so a binned subset can still find its rows in the restricted-profile matrices. Never emitted.
ROW_COLUMN = "_source_row"

#: Lags whose pooled attribution sits at or above this quantile *across the lags* form the hot set.
#: A module constant rather than a setting: an operator who could move it could move which lags a
#: run is said to have concentrated on.
HOT_LAG_QUANTILE = 0.7

#: How many equal-count bins of the pooled per-anchor KL the argmax table is resolved over.
N_KL_QUANTILE_BINS = 10

#: Fewest anchors a recording must hold in **each** arm -- within the contraction window and
#: outside it -- for its enrichment difference to be reported. Below this a share is a coin toss.
MIN_ENRICHMENT_ANCHORS = 5


@dataclass(frozen=True)
class AnchorBand:
    """One quantile band of the pooled per-anchor KL, and whether its readouts are tested.

    Attributes:
        key: The short name every column of the band is prefixed with.
        q_lo: Lower quantile, inclusive.
        q_hi: Upper quantile. Inclusive when it is $1$ (the maximum belongs to the top band),
            exclusive otherwise, so adjacent bands partition rather than overlap.
        tested: Whether this band's centroid and anchor share enter the inference. One band is,
            which keeps each clock at two families rather than eight.
        meaning: What the band is, written into every record derived from it.
        on: The per-anchor quantity the band is cut on -- ``"kl"`` for $K_t$, ``"gain"`` for the
            forecast gain. The ``gain`` band is the usefulness counterpart of the ``high`` one:
            the anchors where the source bought the most forecast, whatever their KL.
    """

    key: str
    q_lo: float
    q_hi: float
    tested: bool
    meaning: str
    on: str = "kl"
    scope: str = "pooled"


#: The bands. ``high`` is the hypothesis; ``rest`` is its complement, so the two recompose to
#: every anchor and the contrast is against everything unselected; ``top`` is the same question
#: asked of the sharpest pooled tenth, and ``seg_top`` is its per-segment top-10% companion.
ANCHOR_BANDS: Tuple[AnchorBand, ...] = (
    AnchorBand(
        "high", 0.7, 1.0, tested=True,
        meaning="anchors whose KL lies in the upper 30% of the pooled per-anchor distribution",
    ),
    AnchorBand(
        "rest", 0.0, 0.7, tested=False,
        meaning="the complement of the high band: every anchor below its pooled 0.7 quantile",
    ),
    AnchorBand(
        "top", 0.9, 1.0, tested=False,
        meaning="anchors whose KL lies in the upper 10% of the pooled per-anchor distribution",
    ),
    AnchorBand(
        "gain", 0.7, 1.0, tested=False,
        meaning=(
            "anchors whose forecast gain (base minus full block NLL, nats) lies in the upper 30% "
            "of the pooled per-anchor distribution -- selected on usefulness rather than on KL"
        ),
        on="gain",
    ),
    AnchorBand(
        "seg_top", 0.9, 1.0, tested=False,
        meaning=(
            "companion per-segment selection: anchors whose KL lies in the upper 10% of each "
            "segment's own K_t distribution (isolates per-segment KLD peaks regardless of overall KLD level)"
        ),
        on="kl",
        scope="per_segment",
    ),
)

#: The band the usefulness readouts are stated against, the one it is contrasted with, and the
#: last-decile band keys.
HIGH_BAND_KEY = "high"
REST_BAND_KEY = "rest"
GAIN_BAND_KEY = "gain"
TOP_BAND_KEY = "top"
SEG_TOP_BAND_KEY = "seg_top"

#: The two per-anchor maps a band's profile is read from, and why both: the attribution is $K_t$
#: times the attention and inherits the prior-variance inflation the attention is immune to, so a
#: shift visible in one and absent from the other is a finding about which is being read.
PROFILE_SOURCES: Tuple[Tuple[str, str, str], ...] = (
    ("kl", KL_MAP_KEY, "the per-anchor KL attribution over the lags, at the selected anchors"),
    ("attn", ATTENTION_MAP_KEY, "the head-averaged attention over the lags, at the selected anchors"),
)

#: The unit each statistic is spelled into its column name with. Seconds for the positional ones,
#: nats for the entropy; the shares, the moment and the two nats-scale totals carry their unit in
#: the key already.
STATISTIC_SUFFIX: Dict[str, str] = {
    "centroid": "_s",
    "spread": "_s",
    "median": "_s",
    "iqr": "_s",
    "effective_support": "_s",
    "peak": "_s",
    "peak_width": "_s",
    "entropy": "_nats",
}

#: The clock-independent columns every band adds beside its profile statistics: its share of the
#: segment's anchors, their count, and the mean forecast gain over them.
ANCHOR_FRAC_SUFFIX = "anchor_frac"
N_ANCHORS_SUFFIX = "n_anchors"
PRED_GAP_SUFFIX = "pred_gap_nats"

#: The hot-lag readouts, one per profile source.
HOT_SHARE_COLUMNS: Dict[str, str] = {"kl": "hot_lag_share_kl", "attn": "hot_lag_share_attn"}


def band_column(band_key: str, suffix: str) -> str:
    """Build a band-prefixed column name -- ``<band>_<suffix>`` -- in one place."""
    return f"{band_key}_{suffix}"


def feature_column(band_key: str, source_key: str, statistic: str) -> str:
    """The column one statistic of one profile of one band is carried under.

    Args:
        band_key: The anchor band's short name.
        source_key: ``"kl"`` or ``"attn"``.
        statistic: One of :data:`~teb_vae.lag_attn_cfs.eval.lag_shape.STATISTIC_KEYS`.

    Returns:
        ``<band>_lag_<statistic>_<source><unit suffix>`` -- for example
        ``high_lag_centroid_kl_s``, the tested one.
    """
    return f"{band_key}_lag_{statistic}_{source_key}{STATISTIC_SUFFIX.get(statistic, '')}"


#: Every per-segment column this analysis attaches, in table order: per band, its anchor share and
#: count, then every statistic of both profiles; then the two hot-lag shares.
FEATURE_COLUMNS: Tuple[str, ...] = tuple(
    [
        column
        for band in ANCHOR_BANDS
        for column in (
            band_column(band.key, ANCHOR_FRAC_SUFFIX),
            band_column(band.key, N_ANCHORS_SUFFIX),
            band_column(band.key, PRED_GAP_SUFFIX),
            *(
                feature_column(band.key, source_key, statistic)
                for statistic in STATISTIC_KEYS
                for source_key, _, _ in PROFILE_SOURCES
            ),
        )
    ]
    + list(HOT_SHARE_COLUMNS.values())
)

#: The tested readouts: the high band's KL centroid and its anchor share. Two, so each clock is two
#: Holm families; promoting another is a change to this tuple and nothing else.
READOUTS: Tuple[str, ...] = tuple(
    column
    for band in ANCHOR_BANDS
    if band.tested
    for column in (
        feature_column(band.key, "kl", "centroid"),
        band_column(band.key, ANCHOR_FRAC_SUFFIX),
    )
)

#: The bands whose selection is read as a **distribution** rather than as a handful of scalars.
#: The upper $30\%$ (``high``), the pooled last decile (``top``), and its per-segment companion
#: (``seg_top``) -- not ``rest`` or ``gain``: the first is the complement rather than a selection
#: and the second is cut on a different quantity.
HISTOGRAM_BANDS: Tuple[str, ...] = ("high", "top", "seg_top")
#: The shipped ``lag_high_kl_<clock>_histogram.pdf`` top overlay stays compact on the original pair.
_SHIPPED_HISTOGRAM_OVERLAY_BANDS: Tuple[str, ...] = ("high", "top")

#: The shape statistics reported of a **normalised** histogram, which is every one of
#: :data:`~teb_vae.lag_attn_cfs.eval.lag_shape.STATISTIC_KEYS` except the two that carry the
#: magnitude the others divide out. On a distribution ``total_nats`` is identically $1$ -- a column
#: constant by construction, which reads in a table as a measurement -- and ``peak_nats`` is the
#: modal *share*, which :data:`STATISTIC_SUFFIX` would spell with a nats unit it does not have.
#: ``peak_mass`` already reports the concentration those two would have carried.
HISTOGRAM_STATISTICS: Tuple[str, ...] = tuple(
    statistic for statistic in STATISTIC_KEYS if statistic not in ("total_nats", "peak_nats")
)


def histogram_feature_column(statistic: str) -> str:
    """The column one shape statistic of a histogram is carried under.

    No band or source prefix, unlike :func:`feature_column`: the histogram tables are **long form**
    on both, so a band and a source are values in their own columns rather than fragments of a
    column name. One statistic therefore has one spelling across every band, source and clock.

    Args:
        statistic: One of :data:`HISTOGRAM_STATISTICS`.

    Returns:
        ``hist_<statistic><unit suffix>`` -- for example ``hist_centroid_s``.
    """
    return f"hist_{statistic}{STATISTIC_SUFFIX.get(statistic, '')}"


#: Every per-recording histogram feature, in table order.
HISTOGRAM_FEATURE_COLUMNS: Tuple[str, ...] = tuple(
    histogram_feature_column(statistic) for statistic in HISTOGRAM_STATISTICS
)

#: The histogram statistics whose class trajectories are **tested**, on the high band's KL
#: attribution: the median lag (*where* the distribution sits), the inter-quartile lag range (*how
#: wide* it is) and the entropy (*how concentrated*) -- one from each of the three scale-free
#: families ``lag_shape`` names, so the three ways a distribution can differ are each asked once.
#: The centroid is deliberately absent: ``high_lag_centroid_kl_s`` already tests the same position
#: on the same band and source, and a second family on it would be one question asked twice
#: against two corrections.
HISTOGRAM_TESTED_STATISTICS: Tuple[str, ...] = ("median", "iqr", "entropy")
HISTOGRAM_TESTED_BAND = HIGH_BAND_KEY
HISTOGRAM_TESTED_SOURCE = "kl"

#: The tested histogram readouts, as feature columns. Each is one Holm family per clock.
HISTOGRAM_READOUTS: Tuple[str, ...] = tuple(
    histogram_feature_column(statistic) for statistic in HISTOGRAM_TESTED_STATISTICS
)

#: Last-decile (``top``) readouts: tested across classes per window in their own tables, and
#: within-recording drift on the three shape features.
TOP_DECILE_TESTED_STATISTICS: Tuple[str, ...] = ("centroid", "median", "iqr", "entropy")
TOP_DECILE_HISTOGRAM_READOUTS: Tuple[str, ...] = tuple(
    histogram_feature_column(statistic) for statistic in TOP_DECILE_TESTED_STATISTICS
)
TOP_DECILE_DRIFT_READOUTS: Tuple[str, ...] = tuple(
    histogram_feature_column(statistic) for statistic in ("median", "iqr", "entropy")
)

#: Fewest windows a recording must be scored in for a within-recording drift to be fitted. Two
#: points always fit a line exactly; three is the first count at which a slope carries any evidence
#: against its own noise.
MIN_DRIFT_WINDOWS = 3

#: The within-recording drift table, one row per (feature, recording), and its summary: one row
#: per class (the drift against zero), one per feature (the omnibus across classes) and one per
#: surviving class pair. Written out so a consumer lays out its reader before calling.
HISTOGRAM_DRIFT_COLUMNS: Tuple[str, ...] = (
    "clock", "band", "source", "group_column", "metric", "group", "guid", "n_windows",
    "span_h", "first_h", "last_h", "value_first", "value_last", "delta_last_minus_first",
    "slope_per_h",
)
HISTOGRAM_DRIFT_SUMMARY_COLUMNS: Tuple[str, ...] = (
    "clock", "band", "source", "group_column", "metric", "row_kind", "group", "left", "right",
    "n", "median_slope_per_h", "q25_slope_per_h", "q75_slope_per_h", "test", "statistic",
    "p_value", "p_holm", "significant", "cliffs_delta", "magnitude", "note",
)

#: The two comparisons the distance table carries. The first asks whether the classes attend to
#: different lags in the same window; the second asks whether a class's own distribution moves
#: across the clock, each window against that class's distribution pooled over every window.
#:
#: The reference is the pooled cell rather than the first window deliberately: "first" has opposite
#: meanings on the two clocks -- the delivery axis counts *backwards* from delivery while the
#: second-stage axis is signed through its landmark -- so a reference defined by window order would
#: silently be a different reference on each, and the two clocks' columns would stop being
#: comparable. The pooled cell needs no orientation.
CLASS_PAIR_COMPARISON = "class_pair"
WINDOW_DRIFT_COMPARISON = "window_vs_class_pooled"

#: The bottom block of the histogram page, laid out **metric down and comparison across**.
#:
#: Both metrics are computed for *both* comparisons, so which one a panel shows is a display
#: decision rather than a property of the comparison, and it is declared once here rather than four
#: times at the call sites. Neither metric alone is enough on either comparison: Wasserstein says
#: how far the distribution moved and is blind to one that broadens or splits in place, while
#: Jensen-Shannon says how much overlap is left and is blind to distance along the axis once two
#: supports have separated. A cohort whose lag distribution widened toward delivery without shifting
#: reads as near zero under the first and plainly non-zero under the second, which is exactly the
#: finding a single-metric row would lose.
#:
#: Laid out this way a **column** reads one comparison under both metrics, and a **row** compares
#: the two comparisons in one unit.
DISTANCE_METRICS: Tuple[Tuple[str, str], ...] = (
    ("wasserstein_s", "1-Wasserstein (s)"),
    ("jensen_shannon", "Jensen-Shannon distance"),
)

#: The two comparisons across, each with the title its first-row panel carries.
DISTANCE_COMPARISONS: Tuple[Tuple[str, str], ...] = (
    (WINDOW_DRIFT_COMPARISON, "Window vs own class"),
    (CLASS_PAIR_COMPARISON, "Between classes"),
)

#: Columns of the three histogram tables, written out so a consumer can lay out its reader before
#: calling and an added field fails there rather than going silently unemitted.
HISTOGRAM_COLUMNS: Tuple[str, ...] = (
    "clock", "band", "source", "group_column", "group", "time_bin", "bin_center_h",
    "n_recordings", "lag_step", "compensated_seconds", "density", "density_q25", "density_q75",
)
HISTOGRAM_FEATURE_TABLE_COLUMNS: Tuple[str, ...] = (
    "clock", "band", "source", "group_column", "metric", "group", "time_bin", "bin_center_h",
    "n_recordings", "n_recordings_total", "mean", "q25", "median", "q75",
)
HISTOGRAM_DISTANCE_COLUMNS: Tuple[str, ...] = (
    "clock", "band", "source", "group_column", "comparison", "group_left", "group_right",
    "time_bin_left", "time_bin_right", "bin_center_h_left", "bin_center_h_right",
    "n_left", "n_right", "jensen_shannon", "wasserstein_s", "centroid_delta_s",
)
#: The population-pooled cohort table: no clock column, because there is no clock.
COHORT_HISTOGRAM_COLUMNS: Tuple[str, ...] = (
    "band", "source", "group_column", "group", "n_recordings", "lag_step",
    "compensated_seconds", "density",
)

#: The method sentence written into every record, so a $p$-value here is readable without this
#: module.
METHOD = (
    "Anchors are selected by a quantile band of the POOLED per-anchor KL -- pooled over every "
    "scored anchor of every clinical class in the evaluated population -- so one run has one "
    "threshold in nats applied identically to every segment, window and class. Per window of the "
    "named clock: Kruskal-Wallis across clinical classes over one value per recording, Holm "
    "step-down across that clock's windows as one family, pairwise two-sided Mann-Whitney U with "
    "Cliff's delta for the windows significant after Holm only, every pair oriented from the more "
    "severe class to the less severe one. Two readouts are tested -- the high band's KL centroid "
    "and the high-anchor share -- on two clocks, so four Holm families, none joint. Three shape "
    "features of the high band's per-recording KL-attribution histogram -- its median lag, "
    "inter-quartile lag range and entropy -- are tested the same way on both clocks, six further "
    "families. Each of the three is also tested as a within-recording DRIFT: the least-squares "
    "slope of the feature against forward labour time over every recording scored in at least "
    f"{MIN_DRIFT_WINDOWS} windows, Wilcoxon signed-rank against zero per class and Kruskal-Wallis "
    "across classes, Holm across the three features of one clock, pairwise on the survivors. One "
    "further run-level test, its own family of one: a Wilcoxon signed-rank test over recordings "
    "of the high band's mean forecast gain against the rest band's, paired within recording. "
    f"Classes with fewer than {shared_stats.MIN_GROUP_SIZE} recordings in a window are excluded "
    "and recorded."
)

#: What ships untested, said outright.
UNTESTED_NOTE = (
    "the rest, top and gain bands' clock trajectories, every attention-profile statistic, the "
    "hot-lag shares, the argmax-by-KL-decile table, the gain-by-decile and gain-by-argmax tables, "
    "the occlusion-consistency join, the contraction enrichment, the histogram's per-cell lag "
    "distributions, both distances between cells, and every histogram shape feature other than "
    "the three tested ones (and every one of them on the attention source and the top band) are "
    "tabled and drawn with no p-value. They add no Holm family; a trajectory quoted from them is a "
    "description, not a claim."
)

#: What the histogram half is, in the record, so a reader of one table knows which object it
#: describes without this module. The normalisation order is stated because two tables of this
#: analysis normalise at different points on purpose and would otherwise read as disagreeing.
HISTOGRAM_NOTE = (
    "the selected anchors' lag structure read as a DISTRIBUTION rather than as a handful of "
    "scalars. At every anchor the attention over the lags is already a distribution saying which "
    "lags contributed, so the histogram of a cell is those distributions aggregated: within a "
    "recording, then normalised, then averaged over the recordings of the (class, window) cell -- "
    "so every recording counts once however much coupling it carried, and every shape feature "
    "describes the same object the figure draws. Two sources travel: 'attn' counts every selected "
    "timestep once, 'kl' weights each by how far the source moved the belief there, and a shift "
    "visible in one and absent from the other is a finding about which readout is being read. "
    "NOTE the difference from lag_high_kl_profile.csv, which is not a disagreement: that table "
    "normalises AFTER the (class, window) mean, so it reports where a cohort's coupling mass sits; "
    "this one normalises per recording BEFORE it, so it reports what a typical recording looks "
    "like. Three shape features of the high band's KL histogram -- median lag, inter-quartile lag "
    "range, entropy -- are TESTED across classes per window on both clocks, and each is tested "
    "again as a within-recording drift along the clock; see 'tested'. No peak-lag histogram "
    "ships: the per-anchor argmax is already resolved by KL decile in "
    "lag_high_kl_argmax_by_quantile.csv, and on a flat profile numpy's first-maximum rule pins it "
    "at lag 0, so a histogram of it would be a picture of that rule."
)

#: What the usefulness block answers and how, in the record.
USEFULNESS_NOTE = (
    "a large K_t says the source moved the belief, not that the forecast improved. Each band's "
    "anchors are therefore also scored by the forecast gain of the same anchor, "
    "D_base - D_full in nats, and the high band's mean gain is compared with the rest band's "
    "WITHIN each recording. Positive means the anchors carrying the coupling are the anchors "
    "where the source bought forecast; zero or negative means the KL is not where the usefulness "
    "is. The gain band is the same question from the other side: its lag profile is where the "
    "source looked when it helped, and its overlap with the high band against the 30% that "
    "independence would give says whether the two selections name the same anchors."
)

#: The circularity, stated on the artifact rather than left for a reader to notice.
SELECTION_NOTE = (
    "the anchor bands and the hot-lag set are selected FROM the KL they then summarise. A share of "
    "attribution on the hot lags, or a centroid over the high anchors, describes the run's own "
    "selection and is not an independent test of it. Two things keep a cohort contrast on them "
    "honest: the thresholds are pooled over every class, so no class chose its own anchors or its "
    "own lags, and every per-recording value is compared across classes under the same threshold. "
    "The geometry-fixed bands of lag_kld_scaled and the interventional occlusion readout remain "
    "the selections that need no estimate."
)


# =================================================================================================
# The clocks
# =================================================================================================
@dataclass(frozen=True)
class Clock:
    """One clinical landmark and everything that differs about reading a quantity against it.

    Attributes:
        name: Carried on every row, so the two clocks are one file set.
        binner: The shared binning function for this landmark.
        bin_column: The window index column it adds.
        center_column: The window centre column travelling with it.
        axis_label: The x-axis label.
        inverted: Whether the axis is drawn with the landmark at the right.
        figure: This clock's profile-and-trajectory page.
        windows_figure: This clock's tested page.
        histogram_figure: This clock's lag-distribution page.
        features_figure: This clock's tested page for the histogram's shape features.
        drift_figure: This clock's within-recording drift page for the same features.
        eligible_only: Whether the second-stage eligibility rule applies before binning.
    """

    name: str
    binner: Callable[[pd.DataFrame], pd.DataFrame]
    bin_column: str
    center_column: str
    axis_label: str
    inverted: bool
    figure: str
    windows_figure: str
    histogram_figure: str
    features_figure: str
    drift_figure: str
    eligible_only: bool
    top_decile_figure: str
    top_decile_histogram_figure: str
    top_decile_windows_figure: str
    top_decile_drift_figure: str
    delivery_mode_figure: str


#: The two clocks, in the order their pages are written.
CLOCKS: Tuple[Clock, ...] = (
    Clock(
        name="time_to_delivery",
        binner=cohort.add_time_bins,
        bin_column=cohort.BIN_COLUMN,
        center_column=cohort.BIN_CENTER_COLUMN,
        axis_label="Time before delivery (hours)",
        inverted=True,
        figure="lag_high_kl_time_to_delivery",
        windows_figure="lag_high_kl_time_to_delivery_windows",
        histogram_figure="lag_high_kl_time_to_delivery_histogram",
        features_figure="lag_high_kl_time_to_delivery_histogram_features",
        drift_figure="lag_high_kl_time_to_delivery_histogram_drift",
        eligible_only=False,
        top_decile_figure="lag_high_kl_time_to_delivery_top_decile",
        top_decile_histogram_figure="lag_high_kl_time_to_delivery_top_decile_histogram",
        top_decile_windows_figure="lag_high_kl_time_to_delivery_top_decile_windows",
        top_decile_drift_figure="lag_high_kl_time_to_delivery_top_decile_drift",
        delivery_mode_figure="lag_high_kl_time_to_delivery_delivery_mode",
    ),
    Clock(
        name="second_stage",
        binner=cohort.add_second_stage_bins,
        bin_column=cohort.SECOND_STAGE_BIN_COLUMN,
        center_column=cohort.SECOND_STAGE_BIN_CENTER_COLUMN,
        axis_label="Hours from second-stage onset",
        inverted=False,
        figure="lag_high_kl_second_stage",
        windows_figure="lag_high_kl_second_stage_windows",
        histogram_figure="lag_high_kl_second_stage_histogram",
        features_figure="lag_high_kl_second_stage_histogram_features",
        drift_figure="lag_high_kl_second_stage_histogram_drift",
        eligible_only=True,
        top_decile_figure="lag_high_kl_second_stage_top_decile",
        top_decile_histogram_figure="lag_high_kl_second_stage_top_decile_histogram",
        top_decile_windows_figure="lag_high_kl_second_stage_top_decile_windows",
        top_decile_drift_figure="lag_high_kl_second_stage_top_decile_drift",
        delivery_mode_figure="lag_high_kl_second_stage_delivery_mode",
    ),
)


# =================================================================================================
# The anchor population and its thresholds
# =================================================================================================
@dataclass
class AnchorPopulation:
    """The scored anchors of the evaluated population, joined to their segments.

    Attributes:
        rows: Positions into the per-anchor table (and therefore into the sidecar), one per
            anchor that belongs to a segment of the population and carries a finite KL.
        sample_rows: For each of those anchors, the position of its segment in the per-sample
            table's row order.
        kl: Each anchor's $K_t$, in nats.
        argmax_lag: Each anchor's ``argmax_lag``, or ``-1`` where the column is absent.
        contraction_age: Each anchor's seconds since the most recent contraction, NaN where none.
        gain: Each anchor's forecast gain in nats, NaN where the table carries none.
        gain_column: Which of :data:`GAIN_COLUMNS` supplied it, or ``None``.
    """

    rows: np.ndarray
    sample_rows: np.ndarray
    kl: np.ndarray
    argmax_lag: np.ndarray
    contraction_age: np.ndarray
    gain: np.ndarray
    gain_column: Optional[str] = None


def anchor_population(per_sample: pd.DataFrame, per_anchor: pd.DataFrame) -> AnchorPopulation:
    """Join the per-anchor table onto the (horizon-bounded) per-sample table.

    Through ``sample_index``, which both tables carry and which the collection pass assigns in
    one place -- rather than through ``(guid, epoch)``, whose float equality is exact here but
    whose join is a second definition of the same identity.

    Args:
        per_sample: The per-sample table after the run's horizon has been applied.
        per_anchor: The per-anchor table.

    Returns:
        The population. Empty when either table lacks the columns the join needs.
    """
    empty = AnchorPopulation(
        rows=np.zeros(0, dtype=np.int64),
        sample_rows=np.zeros(0, dtype=np.int64),
        kl=np.zeros(0, dtype=np.float64),
        argmax_lag=np.zeros(0, dtype=np.int64),
        contraction_age=np.zeros(0, dtype=np.float64),
        gain=np.zeros(0, dtype=np.float64),
    )
    needed = {SAMPLE_INDEX_COLUMN, KL_COLUMN}
    if (
        per_sample.empty
        or per_anchor.empty
        or SAMPLE_INDEX_COLUMN not in per_sample.columns
        or not needed <= set(per_anchor.columns)
    ):
        return empty
    position = pd.Series(
        np.arange(len(per_sample), dtype=np.int64),
        index=np.asarray(per_sample[SAMPLE_INDEX_COLUMN], dtype=np.int64),
    )
    # A duplicated sample index would map one anchor onto two rows; the table is built so it
    # cannot happen, and the first is taken rather than raising over a table another guard owns.
    position = position[~position.index.duplicated(keep="first")]
    anchor_sample = np.asarray(per_anchor[SAMPLE_INDEX_COLUMN], dtype=np.int64)
    kl = np.asarray(per_anchor[KL_COLUMN], dtype=np.float64)
    mapped = position.reindex(anchor_sample).to_numpy()
    keep = np.isfinite(mapped) & np.isfinite(kl)
    rows = np.nonzero(keep)[0].astype(np.int64)
    argmax = (
        np.asarray(per_anchor[ARGMAX_COLUMN], dtype=np.int64)[rows]
        if ARGMAX_COLUMN in per_anchor.columns
        else np.full(rows.size, -1, dtype=np.int64)
    )
    ages = (
        np.asarray(per_anchor[CONTRACTION_AGE_COLUMN], dtype=np.float64)[rows]
        if CONTRACTION_AGE_COLUMN in per_anchor.columns
        else np.full(rows.size, np.nan, dtype=np.float64)
    )
    gain_column = next((name for name in GAIN_COLUMNS if name in per_anchor.columns), None)
    gain = (
        np.asarray(per_anchor[gain_column], dtype=np.float64)[rows]
        if gain_column is not None
        else np.full(rows.size, np.nan, dtype=np.float64)
    )
    return AnchorPopulation(
        rows=rows,
        sample_rows=mapped[rows].astype(np.int64),
        kl=kl[rows],
        argmax_lag=argmax,
        contraction_age=ages,
        gain=gain,
        gain_column=gain_column,
    )


def band_values(population: AnchorPopulation, band: AnchorBand) -> np.ndarray:
    """The per-anchor quantity one band is cut on."""
    return population.gain if band.on == "gain" else population.kl


def band_thresholds(
    population: AnchorPopulation, bands: Sequence[AnchorBand] = ANCHOR_BANDS
) -> Dict[str, Dict[str, Any]]:
    """Turn each band's quantile pair into thresholds, in nats.

    For ``scope="pooled"``, computes one run-level threshold over all finite anchors.
    For ``scope="per_segment"``, computes the quantile independently inside each segment that
    carries at least one positive value, recording the median per-segment cutoff as ``lo_nats``
    alongside its quartiles and positive segment count.

    Args:
        population: The anchor population; each band is cut on the quantity :attr:`AnchorBand.on`
            names.
        bands: The bands.

    Returns:
        Band key to threshold metadata dict. NaN thresholds on an empty sample.
    """
    thresholds: Dict[str, Dict[str, Any]] = {}
    for band in bands:
        values = band_values(population, band)
        finite_mask = np.isfinite(values)
        finite = values[finite_mask]
        if band.scope == "per_segment":
            if finite.size:
                samples = population.sample_rows[finite_mask]
                order = np.argsort(samples, kind="stable")
                sorted_samples = samples[order]
                sorted_vals = finite[order]
                _, starts = np.unique(sorted_samples, return_index=True)
                splits = np.split(sorted_vals, starts[1:])
                seg_los = [
                    float(np.quantile(seg_vals, band.q_lo))
                    for seg_vals in splits
                    if seg_vals.size > 0 and float(seg_vals.max()) > 0.0
                ]
                lo = float(np.median(seg_los)) if seg_los else float("nan")
                q25 = float(np.percentile(seg_los, 25)) if seg_los else float("nan")
                q75 = float(np.percentile(seg_los, 75)) if seg_los else float("nan")
                hi = float(finite.max())
                n_pos = int(len(seg_los))
            else:
                lo = hi = q25 = q75 = float("nan")
                n_pos = 0
            thresholds[band.key] = {
                "on": band.on,
                "scope": "per_segment",
                "q_lo": float(band.q_lo),
                "q_hi": float(band.q_hi),
                "lo_nats": lo,
                "hi_nats": hi,
                "q25_seg_lo_nats": q25,
                "q75_seg_lo_nats": q75,
                "n_segments_positive": n_pos,
                "n_pooled": int(finite.size),
            }
            continue
        lo = float(np.quantile(finite, band.q_lo)) if finite.size else float("nan")
        hi = float(np.quantile(finite, band.q_hi)) if finite.size else float("nan")
        thresholds[band.key] = {
            "on": band.on,
            "scope": "pooled",
            "q_lo": float(band.q_lo),
            "q_hi": float(band.q_hi),
            "lo_nats": lo,
            "hi_nats": hi,
            "n_pooled": int(finite.size),
        }
    return thresholds


def band_mask(values: np.ndarray, band: AnchorBand, threshold: Dict[str, Any]) -> np.ndarray:
    """Which anchors fall in a band: ``lo <= v < hi``, upper edge inclusive at $q = 1$."""
    lo, hi = threshold["lo_nats"], threshold["hi_nats"]
    if not (np.isfinite(lo) and np.isfinite(hi)):
        return np.zeros(values.shape, dtype=bool)
    finite = np.isfinite(values)
    upper = values <= hi if band.q_hi >= 1.0 else values < hi
    return finite & (values >= lo) & upper


def select_band_mask(
    population: AnchorPopulation, band: AnchorBand, threshold: Dict[str, Any]
) -> np.ndarray:
    """Select anchors in ``band``, dispatching pooled vs per-segment quantile rules."""
    values = band_values(population, band)
    if band.scope != "per_segment":
        return band_mask(values, band, threshold)
    out = np.zeros(values.shape, dtype=bool)
    finite = np.isfinite(values)
    if not finite.any():
        return out
    idx = np.nonzero(finite)[0]
    samples = population.sample_rows[idx]
    vals = values[idx]
    order = np.argsort(samples, kind="stable")
    idx_s = idx[order]
    samples_s = samples[order]
    vals_s = vals[order]
    _, starts = np.unique(samples_s, return_index=True)
    ends = np.r_[starts[1:], len(samples_s)]
    for start, end in zip(starts, ends):
        seg_vals = vals_s[start:end]
        if seg_vals.size == 0:
            continue
        seg_max = float(seg_vals.max())
        if seg_max <= 0.0:
            continue
        lo = float(np.quantile(seg_vals, band.q_lo))
        hi = float(np.quantile(seg_vals, band.q_hi)) if band.q_hi < 1.0 else seg_max
        sel = (seg_vals >= lo) & (seg_vals > 0.0)
        if band.q_hi >= 1.0:
            sel &= seg_vals <= hi
        else:
            sel &= seg_vals < hi
        out[idx_s[start:end][sel]] = True
    return out


# =================================================================================================
# Restricted profiles: the per-anchor map averaged over a selection, per segment
# =================================================================================================
#: Rows of the sidecar read per chunk. The maps are stored in half precision and widened to
#: float64 as they are read, so a whole real split at once would be several gigabytes.
_CHUNK_ROWS = 250_000


def restricted_profiles(
    lag_map: Any,
    population: AnchorPopulation,
    selected: np.ndarray,
    n_samples: int,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    r"""Average a per-anchor lag map over the selected anchors of each segment.

    $$\bar w_{i\ell} = \frac{\sum_{t \in S_i} u_t\, w_{t\ell}}{\sum_{t \in S_i} u_t},$$

    with $S_i$ the selected anchors of segment $i$ and $u_t \ge 0$ the per-anchor weight, which
    is $1$ unless ``weights`` is given. A segment with no selected anchor (or no positive weight)
    is a NaN row rather than a zero one -- "nothing selected here" and "the selection attends
    nowhere" are different statements, and the shape reducer drops NaN rows from every statistic.

    Args:
        lag_map: The sidecar's $(N, L)$ map, in any float dtype; read in chunks.
        population: The anchor population.
        selected: A boolean mask over the population's anchors.
        n_samples: Rows of the per-sample table, which is the first axis of the result.
        weights: Optional non-negative per-anchor weights over the population, for a weighted
            mean -- the gain-weighted attention profile is the one consumer. Non-finite weights
            count as zero.

    Returns:
        ``(profiles, counts)`` -- the $(n_{\mathrm{samples}}, L)$ mean map and the $(n,)$ total
        weight (the anchor count when unweighted) each row averaged over.
    """
    n_lags = int(np.asarray(lag_map).shape[1]) if np.asarray(lag_map).ndim == 2 else 0
    sums = np.zeros((int(n_samples), n_lags), dtype=np.float64)
    counts = np.zeros(int(n_samples), dtype=np.float64)
    if n_lags == 0 or not selected.any():
        return np.full_like(sums, np.nan), counts
    rows = population.rows[selected]
    sample_rows = population.sample_rows[selected]
    anchor_weight = (
        np.ones(rows.size, dtype=np.float64)
        if weights is None
        else np.where(np.isfinite(weights[selected]), np.maximum(weights[selected], 0.0), 0.0)
    )
    for start in range(0, rows.size, _CHUNK_ROWS):
        stop = start + _CHUNK_ROWS
        block = np.asarray(lag_map[rows[start:stop]], dtype=np.float64)
        # Non-finite bins are dropped from the mean rather than propagated: one unmeasured lag
        # must not blank a whole anchor's row.
        block = np.where(np.isfinite(block), block, 0.0) * anchor_weight[start:stop, None]
        targets = sample_rows[start:stop]
        # ``bincount`` per lag rather than ``np.add.at`` on the whole block: the latter is
        # unbuffered and at a real split's million-plus rows is minutes per call, while ninety-one
        # C-speed bincounts over the same rows are well under a second.
        for lag in range(n_lags):
            sums[:, lag] += np.bincount(targets, weights=block[:, lag], minlength=int(n_samples))
        counts += np.bincount(targets, weights=anchor_weight[start:stop], minlength=int(n_samples))
    profiles = np.divide(
        sums, counts[:, None], out=np.full_like(sums, np.nan), where=counts[:, None] > 0.0
    )
    return profiles, counts


def hot_lag_set(pooled: np.ndarray, quantile: float = HOT_LAG_QUANTILE) -> Tuple[np.ndarray, float]:
    """The lags whose pooled attribution sits at or above ``quantile`` across the lag axis.

    Args:
        pooled: The pooled $(L,)$ attribution.
        quantile: The quantile across lags.

    Returns:
        ``(mask, threshold)`` -- the boolean lag mask and the nats threshold it was cut at. An
        all-``False`` mask with a NaN threshold when the profile carries no finite value.
    """
    finite = pooled[np.isfinite(pooled)]
    if finite.size == 0:
        return np.zeros(pooled.shape, dtype=bool), float("nan")
    threshold = float(np.quantile(finite, quantile))
    return np.isfinite(pooled) & (pooled >= threshold), threshold


def share_on(profiles: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Share of each row's finite mass that sits on the masked lags; NaN where a row has none."""
    finite = np.where(np.isfinite(profiles), profiles, 0.0)
    total = finite.sum(axis=1)
    inside = finite[:, mask].sum(axis=1) if mask.any() else np.zeros(total.shape)
    return np.divide(inside, total, out=np.full(total.shape, np.nan), where=total > 0.0)


# =================================================================================================
# The per-segment features
# =================================================================================================
def add_feature_columns(
    per_sample: pd.DataFrame,
    population: AnchorPopulation,
    maps: Dict[str, Any],
    thresholds: Dict[str, Dict[str, float]],
    seconds: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray], Dict[str, Any]]:
    """Attach every per-segment feature to a copy of the per-sample table.

    Args:
        per_sample: The horizon-bounded per-sample table.
        population: The anchor population joined onto it.
        maps: The sidecar's maps by key; the attention map may be absent.
        thresholds: The bands' KL thresholds.
        seconds: The compensated lag axis.

    Returns:
        ``(frame, profiles, record)`` -- the copy carrying :data:`FEATURE_COLUMNS` and
        :data:`ROW_COLUMN`; the restricted profile matrices keyed ``<band>_<source>`` plus the
        all-anchor ``all_kl`` / ``all_attn`` ones the hot-lag readouts are built from; and the
        record of what each band selected, including the hot-lag set.
    """
    frame = per_sample.copy()
    frame[ROW_COLUMN] = np.arange(len(frame), dtype=np.int64)
    n_samples = len(frame)
    built: Dict[str, np.ndarray] = {}
    profiles: Dict[str, np.ndarray] = {}
    record: Dict[str, Any] = {"bands": {}, "sources": {}}

    # Per-segment anchor counts over the whole population, the denominator of every band share.
    total = np.zeros(n_samples, dtype=np.float64)
    np.add.at(total, population.sample_rows, 1.0)

    classes = (
        np.asarray(frame[labels.CLASS_COLUMN].astype(object))
        if labels.CLASS_COLUMN in frame.columns
        else np.full(n_samples, None, dtype=object)
    )
    anchor_classes = classes[population.sample_rows] if population.rows.size else classes[:0]
    # One string array over the anchors, compared once per class, rather than a Python
    # comprehension per band per class over a million anchors.
    anchor_class_names = np.asarray(
        [str(value) if value is not None else "" for value in anchor_classes], dtype=object
    )
    present_classes = cohort.ordered_groups(
        sorted({name for name in anchor_class_names if name}), labels.CLASS_COLUMN
    )

    available = [(key, attribute, meaning) for key, attribute, meaning in PROFILE_SOURCES
                 if attribute in maps]
    available_keys = {key for key, _, _ in available}
    for key, attribute, meaning in PROFILE_SOURCES:
        record["sources"][key] = {
            "attribute": attribute,
            "meaning": meaning,
            "available": attribute in maps,
        }

    masks: Dict[str, np.ndarray] = {}
    for band in ANCHOR_BANDS:
        selected = select_band_mask(population, band, thresholds[band.key])
        masks[band.key] = selected
        counts = np.bincount(
            population.sample_rows[selected], minlength=n_samples
        ).astype(np.float64)
        built[band_column(band.key, N_ANCHORS_SUFFIX)] = np.where(total > 0.0, counts, np.nan)
        built[band_column(band.key, ANCHOR_FRAC_SUFFIX)] = np.divide(
            counts, total, out=np.full(n_samples, np.nan), where=total > 0.0
        )
        # The forecast gain the source bought at the selected anchors, per segment: the mean of
        # the per-anchor gain over the band's anchors that carry one.
        with_gain = selected & np.isfinite(population.gain)
        gain_sum = np.bincount(
            population.sample_rows[with_gain], weights=population.gain[with_gain],
            minlength=n_samples,
        )
        gain_count = np.bincount(population.sample_rows[with_gain], minlength=n_samples)
        built[band_column(band.key, PRED_GAP_SUFFIX)] = np.divide(
            gain_sum, gain_count, out=np.full(n_samples, np.nan), where=gain_count > 0
        )
        by_class: Dict[str, Dict[str, Any]] = {}
        for group in present_classes:
            member = anchor_class_names == group
            n_group = int(member.sum())
            by_class[group] = {
                "n_anchors": n_group,
                "n_selected": int((member & selected).sum()),
                "share": float((member & selected).sum() / n_group) if n_group else float("nan"),
            }
        record["bands"][band.key] = {
            **thresholds[band.key],
            "meaning": band.meaning,
            "tested": band.tested,
            "n_anchors_selected": int(selected.sum()),
            "n_anchors_population": int(selected.size),
            "n_segments_with_selected_anchor": int((counts > 0.0).sum()),
            "share_by_class": by_class,
        }
        for key, attribute, _ in available:
            matrix, _ = restricted_profiles(maps[attribute], population, selected, n_samples)
            profiles[f"{band.key}_{key}"] = matrix
            statistics, census = profile_statistics(matrix, seconds)
            for statistic in STATISTIC_KEYS:
                built[feature_column(band.key, key, statistic)] = statistics[statistic]
            record["bands"][band.key][f"profile_{key}"] = census
        # A source the sidecar does not carry yields NaN columns rather than absent ones, so the
        # table's schema is the same on every run and a reader meets a blank rather than a
        # missing column.
        for key, _, _ in PROFILE_SOURCES:
            if key not in available_keys:
                for statistic in STATISTIC_KEYS:
                    built[feature_column(band.key, key, statistic)] = np.full(n_samples, np.nan)

    # The hot-lag set, from the pooled attribution: each segment's mean over ALL its anchors,
    # then the mean over every segment of the population, every class -- one selection for the
    # run, on the same per-segment unit every other pooled profile in the pipeline uses.
    everything = np.ones(population.kl.shape, dtype=bool)
    hot = np.zeros(int(seconds.size), dtype=bool)
    hot_threshold = float("nan")
    pooled = np.full(int(seconds.size), np.nan)
    for key, attribute, _ in available:
        matrix, _ = restricted_profiles(maps[attribute], population, everything, n_samples)
        profiles[f"all_{key}"] = matrix
    if "all_kl" in profiles and np.isfinite(profiles["all_kl"]).any():
        pooled = np.nanmean(profiles["all_kl"], axis=0)
        hot, hot_threshold = hot_lag_set(pooled)
    for key, _, _ in PROFILE_SOURCES:
        column = HOT_SHARE_COLUMNS[key]
        built[column] = (
            share_on(profiles[f"all_{key}"], hot)
            if f"all_{key}" in profiles and hot.any()
            else np.full(n_samples, np.nan)
        )
    # The gain-weighted attention profile: where the source looked, weighted by what it bought.
    # Positive gain only -- an anchor the source made worse is not evidence about where useful
    # information sat -- and over every anchor, so a segment whose source never helped is NaN.
    if ATTENTION_MAP_KEY in maps and np.isfinite(population.gain).any():
        profiles["gainw_attn"], _ = restricted_profiles(
            maps[ATTENTION_MAP_KEY], population, everything, n_samples, weights=population.gain
        )
    record["masks"] = masks
    record["hot_lags"] = {
        "quantile_across_lags": float(HOT_LAG_QUANTILE),
        "threshold_nats": hot_threshold,
        "n_lags": int(hot.sum()),
        "lag_steps": [int(index) for index in np.nonzero(hot)[0]],
        "compensated_seconds": [float(seconds[index]) for index in np.nonzero(hot)[0]],
        "pooled_attribution_nats": [float(value) for value in pooled],
        "selection_note": SELECTION_NOTE,
    }
    record["hot_mask"] = hot

    ordered = {column: built[column] for column in FEATURE_COLUMNS if column in built}
    frame = pd.concat([frame, pd.DataFrame(ordered, index=frame.index)], axis=1, copy=False)
    return frame, profiles, record


# =================================================================================================
# The argmax against the KL decile, and the contraction enrichment
# =================================================================================================
def argmax_by_quantile(
    population: AnchorPopulation,
    classes: np.ndarray,
    n_lags: int,
    seconds: np.ndarray,
    n_bins: int = N_KL_QUANTILE_BINS,
) -> Tuple[pd.DataFrame, np.ndarray, List[float]]:
    r"""Resolve where the per-anchor argmax sits, by equal-count bin of the pooled KL.

    Args:
        population: The anchor population.
        classes: Each anchor's clinical class, or ``None``.
        n_lags: The lag axis width.
        seconds: The compensated axis.
        n_bins: How many equal-count KL bins.

    Returns:
        ``(table, pooled_field, edges)`` -- the long-form table (one row per bin, lag and cohort,
        the pooled cohort named ``all``), the pooled $(n_{\mathrm{bins}}, L)$ share field the
        selection page draws, and the bin edges in nats.
    """
    columns = [
        "group", "kl_bin", "kl_lo_nats", "kl_hi_nats", "mean_kl_nats", "n_anchors",
        "lag_step", "compensated_seconds", "argmax_share",
    ]
    valid = population.argmax_lag >= 0
    if not valid.any() or population.kl.size == 0:
        return pd.DataFrame(columns=columns), np.zeros((0, n_lags)), []
    kl = population.kl[valid]
    argmax = np.clip(population.argmax_lag[valid], 0, n_lags - 1)
    group = np.asarray(
        [str(value) if value is not None else "" for value in classes[valid]], dtype=object
    )
    edges = [float(value) for value in np.quantile(kl, np.linspace(0.0, 1.0, int(n_bins) + 1))]
    bins = np.clip(np.searchsorted(edges, kl, side="right") - 1, 0, int(n_bins) - 1)
    rows: List[Dict[str, Any]] = []
    field = np.zeros((int(n_bins), n_lags), dtype=np.float64)
    cohorts = ["all"] + cohort.ordered_groups(
        sorted({name for name in group if name}), labels.CLASS_COLUMN
    )
    for name in cohorts:
        member = np.ones(kl.shape, dtype=bool) if name == "all" else (group == name)
        for index in range(int(n_bins)):
            cell = member & (bins == index)
            count = int(cell.sum())
            shares = (
                np.bincount(argmax[cell], minlength=n_lags).astype(np.float64) / count
                if count else np.full(n_lags, np.nan)
            )
            if name == "all":
                field[index] = shares
            for lag in range(n_lags):
                rows.append(
                    {
                        "group": name,
                        "kl_bin": index,
                        "kl_lo_nats": edges[index],
                        "kl_hi_nats": edges[index + 1],
                        "mean_kl_nats": float(kl[cell].mean()) if count else float("nan"),
                        "n_anchors": count,
                        "lag_step": lag,
                        "compensated_seconds": float(seconds[lag]),
                        "argmax_share": float(shares[lag]),
                    }
                )
    return pd.DataFrame(rows, columns=columns), field, edges


def gain_by_kl_quantile(
    population: AnchorPopulation,
    per_sample: pd.DataFrame,
    n_bins: int = N_KL_QUANTILE_BINS,
) -> Tuple[pd.DataFrame, List[float]]:
    """The forecast gain against the KL of the same anchor, by equal-count KL bin, per class.

    Per recording first -- each recording's mean gain in each bin -- and then the median and
    quartiles over recordings per (class, bin), so a recording contributing many anchors to a bin
    cannot outvote one contributing few. The pooled cohort is named ``all``.

    Args:
        population: The anchor population.
        per_sample: The horizon-bounded per-sample table, for each anchor's recording and class.
        n_bins: How many equal-count KL bins.

    Returns:
        ``(table, edges)`` -- one row per (cohort, bin) with the recording count, the mean and
        the quartiles of the per-recording mean gain and the pooled share of anchors with a
        positive gain; and the bin edges in nats. Empty when the table carries no gain.
    """
    columns = [
        "group", "kl_bin", "kl_lo_nats", "kl_hi_nats", "n_recordings", "n_recordings_total",
        "n_anchors", "mean_gain_nats", "q25", "median", "q75", "positive_anchor_share",
    ]
    finite = np.isfinite(population.gain)
    if not finite.any():
        return pd.DataFrame(columns=columns), []
    kl = population.kl[finite]
    gain = population.gain[finite]
    edges = [float(v) for v in np.quantile(kl, np.linspace(0.0, 1.0, int(n_bins) + 1))]
    bins = np.clip(np.searchsorted(edges, kl, side="right") - 1, 0, int(n_bins) - 1)
    guids = np.asarray(per_sample["guid"].astype(str))[population.sample_rows[finite]]
    classes = (
        np.asarray(per_sample[labels.CLASS_COLUMN].astype(object))[population.sample_rows[finite]]
        if labels.CLASS_COLUMN in per_sample.columns
        else np.full(guids.shape, None, dtype=object)
    )
    table = pd.DataFrame({"guid": guids, "group": [str(c) if c is not None else "" for c in classes],
                          "bin": bins, "gain": gain})
    rows: List[Dict[str, Any]] = []
    cohorts = ["all"] + cohort.ordered_groups(
        sorted({g for g in table["group"] if g}), labels.CLASS_COLUMN
    )
    for name in cohorts:
        subset = table if name == "all" else table[table["group"] == name]
        per_guid = subset.groupby(["bin", "guid"])["gain"].mean()
        n_total = int(subset["guid"].nunique())
        for index in range(int(n_bins)):
            values = (
                per_guid.loc[index].to_numpy(dtype=np.float64)
                if index in per_guid.index.get_level_values(0) else np.zeros(0)
            )
            anchors = subset[subset["bin"] == index]["gain"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "group": name,
                    "kl_bin": index,
                    "kl_lo_nats": edges[index],
                    "kl_hi_nats": edges[index + 1],
                    "n_recordings": int(values.size),
                    "n_recordings_total": n_total,
                    "n_anchors": int(anchors.size),
                    "mean_gain_nats": float(values.mean()) if values.size else float("nan"),
                    "q25": float(np.percentile(values, 25)) if values.size else float("nan"),
                    "median": float(np.percentile(values, 50)) if values.size else float("nan"),
                    "q75": float(np.percentile(values, 75)) if values.size else float("nan"),
                    "positive_anchor_share": (
                        float((anchors > 0.0).mean()) if anchors.size else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows, columns=columns), edges


def gain_by_argmax(
    population: AnchorPopulation,
    masks: Dict[str, np.ndarray],
    n_lags: int,
    seconds: np.ndarray,
) -> pd.DataFrame:
    """The forecast gain against the lag the anchor's attribution peaks at, pooled and per band.

    Args:
        population: The anchor population.
        masks: The band masks, keyed by band; the pooled selection is named ``all``.
        n_lags: The lag axis width.
        seconds: The compensated axis.

    Returns:
        One row per (selection, lag): the anchor count, the mean gain and the share of anchors
        with a positive gain. Empty when there is no gain or no argmax.
    """
    columns = ["selection", "lag_step", "compensated_seconds", "n_anchors", "mean_gain_nats",
               "positive_anchor_share"]
    usable = np.isfinite(population.gain) & (population.argmax_lag >= 0)
    if not usable.any():
        return pd.DataFrame(columns=columns)
    rows: List[Dict[str, Any]] = []
    selections = {"all": np.ones(usable.shape, dtype=bool), **masks}
    for name, mask in selections.items():
        member = usable & mask
        argmax = np.clip(population.argmax_lag[member], 0, n_lags - 1)
        gain = population.gain[member]
        counts = np.bincount(argmax, minlength=n_lags).astype(np.float64)
        sums = np.bincount(argmax, weights=gain, minlength=n_lags)
        positive = np.bincount(argmax, weights=(gain > 0.0).astype(np.float64), minlength=n_lags)
        for lag in range(n_lags):
            rows.append(
                {
                    "selection": name,
                    "lag_step": lag,
                    "compensated_seconds": float(seconds[lag]),
                    "n_anchors": int(counts[lag]),
                    "mean_gain_nats": float(sums[lag] / counts[lag]) if counts[lag] else float("nan"),
                    "positive_anchor_share": (
                        float(positive[lag] / counts[lag]) if counts[lag] else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows, columns=columns)


def band_overlap(masks: Dict[str, np.ndarray]) -> Dict[str, Any]:
    """How far the high-KL anchors and the high-gain anchors are the same anchors.

    Returns:
        The two counts, their intersection, the share of high anchors that are gain anchors, the
        share independence would give (the gain band's share of all anchors), and the Jaccard
        index. ``available`` is ``False`` when the gain band is empty.
    """
    high = masks.get(HIGH_BAND_KEY)
    gain = masks.get(GAIN_BAND_KEY)
    if high is None or gain is None or not gain.any() or not high.any():
        return {"available": False, "reason": "the gain band selected no anchor"}
    both = int((high & gain).sum())
    return {
        "available": True,
        "n_high": int(high.sum()),
        "n_gain": int(gain.sum()),
        "n_both": both,
        "share_of_high_in_gain": both / int(high.sum()),
        "share_expected_if_independent": float(gain.mean()),
        "jaccard": both / int((high | gain).sum()),
    }


def usefulness_test(recordings: pd.DataFrame, *, resamples: int, seed: int) -> Dict[str, Any]:
    """The high band's forecast gain against the rest band's, paired within recording.

    Args:
        recordings: The whole-recording table.
        resamples: Bootstrap resamples for the interval on the mean difference.
        seed: Seed for that bootstrap.

    Returns:
        The paired Wilcoxon record, the mean difference with its bootstrap interval over
        recordings, the positive fraction with its denominator, and ``tested``.
    """
    high_column = band_column(HIGH_BAND_KEY, PRED_GAP_SUFFIX)
    rest_column = band_column(REST_BAND_KEY, PRED_GAP_SUFFIX)
    base = {
        "left": high_column,
        "right": rest_column,
        "note": USEFULNESS_NOTE,
        "family": "its own family of one; not corrected with the four clock families",
    }
    if recordings.empty or high_column not in recordings.columns or rest_column not in recordings.columns:
        return {**base, "tested": False, "reason": "no per-recording gain columns"}
    high = recordings[high_column].to_numpy(dtype=np.float64)
    rest = recordings[rest_column].to_numpy(dtype=np.float64)
    paired = np.isfinite(high) & np.isfinite(rest)
    difference = high[paired] - rest[paired]
    if difference.size < shared_stats.MIN_GROUP_SIZE:
        return {
            **base, "tested": False, "n_pairs": int(difference.size),
            "reason": f"fewer than {shared_stats.MIN_GROUP_SIZE} recordings carry both bands' gain",
        }
    wilcoxon = shared_stats.wilcoxon_paired(
        high[paired], rest[paired], label_left=high_column, label_right=rest_column
    )
    interval = shared_stats.bootstrap_ci(difference, resamples=int(resamples), seed=int(seed))
    return {
        **base,
        "tested": True,
        "n_pairs": int(difference.size),
        "mean_difference_nats": float(difference.mean()),
        "median_difference_nats": float(np.median(difference)),
        "ci_lo": interval.get("lo"),
        "ci_hi": interval.get("hi"),
        "positive_fraction": float((difference > 0.0).mean()),
        "wilcoxon": wilcoxon,
    }


def occlusion_consistency(
    output_dir: Any,
    featured: pd.DataFrame,
    profiles: Dict[str, np.ndarray],
    bands: Dict[str, Tuple[int, int]],
    seconds: np.ndarray,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Join each geometry band's attribution share against the forecast cost of occluding it.

    The observational reading and the interventional one on the same partition, per recording:
    the share of a recording's all-anchor KL attribution inside a band (and of its high band's),
    beside the ``occlusion`` analysis's per-recording total delta for that band. Read off disk,
    so ``--only lag_high_kl`` against a directory whose interventional pass never ran records a
    skip rather than raising.

    Args:
        output_dir: The results directory.
        featured: The featured per-sample table, carrying :data:`ROW_COLUMN`.
        profiles: The restricted profile matrices, in per-sample row order.
        bands: ``eval_config.occlusion_bands``.
        seconds: The compensated axis, for the row count.

    Returns:
        ``(table, record)`` -- one row per (recording, band) with both shares and the delta, and
        the record: per band, the recording count and Spearman's rho between the all-anchor share
        and the delta, descriptive only.
    """
    columns = ["guid", labels.CLASS_COLUMN, labels.SUBGROUP_COLUMN, "band", "lag_lo", "lag_hi",
               "attribution_share_all", "attribution_share_high", "occlusion_delta_nats"]
    path = Path(output_dir) / OCCLUSION_PER_RECORDING[0] / OCCLUSION_PER_RECORDING[1]
    if not bands:
        return pd.DataFrame(columns=columns), {
            "available": False, "reason": "eval_config.occlusion_bands names no band"}
    if not path.is_file():
        return pd.DataFrame(columns=columns), {
            "available": False,
            "reason": f"{OCCLUSION_PER_RECORDING[0]}/{OCCLUSION_PER_RECORDING[1]} was not written; "
                      "the interventional pass needs a checkpoint and did not run in this directory",
        }
    occluded = pd.read_csv(path)
    if "guid" not in occluded.columns:
        occluded = occluded.rename(columns={occluded.columns[0]: "guid"})
    occluded["guid"] = occluded["guid"].astype(str)
    all_kl = profiles.get("all_kl")
    high_kl = profiles.get(f"{HIGH_BAND_KEY}_kl")
    if all_kl is None or "guid" not in featured.columns:
        return pd.DataFrame(columns=columns), {
            "available": False, "reason": "no all-anchor attribution profile to take a share from"}

    def _per_recording_share(matrix: Optional[np.ndarray], span: Tuple[int, int]) -> pd.Series:
        """Share of the attribution inside ``span``, per segment then averaged per recording."""
        if matrix is None:
            return pd.Series(dtype=np.float64)
        mask = np.zeros(int(seconds.size), dtype=bool)
        mask[max(span[0], 0): min(span[1], seconds.size - 1) + 1] = True
        share = share_on(matrix, mask)
        return pd.Series(share, index=featured["guid"].astype(str).to_numpy()).groupby(level=0).mean()

    identity = per_recording_labels(featured)
    identity.index = identity.index.astype(str)
    rows: List[Dict[str, Any]] = []
    record: Dict[str, Any] = {"available": True, "bands": {}, "tested": False}
    for name, span in bands.items():
        column = f"{OCCLUSION_DELTA_PREFIX}{name}{OCCLUSION_DELTA_SUFFIX}"
        if column not in occluded.columns:
            record["bands"][name] = {"available": False, "reason": f"{column} absent"}
            continue
        delta = occluded.set_index("guid")[column]
        share_all = _per_recording_share(all_kl, span)
        share_high = _per_recording_share(high_kl, span)
        joined = pd.concat(
            [share_all.rename("all"), share_high.rename("high"), delta.rename("delta")],
            axis=1, join="inner",
        )
        for guid, row in joined.iterrows():
            rows.append(
                {
                    "guid": str(guid),
                    **{
                        axis: (
                            identity.at[str(guid), axis]
                            if axis in identity.columns and str(guid) in identity.index else None
                        )
                        for axis in (labels.CLASS_COLUMN, labels.SUBGROUP_COLUMN)
                    },
                    "band": name,
                    "lag_lo": int(span[0]),
                    "lag_hi": int(span[1]),
                    "attribution_share_all": float(row["all"]),
                    "attribution_share_high": float(row["high"]),
                    "occlusion_delta_nats": float(row["delta"]),
                }
            )
        usable = joined[np.isfinite(joined["all"]) & np.isfinite(joined["delta"])]
        rho = float("nan")
        if len(usable) >= shared_stats.MIN_GROUP_SIZE:
            from scipy import stats as scipy_stats

            rho = float(scipy_stats.spearmanr(usable["all"], usable["delta"]).statistic)
        record["bands"][name] = {
            "available": True,
            "n_recordings": int(len(usable)),
            "spearman_rho_share_vs_delta": rho if np.isfinite(rho) else None,
            "mean_share_all": float(usable["all"].mean()) if len(usable) else None,
            "mean_delta_nats": float(usable["delta"].mean()) if len(usable) else None,
        }
    record["note"] = (
        "descriptive: Spearman's rho between a recording's share of KL attribution inside a "
        "geometry band and the forecast cost of occluding that band. Positive means the lags the "
        "attribution names are the lags the forecast used; near zero means the attribution and "
        "the intervention disagree about where the source mattered"
    )
    return pd.DataFrame(rows, columns=columns), record


def contraction_enrichment(
    population: AnchorPopulation,
    high: np.ndarray,
    per_sample: pd.DataFrame,
    window_s: float,
) -> pd.DataFrame:
    """Per recording: the high-anchor share within the contraction window against outside it.

    Args:
        population: The anchor population.
        high: The high band's membership over the population's anchors.
        per_sample: The horizon-bounded per-sample table, for the recording and cohort of each
            segment.
        window_s: ``eval_config.event_lag_window_s``.

    Returns:
        One row per recording: the two shares, the two anchor counts, their difference and
        whether both arms clear :data:`MIN_ENRICHMENT_ANCHORS`. Empty when the age column was
        never measured.
    """
    columns = [
        "guid", labels.CLASS_COLUMN, labels.SUBGROUP_COLUMN, "n_event_anchors",
        "n_control_anchors", "high_share_event", "high_share_control", "enrichment",
        "reportable",
    ]
    if population.rows.size == 0 or not np.isfinite(population.contraction_age).any():
        return pd.DataFrame(columns=columns)
    event = np.isfinite(population.contraction_age) & (population.contraction_age <= float(window_s))
    guids = np.asarray(per_sample["guid"].astype(str))[population.sample_rows]
    table = pd.DataFrame({"guid": guids, "event": event, "high": high})
    grouped = table.groupby("guid", sort=True)
    n_event = grouped["event"].sum()
    n_total = grouped["event"].size()
    high_event = table[table["event"]].groupby("guid")["high"].mean()
    high_control = table[~table["event"]].groupby("guid")["high"].mean()
    identity = (
        per_sample.drop_duplicates("guid").set_index(per_sample.drop_duplicates("guid")["guid"].astype(str))
        if "guid" in per_sample.columns else pd.DataFrame()
    )
    rows: List[Dict[str, Any]] = []
    for guid in n_total.index:
        n_e = int(n_event.loc[guid])
        n_c = int(n_total.loc[guid] - n_e)
        share_e = float(high_event.get(guid, np.nan))
        share_c = float(high_control.get(guid, np.nan))
        reportable = n_e >= MIN_ENRICHMENT_ANCHORS and n_c >= MIN_ENRICHMENT_ANCHORS
        rows.append(
            {
                "guid": str(guid),
                labels.CLASS_COLUMN: (
                    identity.loc[str(guid), labels.CLASS_COLUMN]
                    if labels.CLASS_COLUMN in identity.columns and str(guid) in identity.index
                    else None
                ),
                labels.SUBGROUP_COLUMN: (
                    identity.loc[str(guid), labels.SUBGROUP_COLUMN]
                    if labels.SUBGROUP_COLUMN in identity.columns and str(guid) in identity.index
                    else None
                ),
                "n_event_anchors": n_e,
                "n_control_anchors": n_c,
                "high_share_event": share_e,
                "high_share_control": share_c,
                "enrichment": share_e - share_c if reportable else float("nan"),
                "reportable": bool(reportable),
            }
        )
    return pd.DataFrame(rows, columns=columns)


def enrichment_summary(table: pd.DataFrame) -> Dict[str, Any]:
    """Median and quartiles of the per-recording enrichment, by class, over reportable rows."""
    summary: Dict[str, Any] = {
        "min_anchors_per_arm": int(MIN_ENRICHMENT_ANCHORS),
        "n_recordings": int(len(table)),
        "n_reportable": int(table["reportable"].sum()) if len(table) else 0,
        "by_class": {},
        "tested": False,
    }
    if not len(table):
        return summary
    usable = table[table["reportable"].astype(bool) & table[labels.CLASS_COLUMN].notna()]
    for group in cohort.ordered_groups(
        sorted({str(value) for value in usable[labels.CLASS_COLUMN]}), labels.CLASS_COLUMN
    ):
        values = np.asarray(
            usable.loc[usable[labels.CLASS_COLUMN].astype(str) == group, "enrichment"],
            dtype=np.float64,
        )
        values = values[np.isfinite(values)]
        summary["by_class"][group] = {
            "n_recordings": int(values.size),
            "median": float(np.median(values)) if values.size else None,
            "q25": float(np.percentile(values, 25)) if values.size else None,
            "q75": float(np.percentile(values, 75)) if values.size else None,
            "positive_fraction": float((values > 0.0).mean()) if values.size else None,
        }
    return summary


# =================================================================================================
# The clocks
# =================================================================================================
def clock_rows(clock: Clock, featured: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Bin the featured table on one clock, applying that clock's population rule first."""
    population: Dict[str, Any] = {"clock": clock.name, "n_segments_before": int(len(featured))}
    frame = featured
    if clock.eligible_only:
        eligibility = cohort.second_stage_eligibility(featured)
        keep = (
            set(eligibility.loc[eligibility["eligible"].astype(bool), "guid"].astype(str))
            if len(eligibility) else set()
        )
        frame = (
            featured[featured["guid"].astype(str).isin(sorted(keep))]
            if "guid" in featured.columns else featured.iloc[:0]
        )
        population["n_recordings_eligible"] = int(len(keep))
        population["eligibility_table"] = "second_stage/second_stage_eligibility.csv"
    binned = clock.binner(frame)
    population["n_segments"] = int(len(binned))
    population["n_windows"] = int(binned[clock.bin_column].nunique()) if len(binned) else 0
    return binned, population


def _class_values(frame: pd.DataFrame, column: str) -> Dict[str, np.ndarray]:
    """One window's rows split into per-class finite vectors, in the canonical severity order."""
    values_by_class: Dict[str, np.ndarray] = {}
    if frame.empty or "group" not in frame.columns or column not in frame.columns:
        return values_by_class
    for group in cohort.ordered_groups(
        sorted(set(frame["group"].astype(str))), labels.CLASS_COLUMN
    ):
        values = np.asarray(frame.loc[frame["group"].astype(str) == group, column], dtype=np.float64)
        values_by_class[group] = values[np.isfinite(values)]
    return values_by_class


def window_samples(
    clock: Clock, per_recording: pd.DataFrame, column: str
) -> Tuple[Dict[int, Dict[str, np.ndarray]], Dict[int, Dict[str, Any]]]:
    """The cells one readout is tested and drawn from -- one function, so the two agree."""
    samples: Dict[int, Dict[str, np.ndarray]] = {}
    meta: Dict[int, Dict[str, Any]] = {}
    if per_recording.empty or clock.bin_column not in getattr(per_recording, "columns", []):
        return samples, meta
    for window in sorted(int(value) for value in per_recording[clock.bin_column].unique()):
        cell = per_recording[per_recording[clock.bin_column] == window]
        values_by_class = _class_values(cell, column)
        samples[window] = values_by_class
        meta[window] = {
            "bin_center_h": float(cell[clock.center_column].iloc[0]),
            "groups_excluded_as_too_small": {
                group: int(values.size)
                for group, values in values_by_class.items()
                if values.size < shared_stats.MIN_GROUP_SIZE
            },
            "min_group_size": shared_stats.MIN_GROUP_SIZE,
        }
    return samples, meta


def analyse_windows(
    clock: Clock, per_recording: pd.DataFrame, column: str, *, alpha: float = DEFAULT_ALPHA
) -> Dict[str, Any]:
    """Test one readout's class trajectories window by window; Holm across the clock's windows."""
    groups = (
        cohort.ordered_groups(sorted(set(per_recording["group"].astype(str))), labels.CLASS_COLUMN)
        if not per_recording.empty and "group" in per_recording.columns else []
    )
    base: Dict[str, Any] = {
        "clock": clock.name,
        "metric_column": column,
        "group_column": labels.CLASS_COLUMN,
        "alpha": float(alpha),
        "bin_width_hours": float(TRAJECTORY_BIN_HOURS),
        "method": METHOD,
    }
    if len(groups) < 2:
        return {
            **base,
            "tested": False,
            "reason": f"fewer than two clinical classes present ({groups or 'none'})",
            "per_window": [],
            "pairwise": {},
        }
    samples, meta = window_samples(clock, per_recording, column)
    testable = {
        window: {
            group: values for group, values in cell.items()
            if values.size >= shared_stats.MIN_GROUP_SIZE
        }
        for window, cell in samples.items()
    }
    outcome = shared_stats.windowed_group_comparisons(testable, meta_by_window=meta, alpha=alpha)
    significant = [record for record in outcome["per_window"] if record["significant"]]
    return {
        **base,
        "tested": True,
        "classes": groups,
        "n_windows": outcome["n_windows"],
        "n_windows_tested": outcome["n_windows_tested"],
        "n_significant_windows": len(significant),
        "significant_bin_centers_h": [record["bin_center_h"] for record in significant],
        "per_window": outcome["per_window"],
        "pairwise": outcome["pairwise"],
    }


def recording_table(
    clock: Clock, binned: pd.DataFrame, identity: pd.DataFrame
) -> pd.DataFrame:
    """One row per (recording, window) on one clock, carrying the recording's subgroup and class.

    The emitted per-recording table. A recording's mean in a window does not depend on which
    cohort axis it is later grouped by, so the per-axis frames stacked wrote every value once per
    axis and named each row by one label only; this writes each row once, with both labels.

    Args:
        clock: The clock whose windows to group on.
        binned: The binned featured table.
        identity: :func:`~teb_vae.lag_attn_cfs.eval.frames.per_recording_labels` of the table.

    Returns:
        ``clock, guid, <labels>, time_bin, bin_center_h`` and :data:`FEATURE_COLUMNS`.
    """
    wide = cohort.per_recording_in_bins(
        binned, FEATURE_COLUMNS, group_column="guid",
        bin_column=clock.bin_column, center_column=clock.center_column,
    )
    if wide.empty:
        return wide
    wide = wide.drop(columns="group").rename(
        columns={clock.bin_column: "time_bin", clock.center_column: "bin_center_h"}
    )
    wide.insert(0, "clock", clock.name)
    missing = [name for name in identity.columns if name not in wide.columns]
    if missing:
        wide = wide.merge(identity[missing], left_on="guid", right_index=True, how="left")
    keys = ["clock", "guid", *identity.columns, "time_bin", "bin_center_h"]
    return wide[keys + [column for column in wide.columns if column not in keys]]


def narrow(frame: pd.DataFrame, column: str, bin_column: str, center_column: str) -> pd.DataFrame:
    """The columns :func:`~teb_vae.lag_attn_cfs.eval.cohort.trajectory_rows` reads, and no more.

    Handed a frame carrying every feature, that reduction copies the whole width on its finite-row
    filter and on every cell of its groupby -- once per summarised column, so a table as wide as
    :data:`FEATURE_COLUMNS` cost the square of its width. The same rows come out either way.
    """
    keep = [
        name for name in ("group", bin_column, center_column, "guid", "n_segments", column)
        if name in frame.columns
    ]
    return frame[keep]


def lag_columns(n_lags: int) -> List[int]:
    """The integer column labels a per-lag matrix is laid out under inside a frame."""
    return list(range(int(n_lags)))


def recording_profiles(
    clock: Clock, binned: pd.DataFrame, matrix: Optional[np.ndarray], n_lags: int
) -> pd.DataFrame:
    """Average a per-segment profile within each recording, inside each window of one clock.

    The aggregation chain's middle step, and the reason it is a function of its own: two readouts
    are built from it -- the per-cell field :func:`window_profiles` draws, and the per-recording
    histogram whose shape features are compared -- and a second copy of this groupby is a second
    definition of what a recording's profile in a window *is*.

    Args:
        clock: The clock whose window and centre columns the frame is binned on.
        binned: The featured per-sample table after that clock's binner.
        matrix: The $(n_{\\mathrm{segments}}, L)$ restricted profiles, in the per-sample row order
            :data:`ROW_COLUMN` indexes; ``None`` where the source is absent from the sidecar.
        n_lags: The lag axis width.

    Returns:
        One row per ``(group, window, centre, guid)`` with the $L$ lag columns labelled $0 \\ldots
        L-1$. Empty with those columns present when there is nothing usable -- an absent source, a
        matrix of another width, or a table carrying no class label.
    """
    columns = lag_columns(n_lags)
    empty = pd.DataFrame(columns=["group", "window", "centre", "guid", *columns])
    if matrix is None:
        return empty
    values = np.asarray(matrix, dtype=np.float64)
    needed = {labels.CLASS_COLUMN, "guid", clock.bin_column, clock.center_column, ROW_COLUMN}
    if binned.empty or values.ndim != 2 or values.shape[1] != int(n_lags) or not needed <= set(binned.columns):
        return empty
    frame = binned[binned[labels.CLASS_COLUMN].notna()]
    if frame.empty:
        return empty
    positions = np.asarray(frame[ROW_COLUMN], dtype=np.int64)
    table = pd.DataFrame(values[positions], columns=columns)
    table["group"] = [str(value) for value in frame[labels.CLASS_COLUMN]]
    table["window"] = [int(value) for value in frame[clock.bin_column]]
    table["centre"] = [float(value) for value in frame[clock.center_column]]
    table["guid"] = list(frame["guid"].astype(str))
    # The centre joins the keys rather than being carried separately: it is a function of the
    # window, so it does not change the partition, and grouping on it keeps it on every row --
    # which is what ``cohort.per_recording_in_bins`` does with the same two columns.
    return (
        table.groupby(["group", "window", "centre", "guid"], sort=True)[columns].mean().reset_index()
    )


def window_profiles(
    clock: Clock, binned: pd.DataFrame, matrix: Optional[np.ndarray], n_lags: int
) -> Tuple[List[int], List[float], List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]]]:
    """Average a per-segment profile within each recording, then within each (class, window).

    Returns:
        ``(windows, centres, fields)`` with one ``(group, mean, share, counts, n_recordings)`` per
        class in the canonical order -- the last being the cohort's distinct recordings over the
        whole axis -- every class on the same window axis with NaN where it has no recording.
    """
    recordings = recording_profiles(clock, binned, matrix, n_lags)
    if recordings.empty:
        return [], [], []
    columns = lag_columns(n_lags)
    per_cell = recordings.groupby(["group", "window"], sort=True)[columns].mean()
    counted = (
        recordings[columns].notna().any(axis=1)
        .groupby([recordings["group"], recordings["window"]], sort=True).sum()
    )
    # Every window between the first and the last, so an empty interior window is a blank
    # column rather than a shift of every later column onto the wrong hour.
    lowest, highest = int(recordings["window"].min()), int(recordings["window"].max())
    windows = list(range(lowest, highest + 1))
    centres = [(window + 0.5) * float(TRAJECTORY_BIN_HOURS) for window in windows]
    fields: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]] = []
    for group in cohort.ordered_groups(sorted(set(recordings["group"])), labels.CLASS_COLUMN):
        mean = np.full((int(n_lags), len(windows)), np.nan)
        counts = np.zeros(len(windows), dtype=np.int64)
        for index, window in enumerate(windows):
            if (group, window) in per_cell.index:
                mean[:, index] = np.asarray(per_cell.loc[(group, window)], dtype=np.float64)
                counts[index] = int(counted.loc[(group, window)])
        totals = np.nansum(mean, axis=0)
        share = np.divide(
            mean, np.where(totals > 0.0, totals, np.nan)[None, :],
            out=np.full_like(mean, np.nan), where=np.isfinite(mean),
        )
        fields.append(
            (
                group, mean, share, counts,
                int(recordings.loc[recordings["group"] == group, "guid"].nunique()),
            )
        )
    return windows, centres, fields


def profile_frame(
    clock: Clock,
    band_key: str,
    windows: Sequence[int],
    centres: Sequence[float],
    fields: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]],
    seconds: np.ndarray,
) -> pd.DataFrame:
    """Lay the per-cell mean restricted profiles out long-form: one row per (class, window, lag)."""
    rows: List[Dict[str, Any]] = []
    for group, mean, share, counts, _ in fields:
        for index, window in enumerate(windows):
            for lag in range(int(seconds.size)):
                rows.append(
                    {
                        "clock": clock.name,
                        "band": band_key,
                        "group_column": labels.CLASS_COLUMN,
                        "group": group,
                        "time_bin": int(window),
                        "bin_center_h": float(centres[index]),
                        "n_recordings": int(counts[index]),
                        "lag_step": int(lag),
                        "compensated_seconds": float(seconds[lag]),
                        "mean_nats": float(mean[lag, index]),
                        "share": float(share[lag, index]),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "clock", "band", "group_column", "group", "time_bin", "bin_center_h", "n_recordings",
            "lag_step", "compensated_seconds", "mean_nats", "share",
        ],
    )


# =================================================================================================
# The lag distribution of the selection, and how far apart two of them are
# =================================================================================================
def _cell_mean(rows: np.ndarray) -> np.ndarray:
    """Mean a stack of per-lag rows down to one, ignoring bins no row measured.

    A lag every recording of a cell left unmeasured stays ``NaN`` rather than becoming zero, which
    is the convention every per-lag function in this pipeline holds and the reason the mean is
    ``nanmean``. NumPy warns rather than raising on such a column, and the warning is suppressed
    because the column is a legitimate outcome here, not a defect -- the same handling
    ``figures.ribbon_plot`` gives the identical case.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(rows, axis=0)


def _cell_quantile(rows: np.ndarray, quantile: float) -> np.ndarray:
    """One quantile of a stack of per-lag rows, bin by bin, on the same convention as :func:`_cell_mean`."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanquantile(rows, quantile, axis=0)


@dataclass(frozen=True)
class HistogramCells:
    r"""The pooled lag distributions of one (clock, band, source), by class and by window.

    Attributes:
        groups: The classes present, worst first -- :func:`~teb_vae.lag_attn_cfs.eval.cohort.
            ordered_groups`' order, which is also what orients every pair the distance table names.
        windows: Every window index present, ascending.
        centres: Window index to its centre in hours on this clock.
        cell: ``(group, window)`` to the mean of that cell's per-recording distributions.
        cell_counts: ``(group, window)`` to how many recordings that mean is over.
        pooled: Group to its distribution pooled over every window, which is what each of its
            windows is compared against.
        pooled_counts: Group to its distinct recordings over the whole axis.
    """

    groups: List[str]
    windows: List[int]
    centres: Dict[int, float]
    cell: Dict[Tuple[str, int], np.ndarray]
    cell_counts: Dict[Tuple[str, int], int]
    pooled: Dict[str, np.ndarray]
    pooled_counts: Dict[str, int]


def recording_densities(
    clock: Clock, binned: pd.DataFrame, matrix: Optional[np.ndarray], n_lags: int
) -> pd.DataFrame:
    r"""Each recording's own lag **distribution** in each window: normalised, then compared.

    :func:`recording_profiles` averages the selected anchors' lag map within a recording; this
    normalises that average so each recording contributes a distribution summing to one over the
    lags rather than a magnitude.

    **The normalisation order is the whole point and it differs deliberately from
    ``lag_high_kl_profile.csv``.** That table's ``share`` column normalises the (class, window) mean
    *after* averaging, so a recording carrying ten times the coupling of its neighbours moves the
    cell ten times as far. Here each recording is normalised *before* the average, so every
    recording of a cell counts once -- which is what makes the histogram, and the per-recording
    shape features compared across classes, describe the same object. Both tables ship, and neither
    is a re-derivation of the other: one says where a cohort's *coupling mass* sits, the other what
    a *typical recording* of it looks like.

    Args:
        clock: The clock the table is binned on.
        binned: The featured per-sample table after that clock's binner.
        matrix: The restricted profiles for one band and one source, or ``None``.
        n_lags: The lag axis width.

    Returns:
        :func:`recording_profiles`' frame with the lag columns replaced by their normalised form.
        A recording with no selected anchor in a window stays all-``NaN`` rather than becoming a
        uniform row.
    """
    recordings = recording_profiles(clock, binned, matrix, n_lags)
    if recordings.empty:
        return recordings
    columns = lag_columns(n_lags)
    densities = recordings.copy()
    densities[columns] = normalise(recordings[columns].to_numpy(dtype=np.float64))
    return densities


def histogram_cells(densities: pd.DataFrame, n_lags: int) -> HistogramCells:
    """Pool the per-recording distributions into the cells the figure draws and the table compares.

    Args:
        densities: :func:`recording_densities`' frame.
        n_lags: The lag axis width.

    Returns:
        The cells. Empty throughout when nothing is usable; a cell whose every recording is
        ``NaN`` is absent rather than present and blank, so a consumer meets "no cell here" rather
        than a row of zeros.
    """
    columns = lag_columns(n_lags)
    if densities.empty:
        return HistogramCells([], [], {}, {}, {}, {}, {})
    groups = cohort.ordered_groups(sorted(set(densities["group"])), labels.CLASS_COLUMN)
    windows = sorted({int(value) for value in densities["window"]})
    centres = {
        int(window): float(centre)
        for window, centre in zip(densities["window"], densities["centre"])
    }
    cell: Dict[Tuple[str, int], np.ndarray] = {}
    cell_counts: Dict[Tuple[str, int], int] = {}
    for (group, window), block in densities.groupby(["group", "window"], sort=True):
        rows = block[columns].to_numpy(dtype=np.float64)
        usable = np.isfinite(rows).any(axis=1)
        if not usable.any():
            continue
        cell[(str(group), int(window))] = _cell_mean(rows[usable])
        # One row per recording by construction, so the usable count *is* the recording count.
        cell_counts[(str(group), int(window))] = int(usable.sum())
    pooled: Dict[str, np.ndarray] = {}
    pooled_counts: Dict[str, int] = {}
    for group, block in densities.groupby("group", sort=True):
        rows = block[columns].to_numpy(dtype=np.float64)
        usable = np.isfinite(rows).any(axis=1)
        if not usable.any():
            continue
        pooled[str(group)] = _cell_mean(rows[usable])
        # Distinct recordings rather than rows: a recording appearing in six windows is one
        # delivery, and summing the per-window counts would report six.
        pooled_counts[str(group)] = int(np.unique(block["guid"].to_numpy()[usable]).size)
    return HistogramCells(groups, windows, centres, cell, cell_counts, pooled, pooled_counts)


@dataclass
class CohortDensities:
    """The lag distributions of one (band, source) pooled over the whole population, by cohort.

    Attributes:
        groups: The cohorts present on the axis, in the canonical order.
        cell: Cohort to the mean of its recordings' distributions over the lags.
        counts: Cohort to how many recordings that mean is over.
    """

    groups: List[str]
    cell: Dict[str, np.ndarray]
    counts: Dict[str, int]


def cohort_densities(
    featured: pd.DataFrame, matrix: Optional[np.ndarray], n_lags: int, group_column: str
) -> CohortDensities:
    r"""Pool each recording's lag distribution over its **whole** evaluated span, then by cohort.

    The clock pages bin a recording into windows before pooling; this does not. Each recording's
    selected-anchor profile is averaged over every one of its segments, normalised once into a
    distribution over the lags, and the cohort mean is taken over recordings -- the same
    normalise-then-average order the windowed cells use, so a cohort curve here is what a typical
    recording of that cohort looks like and every recording counts once.

    Args:
        featured: The featured per-sample table, carrying :data:`ROW_COLUMN`.
        matrix: The $(n_{\mathrm{segments}}, L)$ restricted profiles in per-sample row order, or
            ``None`` where the source is absent from the sidecar.
        n_lags: The lag axis width.
        group_column: The cohort axis, ``labels.CLASS_COLUMN`` or ``labels.SUBGROUP_COLUMN``.

    Returns:
        The cohort distributions. Empty throughout when nothing is usable.
    """
    empty = CohortDensities([], {}, {})
    if matrix is None:
        return empty
    values = np.asarray(matrix, dtype=np.float64)
    needed = {group_column, "guid", ROW_COLUMN}
    if (
        featured.empty or values.ndim != 2 or values.shape[1] != int(n_lags)
        or not needed <= set(featured.columns)
    ):
        return empty
    frame = featured[featured[group_column].notna()]
    if frame.empty:
        return empty
    columns = lag_columns(n_lags)
    table = pd.DataFrame(values[np.asarray(frame[ROW_COLUMN], dtype=np.int64)], columns=columns)
    table["group"] = [str(value) for value in frame[group_column]]
    table["guid"] = list(frame["guid"].astype(str))
    per_recording = table.groupby(["group", "guid"], sort=True)[columns].mean().reset_index()
    per_recording[columns] = normalise(per_recording[columns].to_numpy(dtype=np.float64))
    cell: Dict[str, np.ndarray] = {}
    counts: Dict[str, int] = {}
    for group, block in per_recording.groupby("group", sort=True):
        rows = block[columns].to_numpy(dtype=np.float64)
        usable = np.isfinite(rows).any(axis=1)
        if not usable.any():
            continue
        cell[str(group)] = _cell_mean(rows[usable])
        counts[str(group)] = int(usable.sum())
    groups = cohort.ordered_groups(sorted(cell), group_column)
    return CohortDensities(groups, cell, counts)


def cohort_histogram_frame(
    band_key: str, source_key: str, group_column: str, densities: CohortDensities,
    seconds: np.ndarray,
) -> pd.DataFrame:
    """Lay the population-pooled cohort distributions out long-form: one row per (cohort, lag).

    Args:
        band_key: The selection band.
        source_key: ``"attn"`` or ``"kl"``.
        group_column: The cohort axis the rows are cut on.
        densities: :func:`cohort_densities`' result.
        seconds: The compensated lag axis.

    Returns:
        The table, with :data:`COHORT_HISTOGRAM_COLUMNS`.
    """
    rows: List[Dict[str, Any]] = []
    for group in densities.groups:
        density = densities.cell[group]
        for lag in range(int(seconds.size)):
            rows.append(
                {
                    "band": band_key,
                    "source": source_key,
                    "group_column": group_column,
                    "group": group,
                    "n_recordings": int(densities.counts.get(group, 0)),
                    "lag_step": int(lag),
                    "compensated_seconds": float(seconds[lag]),
                    "density": float(density[lag]),
                }
            )
    return pd.DataFrame(rows, columns=list(COHORT_HISTOGRAM_COLUMNS))


def histogram_frame(
    clock: Clock,
    band_key: str,
    source_key: str,
    densities: pd.DataFrame,
    seconds: np.ndarray,
) -> pd.DataFrame:
    """Lay the per-cell lag distributions out long-form: one row per (class, window, lag).

    Args:
        clock: The clock, named on every row.
        band_key: The selection band.
        source_key: ``"attn"`` or ``"kl"``.
        densities: :func:`recording_densities`' frame.
        seconds: The compensated lag axis.

    Returns:
        The table, carrying the cell mean and the inter-quartile range **over recordings** at each
        lag -- quartiles rather than a standard deviation, matching every other cell summary in
        this package, because these distributions are skewed.
    """
    n_lags = int(seconds.size)
    columns = lag_columns(n_lags)
    rows: List[Dict[str, Any]] = []
    if not densities.empty:
        for (group, window, centre), block in densities.groupby(
            ["group", "window", "centre"], sort=True
        ):
            values = block[columns].to_numpy(dtype=np.float64)
            usable = np.isfinite(values).any(axis=1)
            if not usable.any():
                continue
            used = values[usable]
            mean = _cell_mean(used)
            low = _cell_quantile(used, 0.25)
            high = _cell_quantile(used, 0.75)
            for lag in range(n_lags):
                rows.append(
                    {
                        "clock": clock.name,
                        "band": band_key,
                        "source": source_key,
                        "group_column": labels.CLASS_COLUMN,
                        "group": str(group),
                        "time_bin": int(window),
                        "bin_center_h": float(centre),
                        "n_recordings": int(usable.sum()),
                        "lag_step": int(lag),
                        "compensated_seconds": float(seconds[lag]),
                        "density": float(mean[lag]),
                        "density_q25": float(low[lag]),
                        "density_q75": float(high[lag]),
                    }
                )
    return pd.DataFrame(rows, columns=list(HISTOGRAM_COLUMNS))


def histogram_feature_frame(
    densities: pd.DataFrame, seconds: np.ndarray
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Reduce each recording's own histogram to the shared shape vocabulary.

    The features are taken of the **per-recording histogram**, not of each segment's profile with
    the resulting scalars then averaged. The two are different numbers -- the mean of a centroid is
    not the centroid of the mean -- and this is the one that describes the object the figure draws.
    The per-segment reduction remains on the ``<band>_lag_<statistic>_<source>`` columns, unchanged.

    Args:
        densities: :func:`recording_densities`' frame.
        seconds: The compensated lag axis.

    Returns:
        ``(frame, census)`` -- the frame's key columns plus :data:`HISTOGRAM_FEATURE_COLUMNS`, and
        the reducer's own census of how many rows carried usable mass.
    """
    columns = lag_columns(int(seconds.size))
    keys = ["group", "window", "centre", "guid"]
    if densities.empty:
        return (
            pd.DataFrame(columns=[*keys, *HISTOGRAM_FEATURE_COLUMNS]),
            {"n_rows": 0, "n_usable": 0, "n_empty": 0, "n_negative": 0},
        )
    statistics, census = profile_statistics(
        densities[columns].to_numpy(dtype=np.float64), seconds
    )
    frame = densities[keys].copy()
    for statistic in HISTOGRAM_STATISTICS:
        frame[histogram_feature_column(statistic)] = statistics[statistic]
    return frame, census


def histogram_feature_rows(
    clock: Clock, band_key: str, source_key: str, features: pd.DataFrame
) -> List[Dict[str, Any]]:
    """Summarise every histogram feature within each (class, window) cell, over its recordings.

    Reuses :func:`~teb_vae.lag_attn_cfs.eval.cohort.trajectory_rows` rather than restating its
    arithmetic, so the shape of this table -- the recording count, the cohort's distinct-delivery
    total, the mean and the quartiles -- is the shape of every other trajectory table in the run.

    Args:
        clock: The clock, named on every row.
        band_key: The selection band.
        source_key: ``"attn"`` or ``"kl"``.
        features: :func:`histogram_feature_frame`'s frame.

    Returns:
        One row per (feature, class, window) cell that carries at least one finite value.
    """
    rows: List[Dict[str, Any]] = []
    for statistic in HISTOGRAM_STATISTICS:
        column = histogram_feature_column(statistic)
        for row in cohort.trajectory_rows(
            narrow(features, column, "window", "centre"), column, metric=column,
            bin_column="window", center_column="centre",
        ):
            rows.append(
                {
                    "clock": clock.name,
                    "band": band_key,
                    "source": source_key,
                    "group_column": labels.CLASS_COLUMN,
                    **row,
                }
            )
    return rows


def clock_features(clock: Clock, features: pd.DataFrame) -> pd.DataFrame:
    """Key the per-recording histogram features by the clock's own window columns.

    :func:`histogram_feature_frame` keys its rows ``window`` / ``centre`` because it serves both
    clocks from one frame; the per-window machinery every tested readout goes through --
    :func:`window_samples`, :func:`analyse_windows` and the shared page builder -- reads a clock's
    own ``bin_column`` and ``center_column``. Renaming is what lets the histogram features be
    tested and drawn by the *same* functions as the two shipped readouts rather than by a copy.

    Args:
        clock: The clock whose column names the frame should carry.
        features: :func:`histogram_feature_frame`'s frame.

    Returns:
        The same frame with the two key columns renamed.
    """
    return features.rename(columns={"window": clock.bin_column, "centre": clock.center_column})


def forward_hours(clock: Clock, centres: np.ndarray) -> np.ndarray:
    """Window centres as a coordinate that **increases as labour progresses** on either clock.

    The delivery clock counts hours *before* delivery, so its centres run backwards in time; the
    second-stage clock is signed through its onset and runs forwards. A slope fitted against the
    raw centre would therefore carry opposite signs for the same physiological drift on the two
    clocks, and a reader comparing the two drift tables would read one of them backwards. Negating
    the inverted clock's centres gives both tables one convention: **positive means the feature
    rises as delivery approaches**.

    Args:
        clock: The clock the centres are on.
        centres: Window centres in hours, as the clock reports them.

    Returns:
        The forward-time coordinate, in hours.
    """
    values = np.asarray(centres, dtype=np.float64)
    return -values if clock.inverted else values


def recording_drift(
    clock: Clock,
    band_key: str,
    source_key: str,
    features: pd.DataFrame,
    column: str,
    *,
    min_windows: int = MIN_DRIFT_WINDOWS,
) -> pd.DataFrame:
    r"""Fit each recording's own drift of one histogram feature along the clock.

    The per-window class tests compare *different* recordings in every window -- a cohort thins
    toward the edge of the axis and the recordings present at $1$ h are not the recordings present
    at $6$ h -- so a trajectory of cell medians can move because the population changed rather
    than because any recording's lag structure did. The drift is the within-recording reading that
    the between-recording one cannot give: for each recording scored in at least ``min_windows``
    windows, the least-squares slope

    $$\hat\beta = \frac{\sum_w (t_w - \bar t)(v_w - \bar v)}{\sum_w (t_w - \bar t)^2}$$

    of the feature $v_w$ against the forward-time coordinate $t_w$ of :func:`forward_hours`, in the
    feature's own unit per hour, beside the plain difference between its last and first scored
    window. Both are one number per recording, so the tests run on them are over recordings.

    Args:
        clock: The clock the features are binned on.
        band_key: The selection band, stamped on every row.
        source_key: ``"attn"`` or ``"kl"``, stamped on every row.
        features: :func:`clock_features`' frame -- one row per (class, window, recording).
        column: The feature column to fit.
        min_windows: Fewest finite windows a recording needs to be fitted.

    Returns:
        One row per fitted recording, in :data:`HISTOGRAM_DRIFT_COLUMNS` order. Empty with those
        columns when the frame is empty, the column is absent, or no recording spans enough
        windows. A recording whose scored windows all share one centre cannot carry a slope and is
        skipped rather than reported as zero.
    """
    empty = pd.DataFrame(columns=list(HISTOGRAM_DRIFT_COLUMNS))
    needed = {"group", "guid", clock.center_column, column}
    if features.empty or not needed <= set(features.columns):
        return empty
    rows: List[Dict[str, Any]] = []
    for (group, guid), block in features.groupby(["group", "guid"], sort=True):
        values = np.asarray(block[column], dtype=np.float64)
        centres = np.asarray(block[clock.center_column], dtype=np.float64)
        finite = np.isfinite(values) & np.isfinite(centres)
        if int(finite.sum()) < int(min_windows):
            continue
        forward = forward_hours(clock, centres[finite])
        order = np.argsort(forward, kind="stable")
        forward, fitted, raw = forward[order], values[finite][order], centres[finite][order]
        span = float(forward[-1] - forward[0])
        if span <= 0.0:
            continue
        centred = forward - forward.mean()
        slope = float(np.dot(centred, fitted - fitted.mean()) / np.dot(centred, centred))
        rows.append(
            {
                "clock": clock.name,
                "band": band_key,
                "source": source_key,
                "group_column": labels.CLASS_COLUMN,
                "metric": column,
                "group": str(group),
                "guid": str(guid),
                "n_windows": int(finite.sum()),
                "span_h": span,
                # The clock's own centres, so a reader can find the two windows on every other
                # table; ``first`` is the earliest in labour, whichever way the clock counts.
                "first_h": float(raw[0]),
                "last_h": float(raw[-1]),
                "value_first": float(fitted[0]),
                "value_last": float(fitted[-1]),
                "delta_last_minus_first": float(fitted[-1] - fitted[0]),
                "slope_per_h": slope,
            }
        )
    return pd.DataFrame(rows, columns=list(HISTOGRAM_DRIFT_COLUMNS))


def _wilcoxon_against_zero(values: np.ndarray) -> Dict[str, Any]:
    """One class's drift against no drift: a Wilcoxon signed-rank test of the slopes against zero.

    A one-sample form of the paired test the usefulness block runs: each recording's slope is its
    own paired difference between later and earlier labour, so the test asks whether the class as a
    whole drifts, with the between-recording variance removed the same way.

    Returns:
        ``statistic`` and ``p_value``, ``NaN`` with a ``note`` when fewer than
        ``shared_stats.MIN_GROUP_SIZE`` finite slopes are available or every slope is exactly zero,
        which SciPy rejects because the signed ranks then carry nothing.
    """
    finite = values[np.isfinite(values)]
    record: Dict[str, Any] = {
        "test": "wilcoxon-signed-rank-vs-zero",
        "n": int(finite.size),
        "statistic": float("nan"),
        "p_value": float("nan"),
    }
    if finite.size < int(shared_stats.MIN_GROUP_SIZE):
        record["note"] = f"fewer than {shared_stats.MIN_GROUP_SIZE} fitted recordings"
        return record
    if not (finite != 0.0).any():
        record["note"] = "every slope is exactly zero, so the signed ranks carry nothing"
        return record
    from scipy import stats

    statistic, p_value = stats.wilcoxon(finite)
    record.update({"statistic": float(statistic), "p_value": float(p_value)})
    return record


def analyse_drift(
    clock: Clock,
    band_key: str,
    source_key: str,
    drifts: Dict[str, pd.DataFrame],
    *,
    alpha: float = DEFAULT_ALPHA,
) -> Dict[str, Any]:
    r"""Test the within-recording drifts: each class against zero, and the classes against each other.

    Two questions, two Holm families, both spanning the tested features of one clock:

    * **Does a class drift at all?** Per (feature, class), :func:`_wilcoxon_against_zero` on the
      recordings' slopes. One family of (features $\times$ classes) tests.
    * **Do the classes drift differently?** Per feature, Kruskal--Wallis across the classes' slopes,
      one family of (features) tests, and pairwise Mann--Whitney with Cliff's delta on the
      survivors only -- oriented worst class first, as every pairwise table here is.

    Holm runs across the features rather than across the clocks because the two clocks score two
    populations and their drift tables are read separately, which is the same reason the per-window
    families are per clock.

    Args:
        clock: The clock, named on the record.
        band_key: The selection band.
        source_key: ``"attn"`` or ``"kl"``.
        drifts: Feature column to :func:`recording_drift`'s frame.
        alpha: Family-wise error rate for both corrections.

    Returns:
        ``per_class`` (one record per feature and class), ``omnibus`` (one per feature),
        ``pairwise`` (feature to its surviving comparisons) and the counts, beside the keys that
        name the family.
    """
    per_class: List[Dict[str, Any]] = []
    omnibus: List[Dict[str, Any]] = []
    usable_by_metric: Dict[str, Dict[str, np.ndarray]] = {}
    for metric, table in drifts.items():
        by_class: Dict[str, np.ndarray] = {}
        if len(table):
            groups = cohort.ordered_groups(
                sorted(set(table["group"].astype(str))), labels.CLASS_COLUMN
            )
            for group in groups:
                slopes = np.asarray(
                    table.loc[table["group"].astype(str) == group, "slope_per_h"],
                    dtype=np.float64,
                )
                by_class[group] = slopes[np.isfinite(slopes)]
        for group, slopes in by_class.items():
            quartiles = (
                np.percentile(slopes, [25, 50, 75]) if slopes.size else np.full(3, np.nan)
            )
            per_class.append(
                {
                    "metric": metric,
                    "group": group,
                    "q25_slope_per_h": float(quartiles[0]),
                    "median_slope_per_h": float(quartiles[1]),
                    "q75_slope_per_h": float(quartiles[2]),
                    **_wilcoxon_against_zero(slopes),
                }
            )
        usable = {
            group: slopes for group, slopes in by_class.items()
            if slopes.size >= int(shared_stats.MIN_GROUP_SIZE)
        }
        usable_by_metric[metric] = usable
        if len(usable) >= 2:
            omnibus.append({"metric": metric, **shared_stats.kruskal_across_groups(usable)})
        else:
            omnibus.append(
                {
                    "metric": metric,
                    "test": "kruskal-wallis",
                    "n_groups": len(usable),
                    "n_per_group": {group: int(v.size) for group, v in usable.items()},
                    "statistic": float("nan"),
                    "p_value": float("nan"),
                    "note": shared_stats.TOO_FEW_GROUPS_NOTE,
                }
            )
    # Holm, each family across everything it holds; a non-finite p passes through unchanged and
    # consumes no rank, which is how the shared adjuster treats an untestable member.
    for family in (per_class, omnibus):
        adjusted = shared_stats.holm_adjust([record["p_value"] for record in family])
        for record, p_holm in zip(family, adjusted):
            record["p_holm"] = float(p_holm)
            record["alpha"] = float(alpha)
            record["significant"] = bool(np.isfinite(p_holm) and p_holm < alpha)
    pairwise = {
        record["metric"]: shared_stats.pairwise_comparisons(usable_by_metric[record["metric"]])
        for record in omnibus
        if record["significant"]
    }
    return {
        "clock": clock.name,
        "band": band_key,
        "source": source_key,
        "group_column": labels.CLASS_COLUMN,
        "alpha": float(alpha),
        "min_windows": int(MIN_DRIFT_WINDOWS),
        "forward_time": (
            "slopes are per hour of forward labour time, so positive means the feature rises as "
            "delivery approaches on both clocks"
        ),
        "n_features": len(drifts),
        "n_classes_drifting": sum(1 for record in per_class if record["significant"]),
        "n_features_differing": sum(1 for record in omnibus if record["significant"]),
        "per_class": per_class,
        "omnibus": omnibus,
        "pairwise": pairwise,
    }


def drift_summary_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Flatten the drift records into one table: class rows, omnibus rows and surviving pairs."""
    rows: List[Dict[str, Any]] = []
    for record in records:
        base = {
            "clock": record["clock"],
            "band": record["band"],
            "source": record["source"],
            "group_column": record["group_column"],
        }
        for item in record["per_class"]:
            rows.append(
                {
                    **base,
                    "metric": item["metric"],
                    "row_kind": "class_vs_zero",
                    "group": item["group"],
                    "n": item["n"],
                    "median_slope_per_h": item["median_slope_per_h"],
                    "q25_slope_per_h": item["q25_slope_per_h"],
                    "q75_slope_per_h": item["q75_slope_per_h"],
                    "test": item["test"],
                    "statistic": item["statistic"],
                    "p_value": item["p_value"],
                    "p_holm": item["p_holm"],
                    "significant": item["significant"],
                    "note": item.get("note", ""),
                }
            )
        for item in record["omnibus"]:
            rows.append(
                {
                    **base,
                    "metric": item["metric"],
                    "row_kind": "across_classes",
                    "n": sum((item.get("n_per_group") or {}).values()),
                    "test": item.get("test"),
                    "statistic": item.get("statistic"),
                    "p_value": item.get("p_value"),
                    "p_holm": item["p_holm"],
                    "significant": item["significant"],
                    "note": item.get("note", ""),
                }
            )
        for metric, comparisons in record["pairwise"].items():
            for item in comparisons:
                rows.append(
                    {
                        **base,
                        "metric": metric,
                        "row_kind": "class_pair",
                        "left": item["left"],
                        "right": item["right"],
                        "n": int(item["n_left"]) + int(item["n_right"]),
                        "test": item["test"],
                        "statistic": item.get("u_statistic"),
                        "p_value": item["p_value"],
                        "cliffs_delta": item["cliffs_delta"],
                        "magnitude": item["magnitude"],
                        "note": item.get("note", ""),
                    }
                )
    return pd.DataFrame(rows, columns=list(HISTOGRAM_DRIFT_SUMMARY_COLUMNS))


def _tagged_frame(
    builder: Callable[[Sequence[Dict[str, Any]]], pd.DataFrame],
    records: Sequence[Dict[str, Any]],
) -> pd.DataFrame:
    """Flatten histogram significance records through a shared builder, adding band and source.

    The shipped :func:`significance_frame` and :func:`pairwise_frame` know nothing of a band or a
    source because the readouts they serve are named by column; the histogram families are long
    form on both, so the two keys are stamped per record and put first.
    """
    tables = [
        builder([record]).assign(band=record["band"], source=record["source"])
        for record in records
    ]
    frame = _concat_tables(tables, [*builder([]).columns, "band", "source"])
    ordered = ["clock", "band", "source", *[c for c in frame.columns if c not in ("clock", "band", "source")]]
    return frame[ordered]


#: What a comparison reports when it could not be made. Explicit rather than an omitted row, so a
#: reader meets the pair and its counts and can see *why* there is no number.
_BLANK_DISTANCE: Dict[str, float] = {
    "jensen_shannon": float("nan"),
    "wasserstein_s": float("nan"),
    "centroid_delta_s": float("nan"),
}


def _concat_tables(tables: Sequence[pd.DataFrame], columns: Sequence[str]) -> pd.DataFrame:
    """Concatenate the non-empty frames of a list, or return the empty table with its schema.

    An empty frame is dropped rather than concatenated, which is what pandas asks for: an all-NA
    entry is currently excluded from the result's dtype resolution and a future version will let it
    participate. The schema is preserved either way, so a run where one source was absent writes a
    table a reader can open rather than a headerless file.
    """
    usable = [table for table in tables if len(table)]
    return (
        pd.concat(usable, ignore_index=True) if usable else pd.DataFrame(columns=list(columns))
    )


def distance_frame(
    clock: Clock,
    band_key: str,
    source_key: str,
    cells: HistogramCells,
    seconds: np.ndarray,
) -> pd.DataFrame:
    r"""How far apart the lag distributions are: across classes, and across the clock.

    Two comparisons, and they answer the two halves of the question this analysis was extended for:

    * :data:`CLASS_PAIR_COMPARISON` -- every class pair within a window, oriented worst first, so a
      positive ``centroid_delta_s`` means the more severe class sits at the longer lag. The same
      orientation Cliff's delta carries everywhere else in this package.
    * :data:`WINDOW_DRIFT_COMPARISON` -- each window of a class against that class's own
      distribution pooled over every window, so the column reads as how far this window departs
      from that cohort's overall lag structure.

    Both are **descriptive and carry no $p$-value**. A distance between two estimated histograms is
    positive almost surely even when the two populations coincide, so a value here is a
    description of two cells rather than evidence that they differ; the recording counts travel on
    every row for exactly that reason.

    Args:
        clock: The clock, named on every row.
        band_key: The selection band.
        source_key: ``"attn"`` or ``"kl"``.
        cells: :func:`histogram_cells`' pooled cells.
        seconds: The compensated lag axis.

    Returns:
        The table. A comparison either of whose cells holds fewer than
        ``shared_stats.MIN_GROUP_SIZE`` recordings is emitted with its counts and ``NaN`` distances
        -- the same floor every other cell-level statement in this pipeline is held to.
    """
    minimum = int(shared_stats.MIN_GROUP_SIZE)
    rows: List[Dict[str, Any]] = []
    base = {
        "clock": clock.name,
        "band": band_key,
        "source": source_key,
        "group_column": labels.CLASS_COLUMN,
    }
    for window in cells.windows:
        centre = cells.centres.get(window, float("nan"))
        for index, left in enumerate(cells.groups):
            for right in cells.groups[index + 1:]:
                left_cell = cells.cell.get((left, window))
                right_cell = cells.cell.get((right, window))
                if left_cell is None or right_cell is None:
                    continue
                n_left = cells.cell_counts.get((left, window), 0)
                n_right = cells.cell_counts.get((right, window), 0)
                measured = min(n_left, n_right) >= minimum
                rows.append(
                    {
                        **base,
                        "comparison": CLASS_PAIR_COMPARISON,
                        "group_left": left,
                        "group_right": right,
                        "time_bin_left": float(window),
                        "time_bin_right": float(window),
                        "bin_center_h_left": float(centre),
                        "bin_center_h_right": float(centre),
                        "n_left": n_left,
                        "n_right": n_right,
                        **(
                            cell_distances(left_cell, right_cell, seconds)
                            if measured else _BLANK_DISTANCE
                        ),
                    }
                )
    for group in cells.groups:
        reference = cells.pooled.get(group)
        if reference is None:
            continue
        for window in cells.windows:
            cell = cells.cell.get((group, window))
            if cell is None:
                continue
            count = cells.cell_counts.get((group, window), 0)
            rows.append(
                {
                    **base,
                    "comparison": WINDOW_DRIFT_COMPARISON,
                    "group_left": group,
                    "group_right": group,
                    "time_bin_left": float(window),
                    # The reference is the pooled cell, which is not a window; NaN rather than a
                    # sentinel index, which a reader would have to be told how to decode.
                    "time_bin_right": float("nan"),
                    "bin_center_h_left": float(cells.centres.get(window, float("nan"))),
                    "bin_center_h_right": float("nan"),
                    "n_left": count,
                    "n_right": cells.pooled_counts.get(group, 0),
                    **(
                        cell_distances(cell, reference, seconds)
                        if count >= minimum else _BLANK_DISTANCE
                    ),
                }
            )
    return pd.DataFrame(rows, columns=list(HISTOGRAM_DISTANCE_COLUMNS))


def significance_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Flatten the per-window omnibus results of every (clock, readout) into one table."""
    rows: List[Dict[str, Any]] = []
    for record in records:
        for window in record.get("per_window") or []:
            rows.append(
                {
                    "clock": record["clock"],
                    "metric_column": record["metric_column"],
                    "time_bin": window["time_bin"],
                    "bin_center_h": window["bin_center_h"],
                    "n_classes": window.get("n_groups"),
                    "n_recordings": sum((window.get("n_per_group") or {}).values()),
                    "statistic": window.get("statistic"),
                    "p_value": window.get("p_value"),
                    "p_holm": window.get("p_holm", float("nan")),
                    "significant": window.get("significant", False),
                    "alpha": window.get("alpha", float("nan")),
                }
            )
    return pd.DataFrame(
        rows,
        columns=[
            "clock", "metric_column", "time_bin", "bin_center_h", "n_classes", "n_recordings",
            "statistic", "p_value", "p_holm", "significant", "alpha",
        ],
    )


def pairwise_frame(records: Sequence[Dict[str, Any]]) -> pd.DataFrame:
    """Flatten the surviving windows' pairwise comparisons into one table."""
    rows: List[Dict[str, Any]] = []
    for record in records:
        centres = {int(w["time_bin"]): w["bin_center_h"] for w in record.get("per_window") or []}
        for key, comparisons in (record.get("pairwise") or {}).items():
            for item in comparisons:
                rows.append(
                    {
                        "clock": record["clock"],
                        "metric_column": record["metric_column"],
                        "time_bin": int(key),
                        "bin_center_h": centres.get(int(key), float("nan")),
                        "left": item["left"],
                        "right": item["right"],
                        "n_left": item["n_left"],
                        "n_right": item["n_right"],
                        "p_value": item["p_value"],
                        "cliffs_delta": item["cliffs_delta"],
                        "magnitude": item["magnitude"],
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "clock", "metric_column", "time_bin", "bin_center_h", "left", "right", "n_left",
            "n_right", "p_value", "cliffs_delta", "magnitude",
        ],
    )


# =================================================================================================
# The figures
# =================================================================================================
#: How a profile source is named on a panel: the source key is a column-name fragment.
SOURCE_TITLES: Dict[str, str] = {"kl": "KL", "attn": "Attention"}


def _source_title(source_key: str) -> str:
    """Name a profile source as a panel title, for example ``KL``."""
    return SOURCE_TITLES.get(source_key, source_key)


def _key_legend(ax: Any, *, classes: bool, solid: str = "", dashed: str = "") -> None:
    """Draw a trajectory panel's legend: the classes, then what the line styles mean.

    The classes carry their own colour, so the line-style entries are neutral grey: an entry
    coloured by one class would read as that class's alone.

    Args:
        ax: Target axes, whose labelled lines are the classes.
        classes: Whether the class entries are drawn. They are the same on every panel of a page,
            so the caller draws them once.
        solid: Name of the solid line, or empty when the panel title already names it.
        dashed: Name of the dashed line, or empty when the panel has none.
    """
    handles, names = ax.get_legend_handles_labels() if classes else ([], [])
    for style, name in (("-", solid), ("--", dashed)):
        if name:
            handles.append(Line2D([], [], color=figures.COLOR_GRAY, linestyle=style,
                                  linewidth=figures.LINE_THIN))
            names.append(name)
    if handles:
        ax.legend(handles, names, fontsize=figures.FONT_LABEL, loc="best", ncol=2)


#: A tested readout as a panel title, keyed by its column; a column not listed is shown as is.
_READOUT_TITLES: Dict[str, str] = {
    feature_column(HIGH_BAND_KEY, "kl", "centroid"): "High-band KL centroid",
    band_column(HIGH_BAND_KEY, ANCHOR_FRAC_SUFFIX): "High-anchor share",
    band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX): "Top-decile anchor share",
    histogram_feature_column("centroid"): "Centroid lag",
    histogram_feature_column("median"): "Median lag",
    histogram_feature_column("iqr"): "IQR",
    histogram_feature_column("entropy"): "Entropy",
}


def _readout_title(column: str) -> str:
    """Name a tested readout as a panel title, for example ``High-anchor share``."""
    return _READOUT_TITLES.get(column, column)


def _empty_panel(ax: Any, title: str) -> None:
    """Mark a panel that has nothing to draw, rather than leaving blank axes."""
    ax.text(
        0.5, 0.5, figures.EMPTY_NOTE, transform=ax.transAxes,
        ha="center", va="center", fontsize=figures.FONT_NOTE, color=figures.COLOR_GRAY,
    )
    ax.set_title(title)
    figures.style_axes(ax)


def build_selection_figure(
    population: AnchorPopulation,
    classes: np.ndarray,
    guids: np.ndarray,
    thresholds: Dict[str, Dict[str, float]],
    profiles: Dict[str, np.ndarray],
    hot: np.ndarray,
    field: np.ndarray,
    edges: Sequence[float],
    enrichment: pd.DataFrame,
    seconds: np.ndarray,
) -> Any:
    r"""Draw the run-level selection: what was chosen, and what it looks like pooled.

    Four panels. The pooled per-anchor KL distribution per class on a $\log_{10}$ axis with the
    band thresholds marked -- the histogram the bands were cut on; the pooled restricted lag
    profiles of the three bands with the hot-lag set shaded; the argmax share by KL decile and
    lag; and the per-recording contraction enrichment of high anchors, by class.

    Args:
        population: The anchor population.
        classes: Each anchor's class, or ``None``.
        guids: Each per-sample row's recording, in per-sample row order, so a count on this page
            can be stated in deliveries rather than in anchors or segments.
        thresholds: The bands' thresholds.
        profiles: The restricted profile matrices.
        hot: The hot-lag mask.
        field: The pooled argmax-share field, $(n_{\mathrm{bins}}, L)$.
        edges: The KL bin edges.
        enrichment: The per-recording enrichment table.
        seconds: The compensated axis.

    Returns:
        The figure; the caller renders and closes it.
    """
    figure, axes = figures.new_figure(4, height_per_row=3.0)

    # --- Panel 1: the pooled KL, by class, and the thresholds -----------------------------------
    ax = axes[0, 0]
    positive = population.kl > 0.0
    if positive.any():
        log_kl = np.log10(population.kl[positive])
        groups = cohort.ordered_groups(
            sorted({str(value) for value in classes[positive] if value is not None}),
            labels.CLASS_COLUMN,
        )
        colours = figures.group_colors(groups)
        bins = np.linspace(float(log_kl.min()), float(log_kl.max()) + 1e-9, 60)
        anchor_guids = np.asarray(guids, dtype=object)[population.sample_rows[positive]]
        for group in groups:
            member = np.asarray([str(value) == group for value in classes[positive]], dtype=bool)
            ax.hist(
                log_kl[member], bins=bins, density=True, histtype="step",
                color=colours.get(group, figures.COLOR_BLUE), linewidth=figures.LINE_REGULAR,
                label=group,
            )
        for band in ANCHOR_BANDS:
            # Only the pooled bands cut on the KL belong on a pooled KL histogram.
            lo = thresholds[band.key]["lo_nats"]
            if band.on == "kl" and band.scope == "pooled" and np.isfinite(lo) and lo > 0.0 and band.q_lo > 0.0:
                ax.axvline(
                    np.log10(lo), color=figures.COLOR_GRAY, linestyle="--",
                    linewidth=figures.LINE_THIN,
                )
                ax.annotate(
                    f"{band.key}: {lo:.3g} nats", (np.log10(lo), 0.0),
                    xycoords=("data", "axes fraction"), xytext=(2, 4), textcoords="offset points",
                    fontsize=figures.FONT_TINY, color=figures.COLOR_GRAY, rotation=90,
                    va="bottom",
                )
        ax.set_title("Per-anchor KL")
        ax.set_xlabel(r"$\log_{10} K_t$ (nats per anchor)")
        ax.set_ylabel("density of anchors")
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Per-anchor KL")

    # --- Panel 2: the pooled restricted profiles and the hot lags -------------------------------
    ax = axes[1, 0]
    drawn = 0
    if hot.any():
        for rank, index in enumerate(np.nonzero(hot)[0]):
            ax.axvspan(
                float(seconds[index]) - SECONDS_PER_LAG_STEP / 2.0,
                float(seconds[index]) + SECONDS_PER_LAG_STEP / 2.0,
                color=figures.COLOR_LIGHT_GRAY, alpha=0.5, linewidth=0,
                label="hot lags" if rank == 0 else "_nolegend_",
            )
    styles = {"high": (figures.COLOR_VERMILLION, "-"), "top": (figures.COLOR_ORANGE, "-"),
              "rest": (figures.COLOR_BLUE, "--")}
    for band in ANCHOR_BANDS:
        matrix = profiles.get(f"{band.key}_kl")
        if matrix is None or not np.isfinite(matrix).any():
            continue
        colour, style = styles.get(band.key, (figures.COLOR_GRAY, "-"))
        with_rows = np.isfinite(matrix).any(axis=1)
        ax.plot(
            seconds, np.nanmean(matrix, axis=0), color=colour, linestyle=style,
            linewidth=figures.LINE_EMPHASIS,
            label=band.key,
        )
        drawn += 1
    if drawn:
        ax.set_title("Attribution by band")
        ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
        ax.set_ylabel("nats per anchor")
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Attribution by band")

    # --- Panel 3: the argmax by KL decile -------------------------------------------------------
    ax = axes[2, 0]
    if field.size and np.isfinite(field).any():
        extent = (
            float(seconds[0]) - SECONDS_PER_LAG_STEP / 2.0,
            float(seconds[-1]) + SECONDS_PER_LAG_STEP / 2.0,
            -0.5, field.shape[0] - 0.5,
        )
        figures.heatmap_with_colorbar(
            figure, ax, field[::-1], title="Peak lag by KL decile",
            xlabel=figures.COEFFICIENT_LAG_AXIS_LABEL, ylabel="KL decile (0 = lowest)",
            symmetric=False, colorbar_label="share of the decile's anchors", extent=extent,
            interpolation="none",
        )
        # ``field[::-1]`` under ``origin='upper'`` already puts decile 0 at the bottom, where
        # tick 0 sits; the labels are therefore in natural order, not reversed a second time.
        ax.set_yticks(range(field.shape[0]))
        ax.set_yticklabels([
            f"{index}: {edges[index]:.2g}-{edges[index + 1]:.2g}"
            for index in range(field.shape[0])
        ], fontsize=figures.FONT_TINY)
    else:
        _empty_panel(ax, "Peak lag by KL decile")

    # --- Panel 4: the contraction enrichment ----------------------------------------------------
    ax = axes[3, 0]
    usable = (
        enrichment[enrichment["reportable"].astype(bool) & enrichment[labels.CLASS_COLUMN].notna()]
        if len(enrichment) else enrichment
    )
    if len(usable):
        groups = cohort.ordered_groups(
            sorted({str(value) for value in usable[labels.CLASS_COLUMN]}), labels.CLASS_COLUMN
        )
        samples = {
            group: np.asarray(
                usable.loc[usable[labels.CLASS_COLUMN].astype(str) == group, "enrichment"],
                dtype=np.float64,
            )
            for group in groups
        }
        figures.violin_panel(
            ax, samples, title="Contraction enrichment",
            ylabel="enrichment (share difference)", colors=figures.group_colors(groups),
            reference=0.0, reference_label="no enrichment",
        )
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Contraction enrichment")

    figures.caveat_note(figure)
    return figure


def build_usefulness_figure(
    gain_table: pd.DataFrame,
    argmax_gain: pd.DataFrame,
    profiles: Dict[str, np.ndarray],
    overlap: Dict[str, Any],
    usefulness: Dict[str, Any],
    consistency: pd.DataFrame,
    seconds: np.ndarray,
) -> Any:
    r"""Draw whether the lags the model attends to are lags it forecasts better from.

    Four panels. The forecast gain by KL decile, per class, as the median over recordings with
    its inter-quartile ribbon and zero marked; the mean gain by the anchor's argmax lag for every
    anchor and for the high and gain bands; the pooled lag profiles as shares -- the all-anchor
    KL attribution, the gain-weighted attention and the gain band's attribution -- with the
    overlap statement in the legend; and the observational-against-interventional scatter per
    geometry band, or the note saying the interventional pass did not run.

    Args:
        gain_table: :func:`gain_by_kl_quantile`'s table.
        argmax_gain: :func:`gain_by_argmax`'s table.
        profiles: The restricted profile matrices.
        overlap: :func:`band_overlap`'s record.
        usefulness: :func:`usefulness_test`'s record.
        consistency: :func:`occlusion_consistency`'s table.
        seconds: The compensated axis.

    Returns:
        The figure; the caller renders and closes it.
    """
    figure, axes = figures.new_figure(4, height_per_row=3.0)

    # --- Panel 1: gain by KL decile, per class ---------------------------------------------------
    ax = axes[0, 0]
    populated = gain_table[gain_table["n_recordings"] > 0] if len(gain_table) else gain_table
    if len(populated):
        groups = cohort.ordered_groups(
            sorted({g for g in populated["group"] if g != "all"}), labels.CLASS_COLUMN
        )
        colours = figures.group_colors(groups)
        for group in ["all"] + groups:
            cell = populated[populated["group"] == group].sort_values("kl_bin")
            if not len(cell):
                continue
            colour = figures.COLOR_BLACK if group == "all" else colours.get(group, figures.COLOR_BLUE)
            x = cell["kl_bin"].to_numpy(dtype=np.float64)
            ax.fill_between(x, cell["q25"], cell["q75"], color=colour, alpha=0.12, linewidth=0)
            ax.plot(
                x, cell["median"], marker="o", markersize=3, color=colour,
                linewidth=figures.LINE_EMPHASIS if group == "all" else figures.LINE_REGULAR,
                label=str(group),
            )
        ax.axhline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR)
        ax.set_title("Forecast gain by KL decile")
        ax.set_xlabel("KL decile (0 = lowest)")
        ax.set_ylabel("nats per anchor")
        ax.legend(fontsize=figures.FONT_LABEL, loc="best", ncol=2)
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Forecast gain by KL decile")

    # --- Panel 2: gain by argmax lag -------------------------------------------------------------
    ax = axes[1, 0]
    drawn = 0
    styles = {"all": (figures.COLOR_BLACK, "-"), HIGH_BAND_KEY: (figures.COLOR_VERMILLION, "-"),
              GAIN_BAND_KEY: (figures.COLOR_GREEN, "-"), REST_BAND_KEY: (figures.COLOR_BLUE, "--")}
    for name, (colour, style) in styles.items():
        cell = argmax_gain[argmax_gain["selection"] == name] if len(argmax_gain) else argmax_gain
        if not len(cell) or not np.isfinite(cell["mean_gain_nats"]).any():
            continue
        ax.plot(
            cell["compensated_seconds"], cell["mean_gain_nats"], color=colour, linestyle=style,
            linewidth=figures.LINE_REGULAR, label=name,
        )
        drawn += 1
    if drawn:
        ax.axhline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR)
        ax.set_title("Forecast gain by peak lag")
        ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
        ax.set_ylabel("nats per anchor")
        ax.legend(fontsize=figures.FONT_LABEL, loc="best", ncol=2)
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Forecast gain by peak lag")

    # --- Panel 3: where the source looks when it helps -------------------------------------------
    ax = axes[2, 0]
    drawn = 0
    for key, label, colour, style in (
        ("all_kl", "KL, all anchors", figures.COLOR_BLACK, "-"),
        ("gainw_attn", "gain-weighted attn", figures.COLOR_GREEN, "-"),
        (f"{GAIN_BAND_KEY}_kl", "KL, gain band", figures.COLOR_GREEN, "--"),
        (f"{HIGH_BAND_KEY}_kl", "KL, high band", figures.COLOR_VERMILLION, "--"),
    ):
        matrix = profiles.get(key)
        if matrix is None or not np.isfinite(matrix).any():
            continue
        pooled = np.nanmean(matrix, axis=0)
        total = np.nansum(pooled)
        if not np.isfinite(total) or total <= 0.0:
            continue
        ax.plot(seconds, pooled / total, color=colour, linestyle=style,
                linewidth=figures.LINE_REGULAR, label=label)
        drawn += 1
    if drawn:
        ax.set_title("Pooled lag profiles")
        ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
        ax.set_ylabel("share of the profile")
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Pooled lag profiles")

    # --- Panel 4: observational against interventional ------------------------------------------
    ax = axes[3, 0]
    usable = (
        consistency[np.isfinite(consistency["attribution_share_all"])
                    & np.isfinite(consistency["occlusion_delta_nats"])]
        if len(consistency) else consistency
    )
    if len(usable):
        bands = list(dict.fromkeys(usable["band"]))
        palette = [figures.COLOR_BLUE, figures.COLOR_ORANGE, figures.COLOR_PURPLE,
                   figures.COLOR_GREEN, figures.COLOR_VERMILLION, figures.COLOR_GRAY]
        for index, name in enumerate(bands):
            cell = usable[usable["band"] == name]
            ax.scatter(
                cell["attribution_share_all"], cell["occlusion_delta_nats"], s=9,
                color=palette[index % len(palette)], alpha=0.7,
                label=str(name),
            )
        ax.axhline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR)
        ax.set_title("Attribution against occlusion")
        ax.set_xlabel("KL attribution share in band")
        ax.set_ylabel("occlusion delta (nats/anchor)")
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
        figures.style_axes(ax)
    else:
        _empty_panel(ax, "Attribution against occlusion")

    figures.caveat_note(figure)
    return figure


def _draw_trajectory_panel(
    ax: Any,
    clock: Clock,
    rows: Sequence[Dict[str, Any]],
    column: str,
    *,
    companion: Optional[str],
    ylabel: str,
    title: str,
    solid_label: str = "",
    companion_label: str = "",
    legend_classes: bool = True,
) -> int:
    """Draw one readout's class trajectories -- median with its inter-quartile ribbon -- and,
    dashed, a companion column's median on the same axis.

    The legend holds the classes (drawn once per page, by ``legend_classes``) and what the solid
    and dashed lines are, in neutral grey.
    """
    selected = [
        row for row in rows
        if row["group_column"] == labels.CLASS_COLUMN and row["clock"] == clock.name
    ]
    primary = [row for row in selected if row["metric"] == column]
    secondary = [row for row in selected if companion and row["metric"] == companion]
    groups = cohort.ordered_groups([row["group"] for row in primary], labels.CLASS_COLUMN) if primary else []
    if not groups:
        _empty_panel(ax, title)
        return 0
    colours = figures.group_colors(groups)
    for group in groups:
        cell = sorted((row for row in primary if row["group"] == group), key=lambda r: r["bin_center_h"])
        if not cell:
            continue
        x = np.array([row["bin_center_h"] for row in cell], dtype=np.float64)
        colour = colours.get(group, figures.COLOR_BLUE)
        ax.fill_between(
            x, np.array([row["q25"] for row in cell]), np.array([row["q75"] for row in cell]),
            color=colour, alpha=0.15, linewidth=0,
        )
        ax.plot(
            x, np.array([row["median"] for row in cell]), marker="o", markersize=3, color=colour,
            linewidth=figures.LINE_EMPHASIS,
            label=str(group),
        )
        for row in cell:
            ax.annotate(
                str(int(row["n_recordings"])), (float(row["bin_center_h"]), float(row["median"])),
                textcoords="offset points", xytext=(0, 5), ha="center",
                fontsize=figures.FONT_TINY, color=colour,
            )
        other = sorted((row for row in secondary if row["group"] == group), key=lambda r: r["bin_center_h"])
        if other:
            ax.plot(
                np.array([row["bin_center_h"] for row in other]),
                np.array([row["median"] for row in other]),
                linestyle="--", color=colour, linewidth=figures.LINE_THIN,
            )
    ax.set_title(title)
    ax.set_xlabel(clock.axis_label)
    ax.set_ylabel(ylabel)
    if clock.inverted:
        ax.invert_xaxis()
    else:
        ax.axvline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR, zorder=0)
    _key_legend(ax, classes=legend_classes, solid=solid_label, dashed=companion_label)
    figures.style_axes(ax)
    return len(groups)


def _build_band_clock_figure(
    clock: Clock,
    windows: Sequence[int],
    centres: Sequence[float],
    fields: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]],
    rows: Sequence[Dict[str, Any]],
    seconds: np.ndarray,
    *,
    colorbar_label: str,
    empty_title: str,
    trajectory_specs: Sequence[Tuple[str, Optional[str], str, str, str, str]],
) -> Any:
    """Shared clock-page builder: per-class lag share heatmaps above four trajectory panels."""
    figure, axes = figures.new_figure(max(len(fields), 1) + len(trajectory_specs), height_per_row=3.0)
    limit = max(
        (float(np.nanmax(share)) for _, _, share, _, _ in fields if np.isfinite(share).any()),
        default=0.0,
    )
    half = float(TRAJECTORY_BIN_HOURS) / 2.0
    half_lag = SECONDS_PER_LAG_STEP / 2.0
    extent = (
        (float(centres[0]) - half, float(centres[-1]) + half,
         float(seconds[0]) - half_lag, float(seconds[-1]) + half_lag)
        if centres and seconds.size else None
    )
    for index, (group, _, share, _, n_recordings) in enumerate(fields):
        ax = axes[index, 0]
        figures.heatmap_with_colorbar(
            figure, ax, share[::-1],
            title=f"{group} (n = {int(n_recordings)})",
            ylabel=figures.COEFFICIENT_LAG_AXIS_LABEL, symmetric=False,
            vlimits=(0.0, limit) if limit > 0.0 else None,
            colorbar_label=colorbar_label, extent=extent, interpolation="none",
        )
        if clock.inverted:
            ax.invert_xaxis()
        else:
            ax.axvline(0.0, color=figures.COLOR_LIGHT_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR)
        ax.set_xlabel(clock.axis_label)
    if not fields:
        _empty_panel(axes[0, 0], empty_title)

    base = max(len(fields), 1)
    for offset, (column, companion, ylabel, title, solid_lbl, comp_lbl) in enumerate(trajectory_specs):
        _draw_trajectory_panel(
            axes[base + offset, 0], clock, rows, column, companion=companion,
            ylabel=ylabel, title=title, solid_label=solid_lbl, companion_label=comp_lbl,
            legend_classes=offset == 0,
        )
    figures.caveat_note(figure)
    return figure


def build_clock_figure(
    clock: Clock,
    windows: Sequence[int],
    centres: Sequence[float],
    fields: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]],
    rows: Sequence[Dict[str, Any]],
    seconds: np.ndarray,
) -> Any:
    """One clock's page: the high band's lag share by window per class, then four trajectories.

    The heatmaps share one colour scale across the classes, for the reason ``lag_clocks`` gives:
    three panels each scaled to their own extremes paint one colour for three different shares.
    The trajectories are the high-anchor share, the high band's KL centroid with the rest band's
    dashed beside it, and the hot-lag share of the attribution.
    """
    specs = (
        (
            band_column("high", ANCHOR_FRAC_SUFFIX),
            band_column("top", ANCHOR_FRAC_SUFFIX),
            "share of the segment's anchors",
            "High-anchor share",
            "high band",
            "top band",
        ),
        (
            feature_column("high", "kl", "centroid"),
            feature_column("rest", "kl", "centroid"),
            figures.COEFFICIENT_LAG_AXIS_LABEL,
            "High-band KL centroid",
            "high band",
            "rest band",
        ),
        (
            HOT_SHARE_COLUMNS["kl"],
            HOT_SHARE_COLUMNS["attn"],
            "attribution share on hot lags",
            "Hot-lag share",
            "KL",
            "attention",
        ),
        (
            band_column(HIGH_BAND_KEY, PRED_GAP_SUFFIX),
            band_column(REST_BAND_KEY, PRED_GAP_SUFFIX),
            "forecast gain (nats per anchor)",
            "High-band gain",
            "high band",
            "rest band",
        ),
    )
    return _build_band_clock_figure(
        clock, windows, centres, fields, rows, seconds,
        colorbar_label="share of high-band KL",
        empty_title="High-band lag share",
        trajectory_specs=specs,
    )


def build_top_decile_clock_figure(
    clock: Clock,
    windows: Sequence[int],
    centres: Sequence[float],
    fields: Sequence[Tuple[str, np.ndarray, np.ndarray, np.ndarray, int]],
    rows: Sequence[Dict[str, Any]],
    seconds: np.ndarray,
) -> Any:
    """One clock's last-decile page: ``top`` band lag share by window per class and four trajectories."""
    specs = (
        (
            band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX),
            band_column(HIGH_BAND_KEY, ANCHOR_FRAC_SUFFIX),
            "share of the segment's anchors",
            "Top-decile anchor share (pooled >=90th pct)",
            "top band",
            "high band",
        ),
        (
            feature_column(TOP_BAND_KEY, "kl", "centroid"),
            feature_column(SEG_TOP_BAND_KEY, "kl", "centroid"),
            figures.COEFFICIENT_LAG_AXIS_LABEL,
            "Top-decile KL lag centroid",
            "pooled top 10%",
            "per-segment top 10%",
        ),
        (
            feature_column(TOP_BAND_KEY, "attn", "centroid"),
            feature_column(SEG_TOP_BAND_KEY, "attn", "centroid"),
            figures.COEFFICIENT_LAG_AXIS_LABEL,
            "Top-decile attention lag centroid",
            "pooled top 10%",
            "per-segment top 10%",
        ),
        (
            band_column(TOP_BAND_KEY, PRED_GAP_SUFFIX),
            band_column(REST_BAND_KEY, PRED_GAP_SUFFIX),
            "forecast gain (nats per anchor)",
            "Top-decile forecast gain",
            "top band",
            "rest band",
        ),
    )
    return _build_band_clock_figure(
        clock, windows, centres, fields, rows, seconds,
        colorbar_label="share of top-decile KL",
        empty_title="Top-decile lag share",
        trajectory_specs=specs,
    )


def _build_windowed_readouts_figure(
    clock: Clock,
    column_frame_pairs: Sequence[Tuple[str, pd.DataFrame]],
    records: Sequence[Dict[str, Any]],
    *,
    ylabel: str,
) -> Any:
    """Shared wrapper around ``figures.windowed_comparison_figure`` with group ordering and caveat."""
    present_set = set()
    for _, frame in column_frame_pairs:
        if len(frame) and "group" in frame.columns:
            present_set.update(str(v) for v in frame["group"])
    readouts = []
    for (column, frame), record in zip(column_frame_pairs, records):
        samples, _ = window_samples(clock, frame, column)
        order = [int(row["time_bin"]) for row in record.get("per_window") or []]
        readouts.append((_readout_title(column), [samples.get(key, {}) for key in order], record))
    figure = figures.windowed_comparison_figure(
        readouts,
        groups=cohort.ordered_groups(sorted(present_set), labels.CLASS_COLUMN),
        bin_width=TRAJECTORY_BIN_HOURS,
        min_body_size=shared_stats.MIN_GROUP_SIZE,
        xlabel=clock.axis_label,
        ylabel=ylabel,
        delivery_orientation=clock.inverted,
    )
    figures.caveat_note(figure)
    return figure


def build_windows_figure(
    clock: Clock, class_frame: pd.DataFrame, records: Sequence[Dict[str, Any]]
) -> Any:
    """Draw what the two tested trajectories are made of: the cells, their $p$ and the effects."""
    return _build_windowed_readouts_figure(
        clock,
        [(column, class_frame) for column in READOUTS],
        records,
        ylabel="seconds, or share of anchors",
    )


def build_top_decile_windows_figure(
    clock: Clock,
    class_frame: pd.DataFrame,
    top_features: pd.DataFrame,
    records: Sequence[Dict[str, Any]],
) -> Any:
    """Per-window class comparison for top-decile anchor share and lag-histogram shape features."""
    pairs = [
        (band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX), class_frame),
        *((column, top_features) for column in TOP_DECILE_HISTOGRAM_READOUTS),
    ]
    return _build_windowed_readouts_figure(
        clock,
        pairs,
        records,
        ylabel="seconds, share, or nats",
    )


#: Line styles a series is distinguished by on the two distance panels. Cycled in
#: :func:`~teb_vae.lag_attn_cfs.eval.cohort.ordered_groups`' order, so the same series draws the
#: same way on both clocks, and carried alongside colour rather than instead of it so the panels
#: survive a greyscale print and a colour-blind reader.
_PAIR_STYLES: Tuple[str, ...] = ("-", "--", ":", "-.")

#: Colours a class **pair** is drawn in, and deliberately **off** :data:`CLINICAL_CLASS_COLORS`.
#:
#: A between-class distance is a property of the *pair*, not of either cohort in it, so painting it
#: in one member's colour is a category error with a concrete cost: with three classes, two of the
#: three pairs are led by the most severe one, so colouring by the leading cohort paints
#: ``hie vs acidosis`` and ``hie vs healthy`` identically and leaves the line style carrying the
#: whole distinction. These hues are chosen to be none of the class green, amber or red, so a pair
#: line cannot be mistaken for a cohort line on a page that carries both.
_PAIR_COLORS: Tuple[str, ...] = (
    figures.COLOR_BLUE, figures.COLOR_PURPLE, figures.COLOR_BLACK, figures.COLOR_GRAY,
)


def _draw_distribution_overlay(
    ax: Any,
    profiles: Dict[str, np.ndarray],
    counts: Dict[str, int],
    groups: Sequence[str],
    seconds: np.ndarray,
    *,
    title: str,
    legend: bool = True,
) -> int:
    """Overlay one class's lag distribution per line, on the lag axis.

    Drawn as a step rather than a line: the quantity is a share per lag *bin*, and a line between
    bin centres draws mass at positions no bin covers. Class colour rather than a sequential
    palette, because severity is what the reader is comparing.

    Args:
        ax: Target axes.
        profiles: Class to its pooled distribution over the lags.
        counts: Class to the recordings behind it, for the pooled reference's weights.
        groups: The classes, worst first.
        seconds: The compensated lag axis.
        title: Panel title.
        legend: Whether to draw the legend. The keys are the same on every panel of a page, so
            the caller draws it once.

    Returns:
        How many classes were drawn.
    """
    drawn = [group for group in groups if group in profiles]
    if not drawn:
        _empty_panel(ax, title)
        return 0
    colours = figures.group_colors(list(drawn))
    reference = pooled_reference(profiles, counts, drawn)
    if reference is not None:
        # The recording-weighted pool of every class, in grey and dashed: the one curve a class
        # curve is read against, and the same curve the difference panel below subtracts.
        ax.step(
            seconds, reference, where="mid", color=figures.COLOR_GRAY, linestyle="--",
            linewidth=figures.LINE_THIN, label="all classes pooled", zorder=1,
        )
    for group in drawn:
        colour = colours.get(group, figures.COLOR_BLUE)
        # Lines only, deliberately. The three classes' distributions are all monotone decays over
        # nearly the same support, so a fill per class stacks three tints of nearly the same shape
        # and the eye reads the blend rather than any of them; an outline at emphasis weight is
        # what survives the overlap, and the two panels beneath this one carry the contrast.
        ax.step(
            seconds, profiles[group], where="mid", color=colour,
            linewidth=figures.LINE_EMPHASIS, zorder=2, label=str(group),
        )
    ax.set_title(title)
    ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
    ax.set_ylabel("share of the distribution")
    ax.set_ylim(bottom=0.0)
    if legend:
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
    figures.style_axes(ax)
    return len(drawn)


def pooled_reference(
    profiles: Dict[str, np.ndarray], counts: Dict[str, int], groups: Sequence[str]
) -> Optional[np.ndarray]:
    r"""The recording-weighted pool of every class's distribution: the reference a class is read
    against.

    $$p^{\mathrm{all}}_\ell = \frac{\sum_g n_g\, p^{(g)}_\ell}{\sum_g n_g}$$

    over the classes present, with $n_g$ the recordings behind class $g$. Weighted by recordings
    rather than a plain mean of the class curves, so it is the distribution of a typical recording
    of the whole population and a class's difference from it is read as "this class against
    everyone", not "this class against the average class". Non-finite bins are dropped from the
    weighting bin by bin, as every mean in this module drops them.

    Args:
        profiles: Class to its pooled distribution over the lags.
        counts: Class to the recordings behind it.
        groups: The classes to pool over.

    Returns:
        The pooled distribution, or ``None`` when no class carries a recording.
    """
    stack = [np.asarray(profiles[group], dtype=np.float64) for group in groups if group in profiles]
    weights = np.asarray(
        [float(counts.get(group, 0)) for group in groups if group in profiles], dtype=np.float64
    )
    if not stack or weights.sum() <= 0.0:
        return None
    matrix = np.stack(stack, axis=0)
    finite = np.isfinite(matrix)
    weighted = np.where(finite, matrix, 0.0) * weights[:, None]
    denominator = (finite * weights[:, None]).sum(axis=0)
    return np.divide(
        weighted.sum(axis=0), denominator,
        out=np.full(matrix.shape[1], np.nan), where=denominator > 0.0,
    )


def _draw_distribution_difference(
    ax: Any,
    profiles: Dict[str, np.ndarray],
    counts: Dict[str, int],
    groups: Sequence[str],
    seconds: np.ndarray,
    *,
    title: str,
    legend: bool = True,
) -> int:
    r"""Each class's distribution **minus the pooled one**, in percentage points of share per lag.

    The panel that makes a small class contrast visible at all: three monotone decays that
    coincide to within a few percent of their peak are indistinguishable overlaid, and their
    differences from a common reference are not. Zero is the reference. A class above zero at a
    lag put more of its attention there than the population did; the areas above and below zero
    cancel by construction, because every curve and the reference sum to one.

    Args:
        ax: Target axes.
        profiles: Class to its pooled distribution over the lags.
        counts: Class to the recordings behind it, for the reference weighting.
        groups: The classes, worst first.
        seconds: The compensated lag axis.
        title: Panel title.
        legend: Whether to draw the legend; see :func:`_draw_distribution_overlay`.

    Returns:
        How many classes were drawn.
    """
    drawn = [group for group in groups if group in profiles]
    reference = pooled_reference(profiles, counts, drawn) if drawn else None
    if not drawn or reference is None:
        _empty_panel(ax, title)
        return 0
    colours = figures.group_colors(list(drawn))
    ax.axhline(0.0, color=figures.COLOR_GRAY, linestyle="--", linewidth=figures.LINE_THIN, zorder=1)
    for group in drawn:
        colour = colours.get(group, figures.COLOR_BLUE)
        difference = 100.0 * (np.asarray(profiles[group], dtype=np.float64) - reference)
        ax.step(
            seconds, difference, where="mid", color=colour, linewidth=figures.LINE_EMPHASIS,
            zorder=3, label=str(group),
        )
        # A faint fill toward zero, so the sign of each excursion reads at a glance; faint, so
        # three of them overlapping still read as three outlines.
        ax.fill_between(
            seconds, 0.0, difference, step="mid", color=colour, alpha=0.10, linewidth=0, zorder=2,
        )
    ax.set_title(title)
    ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
    ax.set_ylabel("class minus pooled (% points)")
    if legend:
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
    figures.style_axes(ax)
    return len(drawn)


def _draw_distribution_cdf(
    ax: Any,
    profiles: Dict[str, np.ndarray],
    counts: Dict[str, int],
    groups: Sequence[str],
    seconds: np.ndarray,
    *,
    title: str,
    legend: bool = True,
) -> int:
    r"""Each class's **cumulative** distribution over the lags, with its median lag marked.

    A shift between two skewed distributions is a horizontal offset between their cumulative
    curves, readable directly in seconds at any level -- which is exactly what the overlaid
    densities cannot show and what the $1$-Wasserstein rows at the foot of the page measure. The
    median lag of each class is dropped to the axis at the $0.5$ crossing, so the number the
    feature table tests is on the picture.

    Args:
        ax: Target axes.
        profiles: Class to its pooled distribution over the lags.
        counts: Class to the recordings behind it.
        groups: The classes, worst first.
        seconds: The compensated lag axis.
        title: Panel title.
        legend: Whether to draw the legend; see :func:`_draw_distribution_overlay`.

    Returns:
        How many classes were drawn.
    """
    drawn = [group for group in groups if group in profiles]
    if not drawn:
        _empty_panel(ax, title)
        return 0
    colours = figures.group_colors(list(drawn))
    reference = pooled_reference(profiles, counts, drawn)
    if reference is not None:
        ax.step(
            seconds, np.nancumsum(reference), where="post", color=figures.COLOR_GRAY,
            linestyle="--", linewidth=figures.LINE_THIN, label="all classes pooled", zorder=1,
        )
    ax.axhline(0.5, color=figures.COLOR_LIGHT_GRAY, linestyle=":", linewidth=figures.LINE_HAIRLINE, zorder=0)
    for group in drawn:
        colour = colours.get(group, figures.COLOR_BLUE)
        density = np.asarray(profiles[group], dtype=np.float64)
        cumulative = np.nancumsum(density)
        ax.step(
            seconds, cumulative, where="post", color=colour, linewidth=figures.LINE_EMPHASIS,
            zorder=2, label=str(group),
        )
        median = float(quantile_seconds(density, seconds, (0.5,))[0])
        if np.isfinite(median):
            ax.vlines(
                median, 0.0, 0.5, color=colour, linestyle=":", linewidth=figures.LINE_THIN,
                zorder=2,
            )
    ax.set_title(title)
    ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
    ax.set_ylabel("cumulative share")
    ax.set_ylim(0.0, 1.02)
    ax.text(
        0.99, 0.02, "dotted: median lag",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=figures.FONT_TINY,
        color=figures.COLOR_GRAY,
    )
    if legend:
        ax.legend(fontsize=figures.FONT_LABEL, loc="lower right", bbox_to_anchor=(1.0, 0.08))
    figures.style_axes(ax)
    return len(drawn)


#: The cumulative-mass levels marked inside a density violin: the quartile lags of the cell's own
#: distribution, which are the ``hist_median_s`` and ``hist_iqr_s`` the feature table reports.
_DENSITY_QUARTILES: Tuple[float, ...] = (0.25, 0.5, 0.75)

#: How much of its dodge slot a density violin's body may fill at the cell with the tallest bin.
#: The same fraction the shared binned violins use, so the two marks read alike on one page.
_DENSITY_BODY_FRACTION = 0.8

#: Vertical spacing of the ridgeline's baselines, in the axes' own arbitrary unit, and how far the
#: tallest ridge on the page reaches above its baseline in that unit. Above one, so neighbouring
#: ridges overlap slightly -- which is what makes the drift readable as a texture rather than as
#: a stack of separate panels -- and below two, so no ridge hides the one above it entirely.
_RIDGE_SPACING = 1.0
_RIDGE_HEIGHT = 1.5


def _peak_density(cells: HistogramCells) -> float:
    """The tallest bin over every cell, which is the one scale every body on a panel is drawn at.

    One scale rather than one per cell, because a body's width has to mean the same share of the
    distribution in every window and every class or the panel cannot be read across them.
    """
    return max(
        (float(np.nanmax(density)) for density in cells.cell.values() if np.isfinite(density).any()),
        default=0.0,
    )


def _draw_density_violins(
    ax: Any,
    clock: Clock,
    cells: HistogramCells,
    seconds: np.ndarray,
    *,
    title: str,
    legend: bool = True,
) -> int:
    r"""One violin per (window, class) cell on the clock, whose **body is the cell's lag
    distribution itself**.

    A shared violin estimates a density from samples; here the density is already known -- the
    cell's mean per-recording distribution over the lags -- so the body is that distribution drawn
    directly, with the half-width at lag $\tau_\ell$ proportional to $p_\ell$. It is drawn as a
    step outline because $p_\ell$ is a share per lag *bin*, and a smooth outline would draw mass
    at positions no bin covers. The cells are dodged inside each window by class exactly as the
    shared binned violins are, so a page reader compares the classes side by side within a window
    and reads the drift along the clock, the two questions this page exists for.

    **Inside each body** the heavy bar spans the distribution's own quartile lags and the white dot
    is its median lag -- the ``hist_median_s`` and ``hist_iqr_s`` the feature table reports of the
    same object -- and the short black tick is the centroid, which on these skewed profiles sits
    well away from the median and is what the ``high_lag_centroid_kl_s`` readout tracks.

    A cell below ``shared_stats.MIN_GROUP_SIZE`` recordings is drawn faint and dashed rather than
    omitted: a gap would read as no data, and a body of one recording is not a cohort. Every cell
    carries its recording count above it, because the count is exactly what a body's width hides.

    Args:
        ax: Target axes.
        clock: The clock, for the axis label and its orientation.
        cells: The pooled cells.
        seconds: The compensated lag axis.
        title: Panel title.
        legend: Whether to draw the legend, which is the same on both sources' panels.

    Returns:
        How many cells were drawn.
    """
    groups = list(cells.groups)
    peak = _peak_density(cells)
    if not groups or not cells.windows or peak <= 0.0:
        _empty_panel(ax, title)
        return 0
    colours = figures.group_colors(groups)
    minimum = int(shared_stats.MIN_GROUP_SIZE)
    slot = float(TRAJECTORY_BIN_HOURS) / float(len(groups) + 1)
    half_width = 0.5 * _DENSITY_BODY_FRACTION * slot / peak
    weight = figures.LINE_REGULAR
    drawn = 0
    for index, group in enumerate(groups):
        offset = (float(index) - (len(groups) - 1) / 2.0) * slot
        colour = colours.get(group, figures.COLOR_BLUE)
        for window in cells.windows:
            density = cells.cell.get((group, window))
            if density is None:
                continue
            count = int(cells.cell_counts.get((group, window), 0))
            thin = count < minimum
            x = float(cells.centres.get(window, float("nan"))) + offset
            width = np.where(np.isfinite(density), density, 0.0) * half_width
            ax.fill_betweenx(
                seconds, x - width, x + width, step="mid", color=colour,
                alpha=0.2 if thin else 0.6, linewidth=0, zorder=2,
            )
            for side in (x - width, x + width):
                ax.plot(
                    side, seconds, drawstyle="steps-mid", color=colour,
                    linewidth=figures.VIOLIN_EDGE_WIDTH, linestyle="--" if thin else "-", zorder=2,
                )
            low, median, high = quantile_seconds(density, seconds, _DENSITY_QUARTILES)
            ax.vlines(x, low, high, color=figures.COLOR_BLACK, linewidth=weight * 2.0, zorder=3)
            ax.plot(
                [x], [median], marker="o", markersize=2.4, markerfacecolor="white",
                markeredgecolor=figures.COLOR_BLACK, markeredgewidth=weight * 0.6, zorder=4,
            )
            ax.plot(
                [x], [centroid_seconds(density, seconds)], marker="_", markersize=5,
                color=figures.COLOR_BLACK, markeredgewidth=weight, zorder=4,
            )
            ax.annotate(
                str(count), (x, float(seconds[-1]) + SECONDS_PER_LAG_STEP / 2.0),
                textcoords="offset points", xytext=(0, 2), ha="center",
                fontsize=figures.FONT_TINY, color=colour,
            )
            drawn += 1
    # Proxy handles: a filled body carries no usable legend entry of its own.
    for group in groups:
        ax.plot([], [], marker="s", linestyle="none", color=colours.get(group, figures.COLOR_BLUE), label=group)
    ax.plot([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=figures.COLOR_BLACK, label="median lag")
    ax.plot([], [], marker="_", linestyle="none", color=figures.COLOR_BLACK, label="centroid lag")
    ax.set_title(title)
    ax.set_xlabel(clock.axis_label)
    ax.set_ylabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
    centres = [float(cells.centres[window]) for window in cells.windows]
    ax.set_xlim(min(centres) - float(TRAJECTORY_BIN_HOURS), max(centres) + float(TRAJECTORY_BIN_HOURS))
    if clock.inverted:
        ax.invert_xaxis()
    else:
        ax.axvline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR, zorder=0)
    ax.text(
        0.99, 0.01, f"faint: n < {minimum}",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=figures.FONT_TINY,
        color=figures.COLOR_GRAY,
    )
    if legend:
        ax.legend(fontsize=figures.FONT_LABEL, loc="upper left", ncol=len(groups) + 2)
    figures.style_axes(ax)
    return drawn


def _draw_ridgeline(
    figure: Any,
    slots: Sequence[Any],
    clock: Clock,
    cells: HistogramCells,
    seconds: np.ndarray,
    *,
    title: str,
    header: Any = None,
) -> int:
    """One ridge per window, **one column per class**, time running down the page.

    The density violins above put the clock across and the lag up, which is the right orientation
    for reading a drift; this puts the lag across, so the *shape* of each cell -- a second mode, a
    shoulder, a heavy far tail -- is read at full width, and stacks the windows so a shape change
    along the clock is a change down the page.

    **The classes are not overlaid.** They were, and it did not work: three filled decays of
    nearly the same shape on one baseline blend into a colour no legend explains, and the reader
    is left comparing three edges of one blot. Each class now has its own column, so a ridge is
    one distribution in one colour, and the contrast a reader wants -- this class against the
    population at the same window -- is drawn *inside* every ridge as a grey dashed outline of
    the class's own distribution pooled over the whole clock. A ridge that leaves the outline has
    moved; a column whose ridges all sit on their outline is a stationary class. Across the
    columns, the same window sits at the same height, so a horizontal read compares the classes.

    The windows are ordered so that labour progresses downward on **both** clocks: farthest from
    delivery at the top on the delivery clock, earliest before onset at the top on the
    second-stage clock. Each ridge carries its window centre on the left of the first column and
    its recording count on the right of its own column; the cell's median lag is ticked on the
    baseline. A cell below ``shared_stats.MIN_GROUP_SIZE`` recordings is outlined hairline and
    dashed with no fill.

    Args:
        figure: The parent figure, which the class columns are added to.
        slots: One gridspec cell per class column, left to right, from the page's own grid --
            rather than a nested grid, which ``tight_layout`` cannot place. A slot beyond the
            classes present is left empty.
        clock: The clock, for the window order and the axis label.
        cells: The pooled cells.
        seconds: The compensated lag axis.
        title: Row title, and the reading rule under it, written as the title of ``header``.
        header: A gridspec cell spanning the class columns, one short row above them. The row's
            title is that switched-off axes' title rather than free text over the first column:
            free text hung off a column a third of the width is counted in that column's layout
            box, which is what made ``tight_layout`` give the whole page up and fall back to
            matplotlib's default margins.

    Returns:
        How many ridges (windows) were drawn per column.
    """
    import matplotlib.transforms as mtransforms

    groups = list(cells.groups)
    peak = _peak_density(cells)
    ordered = sorted(
        cells.windows, key=lambda window: float(cells.centres.get(window, 0.0)),
        reverse=bool(clock.inverted),
    )
    if not groups or not ordered or peak <= 0.0 or not len(slots):
        _empty_panel(figure.add_subplot(slots[0]), title)
        return 0
    colours = figures.group_colors(groups)
    minimum = int(shared_stats.MIN_GROUP_SIZE)
    scale = _RIDGE_HEIGHT * _RIDGE_SPACING / peak
    baselines = [float(len(ordered) - 1 - row) * _RIDGE_SPACING for row in range(len(ordered))]
    first_axes = None
    for column, group in enumerate(groups[: len(slots)]):
        ax = figure.add_subplot(slots[column], sharey=first_axes)
        if first_axes is None:
            first_axes = ax
        colour = colours.get(group, figures.COLOR_BLUE)
        # Blended: x in axes fraction so the counts sit just inside the right edge, y in data so
        # they sit on the ridge they describe.
        beside = mtransforms.blended_transform_factory(ax.transAxes, ax.transData)
        reference = cells.pooled.get(group)
        for row, window in enumerate(ordered):
            baseline = baselines[row]
            ax.axhline(
                baseline, color=figures.COLOR_LIGHT_GRAY, linewidth=figures.LINE_HAIRLINE,
                zorder=0,
            )
            if reference is not None:
                # The class's own pooled distribution under every ridge: the shape a ridge is
                # read against, at the same scale as the ridge itself.
                ax.step(
                    seconds, baseline + np.where(np.isfinite(reference), reference, 0.0) * scale,
                    where="mid", color=figures.COLOR_GRAY, linestyle="--",
                    linewidth=figures.LINE_HAIRLINE, zorder=1 + row,
                )
            density = cells.cell.get((group, window))
            if density is None:
                continue
            count = int(cells.cell_counts.get((group, window), 0))
            thin = count < minimum
            top = baseline + np.where(np.isfinite(density), density, 0.0) * scale
            # Later rows draw over earlier ones, so the ridge nearest the reader (lowest on the
            # page) is the one that is complete -- the usual ridgeline convention.
            if not thin:
                ax.fill_between(
                    seconds, baseline, top, step="mid", color=colour, alpha=0.45, linewidth=0,
                    zorder=1 + row,
                )
            ax.step(
                seconds, top, where="mid", color=colour,
                linewidth=figures.LINE_HAIRLINE if thin else figures.LINE_REGULAR,
                linestyle="--" if thin else "-", zorder=1 + row,
            )
            median = float(quantile_seconds(density, seconds, (0.5,))[0])
            ax.plot(
                [median], [baseline], marker="|", markersize=5, color=figures.COLOR_BLACK,
                markeredgewidth=figures.LINE_EMPHASIS, zorder=2 + row,
            )
            ax.text(
                0.99, baseline, str(count), transform=beside, ha="right", va="bottom",
                fontsize=figures.FONT_TINY, color=figures.COLOR_GRAY, zorder=3 + row,
            )
        ax.set_xlim(
            float(seconds[0]) - SECONDS_PER_LAG_STEP / 2.0,
            float(seconds[-1]) + SECONDS_PER_LAG_STEP / 2.0,
        )
        ax.set_title(f"{group} (n = {int(cells.pooled_counts.get(group, 0))})", color=colour)
        ax.set_xlabel(figures.COEFFICIENT_LAG_AXIS_LABEL)
        if column == 0:
            ax.set_yticks(baselines)
            ax.set_yticklabels(
                [f"{float(cells.centres.get(window, float('nan'))):g} h" for window in ordered],
                fontsize=figures.FONT_SMALL,
            )
            # Short on purpose: the clock's full sign convention is on every other panel of the
            # page, and at full length it overruns the panel above.
            ax.set_ylabel("window centre (h)")
        else:
            ax.tick_params(axis="y", labelleft=False)
        figures.style_axes(ax)
    assert first_axes is not None
    first_axes.set_ylim(-0.1 * _RIDGE_SPACING, baselines[0] + _RIDGE_HEIGHT * _RIDGE_SPACING + 0.1)
    # The row's own title and its reading rule, read before the columns are: the per-column
    # titles name the classes only.
    if header is not None:
        head = figure.add_subplot(header)
        head.axis("off")
        head.set_title(
            f"{title}\ngrey: class pooled, tick: median, dashed: n < {minimum}",
            loc="left", fontsize=figures.FONT_SMALL, color=figures.COLOR_BLACK,
        )
    return len(ordered)


def _draw_distance_panel(
    ax: Any,
    clock: Clock,
    distances: pd.DataFrame,
    *,
    comparison: str,
    column: str,
    ylabel: str,
    title: str,
    legend: bool = True,
) -> int:
    """Draw one distance column against the clock, one line per class or per class pair.

    **Two colour conventions, because the two comparisons draw two different things.** A
    ``window_vs_class_pooled`` series belongs to one cohort, so it takes that cohort's severity
    colour and the page reads the same way round as every other cohort figure in the run. A
    ``class_pair`` series belongs to *two* cohorts and to neither alone, so it takes a colour from
    :data:`_PAIR_COLORS` instead -- see that constant for what painting it in one member's colour
    costs.

    Args:
        ax: Target axes.
        clock: The clock, for the axis label and its orientation.
        distances: The distance table, already filtered to one band and one source.
        comparison: Which comparison to draw.
        column: The distance column.
        ylabel: The y-axis label, naming the metric and its unit.
        title: Panel title.
        legend: Whether to draw the legend. The rows of a column share its keys, so the caller
            draws it on the first row.

    Returns:
        How many series were drawn.
    """
    selected = (
        distances[distances["comparison"] == comparison]
        if len(distances) and "comparison" in distances.columns else distances.iloc[:0]
    )
    if selected.empty or not np.isfinite(np.asarray(selected[column], dtype=np.float64)).any():
        _empty_panel(ax, title)
        return 0
    pairs = list(dict.fromkeys(zip(selected["group_left"], selected["group_right"])))
    # Only the self-comparisons name one cohort, so only they take the severity palette.
    cohort_colours = figures.group_colors(
        [str(left) for left, right in pairs if left == right]
    )
    drawn = 0
    for index, (left, right) in enumerate(pairs):
        cell = selected[
            (selected["group_left"] == left) & (selected["group_right"] == right)
        ].sort_values("bin_center_h_left")
        values = np.asarray(cell[column], dtype=np.float64)
        if not np.isfinite(values).any():
            continue
        ax.plot(
            np.asarray(cell["bin_center_h_left"], dtype=np.float64), values,
            marker="o", markersize=3,
            color=(
                cohort_colours.get(str(left), figures.COLOR_BLUE) if left == right
                else _PAIR_COLORS[index % len(_PAIR_COLORS)]
            ),
            linestyle=_PAIR_STYLES[index % len(_PAIR_STYLES)],
            linewidth=figures.LINE_EMPHASIS,
            label=str(left) if left == right else f"{left} vs {right}",
        )
        drawn += 1
    ax.set_title(title)
    ax.set_xlabel(clock.axis_label)
    ax.set_ylabel(ylabel)
    if clock.inverted:
        ax.invert_xaxis()
    else:
        ax.axvline(
            0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR, zorder=0
        )
    if legend:
        ax.legend(fontsize=figures.FONT_LABEL, loc="best", ncol=2)
    figures.style_axes(ax)
    return drawn


_BAND_DISPLAY_NAMES: Dict[str, str] = {
    "high": "High",
    "top": "Top",
    "seg_top": "Per-segment top",
}


def _build_band_histogram_figure(
    clock: Clock,
    cells: Dict[Tuple[str, str], HistogramCells],
    distances: pd.DataFrame,
    seconds: np.ndarray,
    *,
    overlay_bands: Sequence[str],
    main_band: str,
    distance_source: str,
) -> Any:
    """Shared builder for clock-resolved lag distribution pages."""
    import matplotlib.pyplot as plt

    n_windows = max((len(block.windows) for block in cells.values()), default=0)
    heights = (
        [2.6, 2.2, 2.2] * len(overlay_bands)
        + [4.5]
        + [0.05]
        + [max(3.5, 0.32 * n_windows + 1.8)]
        + [3.0] * len(DISTANCE_METRICS)
    )
    n_classes = max((len(block.groups) for block in cells.values()), default=1) or 1
    figure = plt.figure(figsize=(13.0, float(sum(heights))))
    grid = figure.add_gridspec(len(heights), 2 * n_classes, height_ratios=heights)

    def span(row: int, column: int) -> Any:
        return grid[row, column * n_classes:(column + 1) * n_classes]

    for index, band_key in enumerate(overlay_bands):
        top = 3 * index
        created = [
            [figure.add_subplot(span(top + offset, column)) for column in range(len(PROFILE_SOURCES))]
            for offset in range(3)
        ]
        band_label = _BAND_DISPLAY_NAMES.get(band_key, band_key.capitalize())
        for column, (source_key, _, _) in enumerate(PROFILE_SOURCES):
            block = cells.get((band_key, source_key))
            axes = [created[offset][column] for offset in range(3)]
            titles = (
                f"{band_label} band, {_source_title(source_key)}",
                "Class minus pooled",
                "Cumulative distribution",
            )
            if block is None:
                for ax, title in zip(axes, titles):
                    _empty_panel(ax, title)
                continue
            first = index == 0 and column == 0
            _draw_distribution_overlay(
                axes[0], block.pooled, block.pooled_counts, block.groups, seconds,
                title=titles[0], legend=first,
            )
            _draw_distribution_difference(
                axes[1], block.pooled, block.pooled_counts, block.groups, seconds,
                title=titles[1], legend=False,
            )
            _draw_distribution_cdf(
                axes[2], block.pooled, block.pooled_counts, block.groups, seconds,
                title=titles[2], legend=False,
            )

    base = 3 * len(overlay_bands)
    for column, (source_key, _, _) in enumerate(PROFILE_SOURCES):
        block = cells.get((main_band, source_key))
        violin_title = "Lag distribution by window"
        if block is None:
            _empty_panel(figure.add_subplot(span(base, column)), violin_title)
            continue
        _draw_density_violins(
            figure.add_subplot(span(base, column)), clock, block, seconds, title=violin_title,
            legend=column == 0,
        )
    for column, (source_key, _, _) in enumerate(PROFILE_SOURCES):
        block = cells.get((main_band, source_key))
        ridge_title = "Distribution ridges"
        if block is None:
            _empty_panel(figure.add_subplot(span(base + 2, column)), ridge_title)
            continue
        _draw_ridgeline(
            figure,
            [grid[base + 2, column * n_classes + slot] for slot in range(n_classes)],
            clock, block, seconds, title=ridge_title, header=span(base + 1, column),
        )

    last = base + 3
    drawn_distances = (
        distances[(distances["band"] == main_band) & (distances["source"] == distance_source)]
        if len(distances) else distances
    )
    for row, (metric, ylabel) in enumerate(DISTANCE_METRICS):
        for column, (comparison, phrase) in enumerate(DISTANCE_COMPARISONS):
            _draw_distance_panel(
                figure.add_subplot(span(last + row, column)), clock, drawn_distances,
                comparison=comparison, column=metric, ylabel=ylabel,
                title=phrase if row == 0 else "", legend=row == 0,
            )
    figures.caveat_note(figure)
    return figure


def build_histogram_figure(
    clock: Clock,
    cells: Dict[Tuple[str, str], HistogramCells],
    distances: pd.DataFrame,
    seconds: np.ndarray,
) -> Any:
    r"""One clock's lag-distribution page: the selection read as a distribution rather than a scalar."""
    return _build_band_histogram_figure(
        clock, cells, distances, seconds,
        overlay_bands=_SHIPPED_HISTOGRAM_OVERLAY_BANDS,
        main_band=HIGH_BAND_KEY,
        distance_source="attn",
    )


def build_top_decile_histogram_figure(
    clock: Clock,
    cells: Dict[Tuple[str, str], HistogramCells],
    distances: pd.DataFrame,
    seconds: np.ndarray,
) -> Any:
    r"""One clock's last-decile lag-distribution page for pooled ``top`` and companion ``seg_top``."""
    return _build_band_histogram_figure(
        clock, cells, distances, seconds,
        overlay_bands=(TOP_BAND_KEY, SEG_TOP_BAND_KEY),
        main_band=TOP_BAND_KEY,
        distance_source="kl",
    )


def build_subgroup_histogram_figure(
    densities: Dict[Tuple[str, str], CohortDensities],
    seconds: np.ndarray,
) -> Any:
    r"""The high band's lag distribution pooled over the whole population, nested by cohort.

    One column per clinical class, and inside each column that class's **subgroups** as tints of
    the class colour with the class's own pooled distribution as a black dashed reference -- the
    layout the ``distributions`` analysis uses for the same reason: eight curves on one axes are
    unreadable, and a subgroup is a subdivision of a class rather than a cohort of its own. Two
    rows per profile source: the distribution, and its cumulative form with the medians dropped to
    the axis, because a shift between skewed distributions is a horizontal offset of the
    cumulative curves and is invisible in the densities.

    Args:
        densities: ``(source, group_column)`` to that combination's cohort distributions, for the
            high band; both axes of one source are read together.
        seconds: The compensated lag axis.

    Returns:
        The figure, for :func:`~teb_vae.lag_attn_cfs.eval.figures_seam.render_figure`.
    """
    classes: List[str] = []
    for source_key, _, _ in PROFILE_SOURCES:
        block = densities.get((source_key, labels.CLASS_COLUMN))
        if block is not None and block.groups:
            classes = list(block.groups)
            break
    n_columns = max(len(classes), 1)
    figure, axes = figures.new_figure(
        2 * len(PROFILE_SOURCES), n_columns, height_per_row=2.8, width=13.0
    )
    for index, (source_key, _, _) in enumerate(PROFILE_SOURCES):
        by_class = densities.get((source_key, labels.CLASS_COLUMN))
        by_subgroup = densities.get((source_key, labels.SUBGROUP_COLUMN))
        for column in range(n_columns):
            class_name = classes[column] if column < len(classes) else None
            density_ax, cdf_ax = axes[2 * index, column], axes[2 * index + 1, column]
            density_title = (
                f"{class_name}, {_source_title(source_key)}"
                if class_name else _source_title(source_key)
            )
            cdf_title = "Cumulative distribution"
            members = (
                [group for group in by_subgroup.groups
                 if figures._class_of(group) == class_name]
                if by_subgroup is not None and class_name else []
            )
            if class_name is None or by_class is None or not members:
                _empty_panel(density_ax, density_title)
                _empty_panel(cdf_ax, cdf_title)
                continue
            profiles = {group: by_subgroup.cell[group] for group in members}
            counts = {group: by_subgroup.counts.get(group, 0) for group in members}
            reference = by_class.cell.get(class_name)
            _draw_distribution_overlay(
                density_ax, profiles, counts, members, seconds, title=density_title
            )
            _draw_distribution_cdf(cdf_ax, profiles, counts, members, seconds, title=cdf_title)
            if reference is not None:
                # The class the subgroups belong to, over both panels, so a subgroup is read
                # against its own class rather than against the population.
                label = f"{class_name} pooled"
                density_ax.step(
                    seconds, reference, where="mid", color=figures.COLOR_BLACK, linestyle="--",
                    linewidth=figures.LINE_REGULAR, label=label, zorder=4,
                )
                cdf_ax.step(
                    seconds, np.nancumsum(reference), where="post", color=figures.COLOR_BLACK,
                    linestyle="--", linewidth=figures.LINE_REGULAR, label=label, zorder=4,
                )
                density_ax.legend(fontsize=figures.FONT_LABEL, loc="best")
                cdf_ax.legend(
                    fontsize=figures.FONT_LABEL, loc="lower right", bbox_to_anchor=(1.0, 0.08)
                )
    figures.caveat_note(figure)
    return figure


#: The name and unit each tested histogram feature is drawn under, by statistic.
_FEATURE_UNITS: Dict[str, Tuple[str, str]] = {
    "centroid": ("centroid lag", "s"),
    "median": ("median lag", "s"),
    "iqr": ("IQR of lag", "s"),
    "entropy": ("entropy", "nats"),
}


def _feature_label(column: str, per: str = "") -> str:
    """The y label for one tested histogram feature column, or the column itself.

    Args:
        column: The feature column.
        per: A denominator spelled into the unit, for example ``"h"`` for a rate; empty for none.

    Returns:
        ``<name> (<unit>)``, or ``<name> (<unit> per <per>)``.
    """
    for statistic, (name, unit) in _FEATURE_UNITS.items():
        if column == histogram_feature_column(statistic):
            return f"{name} ({unit} per {per})" if per else f"{name} ({unit})"
    return column


def build_histogram_features_figure(
    clock: Clock, features: pd.DataFrame, records: Sequence[Dict[str, Any]]
) -> Any:
    """The tested page for the histogram's shape features: the cells, their $p$ and the effects."""
    return _build_windowed_readouts_figure(
        clock,
        [(column, features) for column in HISTOGRAM_READOUTS],
        records,
        ylabel="seconds, or nats (entropy)",
    )


def _draw_recording_trajectories(
    ax: Any, clock: Clock, features: pd.DataFrame, column: str, *, title: str,
    legend: bool = True,
) -> int:
    """Every recording's own trajectory of one feature, thin, with the class median heavy over it.

    The per-window pages draw one distribution per cell; this draws the *recordings*, so a
    reader can see whether a moving class median is many recordings moving together or a few
    entering and leaving the population -- the composition question the drift test answers in a
    number and this panel answers by eye.

    Args:
        ax: Target axes.
        clock: The clock, for the axis label and its orientation.
        features: :func:`clock_features`' frame.
        column: The feature column.
        title: Panel title.
        legend: Whether to draw the legend, which is the same on every row of the page.

    Returns:
        How many recordings were drawn.
    """
    needed = {"group", "guid", clock.center_column, column}
    if features.empty or not needed <= set(features.columns):
        _empty_panel(ax, title)
        return 0
    frame = features[np.isfinite(np.asarray(features[column], dtype=np.float64))]
    groups = cohort.ordered_groups(sorted(set(frame["group"].astype(str))), labels.CLASS_COLUMN)
    if not groups:
        _empty_panel(ax, title)
        return 0
    colours = figures.group_colors(groups)
    drawn = 0
    for group in groups:
        colour = colours.get(group, figures.COLOR_BLUE)
        block = frame[frame["group"].astype(str) == group]
        for _, recording in block.groupby("guid", sort=True):
            ordered = recording.sort_values(clock.center_column)
            ax.plot(
                np.asarray(ordered[clock.center_column], dtype=np.float64),
                np.asarray(ordered[column], dtype=np.float64),
                color=colour, alpha=0.3, linewidth=figures.LINE_HAIRLINE, marker=".",
                markersize=1.5, zorder=1,
            )
            drawn += 1
        medians = block.groupby(clock.center_column, sort=True)[column].median()
        ax.plot(
            np.asarray(medians.index, dtype=np.float64), np.asarray(medians, dtype=np.float64),
            color=colour, linewidth=figures.LINE_HEAVY, marker="o", markersize=3, zorder=3,
            label=f"{group} median",
        )
    ax.set_title(title)
    ax.set_xlabel(clock.axis_label)
    ax.set_ylabel(_feature_label(column))
    if clock.inverted:
        ax.invert_xaxis()
    else:
        ax.axvline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR, zorder=0)
    if legend:
        ax.legend(fontsize=figures.FONT_LABEL, loc="best")
    figures.style_axes(ax)
    return drawn


def _format_p(value: Any) -> str:
    """A $p$-value for a title: two significant figures, or ``n/a`` when it was not computed."""
    return f"{float(value):.2g}" if value is not None and np.isfinite(float(value)) else "n/a"


def _draw_drift_violins(
    ax: Any, drift: pd.DataFrame, record: Dict[str, Any], column: str, *, title: str
) -> int:
    """One violin per class of the within-recording slopes, zero marked, the omnibus $p$ in the title.

    The class-against-zero tests and the surviving pairs are in ``record`` and the drift tables, not
    on the figure.
    """
    groups = (
        cohort.ordered_groups(sorted(set(drift["group"].astype(str))), labels.CLASS_COLUMN)
        if len(drift) else []
    )
    samples = {
        group: np.asarray(drift.loc[drift["group"].astype(str) == group, "slope_per_h"], dtype=np.float64)
        for group in groups
    }
    omnibus = next((item for item in record.get("omnibus", []) if item["metric"] == column), {})
    p_text = _format_p(omnibus.get("p_holm"))
    drawn = figures.violin_panel(
        ax, samples, title=title if p_text == "n/a" else f"{title}, p = {p_text}",
        ylabel=_feature_label(column, per="h"),
        colors=figures.group_colors(groups), reference=0.0, reference_label="no drift",
    )
    ax.set_xticklabels(
        [f"{group} (n={int(samples[group].size)})" for group in groups],
        rotation=0, ha="center",
    )
    return drawn


def build_histogram_drift_figure(
    clock: Clock,
    features: pd.DataFrame,
    drifts: Dict[str, pd.DataFrame],
    record: Dict[str, Any],
    *,
    readouts: Sequence[str] = HISTOGRAM_READOUTS,
) -> Any:
    """The within-recording drift page: each recording's trajectory, and the slopes by class."""
    figure, axes = figures.new_figure(len(readouts), 2, height_per_row=3.4, width=13.0)
    for row, column in enumerate(readouts):
        _draw_recording_trajectories(
            axes[row, 0], clock, features, column, title=_readout_title(column), legend=row == 0,
        )
        _draw_drift_violins(
            axes[row, 1], drifts.get(column, pd.DataFrame(columns=list(HISTOGRAM_DRIFT_COLUMNS))),
            record, column, title="Slope per hour",
        )
    figures.caveat_note(figure)
    return figure


# =================================================================================================
# Delivery-mode stratified (no_cs vs cs) trajectories and within-mode contrasts
# =================================================================================================
_DELIVERY_MODE_HIST_MAP: Dict[str, str] = {
    "hist_median_s": "top_hist_median_s",
    "hist_iqr_s": "top_hist_iqr_s",
    "hist_entropy_nats": "top_hist_entropy_nats",
}
DELIVERY_MODE_METRICS: Tuple[str, ...] = (
    feature_column(TOP_BAND_KEY, "kl", "centroid"),
    feature_column(SEG_TOP_BAND_KEY, "kl", "centroid"),
    feature_column(TOP_BAND_KEY, "attn", "centroid"),
    band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX),
    feature_column(HIGH_BAND_KEY, "kl", "centroid"),
    *_DELIVERY_MODE_HIST_MAP.values(),
)
DELIVERY_MODE_TRAJECTORY_COLUMNS: Tuple[str, ...] = (
    "clock", "delivery_mode", "class_axis", "metric", "group", "time_bin", "bin_center_h",
    "n_recordings", "mean", "q25", "median", "q75",
)
DELIVERY_MODE_CONTRAST_COLUMNS: Tuple[str, ...] = (
    "clock", "delivery_mode", "class_axis", "window_scope", "metric", "left", "right",
    "time_bin", "bin_center_h", "n_left", "n_right", "mean_diff", "median_diff",
    "ci95_lo", "ci95_hi", "p_value", "cliffs_delta",
)
_FINE_CLASS_ORDER: Tuple[str, ...] = ("hie", "acidosis", "healthy_bg", "healthy_no_bg")


def delivery_mode_of(subgroup: Any) -> Optional[str]:
    """Return ``'no_cs'`` or ``'cs'`` parsed from a subgroup label, or ``None``."""
    if subgroup is None or (isinstance(subgroup, float) and np.isnan(subgroup)):
        return None
    text = str(subgroup).strip()
    if text.endswith("_no_cs"):
        return "no_cs"
    if text.endswith("_cs"):
        return "cs"
    return None


def _fine_class_from_subgroup(subgroup: Any, fallback: Any) -> Any:
    """Resolve four-way clinical class when ``healthy_bg`` and ``healthy_no_bg`` both appear."""
    if subgroup is not None and not (isinstance(subgroup, float) and np.isnan(subgroup)):
        text = str(subgroup).strip()
        for prefix in _FINE_CLASS_ORDER:
            if text.startswith(f"{prefix}_"):
                return prefix
    return fallback


def resolve_delivery_class_axis(
    frame: pd.DataFrame,
) -> Tuple[pd.Series, str, Tuple[Tuple[str, str], ...]]:
    """Choose fine 4-class axis (when bg/no_bg healthy subgroups exist) else 3-class axis."""
    if labels.SUBGROUP_COLUMN in frame.columns:
        subs = {str(v).strip() for v in frame[labels.SUBGROUP_COLUMN].dropna()}
        has_bg = any(s.startswith("healthy_bg_") for s in subs)
        has_no_bg = any(s.startswith("healthy_no_bg_") for s in subs)
        if has_bg and has_no_bg:
            fallback = (
                frame[labels.CLASS_COLUMN]
                if labels.CLASS_COLUMN in frame.columns
                else pd.Series([None] * len(frame), index=frame.index, dtype=object)
            )
            fine = pd.Series(
                [
                    _fine_class_from_subgroup(sub, fb)
                    for sub, fb in zip(frame[labels.SUBGROUP_COLUMN], fallback)
                ],
                index=frame.index,
                dtype=object,
            )
            return (
                fine,
                "fine_class",
                (
                    ("hie", "healthy_bg"),
                    ("acidosis", "healthy_bg"),
                    ("hie", "acidosis"),
                    ("healthy_bg", "healthy_no_bg"),
                ),
            )
    cls = (
        frame[labels.CLASS_COLUMN].astype(object)
        if labels.CLASS_COLUMN in frame.columns
        else pd.Series([None] * len(frame), index=frame.index, dtype=object)
    )
    return cls, labels.CLASS_COLUMN, (("hie", "healthy"), ("acidosis", "healthy"), ("hie", "acidosis"))


def _delivery_class_order_and_colors(
    groups: Sequence[str], class_axis: str
) -> Tuple[List[str], Dict[str, str]]:
    """Consistent worst-first ordering and colour palette for 3-class or fine 4-class panels."""
    unique = sorted({str(g) for g in groups if g is not None and str(g) != ""})
    if class_axis != "fine_class":
        ordered = cohort.ordered_groups(unique, labels.CLASS_COLUMN)
        return ordered, figures.group_colors(ordered)
    rank = {name: idx for idx, name in enumerate(_FINE_CLASS_ORDER)}
    ordered = sorted(unique, key=lambda name: (rank.get(name, len(_FINE_CLASS_ORDER)), name))
    palette = {
        "hie": figures.CLINICAL_CLASS_COLORS["hie"],
        "acidosis": figures.CLINICAL_CLASS_COLORS["acidosis"],
        "healthy_bg": figures.CLINICAL_CLASS_COLORS["healthy"],
        "healthy_no_bg": figures.COLOR_GRAY,
    }
    fallback = figures.group_colors([g for g in ordered if g not in palette])
    return ordered, {**fallback, **palette}


def _bootstrap_mean_diff(
    vals_left: np.ndarray, vals_right: np.ndarray, *, resamples: int, rng: np.random.Generator
) -> Tuple[float, float, float, float, float, float, np.ndarray]:
    """Compute mean/median diff, 95% recording-bootstrap CI, MWU p, Cliff's delta, and draws."""
    n_l, n_r = vals_left.size, vals_right.size
    mean_diff = float(vals_left.mean() - vals_right.mean())
    median_diff = float(np.median(vals_left) - np.median(vals_right))
    draws_l = rng.integers(0, n_l, size=(resamples, n_l))
    draws_r = rng.integers(0, n_r, size=(resamples, n_r))
    boot_diffs = vals_left[draws_l].mean(axis=1) - vals_right[draws_r].mean(axis=1)
    ci_lo, ci_hi = float(np.percentile(boot_diffs, 2.5)), float(np.percentile(boot_diffs, 97.5))
    from scipy import stats as scipy_stats

    try:
        u_stat, p_val = scipy_stats.mannwhitneyu(vals_left, vals_right, alternative="two-sided")
        delta = float(shared_stats.cliffs_delta(float(u_stat), n_l, n_r))
        p_val = float(p_val)
    except ValueError:
        p_val, delta = float("nan"), float("nan")
    return mean_diff, median_diff, ci_lo, ci_hi, p_val, delta, boot_diffs


def delivery_mode_tables(
    clock: Clock,
    binned: pd.DataFrame,
    top_kl_features: pd.DataFrame,
    *,
    resamples: int,
    seed: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, str]:
    """Compute delivery-mode stratified class trajectories and within-mode class contrasts."""
    empty_traj = pd.DataFrame(columns=list(DELIVERY_MODE_TRAJECTORY_COLUMNS))
    empty_con = pd.DataFrame(columns=list(DELIVERY_MODE_CONTRAST_COLUMNS))
    group_series, class_axis, contrast_pairs = resolve_delivery_class_axis(binned)
    needed = {"guid", clock.bin_column, clock.center_column}
    if binned.empty or not needed <= set(binned.columns) or labels.SUBGROUP_COLUMN not in binned.columns:
        return empty_traj, empty_con, class_axis

    work = binned.copy()
    work["_delivery_mode"] = [delivery_mode_of(v) for v in work[labels.SUBGROUP_COLUMN]]
    work["_group"] = group_series
    work = work[work["_delivery_mode"].notna() & work["_group"].notna()].copy()
    if work.empty:
        return empty_traj, empty_con, class_axis

    work["_delivery_mode"] = work["_delivery_mode"].astype(str)
    work["_group"] = work["_group"].astype(str)
    seg_cols = [c for c in DELIVERY_MODE_METRICS if c not in _DELIVERY_MODE_HIST_MAP.values() and c in work.columns]
    per_rec = (
        work.groupby(["_delivery_mode", "_group", clock.bin_column, clock.center_column, "guid"], sort=True)[seg_cols]
        .mean()
        .reset_index()
        .rename(columns={clock.bin_column: "time_bin", clock.center_column: "bin_center_h"})
    )
    if (
        len(top_kl_features)
        and {"guid", clock.bin_column} <= set(top_kl_features.columns)
    ):
        hist_cols = [c for c in _DELIVERY_MODE_HIST_MAP if c in top_kl_features.columns]
        if hist_cols:
            right = (
                top_kl_features[["guid", clock.bin_column, *hist_cols]]
                .drop_duplicates(["guid", clock.bin_column])
                .rename(columns={clock.bin_column: "time_bin", **_DELIVERY_MODE_HIST_MAP})
            )
            per_rec["guid"] = per_rec["guid"].astype(str)
            right["guid"] = right["guid"].astype(str)
            per_rec = per_rec.merge(right, on=["guid", "time_bin"], how="left")
    for dst in DELIVERY_MODE_METRICS:
        if dst not in per_rec.columns:
            per_rec[dst] = float("nan")

    traj_rows: List[Dict[str, Any]] = []
    for mode in ("no_cs", "cs"):
        mode_df = per_rec[per_rec["_delivery_mode"] == mode]
        if mode_df.empty:
            continue
        for metric in DELIVERY_MODE_METRICS:
            for (group, tbin, centre), cell in mode_df.groupby(
                ["_group", "time_bin", "bin_center_h"], sort=True
            ):
                vals = np.asarray(cell[metric], dtype=np.float64)
                vals = vals[np.isfinite(vals)]
                if not vals.size:
                    continue
                traj_rows.append(
                    {
                        "clock": clock.name,
                        "delivery_mode": mode,
                        "class_axis": class_axis,
                        "metric": metric,
                        "group": str(group),
                        "time_bin": int(tbin),
                        "bin_center_h": float(centre),
                        "n_recordings": int(vals.size),
                        "mean": float(vals.mean()),
                        "q25": float(np.percentile(vals, 25)),
                        "median": float(np.percentile(vals, 50)),
                        "q75": float(np.percentile(vals, 75)),
                    }
                )

    minimum = int(shared_stats.MIN_GROUP_SIZE)
    n_boot = max(int(resamples), 1)
    rng = np.random.default_rng(int(seed))
    contrast_rows: List[Dict[str, Any]] = []

    def _emit_contrast(
        scope: str,
        metric: str,
        left: str,
        right: str,
        tbin: float,
        centre: float,
        by_mode_vals: Dict[str, Tuple[np.ndarray, np.ndarray]],
    ) -> None:
        pooled_boots: List[np.ndarray] = []
        pooled_means: List[float] = []
        pooled_medians: List[float] = []
        pooled_nl, pooled_nr = 0, 0
        for mode in ("no_cs", "cs"):
            if mode not in by_mode_vals:
                continue
            vl, vr = by_mode_vals[mode]
            nl, nr = int(vl.size), int(vr.size)
            if nl == 0 and nr == 0:
                continue
            if min(nl, nr) >= minimum:
                md, med_d, lo, hi, pv, cd, b_draws = _bootstrap_mean_diff(
                    vl, vr, resamples=n_boot, rng=rng
                )
                pooled_boots.append(b_draws)
                pooled_means.append(md)
                pooled_medians.append(med_d)
                pooled_nl += nl
                pooled_nr += nr
            else:
                md = med_d = lo = hi = pv = cd = float("nan")
            contrast_rows.append(
                {
                    "clock": clock.name,
                    "delivery_mode": mode,
                    "class_axis": class_axis,
                    "window_scope": scope,
                    "metric": metric,
                    "left": left,
                    "right": right,
                    "time_bin": tbin,
                    "bin_center_h": centre,
                    "n_left": nl,
                    "n_right": nr,
                    "mean_diff": md,
                    "median_diff": med_d,
                    "ci95_lo": lo,
                    "ci95_hi": hi,
                    "p_value": pv,
                    "cliffs_delta": cd,
                }
            )
        if pooled_boots:
            p_draws = np.mean(np.stack(pooled_boots, axis=0), axis=0)
            contrast_rows.append(
                {
                    "clock": clock.name,
                    "delivery_mode": "pooled_within_mode",
                    "class_axis": class_axis,
                    "window_scope": scope,
                    "metric": metric,
                    "left": left,
                    "right": right,
                    "time_bin": tbin,
                    "bin_center_h": centre,
                    "n_left": pooled_nl,
                    "n_right": pooled_nr,
                    "mean_diff": float(np.mean(pooled_means)),
                    "median_diff": float(np.mean(pooled_medians)),
                    "ci95_lo": float(np.percentile(p_draws, 2.5)),
                    "ci95_hi": float(np.percentile(p_draws, 97.5)),
                    "p_value": float("nan"),
                    "cliffs_delta": float("nan"),
                }
            )

    windows = sorted(
        {(int(tb), float(ch)) for tb, ch in zip(per_rec["time_bin"], per_rec["bin_center_h"])}
    )
    overall_by_mode = {
        mode: per_rec[per_rec["_delivery_mode"] == mode].groupby(["_group", "guid"], sort=True)[
            list(DELIVERY_MODE_METRICS)
        ].mean().reset_index()
        for mode in ("no_cs", "cs")
    }
    for metric in DELIVERY_MODE_METRICS:
        for left, right in contrast_pairs:
            # Overall per-recording contrast inside each mode + pooled within mode
            overall_vals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for mode, odf in overall_by_mode.items():
                if odf.empty:
                    continue
                vl = np.asarray(odf.loc[odf["_group"] == left, metric], dtype=np.float64)
                vr = np.asarray(odf.loc[odf["_group"] == right, metric], dtype=np.float64)
                vl, vr = vl[np.isfinite(vl)], vr[np.isfinite(vr)]
                if vl.size or vr.size:
                    overall_vals[mode] = (vl, vr)
            _emit_contrast("overall", metric, left, right, float("nan"), float("nan"), overall_vals)
            # Per-window contrasts
            for tbin, centre in windows:
                wdf = per_rec[per_rec["time_bin"] == tbin]
                w_vals: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
                for mode in ("no_cs", "cs"):
                    mdf = wdf[wdf["_delivery_mode"] == mode]
                    if mdf.empty:
                        continue
                    vl = np.asarray(mdf.loc[mdf["_group"] == left, metric], dtype=np.float64)
                    vr = np.asarray(mdf.loc[mdf["_group"] == right, metric], dtype=np.float64)
                    vl, vr = vl[np.isfinite(vl)], vr[np.isfinite(vr)]
                    if vl.size or vr.size:
                        w_vals[mode] = (vl, vr)
                if w_vals:
                    _emit_contrast("window", metric, left, right, float(tbin), float(centre), w_vals)

    traj_df = (
        pd.DataFrame(traj_rows, columns=list(DELIVERY_MODE_TRAJECTORY_COLUMNS))
        if traj_rows else empty_traj
    )
    con_df = (
        pd.DataFrame(contrast_rows, columns=list(DELIVERY_MODE_CONTRAST_COLUMNS))
        if contrast_rows else empty_con
    )
    return traj_df, con_df, class_axis


def build_delivery_mode_figure(
    clock: Clock,
    traj_df: pd.DataFrame,
    contrasts_df: pd.DataFrame,
    class_axis: str,
) -> Any:
    """Delivery-mode stratified class trajectories (``no_cs`` left, ``cs`` right) and contrasts."""
    modes = (("no_cs", "Vaginal (no_cs)"), ("cs", "Caesarean (cs)"))
    row_specs = (
        (
            feature_column(TOP_BAND_KEY, "kl", "centroid"),
            feature_column(SEG_TOP_BAND_KEY, "kl", "centroid"),
            "stored lag (s)",
            "Top-decile KL lag centroid",
            "pooled top 10%",
            "per-segment top 10%",
        ),
        (
            "top_hist_median_s",
            None,
            "stored lag (s)",
            "Top-decile KL median lag",
            "",
            "",
        ),
        (
            band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX),
            None,
            "share of anchors",
            "Top-decile anchor share",
            "",
            "",
        ),
    )
    figure, axes = figures.new_figure(4, 2, height_per_row=2.7, width=12.5)
    groups_all = traj_df["group"].astype(str).tolist() if len(traj_df) else []
    ordered_groups, colours = _delivery_class_order_and_colors(groups_all, class_axis)

    for r_idx, (metric, companion, ylabel, base_title, solid_lbl, comp_lbl) in enumerate(row_specs):
        drawn_cols = []
        legend_placed = False
        for c_idx, (mode, mode_label) in enumerate(modes):
            ax = axes[r_idx, c_idx]
            title = f"{mode_label}: {base_title}" if r_idx == 0 else base_title
            sub = (
                traj_df[(traj_df["delivery_mode"] == mode) & (traj_df["metric"] == metric)]
                if len(traj_df) else traj_df
            )
            sub_comp = (
                traj_df[(traj_df["delivery_mode"] == mode) & (traj_df["metric"] == companion)]
                if companion and len(traj_df) else pd.DataFrame()
            )
            if sub.empty:
                _empty_panel(ax, title)
                continue
            has_any = False
            for group in ordered_groups:
                cell = sub[sub["group"].astype(str) == group].sort_values("bin_center_h")
                if cell.empty:
                    continue
                has_any = True
                x = cell["bin_center_h"].to_numpy(dtype=np.float64)
                clr = colours.get(group, figures.COLOR_BLUE)
                ax.fill_between(
                    x, cell["q25"].to_numpy(dtype=np.float64), cell["q75"].to_numpy(dtype=np.float64),
                    color=clr, alpha=0.14, linewidth=0,
                )
                ax.plot(
                    x, cell["median"].to_numpy(dtype=np.float64), marker="o", markersize=3,
                    color=clr, linewidth=figures.LINE_EMPHASIS, label=str(group),
                )
                if not sub_comp.empty:
                    ocell = sub_comp[sub_comp["group"].astype(str) == group].sort_values("bin_center_h")
                    if not ocell.empty:
                        ax.plot(
                            ocell["bin_center_h"].to_numpy(dtype=np.float64),
                            ocell["median"].to_numpy(dtype=np.float64),
                            linestyle="--", color=clr, linewidth=figures.LINE_THIN,
                        )
            if not has_any:
                _empty_panel(ax, title)
                continue
            drawn_cols.append(ax)
            ax.set_title(title)
            ax.set_xlabel(clock.axis_label)
            ax.set_ylabel(ylabel)
            if clock.inverted:
                ax.invert_xaxis()
            else:
                ax.axvline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR, zorder=0)
            if r_idx == 0 and not legend_placed:
                _key_legend(ax, classes=True, solid=solid_lbl, dashed=comp_lbl)
                legend_placed = True
            figures.style_axes(ax)
        if len(drawn_cols) == 2:
            lo = min(a.get_ylim()[0] for a in drawn_cols)
            hi = max(a.get_ylim()[1] for a in drawn_cols)
            for a in drawn_cols:
                a.set_ylim(lo, hi)

    # Row 3: Within-delivery-mode class contrasts for top_lag_centroid_kl_s
    contrast_metric = feature_column(TOP_BAND_KEY, "kl", "centroid")
    drawn_contrast_axes = []
    contrast_legend_placed = False
    for c_idx, (mode, mode_label) in enumerate(modes):
        ax = axes[3, c_idx]
        title = "Within-mode class contrasts (top KL centroid)"
        sub = (
            contrasts_df[
                (contrasts_df["delivery_mode"] == mode)
                & (contrasts_df["window_scope"] == "window")
                & (contrasts_df["metric"] == contrast_metric)
            ]
            if len(contrasts_df) else contrasts_df
        )
        usable = sub[np.isfinite(sub["mean_diff"])] if len(sub) else sub
        if usable.empty:
            _empty_panel(ax, title)
            continue
        pairs = list(dict.fromkeys(zip(usable["left"], usable["right"])))
        for p_idx, (left, right) in enumerate(pairs):
            cell = usable[(usable["left"] == left) & (usable["right"] == right)].sort_values("bin_center_h")
            x = cell["bin_center_h"].to_numpy(dtype=np.float64)
            y = cell["mean_diff"].to_numpy(dtype=np.float64)
            lo = cell["ci95_lo"].to_numpy(dtype=np.float64)
            hi = cell["ci95_hi"].to_numpy(dtype=np.float64)
            clr = _PAIR_COLORS[p_idx % len(_PAIR_COLORS)]
            ls = _PAIR_STYLES[p_idx % len(_PAIR_STYLES)]
            ax.fill_between(x, lo, hi, color=clr, alpha=0.14, linewidth=0)
            ax.plot(x, y, marker="o", markersize=3, color=clr, linestyle=ls,
                    linewidth=figures.LINE_EMPHASIS, label=f"{left} vs {right}")
        ax.axhline(0.0, color=figures.COLOR_GRAY, linestyle="--", linewidth=figures.LINE_THIN)
        ax.set_title(title)
        ax.set_xlabel(clock.axis_label)
        ax.set_ylabel("centroid diff (s)")
        if clock.inverted:
            ax.invert_xaxis()
        else:
            ax.axvline(0.0, color=figures.COLOR_GRAY, linestyle=":", linewidth=figures.LINE_REGULAR, zorder=0)
        if not contrast_legend_placed:
            ax.legend(fontsize=figures.FONT_LABEL, loc="best")
            contrast_legend_placed = True
        figures.style_axes(ax)
        drawn_contrast_axes.append(ax)
    if len(drawn_contrast_axes) == 2:
        lo = min(a.get_ylim()[0] for a in drawn_contrast_axes)
        hi = max(a.get_ylim()[1] for a in drawn_contrast_axes)
        for a in drawn_contrast_axes:
            a.set_ylim(lo, hi)

    figures.caveat_note(figure)
    return figure


# =================================================================================================
# The whole-recording table and the headline
# =================================================================================================
#: The whole-recording columns: the high, top, and companion seg_top shares, their centroids and
#: gains, and the hot-lag share. ``cross_subgroup`` reads the first of them.
RECORDING_COLUMNS: Tuple[str, ...] = (
    band_column("high", ANCHOR_FRAC_SUFFIX),
    band_column("top", ANCHOR_FRAC_SUFFIX),
    band_column("seg_top", ANCHOR_FRAC_SUFFIX),
    band_column("gain", ANCHOR_FRAC_SUFFIX),
    feature_column("high", "kl", "centroid"),
    feature_column("high", "kl", "total_nats"),
    feature_column("top", "kl", "centroid"),
    feature_column("top", "attn", "centroid"),
    feature_column("seg_top", "kl", "centroid"),
    feature_column("seg_top", "attn", "centroid"),
    feature_column("rest", "kl", "centroid"),
    feature_column("gain", "kl", "centroid"),
    band_column("high", PRED_GAP_SUFFIX),
    band_column("top", PRED_GAP_SUFFIX),
    band_column("rest", PRED_GAP_SUFFIX),
    band_column("gain", PRED_GAP_SUFFIX),
    HOT_SHARE_COLUMNS["kl"],
)


def recordings_frame(featured: pd.DataFrame) -> pd.DataFrame:
    """One row per recording over the whole evaluated population, no clock.

    The unweighted mean over a recording's segments, which is the chain's middle step and the unit
    every cohort test in the run consumes.
    """
    present = [column for column in RECORDING_COLUMNS if column in featured.columns]
    keys = ["guid", labels.CLASS_COLUMN, labels.SUBGROUP_COLUMN]
    if featured.empty or "guid" not in featured.columns or not present:
        return pd.DataFrame(columns=keys + list(RECORDING_COLUMNS) + ["n_segments"])
    identity = featured.groupby("guid", sort=True)[[c for c in keys[1:] if c in featured.columns]].first()
    means = featured.groupby("guid", sort=True)[present].mean()
    counts = featured.groupby("guid", sort=True).size().rename("n_segments")
    table = pd.concat([identity, means, counts], axis=1).reset_index()
    return table.reindex(columns=keys + list(RECORDING_COLUMNS) + ["n_segments"])


def _finite_or_none(value: Any) -> Optional[float]:
    """A finite float, or ``None`` -- never NaN, which the headline's finiteness check refuses."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def headline_block(
    thresholds: Dict[str, Dict[str, Any]],
    recordings: pd.DataFrame,
    hot: Dict[str, Any],
    usefulness: Dict[str, Any],
    overlap: Dict[str, Any],
) -> Dict[str, Any]:
    """The flat block of scalars the binding's headline entries resolve into."""
    def _mean(column: str) -> Optional[float]:
        if column not in recordings.columns or not len(recordings):
            return None
        values = np.asarray(recordings[column], dtype=np.float64)
        values = values[np.isfinite(values)]
        return _finite_or_none(values.mean()) if values.size else None

    return {
        "high_kl_threshold_nats": _finite_or_none(thresholds["high"]["lo_nats"]),
        "high_kl_centroid_kl_s": _mean(feature_column("high", "kl", "centroid")),
        "high_kl_total_nats": _mean(feature_column("high", "kl", "total_nats")),
        "top_kl_threshold_nats": _finite_or_none(thresholds[TOP_BAND_KEY]["lo_nats"]),
        "top_kl_centroid_kl_s": _mean(feature_column(TOP_BAND_KEY, "kl", "centroid")),
        "seg_top_kl_centroid_kl_s": _mean(feature_column(SEG_TOP_BAND_KEY, "kl", "centroid")),
        "hot_lag_count": int(hot.get("n_lags") or 0),
        "hot_lag_share_kl": _mean(HOT_SHARE_COLUMNS["kl"]),
        # The usefulness three: the high band's forecast gain, its paired difference against the
        # rest band's, and how far the high-KL anchors are the high-gain anchors.
        "high_kl_pred_gap_nats": _mean(band_column(HIGH_BAND_KEY, PRED_GAP_SUFFIX)),
        "high_minus_rest_pred_gap_nats": _finite_or_none(usefulness.get("mean_difference_nats")),
        "high_gain_overlap_share": _finite_or_none(overlap.get("share_of_high_in_gain")),
    }


# =================================================================================================
# Entry point
# =================================================================================================
def _skip(reason: str, n_segments: int) -> Dict[str, Any]:
    """The recorded skip, carrying the protocol's keys and naming its cause."""
    logger.warning(f"{ANALYSIS_DIRNAME}: skipped -- {reason}")
    return {
        "n_samples": None,
        "composition": {},
        "plan": {"capped": True, "skipped": True, "reason": reason},
        "skipped": True,
        "reason": reason,
        "n_segments": int(n_segments),
        "axis_caveat": GROUP_DELAY_CAVEAT,
        "files": [],
    }


def run_lag_high_kl_analysis(
    context: Any,
    *,
    eval_config: Dict[str, Any],
    output_dir: Any,
    probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Select the anchors by pooled KL quantile band and resolve their lag structure on both clocks.

    Args:
        context: The analysis context, read for the per-sample table, the per-anchor table, the
            per-anchor vector sidecar and the collection's lag block. No model is touched, so this
            runs against a finished run directory with no checkpoint and no GPU.
        eval_config: The validated block, read for ``max_hours_before_delivery`` and
            ``event_lag_window_s``. The quantile bands are module constants, for the reason the
            significance level is.
        output_dir: The results directory; this analysis writes into its own subdirectory.
        probe: The loader probe's record. Unused: the population is what the tables know.

    Returns:
        The protocol's keys, the thresholds and what each band selected, the hot-lag set, the
        headline block, the per-clock populations and significance, and the paths written. A
        recorded skip -- naming its cause -- when the table is empty, when the run predates the
        per-anchor vector sidecar, or when no anchor carries a finite KL.
    """
    collection = context.collection
    per_sample = cohort.within_horizon(
        collection.per_sample, eval_config.get("max_hours_before_delivery")
    )
    if per_sample.empty:
        return _skip("the collected per-sample table was empty", 0)

    lag = dict(dict(getattr(collection, "results", None) or {}).get("lag") or {})
    n_lags = int(lag.get("n_lags") or 0)
    if n_lags <= 0:
        return _skip(
            "the collection record carries no lag geometry, so there is no axis to resolve a "
            "profile against",
            len(per_sample),
        )
    seconds = compensated_seconds_axis(n_lags, int(lag.get("delay_steps") or 0))

    maps = {
        name: array
        for name, array in dict(getattr(collection, "anchor_vectors", None) or {}).items()
        if np.asarray(array).ndim == 2 and int(np.asarray(array).shape[1]) == n_lags
    }
    per_anchor = getattr(collection, "per_anchor", pd.DataFrame())
    if KL_MAP_KEY not in maps or per_anchor is None or len(per_anchor) == 0:
        return _skip(
            f"the run carries no {n_lags}-wide {KL_MAP_KEY!r} per-anchor vector sidecar beside "
            "its per-anchor table, so no anchor's lag map can be read; a directory collected "
            "before the sidecar existed is a partial input, not a broken one -- re-collect to "
            "produce it",
            len(per_sample),
        )
    if int(np.asarray(maps[KL_MAP_KEY]).shape[0]) != len(per_anchor):
        return _skip(
            f"the {KL_MAP_KEY!r} sidecar holds {int(np.asarray(maps[KL_MAP_KEY]).shape[0])} row(s) "
            f"against {len(per_anchor)} per-anchor rows, so it cannot be aligned with the table",
            len(per_sample),
        )

    population = anchor_population(per_sample, per_anchor)
    if population.rows.size == 0:
        return _skip(
            "no anchor of the evaluated population carries a finite KL, or the per-anchor table "
            f"lacks {SAMPLE_INDEX_COLUMN!r} / {KL_COLUMN!r}",
            len(per_sample),
        )

    thresholds = band_thresholds(population)
    featured, profiles, selection = add_feature_columns(
        per_sample, population, maps, thresholds, seconds
    )
    hot = selection.pop("hot_mask")
    masks = selection.pop("masks")

    directory = Path(output_dir) / ANALYSIS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    identity = per_recording_labels(per_sample)

    classes = (
        np.asarray(per_sample[labels.CLASS_COLUMN].astype(object))[population.sample_rows]
        if labels.CLASS_COLUMN in per_sample.columns
        else np.full(population.rows.size, None, dtype=object)
    )
    high = masks[HIGH_BAND_KEY]
    argmax_table, field, edges = argmax_by_quantile(population, classes, n_lags, seconds)
    enrichment = contraction_enrichment(
        population, high, per_sample, float(eval_config.get("event_lag_window_s", 120.0))
    )
    recordings = recordings_frame(featured)
    # The usefulness half: is the coupling where the forecast gain is?
    gain_table, gain_edges = gain_by_kl_quantile(population, per_sample)
    argmax_gain = gain_by_argmax(population, {k: masks[k] for k in (HIGH_BAND_KEY, REST_BAND_KEY, GAIN_BAND_KEY) if k in masks}, n_lags, seconds)
    overlap = band_overlap(masks)
    usefulness = usefulness_test(
        recordings,
        resamples=int(eval_config.get("bootstrap_resamples", shared_stats.DEFAULT_BOOTSTRAP_RESAMPLES)),
        seed=int(eval_config.get("seed", 0)),
    )
    occlusion_bands = {
        str(name): (int(span[0]), int(span[1]))
        for name, span in (eval_config.get("occlusion_bands") or {}).items()
        if isinstance(span, (list, tuple)) and len(span) == 2
    }
    consistency, consistency_record = occlusion_consistency(
        output_dir, featured, profiles, occlusion_bands, seconds
    )

    # --- The clocks ------------------------------------------------------------------------------
    resamples = int(
        eval_config.get("bootstrap_resamples", shared_stats.DEFAULT_BOOTSTRAP_RESAMPLES)
    )
    seed = int(eval_config.get("seed", 0))
    clocks: List[Dict[str, Any]] = []
    significance: List[Dict[str, Any]] = []
    per_recording_tables: List[pd.DataFrame] = []
    trajectory: List[Dict[str, Any]] = []
    profile_tables: List[pd.DataFrame] = []
    histogram_tables: List[pd.DataFrame] = []
    histogram_features: List[Dict[str, Any]] = []
    distance_tables: List[pd.DataFrame] = []
    histogram_census: Dict[str, Any] = {}
    histogram_significance: List[Dict[str, Any]] = []
    drift_records: List[Dict[str, Any]] = []
    drift_tables: List[pd.DataFrame] = []
    top_decile_significance: List[Dict[str, Any]] = []
    top_decile_drift_records: List[Dict[str, Any]] = []
    top_decile_drift_tables: List[pd.DataFrame] = []
    delivery_mode_trajectories: List[pd.DataFrame] = []
    delivery_mode_contrasts: List[pd.DataFrame] = []
    delivery_mode_axes: Dict[str, str] = {}
    written: List[str] = []
    for clock in CLOCKS:
        binned, record = clock_rows(clock, featured)
        if binned.empty:
            record.update({"drawn": False, "reason": f"no segment could be placed on the {clock.name} clock"})
            clocks.append(record)
            continue
        frames = {
            axis: cohort.per_recording_in_bins(
                binned, FEATURE_COLUMNS, group_column=axis,
                bin_column=clock.bin_column, center_column=clock.center_column,
            )
            for axis in labels.GROUP_COLUMNS
        }
        per_recording_tables.append(recording_table(clock, binned, identity))
        rows: List[Dict[str, Any]] = []
        for axis, frame in frames.items():
            for column in FEATURE_COLUMNS:
                for row in cohort.trajectory_rows(
                    narrow(frame, column, clock.bin_column, clock.center_column),
                    column, metric=column,
                    bin_column=clock.bin_column, center_column=clock.center_column,
                ):
                    rows.append({"clock": clock.name, "group_column": axis, **row})
        trajectory.extend(rows)
        class_frame = frames.get(labels.CLASS_COLUMN, pd.DataFrame())
        records = [analyse_windows(clock, class_frame, column) for column in READOUTS]
        significance.extend(records)
        for band in ANCHOR_BANDS:
            windows, centres, fields = window_profiles(clock, binned, profiles.get(f"{band.key}_kl"), n_lags)
            profile_tables.append(profile_frame(clock, band.key, windows, centres, fields, seconds))
            if band.key == HIGH_BAND_KEY:
                written.append(str(figures.render_figure(
                    build_clock_figure(clock, windows, centres, fields, rows, seconds),
                    directory / clock.figure,
                ).name))
            elif band.key == TOP_BAND_KEY:
                written.append(str(figures.render_figure(
                    build_top_decile_clock_figure(clock, windows, centres, fields, rows, seconds),
                    directory / clock.top_decile_figure,
                ).name))
        written.append(str(figures.render_figure(
            build_windows_figure(clock, class_frame, records), directory / clock.windows_figure
        ).name))

        # --- The same selection read as a distribution rather than as a handful of scalars --------
        # Both profile sources, because the two weight the selected timesteps differently: the
        # attention counts each once, the attribution in proportion to how far it moved the belief.
        # No extra pass over the sidecar -- the restricted profiles were built in
        # ``add_feature_columns`` and this is a second reading of them.
        clock_cells: Dict[Tuple[str, str], HistogramCells] = {}
        clock_distances: List[pd.DataFrame] = []
        # The per-recording features of the tested (band, source), kept for the two tested pages
        # below; empty with its schema when that combination produced nothing.
        empty_hist_feat = clock_features(
            clock, histogram_feature_frame(pd.DataFrame(), seconds)[0]
        )
        tested_features = empty_hist_feat
        top_features = empty_hist_feat
        for band_key in HISTOGRAM_BANDS:
            for source_key, _, _ in PROFILE_SOURCES:
                densities = recording_densities(
                    clock, binned, profiles.get(f"{band_key}_{source_key}"), n_lags
                )
                cells = histogram_cells(densities, n_lags)
                clock_cells[(band_key, source_key)] = cells
                histogram_tables.append(
                    histogram_frame(clock, band_key, source_key, densities, seconds)
                )
                features, census = histogram_feature_frame(densities, seconds)
                if (band_key, source_key) == (HISTOGRAM_TESTED_BAND, HISTOGRAM_TESTED_SOURCE):
                    tested_features = clock_features(clock, features)
                if (band_key, source_key) == (TOP_BAND_KEY, HISTOGRAM_TESTED_SOURCE):
                    top_features = clock_features(clock, features)
                histogram_features.extend(
                    histogram_feature_rows(clock, band_key, source_key, features)
                )
                clock_distances.append(
                    distance_frame(clock, band_key, source_key, cells, seconds)
                )
                histogram_census[f"{clock.name}/{band_key}/{source_key}"] = {
                    **census,
                    "n_cells": len(cells.cell),
                    "n_windows": len(cells.windows),
                    "n_classes": len(cells.groups),
                }
        clock_distance = _concat_tables(clock_distances, HISTOGRAM_DISTANCE_COLUMNS)
        distance_tables.append(clock_distance)
        written.append(str(figures.render_figure(
            build_histogram_figure(clock, clock_cells, clock_distance, seconds),
            directory / clock.histogram_figure,
        ).name))
        written.append(str(figures.render_figure(
            build_top_decile_histogram_figure(clock, clock_cells, clock_distance, seconds),
            directory / clock.top_decile_histogram_figure,
        ).name))

        # --- The tested half of the histogram: the shape features across classes per window, --
        # --- and each recording's own drift of them along the clock ---------------------------
        # The same three layers of inference, through the same functions, as the two shipped
        # readouts; the features are one more set of columns on a per-recording frame.
        feature_records = [
            {
                **analyse_windows(clock, tested_features, column),
                "band": HISTOGRAM_TESTED_BAND,
                "source": HISTOGRAM_TESTED_SOURCE,
            }
            for column in HISTOGRAM_READOUTS
        ]
        histogram_significance.extend(feature_records)
        drifts = {
            column: recording_drift(
                clock, HISTOGRAM_TESTED_BAND, HISTOGRAM_TESTED_SOURCE, tested_features, column
            )
            for column in HISTOGRAM_READOUTS
        }
        drift_tables.extend(drifts.values())
        drift_record = analyse_drift(clock, HISTOGRAM_TESTED_BAND, HISTOGRAM_TESTED_SOURCE, drifts)
        drift_records.append(drift_record)
        written.append(str(figures.render_figure(
            build_histogram_features_figure(clock, tested_features, feature_records),
            directory / clock.features_figure,
        ).name))
        written.append(str(figures.render_figure(
            build_histogram_drift_figure(clock, tested_features, drifts, drift_record),
            directory / clock.drift_figure,
        ).name))

        # --- Last-decile (``top``) tests & drift, and delivery-mode stratified trajectories ------
        top_clock_records = [
            {
                **analyse_windows(clock, class_frame, band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX)),
                "band": TOP_BAND_KEY,
                "source": "anchor",
            },
            *[
                {
                    **analyse_windows(clock, top_features, column),
                    "band": TOP_BAND_KEY,
                    "source": HISTOGRAM_TESTED_SOURCE,
                }
                for column in TOP_DECILE_HISTOGRAM_READOUTS
            ],
        ]
        top_decile_significance.extend(top_clock_records)
        written.append(str(figures.render_figure(
            build_top_decile_windows_figure(clock, class_frame, top_features, top_clock_records),
            directory / clock.top_decile_windows_figure,
        ).name))
        top_drifts = {
            column: recording_drift(
                clock, TOP_BAND_KEY, HISTOGRAM_TESTED_SOURCE, top_features, column
            )
            for column in TOP_DECILE_DRIFT_READOUTS
        }
        top_decile_drift_tables.extend(top_drifts.values())
        top_drift_record = analyse_drift(clock, TOP_BAND_KEY, HISTOGRAM_TESTED_SOURCE, top_drifts)
        top_decile_drift_records.append(top_drift_record)
        written.append(str(figures.render_figure(
            build_histogram_drift_figure(
                clock, top_features, top_drifts, top_drift_record,
                readouts=TOP_DECILE_DRIFT_READOUTS,
            ),
            directory / clock.top_decile_drift_figure,
        ).name))

        dm_traj, dm_con, dm_axis = delivery_mode_tables(
            clock, binned, top_features, resamples=resamples, seed=seed
        )
        delivery_mode_trajectories.append(dm_traj)
        delivery_mode_contrasts.append(dm_con)
        delivery_mode_axes[clock.name] = dm_axis
        written.append(str(figures.render_figure(
            build_delivery_mode_figure(clock, dm_traj, dm_con, dm_axis),
            directory / clock.delivery_mode_figure,
        ).name))
        record.update(
            {
                "n_significant_histogram_windows": {
                    r["metric_column"]: r.get("n_significant_windows", 0) for r in feature_records
                },
                "n_recordings_with_drift": {
                    column: int(table["guid"].nunique()) if len(table) else 0
                    for column, table in drifts.items()
                },
                "n_significant_top_decile_windows": {
                    r["metric_column"]: r.get("n_significant_windows", 0) for r in top_clock_records
                },
            }
        )
        record.update(
            {
                "drawn": True,
                "n_recordings": record.get(
                    "n_recordings_eligible",
                    int(class_frame["guid"].nunique()) if len(class_frame) else 0,
                ),
                "n_significant_windows": {
                    r["metric_column"]: r.get("n_significant_windows", 0) for r in records
                },
            }
        )
        clocks.append(record)

    # --- The whole-population cohort histogram: by class and by subgroup, no clock ----------------
    # The eight-cohort question the clock pages cannot ask, on the high band and top decile.
    cohort_tables: List[pd.DataFrame] = []
    cohort_blocks: Dict[Tuple[str, str], CohortDensities] = {}
    top_cohort_tables: List[pd.DataFrame] = []
    top_cohort_blocks: Dict[Tuple[str, str], CohortDensities] = {}
    for source_key, _, _ in PROFILE_SOURCES:
        for axis in labels.GROUP_COLUMNS:
            block = cohort_densities(
                featured, profiles.get(f"{HIGH_BAND_KEY}_{source_key}"), n_lags, axis
            )
            cohort_blocks[(source_key, axis)] = block
            cohort_tables.append(
                cohort_histogram_frame(HIGH_BAND_KEY, source_key, axis, block, seconds)
            )
            top_block = cohort_densities(
                featured, profiles.get(f"{TOP_BAND_KEY}_{source_key}"), n_lags, axis
            )
            top_cohort_blocks[(source_key, axis)] = top_block
            top_cohort_tables.append(
                cohort_histogram_frame(TOP_BAND_KEY, source_key, axis, top_block, seconds)
            )
    _concat_tables(cohort_tables, COHORT_HISTOGRAM_COLUMNS).to_csv(
        directory / COHORT_HISTOGRAM_FILENAME, index=False
    )
    written.append(str(figures.render_figure(
        build_subgroup_histogram_figure(cohort_blocks, seconds),
        directory / SUBGROUP_HISTOGRAM_FIGURE,
    ).name))
    _concat_tables(top_cohort_tables, COHORT_HISTOGRAM_COLUMNS).to_csv(
        directory / TOP_DECILE_COHORT_HISTOGRAM_FILENAME, index=False
    )
    written.append(str(figures.render_figure(
        build_subgroup_histogram_figure(top_cohort_blocks, seconds),
        directory / TOP_DECILE_SUBGROUP_HISTOGRAM_FIGURE,
    ).name))

    # --- The run-level pages and the tables ------------------------------------------------------
    written.append(str(figures.render_figure(
        build_selection_figure(
            population, classes, np.asarray(per_sample["guid"].astype(str)), thresholds,
            profiles, hot, field, edges, enrichment, seconds,
        ),
        directory / SELECTION_FIGURE,
    ).name))
    written.append(str(figures.render_figure(
        build_usefulness_figure(
            gain_table, argmax_gain, profiles, overlap, usefulness, consistency, seconds
        ),
        directory / USEFULNESS_FIGURE,
    ).name))

    pd.DataFrame(
        [
            {"band": key, **{k: v for k, v in value.items() if not isinstance(v, dict)}}
            for key, value in selection["bands"].items()
        ]
    ).to_csv(directory / THRESHOLDS_FILENAME, index=False)
    pd.DataFrame(
        {
            "lag_step": np.arange(n_lags, dtype=np.int64),
            "compensated_seconds": seconds,
            "pooled_attribution_nats": selection["hot_lags"]["pooled_attribution_nats"],
            "hot": hot.astype(bool),
            **{
                f"pooled_{band.key}_kl_nats": (
                    np.nanmean(profiles[f"{band.key}_kl"], axis=0)
                    if f"{band.key}_kl" in profiles and np.isfinite(profiles[f"{band.key}_kl"]).any()
                    else np.full(n_lags, np.nan)
                )
                for band in ANCHOR_BANDS
            },
            "pooled_gain_weighted_attention": (
                np.nanmean(profiles["gainw_attn"], axis=0)
                if "gainw_attn" in profiles and np.isfinite(profiles["gainw_attn"]).any()
                else np.full(n_lags, np.nan)
            ),
        }
    ).to_csv(directory / SELECTION_FILENAME, index=False)
    gain_table.to_csv(directory / GAIN_BY_QUANTILE_FILENAME, index=False)
    argmax_gain.to_csv(directory / GAIN_BY_ARGMAX_FILENAME, index=False)
    consistency.to_csv(directory / OCCLUSION_CONSISTENCY_FILENAME, index=False)
    recordings.to_csv(directory / RECORDINGS_FILENAME, index=False)
    _concat_tables(
        per_recording_tables,
        ["clock", "guid", *identity.columns, "time_bin", "bin_center_h", *FEATURE_COLUMNS],
    ).to_csv(directory / PER_RECORDING_FILENAME, index=False)
    leading = [
        "clock", "group_column", "metric", "group", "time_bin", "bin_center_h",
        "n_recordings", "mean", "q25", "median", "q75",
    ]
    # Every field the shared cell summary carries, after the leading keys.
    table = pd.DataFrame(trajectory)
    table.reindex(
        columns=leading + [name for name in table.columns if name not in leading]
    ).to_csv(directory / TRAJECTORY_FILENAME, index=False)
    (
        pd.concat(profile_tables, ignore_index=True)
        if profile_tables else profile_frame(CLOCKS[0], "high", [], [], [], seconds)
    ).to_csv(directory / PROFILE_FILENAME, index=False)
    # Empty frames are dropped before the concat rather than passed to it: a source the sidecar
    # does not carry contributes a frame with the right columns and no rows, and pandas warns that
    # a future version will let such a frame decide the result's dtypes.
    _concat_tables(histogram_tables, HISTOGRAM_COLUMNS).to_csv(
        directory / HISTOGRAM_FILENAME, index=False
    )
    table = pd.DataFrame(histogram_features)
    table.reindex(
        columns=list(HISTOGRAM_FEATURE_TABLE_COLUMNS)
        + [name for name in table.columns if name not in HISTOGRAM_FEATURE_TABLE_COLUMNS]
    ).to_csv(directory / HISTOGRAM_FEATURES_FILENAME, index=False)
    _concat_tables(distance_tables, HISTOGRAM_DISTANCE_COLUMNS).to_csv(
        directory / HISTOGRAM_DISTANCE_FILENAME, index=False
    )
    _tagged_frame(significance_frame, histogram_significance).to_csv(
        directory / HISTOGRAM_SIGNIFICANCE_FILENAME, index=False
    )
    _tagged_frame(pairwise_frame, histogram_significance).to_csv(
        directory / HISTOGRAM_PAIRWISE_FILENAME, index=False
    )
    _concat_tables(drift_tables, HISTOGRAM_DRIFT_COLUMNS).to_csv(
        directory / HISTOGRAM_DRIFT_FILENAME, index=False
    )
    drift_summary_frame(drift_records).to_csv(
        directory / HISTOGRAM_DRIFT_SUMMARY_FILENAME, index=False
    )
    significance_frame(significance).to_csv(directory / SIGNIFICANCE_FILENAME, index=False)
    pairwise_frame(significance).to_csv(directory / PAIRWISE_FILENAME, index=False)
    _tagged_frame(significance_frame, top_decile_significance).to_csv(
        directory / TOP_DECILE_SIGNIFICANCE_FILENAME, index=False
    )
    _tagged_frame(pairwise_frame, top_decile_significance).to_csv(
        directory / TOP_DECILE_PAIRWISE_FILENAME, index=False
    )
    _concat_tables(top_decile_drift_tables, HISTOGRAM_DRIFT_COLUMNS).to_csv(
        directory / TOP_DECILE_DRIFT_FILENAME, index=False
    )
    drift_summary_frame(top_decile_drift_records).to_csv(
        directory / TOP_DECILE_DRIFT_SUMMARY_FILENAME, index=False
    )
    _concat_tables(delivery_mode_trajectories, DELIVERY_MODE_TRAJECTORY_COLUMNS).to_csv(
        directory / DELIVERY_MODE_TRAJECTORY_FILENAME, index=False
    )
    _concat_tables(delivery_mode_contrasts, DELIVERY_MODE_CONTRAST_COLUMNS).to_csv(
        directory / DELIVERY_MODE_CONTRASTS_FILENAME, index=False
    )
    argmax_table.to_csv(directory / ARGMAX_FILENAME, index=False)
    enrichment.to_csv(directory / CONTRACTION_FILENAME, index=False)

    files = [
        THRESHOLDS_FILENAME, SELECTION_FILENAME, RECORDINGS_FILENAME, PER_RECORDING_FILENAME,
        TRAJECTORY_FILENAME, PROFILE_FILENAME, SIGNIFICANCE_FILENAME, PAIRWISE_FILENAME,
        ARGMAX_FILENAME, CONTRACTION_FILENAME, GAIN_BY_QUANTILE_FILENAME,
        GAIN_BY_ARGMAX_FILENAME, OCCLUSION_CONSISTENCY_FILENAME, HISTOGRAM_FILENAME,
        HISTOGRAM_FEATURES_FILENAME, HISTOGRAM_DISTANCE_FILENAME,
        HISTOGRAM_SIGNIFICANCE_FILENAME, HISTOGRAM_PAIRWISE_FILENAME, HISTOGRAM_DRIFT_FILENAME,
        HISTOGRAM_DRIFT_SUMMARY_FILENAME, COHORT_HISTOGRAM_FILENAME,
        TOP_DECILE_SIGNIFICANCE_FILENAME, TOP_DECILE_PAIRWISE_FILENAME,
        TOP_DECILE_DRIFT_FILENAME, TOP_DECILE_DRIFT_SUMMARY_FILENAME,
        TOP_DECILE_COHORT_HISTOGRAM_FILENAME, DELIVERY_MODE_TRAJECTORY_FILENAME,
        DELIVERY_MODE_CONTRASTS_FILENAME, *written,
    ]
    drawn = [record for record in clocks if record.get("drawn")]
    logger.info(
        f"{ANALYSIS_DIRNAME}: high band >= {thresholds['high']['lo_nats']:.4g} nats selected "
        f"{selection['bands']['high']['n_anchors_selected']} of "
        f"{selection['bands']['high']['n_anchors_population']} anchors; "
        f"{selection['hot_lags']['n_lags']} hot lag(s); {len(drawn)} of {len(CLOCKS)} clock(s) drawn; "
        f"{sum(r.get('n_significant_windows', 0) for r in significance)} significant window(s) "
        f"across {len(significance)} Holm family(ies); histogram features: "
        f"{sum(r.get('n_significant_windows', 0) for r in histogram_significance)} significant "
        f"window(s) across {len(histogram_significance)} family(ies), "
        f"{sum(r['n_classes_drifting'] for r in drift_records)} drifting class(es) and "
        f"{sum(r['n_features_differing'] for r in drift_records)} feature(s) whose drift differs "
        f"by class"
    )
    return {
        "n_samples": scored_sample_count(featured, band_column("high", ANCHOR_FRAC_SUFFIX)),
        "composition": {
            record["clock"]: {
                "n_segments": record.get("n_segments", 0),
                "n_recordings": record.get("n_recordings", 0),
                "n_windows": record.get("n_windows", 0),
            }
            for record in clocks
        },
        # Capped: the second clock scores the recordings that carry an onset only, a strict
        # subset of the evaluated cohort, so the coverage block must read this as a different
        # population by design rather than as a disagreement.
        "plan": {
            "capped": True,
            "reason": (
                "the second-stage half is scored over the recordings that carry an onset only, "
                "which is a subset of the evaluated cohort"
            ),
            "tested_features": len(READOUTS) + len(HISTOGRAM_READOUTS),
        },
        "population": {
            "n_anchors": int(population.rows.size),
            "n_segments": int(len(per_sample)),
            "n_recordings": int(per_sample["guid"].nunique()) if "guid" in per_sample else 0,
            "pooled_over": "every scored anchor of every clinical class within the run's horizon",
        },
        "thresholds": thresholds,
        "bands": selection["bands"],
        "hot_lags": selection["hot_lags"],
        "sources": selection["sources"],
        "headline": headline_block(
            thresholds, recordings, selection["hot_lags"], usefulness, overlap
        ),
        "usefulness": {
            **usefulness,
            "gain_column": population.gain_column,
            "gain_by_kl_quantile_edges_nats": gain_edges,
            "overlap": overlap,
            "occlusion_consistency": consistency_record,
        },
        "argmax_by_quantile": {
            "n_bins": int(N_KL_QUANTILE_BINS),
            "edges_nats": edges,
            "n_anchors": int((population.argmax_lag >= 0).sum()),
        },
        "contraction_enrichment": {
            **enrichment_summary(enrichment),
            "event_lag_window_s": float(eval_config.get("event_lag_window_s", 120.0)),
        },
        "lag_histogram": {
            "note": HISTOGRAM_NOTE,
            "bands": list(HISTOGRAM_BANDS),
            "sources": [key for key, _, _ in PROFILE_SOURCES],
            "statistics": list(HISTOGRAM_STATISTICS),
            "omitted_statistics": {
                "total_nats": "identically 1 on a normalised histogram",
                "peak_nats": (
                    "the modal share, which the column suffix would spell in nats; peak_mass "
                    "reports the same concentration in the right unit"
                ),
            },
            "distance": {
                "comparisons": [CLASS_PAIR_COMPARISON, WINDOW_DRIFT_COMPARISON],
                "jensen_shannon": "distance, base 2, bounded in [0, 1] -- do the cells overlap",
                "wasserstein_s": (
                    "1-Wasserstein in seconds on the compensated axis -- how far the distribution "
                    "moved"
                ),
                "centroid_delta_s": (
                    "left minus right, worst cohort first, so positive means the more severe class "
                    "sits at the longer lag"
                ),
                "min_recordings_per_cell": int(shared_stats.MIN_GROUP_SIZE),
                "tested": False,
            },
            "census": histogram_census,
            # The clock-free half: the same distributions pooled over the whole population, by
            # class and by subgroup, with the recordings behind every cohort curve.
            "whole_population": {
                "band": HIGH_BAND_KEY,
                "note": (
                    "each recording's selected-anchor profile averaged over every one of its "
                    "segments, normalised once, then averaged over the recordings of the cohort; "
                    "no clock, no window, every recording counts once. Descriptive: no test."
                ),
                "n_recordings": {
                    f"{source_key}/{axis}": dict(block.counts)
                    for (source_key, axis), block in cohort_blocks.items()
                },
            },
            # The tested half: which features, on which band and source, and what came of it. The
            # per-window and pairwise detail is on the two CSVs, as it is for the shipped readouts.
            "tested": {
                "band": HISTOGRAM_TESTED_BAND,
                "source": HISTOGRAM_TESTED_SOURCE,
                "statistics": list(HISTOGRAM_TESTED_STATISTICS),
                "readouts": list(HISTOGRAM_READOUTS),
                "n_holm_families": len(histogram_significance),
                "significance": [
                    {
                        key: value for key, value in record.items()
                        if key not in ("per_window", "pairwise")
                    }
                    for record in histogram_significance
                ],
                "drift": {
                    "min_windows": int(MIN_DRIFT_WINDOWS),
                    "forward_time": (
                        "slopes are per hour of forward labour time, so positive means the "
                        "feature rises as delivery approaches on both clocks"
                    ),
                    "families": (
                        "per clock, two: every (feature, class) slope against zero, and every "
                        "feature's omnibus across classes; Holm within each"
                    ),
                    "records": drift_records,
                },
            },
        },
        "top_decile": {
            "primary_band": TOP_BAND_KEY,
            "companion_band": SEG_TOP_BAND_KEY,
            "readouts": [band_column(TOP_BAND_KEY, ANCHOR_FRAC_SUFFIX), *TOP_DECILE_HISTOGRAM_READOUTS],
            "drift_readouts": list(TOP_DECILE_DRIFT_READOUTS),
            "significance": [
                {
                    key: value for key, value in record.items()
                    if key not in ("per_window", "pairwise")
                }
                for record in top_decile_significance
            ],
            "drift_records": top_decile_drift_records,
        },
        "delivery_mode": {
            "metrics": list(DELIVERY_MODE_METRICS),
            "class_axis_by_clock": delivery_mode_axes,
        },
        "bin_width_hours": float(TRAJECTORY_BIN_HOURS),
        "n_lags": n_lags,
        "lag_support": read_lag_support(output_dir),
        "statistic_thresholds": {
            "degenerate_peak_to_median": float(DEGENERATE_PEAK_TO_MEDIAN),
            "degenerate_zero_fraction": float(DEGENERATE_ZERO_FRACTION),
        },
        "features": list(FEATURE_COLUMNS),
        "readouts": list(READOUTS),
        "method": METHOD,
        "untested_note": UNTESTED_NOTE,
        "selection_note": SELECTION_NOTE,
        "axis_caveat": GROUP_DELAY_CAVEAT,
        "clocks": clocks,
        "significance": [
            {key: value for key, value in record.items() if key not in ("per_window", "pairwise")}
            for record in significance
        ],
        "files": files,
    }
