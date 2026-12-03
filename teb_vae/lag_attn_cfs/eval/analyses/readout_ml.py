r"""Unsupervised clustering, supervised classification, and delivery-horizon trajectories of model readouts.

**Classical ML over model readouts, not a probe on latent trajectories.** Every feature here is a
quantity the model already computed during the collection pass — forecast errors and log-likelihoods,
source-conditioned KL divergence and its clock/shuffle controls, prior/posterior latent statistics,
lag-attention profiles, and their $0.5\text{-h}$ trajectories toward delivery — summarised at
**recording level** (``guid``) so overlapping segments never leak across CV folds or pseudo-replicate.
"""
from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats as scipy_stats
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    adjusted_rand_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from teb_vae.lag_attn_cfs.eval import cohort, figures_seam as figures
from teb_vae.lag_attn_cfs.eval._reuse import labels
from teb_vae.lag_attn_cfs.eval.frames import scored_sample_count
from teb_vae.lag_attn_cfs.eval.lag_axis import GROUP_DELAY_CAVEAT, compensated_seconds_axis
from teb_vae.lag_attn_cfs.eval.report_seam import json_safe

#: This analysis's subdirectory under ``eval_results/``.
ANALYSIS_DIRNAME = "readout_ml"

#: Output tables and JSON summary.
FEATURES_FILENAME = "readout_ml_features.csv"
CATALOG_FILENAME = "readout_ml_feature_catalog.csv"
UNSUPERVISED_METRICS_FILENAME = "readout_ml_unsupervised_metrics.csv"
CLUSTERS_FILENAME = "readout_ml_clusters.csv"
CLASSIFICATION_FILENAME = "readout_ml_classification.csv"
PREDICTIONS_FILENAME = "readout_ml_predictions.csv"
IMPORTANCE_FILENAME = "readout_ml_importance.csv"
TTD_CLASSIFICATION_FILENAME = "readout_ml_ttd_classification.csv"
SUMMARY_JSON_FILENAME = "readout_ml_summary.json"

#: Output figure stems (rendered to the active figure format via ``figures_seam``).
UNSUPERVISED_FIGURE = "readout_ml_unsupervised"
CLUSTER_PROFILES_FIGURE = "readout_ml_cluster_profiles"
FAMILY_ABLATION_FIGURE = "readout_ml_family_ablation"
ROC_PR_FIGURE = "readout_ml_roc_pr"
TTD_TRAJECTORY_FIGURE = "readout_ml_ttd_trajectory"
FEATURE_IMPORTANCE_FIGURE = "readout_ml_feature_importance"

#: Ordered readout families and feature sets evaluated in ablations.
FAMILY_ORDER: Tuple[str, ...] = (
    "forecast",
    "kld_coupling",
    "latent",
    "lag_attention",
    "trajectory",
)
STATIC_FAMILIES: Tuple[str, ...] = ("forecast", "kld_coupling", "latent", "lag_attention")
FEATURE_SET_ORDER: Tuple[str, ...] = (*FAMILY_ORDER, "all_static", "all_with_trajectory")

FAMILY_DISPLAY: Dict[str, str] = {
    "forecast": "Forecast",
    "kld_coupling": "KLD & Coupling",
    "latent": "Latent",
    "lag_attention": "Lag & Attention",
    "trajectory": "Trajectory",
    "all_static": "All static",
    "all_with_trajectory": "All + Trajectory",
}

FAMILY_COLORS: Dict[str, str] = {
    "forecast": figures.PAPER_PALETTE["COLOR_BLUE"],
    "kld_coupling": figures.PAPER_PALETTE["COLOR_VERMILLION"],
    "latent": figures.PAPER_PALETTE["COLOR_PURPLE"],
    "lag_attention": figures.PAPER_PALETTE["COLOR_GREEN"],
    "trajectory": figures.PAPER_PALETTE["COLOR_ORANGE"],
    "all_static": figures.PAPER_PALETTE["COLOR_GRAY"],
    "all_with_trajectory": figures.PAPER_PALETTE["COLOR_BLACK"],
}

#: Columns never permitted as features (identities, labels, time coordinates, segment counts).
FORBIDDEN_FEATURE_COLUMNS: frozenset = frozenset(
    {
        "guid",
        "sample_index",
        "epoch",
        "n_anchors",
        "n_segments",
        "n_segments_in_guid",
        labels.CLASS_COLUMN,
        labels.SUBGROUP_COLUMN,
        "delivery_mode",
        "cs_label",
        "bg_label",
        "time_from_labor_onset",
        "second_stage_onset",
        "source_file_basename",
        cohort.HOURS_COLUMN,
        cohort.BIN_COLUMN,
        cohort.BIN_CENTER_COLUMN,
        "anchors_per_sample",
        "target_warm_frac",
    }
)

#: Static per-segment readout columns grouped by model-output family.
STATIC_SEGMENT_COLUMNS: Dict[str, Tuple[str, ...]] = {
    "forecast": (
        "nll_base_block",
        "nll_full_block",
        "mc_nll_base_block",
        "mc_nll_full_block",
        "mean_nll_base_block",
        "mean_nll_full_block",
        "sq_error_base",
        "sq_error_full",
        "abs_error_base",
        "abs_error_full",
        "signed_error_base",
        "signed_error_full",
        "forecast_difference_sq",
        "mean_logvar_full",
        "logvar_full_floor_frac",
        "logvar_full_ceil_frac",
        "skill_vs_persistence",
    ),
    "kld_coupling": (
        "source_conditioned_kl_raw",
        "kld_source_null",
        "coupling_minus_clock",
        "pred_gap",
        "mc_pred_gap",
        "mean_pred_gap",
        "pred_gap_st",
        "pred_gap_ph",
        "pred_gap_warm_lo",
        "pred_gap_warm_mid",
        "pred_gap_warm_hi",
        "kl_minus_shuffled",
    ),
    "latent": (
        "prior_rate",
        "mu_prior_rms",
        "delta_mu_sq",
        "mu_post_prior_gap_sq",
        "mean_logvar_prior",
        "mean_logvar_post",
        "logvar_post_minus_prior",
        "logvar_prior_floor_frac",
        "mu_prior_sat_frac_masked",
        "delta_mu_sat_frac_masked",
    ),
    "lag_attention": (
        "attention_entropy_nats",
        "attention_entropy_ratio",
    ),
}

#: Core readouts summarized over 0.5-h delivery bins to build the ``trajectory`` family.
TRAJECTORY_CORE_COLUMNS: Tuple[str, ...] = (
    "mc_pred_gap",
    "pred_gap",
    "source_conditioned_kl_raw",
    "coupling_minus_clock",
    "nll_full_block",
    "sq_error_full",
    "forecast_difference_sq",
    "mean_logvar_full",
    "delta_mu_sq",
    "mean_logvar_prior",
    "attention_entropy_nats",
    "lag_kl_centroid_s",
    "lag_attn_centroid_s",
)

#: Delivery-horizon TTD windows: uniform 0.5-h (30-min) bins defaulting to the last 6 hours.
DEFAULT_TTD_MAX_HOURS: float = 6.0
TTD_BIN_HOURS: float = float(cohort.TRAJECTORY_BIN_HOURS)


def make_ttd_windows(
    max_hours: float = DEFAULT_TTD_MAX_HOURS,
    bin_hours: float = TTD_BIN_HOURS,
) -> Tuple[Tuple[str, float, float], ...]:
    """Uniform ``bin_hours`` (0.5 h) windows ordered furthest-to-closest toward delivery."""
    n = max(1, int(math.ceil(float(max_hours) / float(bin_hours) - 1e-9)))
    return tuple(
        (f"{i * bin_hours:g}-{(i + 1) * bin_hours:g}h", round(i * bin_hours, 6), round((i + 1) * bin_hours, 6))
        for i in range(n - 1, -1, -1)
    )


def make_cumulative_cutoffs(
    max_hours: float = DEFAULT_TTD_MAX_HOURS,
    bin_hours: float = TTD_BIN_HOURS,
) -> Tuple[float, ...]:
    """Uniform ``bin_hours`` (0.5 h) causal cutoffs from ``max_hours - bin_hours`` down to ``0.0``."""
    n = max(1, int(math.ceil(float(max_hours) / float(bin_hours) - 1e-9)))
    return tuple(round(i * bin_hours, 6) for i in range(n - 1, -1, -1))


WINDOWS_0_5H: Tuple[Tuple[str, float, float], ...] = make_ttd_windows(DEFAULT_TTD_MAX_HOURS, TTD_BIN_HOURS)
CUMULATIVE_CUTOFFS_H: Tuple[float, ...] = make_cumulative_cutoffs(DEFAULT_TTD_MAX_HOURS, TTD_BIN_HOURS)

MODEL_DISPLAY: Dict[str, str] = {
    "logistic_l2": "Logistic (L2)",
    "random_forest": "Random Forest",
    "hist_gbdt": "HistGBDT",
}
MODEL_COLORS: Dict[str, str] = {
    "logistic_l2": figures.PAPER_PALETTE["COLOR_BLUE"],
    "random_forest": figures.PAPER_PALETTE["COLOR_GREEN"],
    "hist_gbdt": figures.PAPER_PALETTE["COLOR_VERMILLION"],
}

SHORT_FOOTNOTE = "Recording-level CV of model readouts; lag axes use stored-coefficient time."


# =================================================================================================
# Helpers: metadata, vector features, trajectories, hygiene
# =================================================================================================
def _delivery_mode_from_row(subgroup: Any, cs_label: Any = None) -> Optional[str]:
    """Parse ``'no_cs'`` / ``'cs'`` from subgroup name or ``cs_label``."""
    if subgroup is not None and not (isinstance(subgroup, float) and np.isnan(subgroup)):
        text = str(subgroup).strip()
        if text.endswith("_no_cs"):
            return "no_cs"
        if text.endswith("_cs"):
            return "cs"
    if cs_label is not None and not (isinstance(cs_label, float) and np.isnan(cs_label)):
        try:
            val = float(cs_label)
            if np.isfinite(val):
                return "cs" if val >= 0.5 else "no_cs"
        except (TypeError, ValueError):
            text = str(cs_label).strip().lower()
            if text in ("cs", "true", "1"):
                return "cs"
            if text in ("no_cs", "false", "0"):
                return "no_cs"
    return None


def _single_mode_or_class(values: Any) -> Optional[str]:
    """Return the unique non-null string value for a recording, or ``None``."""
    distinct = {
        str(v)
        for v in values
        if v is not None and not (isinstance(v, float) and np.isnan(v)) and str(v) != "None"
    }
    return distinct.pop() if len(distinct) == 1 else None


def _align_vector_rows(
    sample_indices: np.ndarray,
    vectors: Mapping[str, Any],
    n_expected: int,
) -> Optional[np.ndarray]:
    """Return row indices into ``vectors`` aligned with ``sample_indices``, or ``None``."""
    if "sample_index" in vectors:
        vec_si = np.asarray(vectors["sample_index"], dtype=np.int64).ravel()
        lookup = {int(si): idx for idx, si in enumerate(vec_si)}
        pos = np.array([lookup.get(int(si), -1) for si in sample_indices], dtype=np.int64)
        return pos if (pos >= 0).any() else None
    if len(sample_indices) == int(n_expected) and int(n_expected) > 0:
        return np.arange(int(n_expected), dtype=np.int64)
    return None


def _lag_shape_stats(mat: np.ndarray, seconds: np.ndarray, prefix: str) -> Dict[str, np.ndarray]:
    """Compute normalised lag-distribution shape features for each segment row."""
    raw = np.asarray(mat, dtype=np.float64)
    safe = np.where(np.isfinite(raw) & (raw > 0.0), raw, 0.0)
    tot = safe.sum(axis=1, keepdims=True)
    valid = tot[:, 0] > 0.0
    p = np.divide(safe, np.where(tot > 0.0, tot, 1.0), out=np.full_like(safe, np.nan), where=valid[:, None])

    sec = np.asarray(seconds, dtype=np.float64)
    step = float(sec[1] - sec[0]) if sec.size > 1 else 4.0
    centroid = np.where(valid, (np.where(valid[:, None], p, 0.0) * sec[None, :]).sum(axis=1), np.nan)

    pos = valid[:, None] & (p > 0.0)
    ent = -np.where(pos, p * np.log(np.where(pos, p, 1.0)), 0.0).sum(axis=1)
    entropy = np.where(valid, ent, np.nan)

    peak_s = np.where(valid, sec[np.argmax(np.where(valid[:, None], p, -1.0), axis=1)], np.nan)

    def _quant(q: float) -> np.ndarray:
        out = np.full(raw.shape[0], np.nan, dtype=np.float64)
        if not valid.any():
            return out
        pv = p[valid]
        cum = np.cumsum(pv, axis=1)
        cum = cum / np.maximum(cum[:, -1:], 1e-12)
        idx = (cum >= q).argmax(axis=1)
        rows = np.arange(len(pv))
        prev = np.where(idx > 0, cum[rows, np.maximum(idx - 1, 0)], 0.0)
        frac = np.clip((q - prev) / np.maximum(cum[rows, idx] - prev, 1e-12), 0.0, 1.0)
        val = (sec[idx] - 0.5 * step) + frac * step
        out[valid] = np.clip(val, sec[0], sec[-1])
        return out

    median_s = _quant(0.5)
    iqr_s = _quant(0.75) - _quant(0.25)
    short_m = sec <= 60.0
    mid_m = (sec > 60.0) & (sec <= 180.0)
    long_m = sec > 180.0
    short_share = np.where(valid, p[:, short_m].sum(axis=1), np.nan) if short_m.any() else np.full(raw.shape[0], np.nan)
    mid_share = np.where(valid, p[:, mid_m].sum(axis=1), np.nan) if mid_m.any() else np.full(raw.shape[0], np.nan)
    long_share = np.where(valid, p[:, long_m].sum(axis=1), np.nan) if long_m.any() else np.full(raw.shape[0], np.nan)
    return {
        f"{prefix}_centroid_s": centroid,
        f"{prefix}_median_s": median_s,
        f"{prefix}_iqr_s": iqr_s,
        f"{prefix}_entropy": entropy,
        f"{prefix}_peak_s": peak_s,
        f"{prefix}_short_share": short_share,
        f"{prefix}_mid_share": mid_share,
        f"{prefix}_long_share": long_share,
    }


def _extract_segment_vector_features(
    seg: pd.DataFrame,
    vectors: Mapping[str, Any],
    seconds: Optional[np.ndarray],
) -> Tuple[Dict[str, np.ndarray], Dict[str, str]]:
    """Derive scalar per-segment features from ``per_sample_vectors.npz`` arrays."""
    cols: Dict[str, np.ndarray] = {}
    families: Dict[str, str] = {}
    if not vectors or "sample_index" not in seg.columns:
        return cols, families

    # Determine vector row count from first 2-D array.
    ref_len = 0
    for k, v in vectors.items():
        if k != "sample_index" and np.asarray(v).ndim >= 2:
            ref_len = int(np.asarray(v).shape[0])
            break
    if ref_len == 0:
        return cols, families

    si = np.asarray(seg["sample_index"], dtype=np.int64)
    pos = _align_vector_rows(si, vectors, ref_len)
    if pos is None:
        return cols, families
    mask = pos >= 0
    safe_pos = np.maximum(pos, 0)

    def _gather(name: str) -> Optional[np.ndarray]:
        if name not in vectors:
            return None
        arr = np.asarray(vectors[name], dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < ref_len or arr.shape[1] == 0:
            return None
        out = arr[safe_pos]
        if not mask.all():
            out = out.copy()
            out[~mask] = np.nan
        return out

    # Latent KL per dimension.
    kdim = _gather("kld_per_dim")
    if kdim is not None:
        safe = np.where(np.isfinite(kdim) & (kdim > 0.0), kdim, 0.0)
        tot = safe.sum(axis=1, keepdims=True)
        valid = tot[:, 0] > 0.0
        p = np.divide(safe, np.where(tot > 0.0, tot, 1.0), out=np.full_like(safe, np.nan), where=valid[:, None])
        pos_p = valid[:, None] & (p > 0.0)
        ent = -np.where(pos_p, p * np.log(np.where(pos_p, p, 1.0)), 0.0).sum(axis=1)
        psort = np.sort(np.where(valid[:, None], p, 0.0), axis=1)[:, ::-1]
        k3 = min(3, psort.shape[1])
        feats_dim = {
            "kld_dim_entropy": np.where(valid, ent, np.nan),
            "kld_dim_eff_rank": np.where(valid, np.exp(ent), np.nan),
            "kld_dim_top1_share": np.where(valid, psort[:, 0], np.nan),
            "kld_dim_top3_share": np.where(valid, psort[:, :k3].sum(axis=1), np.nan),
            "kld_dim_active_frac": np.where(valid, (p > 0.01).mean(axis=1), np.nan),
        }
        cols.update(feats_dim)
        families.update({k: "latent" for k in feats_dim})

    # Latent KL per head.
    kh = _gather("kld_per_head")
    if kh is not None:
        safe = np.where(np.isfinite(kh) & (kh > 0.0), kh, 0.0)
        tot = safe.sum(axis=1, keepdims=True)
        valid = tot[:, 0] > 0.0
        p = np.divide(safe, np.where(tot > 0.0, tot, 1.0), out=np.full_like(safe, np.nan), where=valid[:, None])
        pos_p = valid[:, None] & (p > 0.0)
        ent = -np.where(pos_p, p * np.log(np.where(pos_p, p, 1.0)), 0.0).sum(axis=1)
        cols["kld_head_entropy"] = np.where(valid, ent, np.nan)
        cols["kld_head_max_share"] = np.where(valid, np.nanmax(p, axis=1), np.nan)
        families["kld_head_entropy"] = "latent"
        families["kld_head_max_share"] = "latent"
        for m in range(min(8, p.shape[1])):
            cols[f"kld_head_{m}_share"] = p[:, m]
            families[f"kld_head_{m}_share"] = "latent"

    # Lag profiles (KL, attention, clock null).
    if seconds is not None:
        for vec_key, pref in (
            ("lag_profile", "lag_kl"),
            ("attention_profile", "lag_attn"),
            ("lag_profile_null", "lag_null"),
        ):
            arr = _gather(vec_key)
            if arr is not None and arr.shape[1] == len(seconds):
                lstats = _lag_shape_stats(arr, seconds, pref)
                cols.update(lstats)
                families.update({k: "lag_attention" for k in lstats})
        if "lag_kl_centroid_s" in cols and "lag_null_centroid_s" in cols:
            cols["lag_kl_minus_null_centroid_s"] = cols["lag_kl_centroid_s"] - cols["lag_null_centroid_s"]
            families["lag_kl_minus_null_centroid_s"] = "lag_attention"

    # Per-head attention entropy.
    aeh = _gather("attention_entropy_per_head")
    if aeh is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cols["attn_ent_head_std"] = np.nanstd(aeh, axis=1)
        families["attn_ent_head_std"] = "lag_attention"
        for m in range(min(8, aeh.shape[1])):
            cols[f"attn_ent_head_{m}"] = aeh[:, m]
            families[f"attn_ent_head_{m}"] = "lag_attention"

    # Per-channel forecast dispersion.
    gch = _gather("gap_per_channel")
    if gch is not None:
        fin = np.isfinite(gch)
        has = fin.any(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cols["gap_ch_std"] = np.where(has, np.nanstd(gch, axis=1), np.nan)
            cols["gap_ch_q90"] = np.where(has, np.nanpercentile(gch, 90, axis=1), np.nan)
        cols["gap_ch_pos_frac"] = np.where(
            has, (np.where(fin, gch > 0.0, 0.0).sum(axis=1) / np.maximum(fin.sum(axis=1), 1)), np.nan
        )
        families.update({"gap_ch_std": "forecast", "gap_ch_q90": "forecast", "gap_ch_pos_frac": "forecast"})

    sqch = _gather("sq_error_per_channel_full")
    if sqch is not None:
        has = np.isfinite(sqch).any(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            cols["sq_err_full_ch_std"] = np.where(has, np.nanstd(sqch, axis=1), np.nan)
            cols["sq_err_full_ch_q90"] = np.where(has, np.nanpercentile(sqch, 90, axis=1), np.nan)
        families.update({"sq_err_full_ch_std": "forecast", "sq_err_full_ch_q90": "forecast"})

    return cols, families


def _aggregate_per_anchor_features(
    per_anchor: Optional[pd.DataFrame],
    seg: pd.DataFrame,
    guids: Sequence[str],
    delay_steps: int,
) -> Tuple[pd.DataFrame, Dict[str, str]]:
    """Aggregate per-anchor KL bursts, contraction enrichment, argmax lags, and gates per GUID."""
    families: Dict[str, str] = {}
    out = pd.DataFrame(index=pd.Index(guids, name="guid"))
    if per_anchor is None or per_anchor.empty or "kld_per_t" not in per_anchor.columns:
        return out, families

    anc = per_anchor
    if "sample_index" in anc.columns and "sample_index" in seg.columns:
        anc = anc[anc["sample_index"].isin(set(seg["sample_index"]))].copy()
    if "guid" not in anc.columns and "sample_index" in anc.columns and "sample_index" in seg.columns:
        s_to_g = dict(zip(seg["sample_index"], seg["guid"]))
        anc["guid"] = anc["sample_index"].map(s_to_g)
    if anc.empty or "guid" not in anc.columns:
        return out, families

    anc = anc[anc["guid"].isin(set(guids))]
    if anc.empty:
        return out, families

    step_s = float(compensated_seconds_axis(2, delay_steps)[1] - compensated_seconds_axis(2, delay_steps)[0])
    offset_s = float(compensated_seconds_axis(1, delay_steps)[0])

    rows: List[Dict[str, Any]] = []
    has_gap = "pred_gap" in anc.columns
    has_age = "seconds_since_contraction" in anc.columns
    has_arg = "argmax_lag" in anc.columns
    has_gate = "event_gate" in anc.columns
    has_glearn = "event_gate_learned" in anc.columns

    for g, grp in anc.groupby("guid", sort=False):
        r: Dict[str, Any] = {"guid": g}
        kl = np.asarray(grp["kld_per_t"], dtype=np.float64)
        kl_f = kl[np.isfinite(kl)]
        if kl_f.size:
            med = float(np.median(kl_f))
            q90 = float(np.quantile(kl_f, 0.90))
            r["anchor_kld_median"] = med
            r["anchor_kld_q90"] = q90
            r["anchor_kld_q95"] = float(np.quantile(kl_f, 0.95))
            r["anchor_kld_iqr"] = float(np.quantile(kl_f, 0.75) - np.quantile(kl_f, 0.25))
            r["anchor_kld_burst_ratio"] = q90 / max(med, 1e-6)
        if has_gap:
            pg = np.asarray(grp["pred_gap"], dtype=np.float64)
            pg_f = pg[np.isfinite(pg)]
            if pg_f.size:
                r["anchor_pred_gap_q90"] = float(np.quantile(pg_f, 0.90))
                r["anchor_pred_gap_pos_frac"] = float((pg_f > 0.0).mean())
        if has_age:
            age = np.asarray(grp["seconds_since_contraction"], dtype=np.float64)
            post = np.isfinite(age) & (age >= 0.0) & (age <= 60.0)
            quiet = (~np.isfinite(age)) | (age > 180.0)
            if post.any() and np.isfinite(kl[post]).any():
                r["anchor_kld_post_contraction"] = float(np.nanmean(kl[post]))
            if quiet.any() and np.isfinite(kl[quiet]).any():
                r["anchor_kld_quiet"] = float(np.nanmean(kl[quiet]))
            if "anchor_kld_post_contraction" in r and "anchor_kld_quiet" in r:
                r["anchor_kld_contraction_ratio"] = r["anchor_kld_post_contraction"] / max(
                    abs(r["anchor_kld_quiet"]), 1e-6
                )
            if has_gap:
                pg = np.asarray(grp["pred_gap"], dtype=np.float64)
                if post.any() and np.isfinite(pg[post]).any():
                    r["anchor_gap_post_contraction"] = float(np.nanmean(pg[post]))
                if quiet.any() and np.isfinite(pg[quiet]).any() and "anchor_gap_post_contraction" in r:
                    r["anchor_gap_contraction_delta"] = r["anchor_gap_post_contraction"] - float(
                        np.nanmean(pg[quiet])
                    )
        if has_arg:
            arg = np.asarray(grp["argmax_lag"], dtype=np.float64)
            arg_f = arg[np.isfinite(arg) & (arg >= 0.0)]
            if arg_f.size:
                sec = arg_f * step_s + offset_s
                r["anchor_argmax_lag_median_s"] = float(np.median(sec))
                r["anchor_argmax_lag_iqr_s"] = float(np.quantile(sec, 0.75) - np.quantile(sec, 0.25))
                r["anchor_nonzero_lag_frac"] = float((arg_f > 0.0).mean())
        if has_gate:
            gt = np.asarray(grp["event_gate"], dtype=np.float64)
            gt_f = gt[np.isfinite(gt)]
            if gt_f.size:
                r["gate_mean"] = float(gt_f.mean())
                r["gate_open_frac"] = float((gt_f >= 0.5).mean())
                r["gate_q90"] = float(np.quantile(gt_f, 0.90))
        if has_glearn:
            gl = np.asarray(grp["event_gate_learned"], dtype=np.float64)
            gl_f = gl[np.isfinite(gl)]
            if gl_f.size:
                r["gate_learned_mean"] = float(gl_f.mean())
        rows.append(r)

    if not rows:
        return out, families
    df = pd.DataFrame(rows).set_index("guid").reindex(guids)
    for c in df.columns:
        families[c] = (
            "kld_coupling"
            if (c.startswith("anchor_kld_") or c.startswith("anchor_pred_gap") or c.startswith("anchor_gap_"))
            else "lag_attention"
        )
    return df, families


def _load_optional_recording_tables(
    output_dir: Optional[Path], guids: Sequence[str]
) -> Tuple[pd.DataFrame, Dict[str, str], Dict[str, bool]]:
    """Load optional upstream per-recording CSVs written by ``lag_high_kl`` and ``spectral_skill``."""
    out = pd.DataFrame(index=pd.Index(guids, name="guid"))
    families: Dict[str, str] = {}
    joined = {"lag_high_kl": False, "spectral_skill": False}
    if output_dir is None:
        return out, families, joined

    root = Path(output_dir)
    hk_path = root / "lag_high_kl" / "lag_high_kl_recordings.csv"
    if hk_path.is_file():
        try:
            hk = pd.read_csv(hk_path)
            if "guid" in hk.columns and not hk.empty:
                hk = hk.drop_duplicates("guid").set_index("guid").reindex(guids)
                wanted = (
                    "high_anchor_frac",
                    "top_anchor_frac",
                    "seg_top_anchor_frac",
                    "high_lag_centroid_kl_s",
                    "top_lag_centroid_kl_s",
                    "seg_top_lag_centroid_kl_s",
                    "rest_lag_centroid_kl_s",
                    "top_lag_centroid_attn_s",
                    "hot_lag_share_kl",
                    "high_pred_gap",
                    "top_pred_gap",
                )
                for col in wanted:
                    if col in hk.columns:
                        name = f"hk_{col}"
                        out[name] = np.asarray(hk[col], dtype=np.float64)
                        families[name] = "lag_attention"
                if "hk_top_lag_centroid_kl_s" in out.columns and "hk_rest_lag_centroid_kl_s" in out.columns:
                    out["hk_top_minus_rest_centroid_s"] = (
                        out["hk_top_lag_centroid_kl_s"] - out["hk_rest_lag_centroid_kl_s"]
                    )
                    families["hk_top_minus_rest_centroid_s"] = "lag_attention"
                joined["lag_high_kl"] = True
        except Exception as exc:  # pragma: no cover - defensive read guard
            logger.warning(f"{ANALYSIS_DIRNAME}: could not read {hk_path}: {exc}")

    sp_path = root / "spectral_skill" / "spectral_skill_per_recording.csv"
    if sp_path.is_file():
        try:
            sp = pd.read_csv(sp_path)
            if "guid" in sp.columns and not sp.empty:
                sp = sp.drop_duplicates("guid").set_index("guid").reindex(guids)
                for band in ("slow_baseline", "deceleration", "variability", "beat_to_beat"):
                    col = f"pred_gap_{band}"
                    if col in sp.columns:
                        name = f"spec_{col}"
                        out[name] = np.asarray(sp[col], dtype=np.float64)
                        families[name] = "forecast"
                joined["spectral_skill"] = True
        except Exception as exc:  # pragma: no cover - defensive read guard
            logger.warning(f"{ANALYSIS_DIRNAME}: could not read {sp_path}: {exc}")

    return out, families, joined


def _build_trajectory_features(
    seg: pd.DataFrame,
    guids: Sequence[str],
    core_cols: Sequence[str],
    *,
    cutoff_h: Optional[float] = None,
) -> pd.DataFrame:
    """Compute per-recording trajectory summaries across 0.5-h delivery bins.

    When ``cutoff_h`` is provided, only segments with ``hours_before_delivery >= cutoff_h`` enter,
    enforcing causal horizon cutoff with no peeking closer to delivery.
    """
    out = pd.DataFrame(index=pd.Index(guids, name="guid"))
    present = [c for c in core_cols if c in seg.columns]
    if not present or cohort.HOURS_COLUMN not in seg.columns or cohort.BIN_CENTER_COLUMN not in seg.columns:
        return out

    work = seg[seg[cohort.HOURS_COLUMN].notna() & seg[cohort.BIN_CENTER_COLUMN].notna()].copy()
    if cutoff_h is not None:
        work = work[np.asarray(work[cohort.HOURS_COLUMN], dtype=np.float64) >= float(cutoff_h)]
    if work.empty:
        return out

    binned = (
        work.groupby(["guid", cohort.BIN_CENTER_COLUMN], sort=True)[present]
        .mean()
        .reset_index()
    )

    late_cut = 1.0 if cutoff_h is None else float(cutoff_h) + 1.0
    late_tag = "late_0_1h" if cutoff_h is None else "recent_1h"

    data: Dict[str, Dict[str, float]] = {}
    for g, grp in binned.groupby("guid", sort=False):
        h = np.asarray(grp[cohort.BIN_CENTER_COLUMN], dtype=np.float64)
        rec: Dict[str, float] = {}
        for col in present:
            y = np.asarray(grp[col], dtype=np.float64)
            fin = np.isfinite(y)
            if not fin.any():
                continue
            hf, yf = h[fin], y[fin]
            if cutoff_h is None:
                m_late = hf < 1.0
                m_early = hf >= 2.0
                v_late = float(yf[m_late].mean()) if m_late.any() else np.nan
                v_early = float(yf[m_early].mean()) if m_early.any() else np.nan
                rec[f"{col}__{late_tag}"] = v_late
                rec[f"{col}__early_gt2h"] = v_early
                rec[f"{col}__delta_late_minus_early"] = (
                    v_late - v_early if np.isfinite(v_late) and np.isfinite(v_early) else np.nan
                )
            else:
                m_rec = hf < late_cut
                rec[f"{col}__{late_tag}"] = float(yf[m_rec].mean()) if m_rec.any() else np.nan
            if hf.size >= 3:
                xf = -hf  # forward labour time: positive slope means value rises toward delivery
                xc = xf - xf.mean()
                den = float((xc * xc).sum())
                rec[f"{col}__slope_per_h"] = float((xc * (yf - yf.mean())).sum() / den) if den > 0 else np.nan
            else:
                rec[f"{col}__slope_per_h"] = np.nan
            if hf.size >= 2:
                rec[f"{col}__within_iqr"] = float(np.quantile(yf, 0.75) - np.quantile(yf, 0.25))
                rec[f"{col}__within_q90"] = float(np.quantile(yf, 0.90))
            else:
                rec[f"{col}__within_iqr"] = np.nan
                rec[f"{col}__within_q90"] = np.nan
        data[str(g)] = rec

    if not data:
        return out
    tdf = pd.DataFrame.from_dict(data, orient="index")
    tdf.index.name = "guid"
    return tdf.reindex(guids)


def build_feature_table(
    per_sample: pd.DataFrame,
    *,
    per_anchor: Optional[pd.DataFrame] = None,
    vectors: Optional[Mapping[str, Any]] = None,
    n_lags: int = 0,
    delay_steps: int = 0,
    output_dir: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, str], pd.DataFrame, Dict[str, bool]]:
    """Build recording-level features, per-segment enriched table, family map, and catalog."""
    seg = per_sample.copy()
    if "epoch" in seg.columns:
        ep = np.asarray(seg["epoch"], dtype=np.float64)
        hours = np.where(np.isfinite(ep), -ep / cohort.SECONDS_PER_HOUR, np.nan)
    else:
        hours = np.full(len(seg), np.nan, dtype=np.float64)
    seg[cohort.HOURS_COLUMN] = hours
    seg[cohort.BIN_CENTER_COLUMN] = np.where(
        np.isfinite(hours),
        (np.clip(np.floor(np.maximum(hours, 0.0) / cohort.TRAJECTORY_BIN_HOURS), 0, None) + 0.5)
        * cohort.TRAJECTORY_BIN_HOURS,
        np.nan,
    )

    # Derived static segment columns.
    if "nll_persistence_block" in seg.columns and "nll_full_block" in seg.columns:
        seg["skill_vs_persistence"] = (
            np.asarray(seg["nll_persistence_block"], dtype=np.float64)
            - np.asarray(seg["nll_full_block"], dtype=np.float64)
        )
    if "source_conditioned_kl_raw" in seg.columns and "source_conditioned_kl_shuffled_raw" in seg.columns:
        seg["kl_minus_shuffled"] = (
            np.asarray(seg["source_conditioned_kl_raw"], dtype=np.float64)
            - np.asarray(seg["source_conditioned_kl_shuffled_raw"], dtype=np.float64)
        )
    if "mean_logvar_post" in seg.columns and "mean_logvar_prior" in seg.columns:
        seg["logvar_post_minus_prior"] = (
            np.asarray(seg["mean_logvar_post"], dtype=np.float64)
            - np.asarray(seg["mean_logvar_prior"], dtype=np.float64)
        )
    if "attention_entropy_nats" in seg.columns and "attention_entropy_attainable_nats" in seg.columns:
        num = np.asarray(seg["attention_entropy_nats"], dtype=np.float64)
        den = np.asarray(seg["attention_entropy_attainable_nats"], dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            seg["attention_entropy_ratio"] = np.where(den > 0.0, num / den, np.nan)

    seconds = compensated_seconds_axis(n_lags, delay_steps) if int(n_lags) > 0 else None
    vec_cols, vec_families = _extract_segment_vector_features(seg, vectors or {}, seconds)
    if vec_cols:
        seg = pd.concat([seg, pd.DataFrame(vec_cols, index=seg.index)], axis=1)

    feature_family: Dict[str, str] = {}
    for fam, col_list in STATIC_SEGMENT_COLUMNS.items():
        for col in col_list:
            if col in seg.columns and col not in FORBIDDEN_FEATURE_COLUMNS:
                feature_family[col] = fam
    for col, fam in vec_families.items():
        if col in seg.columns and col not in FORBIDDEN_FEATURE_COLUMNS:
            feature_family[col] = fam

    # Delivery mode per segment.
    subs = seg[labels.SUBGROUP_COLUMN] if labels.SUBGROUP_COLUMN in seg.columns else [None] * len(seg)
    cs_l = seg["cs_label"] if "cs_label" in seg.columns else [None] * len(seg)
    seg["delivery_mode"] = [_delivery_mode_from_row(s, c) for s, c in zip(subs, cs_l)]

    # Recording-level identity + static means.
    grouped = seg.groupby("guid", sort=True)
    guids = list(grouped.groups.keys())
    id_df = pd.DataFrame(index=pd.Index(guids, name="guid"))
    for id_col in (labels.CLASS_COLUMN, labels.SUBGROUP_COLUMN, "delivery_mode", "bg_label"):
        if id_col in seg.columns:
            id_df[id_col] = grouped[id_col].agg(_single_mode_or_class)
        else:
            id_df[id_col] = None
    id_df["n_segments"] = grouped.size().astype(int)

    static_cols = [c for c in feature_family]
    static_df = grouped[static_cols].mean() if static_cols else pd.DataFrame(index=id_df.index)

    # Anchor-level and on-disk optional recording features.
    anc_df, anc_fam = _aggregate_per_anchor_features(per_anchor, seg, guids, delay_steps)
    opt_df, opt_fam, joined = _load_optional_recording_tables(output_dir, guids)
    traj_df = _build_trajectory_features(seg, guids, TRAJECTORY_CORE_COLUMNS, cutoff_h=None)

    for mapping in (anc_fam, opt_fam):
        for col, fam in mapping.items():
            if col not in FORBIDDEN_FEATURE_COLUMNS:
                feature_family[col] = fam
    for col in traj_df.columns:
        if col not in FORBIDDEN_FEATURE_COLUMNS:
            feature_family[col] = "trajectory"

    parts = [id_df, static_df, anc_df, opt_df, traj_df]
    features_df = pd.concat([p for p in parts if p is not None and not p.empty], axis=1)
    features_df = features_df.loc[:, ~features_df.columns.duplicated()].copy()
    features_df = features_df.reset_index()

    return features_df, seg, feature_family, _catalog_placeholder(), joined


def _catalog_placeholder() -> pd.DataFrame:
    """Empty frame replaced after hygiene filtering."""
    return pd.DataFrame(columns=["feature", "family", "n_finite", "missing_frac", "std", "usable"])


def select_usable_columns(
    df: pd.DataFrame,
    candidate_cols: Sequence[str],
    feature_family: Mapping[str, str],
    *,
    max_missing_frac: float = 0.5,
) -> Tuple[Dict[str, List[str]], pd.DataFrame]:
    """Filter columns by missingness & non-zero variance and build family sets + catalog."""
    catalog_rows: List[Dict[str, Any]] = []
    usable_by_fam: Dict[str, List[str]] = {fam: [] for fam in FAMILY_ORDER}
    n = max(int(len(df)), 1)

    for col in candidate_cols:
        if col in FORBIDDEN_FEATURE_COLUMNS or col not in df.columns:
            continue
        vals = np.asarray(df[col], dtype=np.float64)
        fin = vals[np.isfinite(vals)]
        miss = 1.0 - (fin.size / n)
        std = float(np.std(fin)) if fin.size >= 2 else 0.0
        usable = bool(fin.size >= 4 and miss <= max_missing_frac and std > 1e-12)
        fam = feature_family.get(col, "other")
        catalog_rows.append(
            {
                "feature": col,
                "family": fam,
                "n_finite": int(fin.size),
                "missing_frac": float(miss),
                "std": float(std),
                "usable": usable,
            }
        )
        if usable and fam in usable_by_fam:
            usable_by_fam[fam].append(col)

    all_static = [c for fam in STATIC_FAMILIES for c in usable_by_fam[fam]]
    all_traj = [*all_static, *usable_by_fam["trajectory"]]
    sets: Dict[str, List[str]] = {
        **usable_by_fam,
        "all_static": all_static,
        "all_with_trajectory": all_traj,
    }
    return sets, pd.DataFrame(catalog_rows)


# =================================================================================================
# Pillar 1: Unsupervised clustering & PCA
# =================================================================================================
def _contingency_p(cluster_labels: np.ndarray, ext_labels: Sequence[Any]) -> float:
    """Chi-square p-value between clusters and non-null external labels, or NaN."""
    mask = np.array([v is not None and not (isinstance(v, float) and np.isnan(v)) for v in ext_labels], dtype=bool)
    if int(mask.sum()) < 4:
        return float("nan")
    c_sub = np.asarray(cluster_labels)[mask]
    e_sub = np.asarray([str(ext_labels[i]) for i in np.nonzero(mask)[0]])
    if np.unique(c_sub).size < 2 or np.unique(e_sub).size < 2:
        return float("nan")
    tab = pd.crosstab(c_sub, e_sub)
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return float("nan")
    try:
        return float(scipy_stats.chi2_contingency(tab.to_numpy())[1])
    except ValueError:
        return float("nan")


def _external_metrics(cluster_labels: np.ndarray, ext_labels: Sequence[Any]) -> Tuple[float, float]:
    """ARI and NMI between predicted clusters and non-null external labels."""
    mask = np.array([v is not None and not (isinstance(v, float) and np.isnan(v)) for v in ext_labels], dtype=bool)
    if int(mask.sum()) < 4:
        return float("nan"), float("nan")
    c_sub = np.asarray(cluster_labels)[mask]
    e_sub = np.asarray([str(ext_labels[i]) for i in np.nonzero(mask)[0]])
    if np.unique(c_sub).size < 2 or np.unique(e_sub).size < 2:
        return float("nan"), float("nan")
    return float(adjusted_rand_score(e_sub, c_sub)), float(normalized_mutual_info_score(e_sub, c_sub))


def _fit_clusterer(algo: str, k: int, X_std: np.ndarray, seed: int) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Fit one clustering algorithm and return ``(labels, gmm_probs_or_None)``."""
    if algo == "kmeans":
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        return km.fit_predict(X_std), None
    if algo == "ward":
        wc = AgglomerativeClustering(n_clusters=k, linkage="ward")
        return wc.fit_predict(X_std), None
    gmm = GaussianMixture(n_components=k, covariance_type="diag", reg_covar=1e-4, n_init=5, random_state=seed)
    lab = gmm.fit_predict(X_std)
    return lab, gmm.predict_proba(X_std)


def _subsample_stability(algo: str, k: int, X_std: np.ndarray, seed: int, n_boot: int = 8) -> float:
    """Mean pairwise ARI across 80% subsamples on shared recordings."""
    n = len(X_std)
    m = max(k + 2, int(round(0.8 * n)))
    if m >= n:
        m = n - 1
    if m <= k:
        return float("nan")
    rng = np.random.default_rng(seed)
    runs: List[Tuple[np.ndarray, np.ndarray]] = []
    for i in range(n_boot):
        idx = np.sort(rng.choice(n, size=m, replace=False))
        try:
            lab, _ = _fit_clusterer(algo, k, X_std[idx], seed + 100 + i)
            runs.append((idx, lab))
        except Exception:
            continue
    aris: List[float] = []
    for i in range(len(runs)):
        idx_a, lab_a = runs[i]
        map_a = dict(zip(idx_a.tolist(), lab_a.tolist()))
        for j in range(i + 1, len(runs)):
            idx_b, lab_b = runs[j]
            map_b = dict(zip(idx_b.tolist(), lab_b.tolist()))
            shared = sorted(set(map_a) & set(map_b))
            if len(shared) < k + 2:
                continue
            la = [map_a[s] for s in shared]
            lb = [map_b[s] for s in shared]
            aris.append(float(adjusted_rand_score(la, lb)))
    return float(np.mean(aris)) if aris else float("nan")


def fit_unsupervised_analysis(
    features_df: pd.DataFrame,
    seg_df: pd.DataFrame,
    feature_sets: Mapping[str, List[str]],
    feature_family: Mapping[str, str],
    *,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run PCA, K-Means/Ward/GMM sweep across static, trajectory, early, and late spaces."""
    n_rec = len(features_df)
    if n_rec < 6:
        return (
            pd.DataFrame(),
            pd.DataFrame({"guid": features_df.get("guid", pd.Series(dtype=object))}),
            {"skipped": True, "reason": "fewer than 6 recordings for clustering"},
        )

    guids = list(features_df["guid"])
    adverse_lbl = [
        ("adverse" if str(c) in ("hie", "acidosis") else ("healthy" if str(c) == "healthy" else None))
        for c in features_df[labels.CLASS_COLUMN]
    ]
    cls_lbl = list(features_df[labels.CLASS_COLUMN])
    sub_lbl = list(features_df[labels.SUBGROUP_COLUMN])
    dm_lbl = list(features_df["delivery_mode"])
    hbg_lbl = [
        ("healthy_bg" if str(s).startswith("healthy_bg_") else ("healthy_no_bg" if str(s).startswith("healthy_no_bg_") else None))
        for s in sub_lbl
    ]

    # Build unsupervised feature spaces.
    spaces: List[Tuple[str, pd.DataFrame, List[str]]] = []
    for sp_name in ("all_with_trajectory", "all_static"):
        cols = [c for c in feature_sets.get(sp_name, []) if c in features_df.columns]
        if len(cols) >= 2:
            spaces.append((sp_name, features_df, cols))

    static_cols = feature_sets.get("all_static", [])
    if cohort.HOURS_COLUMN in seg_df.columns and static_cols:
        for sp_name, cond in (
            ("early_gt2h", np.asarray(seg_df[cohort.HOURS_COLUMN], dtype=np.float64) >= 2.0),
            ("late_0_1h", np.asarray(seg_df[cohort.HOURS_COLUMN], dtype=np.float64) < 1.0),
        ):
            sub_seg = seg_df[seg_df[cohort.HOURS_COLUMN].notna() & cond]
            if not sub_seg.empty:
                win_df = sub_seg.groupby("guid")[ [c for c in static_cols if c in sub_seg.columns] ].mean()
                win_df = win_df.reindex(guids)
                usable_w = select_usable_columns(win_df, list(win_df.columns), feature_family)[0]
                cols_w = usable_w.get("all_static", [])
                valid_rows = win_df[cols_w].notna().any(axis=1)
                if int(valid_rows.sum()) >= 8 and len(cols_w) >= 2:
                    spaces.append((sp_name, win_df.reset_index(), cols_w))

    metric_rows: List[Dict[str, Any]] = []
    best_choice: Optional[Dict[str, Any]] = None
    best_key_score = -float("inf")
    pca_payloads: Dict[str, Dict[str, Any]] = {}
    space_matrices: Dict[str, Tuple[np.ndarray, List[str], np.ndarray]] = {}

    for sp_name, df_src, cols in spaces:
        X_raw = np.asarray(df_src[cols], dtype=np.float64)
        valid_r = np.isfinite(X_raw).any(axis=1)
        if int(valid_r.sum()) < 6:
            continue
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
        X_use = pipe.fit_transform(X_raw[valid_r])
        n_use, n_feat = X_use.shape
        n_comp = min(10, n_use - 1, n_feat)
        if n_comp < 2:
            continue
        pca = PCA(n_components=n_comp, random_state=seed)
        pcs_use = pca.fit_transform(X_use)
        pcs_full = np.full((n_rec, n_comp), np.nan, dtype=np.float64)
        pcs_full[valid_r] = pcs_use
        X_full = np.full((n_rec, n_feat), np.nan, dtype=np.float64)
        X_full[valid_r] = X_use
        space_matrices[sp_name] = (X_full, cols, valid_r)

        loadings = pd.DataFrame(
            pca.components_[: min(3, n_comp)].T,
            index=cols,
            columns=[f"pc{i + 1}" for i in range(min(3, n_comp))],
        )
        top_loadings = {
            pc: [
                {"feature": f, "loading": float(loadings.loc[f, pc]), "family": feature_family.get(f, "other")}
                for f in loadings[pc].abs().sort_values(ascending=False).head(8).index
            ]
            for pc in loadings.columns
        }
        pca_payloads[sp_name] = {
            "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "top_loadings": top_loadings,
            "pcs": pcs_full,
        }

        max_k = min(5, max(2, n_use // 3))
        k_grid = [k for k in range(2, max_k + 1) if n_use >= k + 2]
        for k in k_grid:
            for algo in ("kmeans", "ward", "gmm"):
                lab_use, prob_use = _fit_clusterer(algo, k, X_use, seed)
                if np.unique(lab_use).size < 2:
                    continue
                sil = float(silhouette_score(X_use, lab_use))
                ch = float(calinski_harabasz_score(X_use, lab_use))
                db = float(davies_bouldin_score(X_use, lab_use))
                stab = _subsample_stability(algo, k, X_use, seed)

                lab_full = np.full(n_rec, -1, dtype=int)
                lab_full[valid_r] = lab_use
                cls_use = [cls_lbl[i] for i in np.nonzero(valid_r)[0]]
                adv_use = [adverse_lbl[i] for i in np.nonzero(valid_r)[0]]
                sub_use = [sub_lbl[i] for i in np.nonzero(valid_r)[0]]
                dm_use = [dm_lbl[i] for i in np.nonzero(valid_r)[0]]
                hbg_use = [hbg_lbl[i] for i in np.nonzero(valid_r)[0]]

                ari_cls, nmi_cls = _external_metrics(lab_use, cls_use)
                ari_adv, nmi_adv = _external_metrics(lab_use, adv_use)
                ari_sub, nmi_sub = _external_metrics(lab_use, sub_use)
                ari_dm, nmi_dm = _external_metrics(lab_use, dm_use)
                ari_hbg, nmi_hbg = _external_metrics(lab_use, hbg_use)
                p_adv = _contingency_p(lab_use, adv_use)
                p_dm = _contingency_p(lab_use, dm_use)

                metric_rows.append(
                    {
                        "space": sp_name,
                        "algorithm": algo,
                        "k": int(k),
                        "n_recordings": int(n_use),
                        "n_features": int(n_feat),
                        "silhouette": sil,
                        "calinski_harabasz": ch,
                        "davies_bouldin": db,
                        "stability_ari": stab,
                        "ari_clinical_class": ari_cls,
                        "nmi_clinical_class": nmi_cls,
                        "ari_adverse_vs_healthy": ari_adv,
                        "nmi_adverse_vs_healthy": nmi_adv,
                        "ari_subgroup": ari_sub,
                        "nmi_subgroup": nmi_sub,
                        "ari_delivery_mode": ari_dm,
                        "nmi_delivery_mode": nmi_dm,
                        "ari_healthy_bg_vs_no_bg": ari_hbg,
                        "nmi_healthy_bg_vs_no_bg": nmi_hbg,
                        "adverse_enrichment_p": p_adv,
                        "delivery_mode_p": p_dm,
                    }
                )
                # Prefer primary overall space when choosing primary clustering summary.
                is_primary_space = sp_name == spaces[0][0]
                score_rank = sil + (0.001 if algo == "kmeans" else 0.0)
                if is_primary_space and score_rank > best_key_score:
                    best_key_score = score_rank
                    best_choice = {
                        "space": sp_name,
                        "algorithm": algo,
                        "k": int(k),
                        "labels_full": lab_full,
                        "probs_use": prob_use,
                        "valid_r": valid_r,
                        "silhouette": sil,
                        "stability_ari": stab,
                        "ari_clinical_class": ari_cls,
                        "ari_adverse_vs_healthy": ari_adv,
                        "ari_delivery_mode": ari_dm,
                        "nmi_clinical_class": nmi_cls,
                    }

    metrics_df = pd.DataFrame(metric_rows)
    clusters_df = pd.DataFrame(
        {
            "guid": features_df["guid"],
            labels.CLASS_COLUMN: features_df[labels.CLASS_COLUMN],
            labels.SUBGROUP_COLUMN: features_df[labels.SUBGROUP_COLUMN],
            "delivery_mode": features_df["delivery_mode"],
        }
    )

    if best_choice is None:
        return metrics_df, clusters_df, {"skipped": True, "reason": "no valid clustering solution"}

    prim_sp = best_choice["space"]
    clusters_df["cluster"] = best_choice["labels_full"]
    pcs = pca_payloads[prim_sp]["pcs"]
    for i in range(min(3, pcs.shape[1])):
        clusters_df[f"pc{i + 1}"] = pcs[:, i]
    if best_choice["probs_use"] is not None:
        for k_i in range(best_choice["probs_use"].shape[1]):
            prob_col = np.full(n_rec, np.nan, dtype=np.float64)
            prob_col[best_choice["valid_r"]] = best_choice["probs_use"][:, k_i]
            clusters_df[f"gmm_prob_c{k_i}"] = prob_col
    else:
        # Also run GMM on same (space, k) to attach soft membership probabilities alongside primary hard label.
        X_full, _cols, valid_r = space_matrices[prim_sp]
        try:
            _, gmm_p = _fit_clusterer("gmm", best_choice["k"], X_full[valid_r], seed)
            if gmm_p is not None:
                for k_i in range(gmm_p.shape[1]):
                    prob_col = np.full(n_rec, np.nan, dtype=np.float64)
                    prob_col[valid_r] = gmm_p[:, k_i]
                    clusters_df[f"gmm_prob_c{k_i}"] = prob_col
        except Exception:
            pass

    # Cluster composition table + z-scored centroid profile across features.
    X_full, sp_cols, valid_r = space_matrices[prim_sp]
    lab = best_choice["labels_full"]
    valid_c = sorted({int(c) for c in lab if c >= 0})
    comp_rows: List[Dict[str, Any]] = []
    centroid_mat = np.zeros((len(valid_c), len(sp_cols)), dtype=np.float64)
    for row_i, c_id in enumerate(valid_c):
        m = lab == c_id
        centroid_mat[row_i] = np.nanmean(X_full[m], axis=0)
        cls_counts = pd.Series([cls_lbl[i] for i in np.nonzero(m)[0]]).value_counts(dropna=False).to_dict()
        dm_counts = pd.Series([dm_lbl[i] for i in np.nonzero(m)[0]]).value_counts(dropna=False).to_dict()
        comp_rows.append(
            {
                "cluster": int(c_id),
                "n_recordings": int(m.sum()),
                "clinical_class_counts": {str(k): int(v) for k, v in cls_counts.items()},
                "delivery_mode_counts": {str(k): int(v) for k, v in dm_counts.items()},
            }
        )

    # Rank features with largest between-cluster centroid spread for the heatmap.
    spread = np.ptp(centroid_mat, axis=0) if len(valid_c) >= 2 else np.abs(centroid_mat[0])
    top_idx = np.argsort(spread)[::-1][: min(24, len(sp_cols))]
    centroid_features = [sp_cols[i] for i in top_idx]
    # Group selected features by family order.
    fam_rank = {fam: i for i, fam in enumerate(FAMILY_ORDER)}
    ordered_pair = sorted(
        zip(top_idx, centroid_features),
        key=lambda item: (fam_rank.get(feature_family.get(item[1], "other"), 99), -spread[item[0]]),
    )
    sel_idx = [i for i, _ in ordered_pair]
    sel_cols = [c for _, c in ordered_pair]

    summary = {
        "skipped": False,
        "primary_space": prim_sp,
        "primary_algorithm": best_choice["algorithm"],
        "primary_k": int(best_choice["k"]),
        "primary_silhouette": float(best_choice["silhouette"]),
        "primary_stability_ari": float(best_choice["stability_ari"]),
        "primary_ari_clinical_class": float(best_choice["ari_clinical_class"]),
        "primary_ari_adverse_vs_healthy": float(best_choice["ari_adverse_vs_healthy"]),
        "primary_ari_delivery_mode": float(best_choice["ari_delivery_mode"]),
        "primary_nmi_clinical_class": float(best_choice["nmi_clinical_class"]),
        "composition": comp_rows,
        "pca_variance_ratio": pca_payloads[prim_sp]["explained_variance_ratio"],
        "pca_top_loadings": pca_payloads[prim_sp]["top_loadings"],
        "centroid_heatmap": {
            "clusters": valid_c,
            "features": sel_cols,
            "families": [feature_family.get(c, "other") for c in sel_cols],
            "zscores": centroid_mat[:, sel_idx].tolist(),
        },
    }
    return metrics_df, clusters_df, summary


# =================================================================================================
# Pillar 2 & 3 shared CV evaluators
# =================================================================================================
def _build_classifier(model_name: str, seed: int, min_leaf_hgb: int = 8) -> Any:
    """Construct an imputation-safe, class-balanced classifier."""
    if model_name == "logistic_l2":
        return Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000, random_state=seed)),
            ]
        )
    if model_name == "random_forest":
        return Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=40,
                        max_depth=4,
                        min_samples_leaf=min(4, max(2, min_leaf_hgb // 2)),
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        )
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_depth=3,
                    max_iter=40,
                    min_samples_leaf=min_leaf_hgb,
                    learning_rate=0.05,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )


def _fast_auc(y: np.ndarray, p: np.ndarray) -> float:
    """Rank-based binary AUROC matching ``roc_auc_score`` with tie handling."""
    n1 = int((y == 1).sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = scipy_stats.rankdata(p, method="average")
    return float((ranks[y == 1].sum() - 0.5 * n1 * (n1 + 1)) / (n1 * n0))


def _batch_fast_auc(y: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Vectorized rank-based binary AUROC along the last axis of ``probs``."""
    n1 = int((y == 1).sum())
    n0 = int(len(y) - n1)
    if n1 == 0 or n0 == 0:
        return np.full(probs.shape[:-1], np.nan, dtype=np.float64)
    ranks = scipy_stats.rankdata(probs, method="average", axis=-1)
    return (ranks[..., y == 1].sum(axis=-1) - 0.5 * n1 * (n1 + 1)) / (n1 * n0)


def _fast_ap(y: np.ndarray, p: np.ndarray) -> float:
    """Exact binary average precision matching ``average_precision_score`` with tie handling."""
    order = np.argsort(-p, kind="mergesort")
    ys = p[order]
    yt = y[order]
    distinct = np.r_[np.flatnonzero(np.diff(ys)), len(ys) - 1]
    tps = np.cumsum(yt)[distinct]
    total_pos = float(tps[-1])
    if total_pos <= 0.0:
        return float("nan")
    prec = tps / (1.0 + distinct)
    rec = tps / total_pos
    drec = np.diff(np.r_[0.0, rec])
    return float(np.sum(drec * prec))


def _metric_bootstrap_ci(
    y: np.ndarray,
    prob: np.ndarray,
    *,
    is_multiclass: bool = False,
    n_boot: int = 150,
    seed: int = 0,
) -> Dict[str, float]:
    """Point estimate and stratified bootstrap 95% CIs from out-of-fold probabilities."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    by_class = [np.flatnonzero(y == c) for c in classes]

    if is_multiclass:
        pred = np.argmax(prob, axis=1)
        auc = float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
        bacc = float(balanced_accuracy_score(y, pred))
        boot_auc = []
        for _ in range(n_boot):
            idx = np.concatenate([rng.choice(c_idx, size=len(c_idx), replace=True) for c_idx in by_class])
            try:
                boot_auc.append(float(roc_auc_score(y[idx], prob[idx], multi_class="ovr", average="macro")))
            except ValueError:
                continue
        return {
            "auroc": auc,
            "auroc_ci_lo": float(np.percentile(boot_auc, 2.5)) if boot_auc else float("nan"),
            "auroc_ci_hi": float(np.percentile(boot_auc, 97.5)) if boot_auc else float("nan"),
            "auprc": float("nan"),
            "auprc_ci_lo": float("nan"),
            "auprc_ci_hi": float("nan"),
            "balanced_accuracy": bacc,
            "brier": float("nan"),
        }

    p1 = np.asarray(prob, dtype=np.float64)
    auc = _fast_auc(y, p1)
    ap = _fast_ap(y, p1)
    bacc = float(balanced_accuracy_score(y, (p1 >= 0.5).astype(int)))
    brier = float(brier_score_loss(y, np.clip(p1, 0.0, 1.0)))
    boot_auc, boot_ap = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(c_idx, size=len(c_idx), replace=True) for c_idx in by_class])
        a_b = _fast_auc(y[idx], p1[idx])
        if np.isfinite(a_b):
            boot_auc.append(a_b)
        ap_b = _fast_ap(y[idx], p1[idx])
        if np.isfinite(ap_b):
            boot_ap.append(ap_b)
    return {
        "auroc": auc,
        "auroc_ci_lo": float(np.percentile(boot_auc, 2.5)) if boot_auc else float("nan"),
        "auroc_ci_hi": float(np.percentile(boot_auc, 97.5)) if boot_auc else float("nan"),
        "auprc": ap,
        "auprc_ci_lo": float(np.percentile(boot_ap, 2.5)) if boot_ap else float("nan"),
        "auprc_ci_hi": float(np.percentile(boot_ap, 97.5)) if boot_ap else float("nan"),
        "balanced_accuracy": bacc,
        "brier": brier,
    }


def _evaluate_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_name: str,
    *,
    n_splits: int = 5,
    n_repeats: int = 2,
    n_boot: int = 150,
    seed: int = 0,
    is_multiclass: bool = False,
    compute_ci: bool = True,
) -> Optional[Dict[str, Any]]:
    """Evaluate recording-level RepeatedStratifiedKFold CV cleanly."""
    y = np.asarray(y, dtype=int)
    classes, counts = np.unique(y, return_counts=True)
    if classes.size < 2 or int(counts.min()) < 3 or len(y) < 10:
        return None
    eff_splits = min(int(n_splits), int(counts.min()))
    rskf = RepeatedStratifiedKFold(n_splits=eff_splits, n_repeats=int(n_repeats), random_state=seed)
    n_classes = int(classes.size)
    oof_sum = np.zeros((len(y), n_classes), dtype=np.float64) if is_multiclass else np.zeros(len(y), dtype=np.float64)
    oof_cnt = np.zeros(len(y), dtype=int)
    n_train_min = int((len(y) * (eff_splits - 1)) // eff_splits)
    min_leaf_hgb = min(8, max(2, n_train_min // 8))

    for tr, te in rskf.split(X, y):
        X_tr, y_tr = X[tr], y[tr]
        # Guard columns completely NaN inside a single training fold.
        col_ok = np.isfinite(X_tr).any(axis=0)
        if not col_ok.any():
            return None
        clf = _build_classifier(model_name, seed, min_leaf_hgb=min_leaf_hgb)
        clf.fit(X_tr[:, col_ok], y_tr)
        probs = clf.predict_proba(X[te][:, col_ok])
        if is_multiclass:
            oof_sum[te] += probs
        else:
            oof_sum[te] += probs[:, 1]
        oof_cnt[te] += 1

    oof_prob = oof_sum / np.maximum(oof_cnt[:, None] if is_multiclass else oof_cnt, 1)
    if compute_ci:
        scores = _metric_bootstrap_ci(y, oof_prob, is_multiclass=is_multiclass, n_boot=n_boot, seed=seed)
    else:
        auc = float(roc_auc_score(y, oof_prob, multi_class="ovr", average="macro")) if is_multiclass else _fast_auc(y, oof_prob)
        scores = {"auroc": auc}
    return {**scores, "oof_prob": oof_prob, "n_splits": eff_splits, "n_repeats": int(n_repeats)}


def _permutation_pvalue(
    X: np.ndarray,
    y: np.ndarray,
    obs_auroc: float,
    *,
    n_perm: int = 25,
    seed: int = 0,
    is_multiclass: bool = False,
) -> float:
    """Stratified label-permutation p-value using fast ``logistic_l2``."""
    if not np.isfinite(obs_auroc) or n_perm <= 0:
        return float("nan")
    rng = np.random.default_rng(seed + 777)
    exceed = 0
    for i in range(n_perm):
        yp = rng.permutation(y)
        res = _evaluate_cv(
            X, yp, "logistic_l2", n_splits=3, n_repeats=1, seed=seed + i, is_multiclass=is_multiclass, compute_ci=False
        )
        if res is not None and np.isfinite(res["auroc"]) and res["auroc"] >= obs_auroc:
            exceed += 1
    return float((1 + exceed) / (1 + n_perm))


def _build_task_targets(features_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Construct clinical binary, within-mode, negative-control, and multiclass targets."""
    cls = np.asarray(features_df[labels.CLASS_COLUMN], dtype=object)
    sub = np.asarray(features_df[labels.SUBGROUP_COLUMN], dtype=object)
    dm = np.asarray(features_df["delivery_mode"], dtype=object)
    is_hie = np.array([c == "hie" for c in cls], dtype=bool)
    is_acd = np.array([c == "acidosis" for c in cls], dtype=bool)
    is_adv = is_hie | is_acd
    is_hl = np.array([c == "healthy" for c in cls], dtype=bool)
    is_hbg = np.array([isinstance(s, str) and s.startswith("healthy_bg_") for s in sub], dtype=bool)
    is_hnobg = np.array([isinstance(s, str) and s.startswith("healthy_no_bg_") for s in sub], dtype=bool)
    is_nocs = np.array([m == "no_cs" for m in dm], dtype=bool)
    is_cs = np.array([m == "cs" for m in dm], dtype=bool)

    tasks: Dict[str, Dict[str, Any]] = {}

    def _add_bin(name: str, pos: np.ndarray, neg: np.ndarray, kind: str) -> None:
        m = pos | neg
        if int(pos[m].sum()) >= 3 and int(neg[m].sum()) >= 3:
            y = np.zeros(int(m.sum()), dtype=int)
            y[pos[m]] = 1
            tasks[name] = {"mask": m, "y": y, "multiclass": False, "kind": kind}

    _add_bin("adverse_vs_healthy", is_adv, is_hl, "clinical")
    _add_bin("hie_vs_healthy", is_hie, is_hl, "clinical")
    _add_bin("acidosis_vs_healthy", is_acd, is_hl, "clinical")
    _add_bin("hie_vs_acidosis", is_hie, is_acd, "clinical")
    _add_bin("adverse_vs_healthy_bg", is_adv, is_hbg, "clinical")
    _add_bin("adverse_vs_healthy_no_cs", is_adv & is_nocs, is_hl & is_nocs, "within_mode")
    _add_bin("adverse_vs_healthy_cs", is_adv & is_cs, is_hl & is_cs, "within_mode")
    _add_bin("placebo_healthy_bg_vs_no_bg", is_hbg, is_hnobg, "negative_control")
    _add_bin("confounder_cs_vs_no_cs_healthy", is_hl & is_cs, is_hl & is_nocs, "confounder")

    m3 = is_hl | is_acd | is_hie
    if int(is_hl.sum()) >= 3 and int(is_acd.sum()) >= 3 and int(is_hie.sum()) >= 3:
        y3 = np.where(is_hie[m3], 2, np.where(is_acd[m3], 1, 0))
        tasks["multiclass_clinical"] = {"mask": m3, "y": y3, "multiclass": True, "kind": "clinical"}
    return tasks


def _oof_permutation_importance(
    X: np.ndarray,
    y: np.ndarray,
    cols: Sequence[str],
    model_name: str,
    *,
    seed: int = 0,
    n_repeats: int = 2,
    n_shuffles: int = 5,
) -> Dict[str, Tuple[float, float, float, float]]:
    """Out-of-fold permutation importance (delta AUROC & delta Brier) with L2 coefs."""
    classes, counts = np.unique(y, return_counts=True)
    if classes.size != 2 or int(counts.min()) < 3 or len(y) < 10:
        return {}
    eff_splits = min(3, int(counts.min()))
    rskf = RepeatedStratifiedKFold(n_splits=eff_splits, n_repeats=n_repeats, random_state=seed)
    deltas: List[np.ndarray] = []
    brier_deltas: List[np.ndarray] = []
    coefs: List[np.ndarray] = []
    rng = np.random.default_rng(seed + 42)
    min_leaf_hgb = min(8, max(2, len(y) // 12))

    for tr, te in rskf.split(X, y):
        if np.unique(y[te]).size < 2:
            continue
        X_tr, y_tr, X_te, y_te = X[tr], y[tr], X[te], y[te]
        col_ok = np.isfinite(X_tr).any(axis=0)
        if not col_ok.any():
            continue
        clf = _build_classifier(model_name, seed, min_leaf_hgb=min_leaf_hgb)
        clf.fit(X_tr[:, col_ok], y_tr)
        base_p = clf.predict_proba(X_te[:, col_ok])[:, 1]
        base_auc = _fast_auc(y_te, base_p)
        base_brier = float(np.mean((base_p - y_te) ** 2))
        if model_name == "logistic_l2":
            full_c = np.zeros(len(cols), dtype=np.float64)
            full_c[col_ok] = clf.named_steps["clf"].coef_[0]
            coefs.append(full_c)

        fold_d = np.zeros(len(cols), dtype=np.float64)
        fold_b = np.zeros(len(cols), dtype=np.float64)
        X_te_sub = X_te[:, col_ok]
        active_indices = np.flatnonzero(col_ok)
        n_te, n_act = X_te_sub.shape
        batch_rows = np.repeat(X_te_sub[None, None, :, :], n_act * n_shuffles, axis=0).reshape(
            n_act, n_shuffles, n_te, n_act
        )
        for local_j in range(n_act):
            for sh in range(n_shuffles):
                batch_rows[local_j, sh, :, local_j] = X_te_sub[rng.permutation(n_te), local_j]
        probs_all = clf.predict_proba(batch_rows.reshape(-1, n_act))[:, 1].reshape(n_act, n_shuffles, n_te)
        aucs_all = _batch_fast_auc(y_te, probs_all)
        fold_d[active_indices] = np.nanmean(base_auc - aucs_all, axis=1)
        briers_all = np.mean((probs_all - y_te[None, None, :]) ** 2, axis=-1)
        fold_b[active_indices] = np.mean(briers_all - base_brier, axis=1)
        deltas.append(fold_d)
        brier_deltas.append(fold_b)

    if not deltas:
        return {}
    mat = np.stack(deltas, axis=0)
    bmat = np.stack(brier_deltas, axis=0)
    mean_c = np.mean(np.stack(coefs, axis=0), axis=0) if coefs else np.full(len(cols), np.nan)
    return {
        str(col): (
            float(mat[:, j].mean()),
            float(mat[:, j].std()),
            float(bmat[:, j].mean()),
            float(mean_c[j]),
        )
        for j, col in enumerate(cols)
    }


def _univariate_auc_table(
    X: np.ndarray, y: np.ndarray, cols: Sequence[str]
) -> Dict[str, Tuple[float, float, str]]:
    """Univariate AUROC, direction, and Mann-Whitney p-value per feature."""
    out: Dict[str, Tuple[float, float, str]] = {}
    for j, col in enumerate(cols):
        v = X[:, j]
        ok = np.isfinite(v)
        if int((ok & (y == 1)).sum()) < 3 or int((ok & (y == 0)).sum()) < 3:
            out[str(col)] = (float("nan"), float("nan"), "n/a")
            continue
        vf, yf = v[ok], y[ok]
        auc = _fast_auc(yf, vf)
        direction = "higher_in_positive" if auc >= 0.5 else "lower_in_positive"
        mag_auc = max(auc, 1.0 - auc)
        try:
            pval = float(scipy_stats.mannwhitneyu(vf[yf == 1], vf[yf == 0], alternative="two-sided").pvalue)
        except ValueError:
            pval = float("nan")
        out[str(col)] = (mag_auc, pval, direction)
    return out


def fit_supervised_analysis(
    features_df: pd.DataFrame,
    feature_sets: Mapping[str, List[str]],
    feature_family: Mapping[str, str],
    *,
    seed: int = 0,
    n_splits: int = 5,
    n_repeats: int = 2,
    n_boot: int = 150,
    n_perm: int = 25,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Run supervised recording-level CV ablations, confounder controls, and feature importance."""
    tasks = _build_task_targets(features_df)
    cls_rows: List[Dict[str, Any]] = []
    pred_rows: List[Dict[str, Any]] = []
    roc_pr_curves: Dict[str, Any] = {}
    ablation_tasks = {"adverse_vs_healthy", "hie_vs_healthy", "adverse_vs_healthy_bg"}
    perm_done: Dict[Tuple[str, str], float] = {}

    for tname, tinfo in tasks.items():
        mask = tinfo["mask"]
        y = tinfo["y"]
        is_mc = bool(tinfo["multiclass"])
        fsets = FEATURE_SET_ORDER if tname in ablation_tasks else ("all_static", "all_with_trajectory")
        guids_t = list(features_df.loc[mask, "guid"])
        cls_t = list(features_df.loc[mask, labels.CLASS_COLUMN])
        dm_t = list(features_df.loc[mask, "delivery_mode"])

        for fs in fsets:
            cols = [c for c in feature_sets.get(fs, []) if c in features_df.columns]
            if not cols:
                continue
            X = np.asarray(features_df.loc[mask, cols], dtype=np.float64)
            if tname == "adverse_vs_healthy" or (
                tname in ablation_tasks and fs in ("all_static", "all_with_trajectory")
            ):
                task_models: Tuple[str, ...] = ("logistic_l2", "random_forest", "hist_gbdt")
            else:
                task_models = ("logistic_l2", "random_forest")
            # Only fit permutation p-value once per (task, fs) using logistic_l2 on key sets.
            for mname in task_models:
                res = _evaluate_cv(
                    X,
                    y,
                    mname,
                    n_splits=n_splits,
                    n_repeats=n_repeats,
                    n_boot=n_boot,
                    seed=seed,
                    is_multiclass=is_mc,
                )
                if res is None:
                    continue
                pval = float("nan")
                if tname in ablation_tasks and fs in ("all_static", "all_with_trajectory") and mname == "logistic_l2":
                    pval = _permutation_pvalue(
                        X, y, res["auroc"], n_perm=n_perm, seed=seed, is_multiclass=is_mc
                    )
                    perm_done[(tname, fs)] = pval
                elif (tname, fs) in perm_done and mname == "logistic_l2":
                    pval = perm_done[(tname, fs)]

                n_pos = int((y == 1).sum()) if not is_mc else int(len(y))
                n_neg = int((y == 0).sum()) if not is_mc else int(len(y))
                cls_rows.append(
                    {
                        "task": tname,
                        "task_kind": tinfo["kind"],
                        "feature_set": fs,
                        "model": mname,
                        "n_recordings": int(len(y)),
                        "n_positive": n_pos,
                        "n_negative": n_neg,
                        "n_features": int(len(cols)),
                        "n_splits": int(res["n_splits"]),
                        "n_repeats": int(res["n_repeats"]),
                        "auroc": float(res["auroc"]),
                        "auroc_ci_lo": float(res["auroc_ci_lo"]),
                        "auroc_ci_hi": float(res["auroc_ci_hi"]),
                        "auprc": float(res["auprc"]),
                        "auprc_ci_lo": float(res["auprc_ci_lo"]),
                        "auprc_ci_hi": float(res["auprc_ci_hi"]),
                        "balanced_accuracy": float(res["balanced_accuracy"]),
                        "brier": float(res["brier"]),
                        "perm_pvalue": pval,
                    }
                )
                if not is_mc and fs in ("forecast", "all_static", "all_with_trajectory") and tname in (
                    "adverse_vs_healthy",
                    "hie_vs_healthy",
                    "adverse_vs_healthy_bg",
                ):
                    p1 = np.asarray(res["oof_prob"], dtype=np.float64)
                    for gi, yi, pi, ci, di in zip(guids_t, y, p1, cls_t, dm_t):
                        pred_rows.append(
                            {
                                "task": tname,
                                "feature_set": fs,
                                "model": mname,
                                "guid": gi,
                                labels.CLASS_COLUMN: ci,
                                "delivery_mode": di,
                                "y_true": int(yi),
                                "oof_prob": float(pi),
                            }
                        )
                    if mname == "logistic_l2" and tname in ("adverse_vs_healthy", "hie_vs_healthy"):
                        fpr, tpr, _ = roc_curve(y, p1)
                        prec, rec, _ = precision_recall_curve(y, p1)
                        roc_pr_curves[f"{tname}|{fs}"] = {
                            "fpr": fpr.tolist(),
                            "tpr": tpr.tolist(),
                            "recall": rec.tolist(),
                            "precision": prec.tolist(),
                            "auroc": float(res["auroc"]),
                            "auprc": float(res["auprc"]),
                            "prevalence": float(y.mean()),
                        }

    # Feature importance for primary tasks.
    imp_rows: List[Dict[str, Any]] = []
    cols_all = [c for c in feature_sets.get("all_with_trajectory", []) if c in features_df.columns]
    if cols_all:
        for tname in ("adverse_vs_healthy", "hie_vs_healthy"):
            if tname not in tasks:
                continue
            mask, y = tasks[tname]["mask"], tasks[tname]["y"]
            X = np.asarray(features_df.loc[mask, cols_all], dtype=np.float64)
            uni = _univariate_auc_table(X, y, cols_all)
            imp_log = _oof_permutation_importance(
                X, y, cols_all, "logistic_l2", seed=seed, n_repeats=n_repeats
            )
            imp_rf = _oof_permutation_importance(
                X, y, cols_all, "random_forest", seed=seed, n_repeats=n_repeats
            )
            for model_n, imp_d in (("logistic_l2", imp_log), ("random_forest", imp_rf)):
                for col, (dm, ds, db, lc) in imp_d.items():
                    uauc, up, udir = uni.get(col, (float("nan"), float("nan"), "n/a"))
                    imp_rows.append(
                        {
                            "task": tname,
                            "model": model_n,
                            "feature": col,
                            "family": feature_family.get(col, "other"),
                            "perm_delta_auroc_mean": dm,
                            "perm_delta_auroc_std": ds,
                            "perm_delta_brier_mean": db,
                            "logistic_coef": lc,
                            "univariate_auroc": uauc,
                            "univariate_p": up,
                            "direction": udir,
                        }
                    )

    cls_df = pd.DataFrame(cls_rows)
    pred_df = pd.DataFrame(pred_rows)
    imp_df = pd.DataFrame(imp_rows)
    if not imp_df.empty:
        imp_df = imp_df.sort_values(
            ["task", "model", "perm_delta_auroc_mean", "perm_delta_brier_mean", "univariate_auroc"],
            ascending=[True, True, False, False, False],
        ).reset_index(drop=True)

    summary = {"tasks_evaluated": sorted({r["task"] for r in cls_rows}), "roc_pr_curves": roc_pr_curves}
    return cls_df, pred_df, imp_df, summary


# =================================================================================================
# Pillar 3: Time-to-delivery windows, matched cohort, cumulative horizons
# =================================================================================================
def _window_mask(hours: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Boolean mask for segments in ``[lo, hi)`` (``h < hi`` when ``lo == 0``)."""
    fin = np.isfinite(hours)
    return fin & (hours < float(hi)) if float(lo) <= 0.0 else fin & (hours >= float(lo)) & (hours < float(hi))


def fit_ttd_classification(
    seg_df: pd.DataFrame,
    features_df: pd.DataFrame,
    feature_sets: Mapping[str, List[str]],
    feature_family: Mapping[str, str],
    *,
    seed: int = 0,
    n_splits: int = 5,
    n_repeats: int = 2,
    n_boot: int = 150,
    max_hours: Optional[float] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evaluate classification across uniform 0.5-h delivery windows, matched cohort, and causal horizons."""
    if cohort.HOURS_COLUMN not in seg_df.columns or seg_df[cohort.HOURS_COLUMN].notna().sum() == 0:
        return pd.DataFrame(), {"skipped": True, "reason": "no finite epoch / delivery-clock timestamps"}

    static_cols = [c for c in feature_sets.get("all_static", []) if c in seg_df.columns]
    if not static_cols:
        return pd.DataFrame(), {"skipped": True, "reason": "no static model readout features available"}

    horizon_h = float(max_hours) if max_hours is not None else DEFAULT_TTD_MAX_HOURS
    windows_0_5h = make_ttd_windows(horizon_h, TTD_BIN_HOURS)
    cutoffs_h = make_cumulative_cutoffs(horizon_h, TTD_BIN_HOURS)

    meta = features_df.set_index("guid")[[labels.CLASS_COLUMN, labels.SUBGROUP_COLUMN, "delivery_mode"]]
    hours = np.asarray(seg_df[cohort.HOURS_COLUMN], dtype=np.float64)
    ttd_rows: List[Dict[str, Any]] = []

    def _eval_slice(
        slice_df: pd.DataFrame,
        cols: Sequence[str],
        *,
        mode: str,
        win_label: str,
        center_h: float,
        fset_name: str,
        task_names: Sequence[str],
        restrict_guids: Optional[Sequence[str]] = None,
        models: Sequence[str] = ("logistic_l2", "random_forest"),
    ) -> Dict[Tuple[str, str], np.ndarray]:
        if slice_df.empty or not cols:
            return {}
        w_df = slice_df.groupby("guid")[list(cols)].mean()
        w_df = w_df.join(meta, how="inner").reset_index()
        if restrict_guids is not None:
            w_df = w_df[w_df["guid"].isin(set(restrict_guids))].sort_values("guid").reset_index(drop=True)
        tasks = _build_task_targets(w_df)
        oofs: Dict[Tuple[str, str], np.ndarray] = {}
        for tname in task_names:
            if tname not in tasks:
                continue
            m, y = tasks[tname]["mask"], tasks[tname]["y"]
            X = np.asarray(w_df.loc[m, cols], dtype=np.float64)
            col_ok = np.isfinite(X).mean(axis=0) >= 0.5
            if not col_ok.any():
                continue
            X_use = X[:, col_ok]
            for mname in models:
                res = _evaluate_cv(
                    X_use,
                    y,
                    mname,
                    n_splits=n_splits,
                    n_repeats=n_repeats,
                    n_boot=n_boot,
                    seed=seed,
                    is_multiclass=False,
                )
                if res is None:
                    continue
                ttd_rows.append(
                    {
                        "mode": mode,
                        "window_label": win_label,
                        "center_h": float(center_h),
                        "task": tname,
                        "feature_set": fset_name,
                        "model": mname,
                        "n_recordings": int(len(y)),
                        "n_positive": int((y == 1).sum()),
                        "n_negative": int((y == 0).sum()),
                        "auroc": float(res["auroc"]),
                        "auroc_ci_lo": float(res["auroc_ci_lo"]),
                        "auroc_ci_hi": float(res["auroc_ci_hi"]),
                        "auprc": float(res["auprc"]),
                        "balanced_accuracy": float(res["balanced_accuracy"]),
                    }
                )
                oofs[(tname, mname)] = np.asarray(res["oof_prob"], dtype=np.float64)
        return oofs

    # 1. Instantaneous uniform 0.5-h windows across the whole configured horizon.
    for wlbl, lo, hi in windows_0_5h:
        wm = _window_mask(hours, lo, hi)
        if not wm.any():
            continue
        sub_seg = seg_df[wm]
        center = 0.5 * (lo + hi)
        _eval_slice(
            sub_seg,
            static_cols,
            mode="window_0_5h",
            win_label=wlbl,
            center_h=center,
            fset_name="all_static",
            task_names=("adverse_vs_healthy", "hie_vs_healthy"),
            models=("logistic_l2", "random_forest"),
        )
        _eval_slice(
            sub_seg,
            static_cols,
            mode="window_0_5h",
            win_label=wlbl,
            center_h=center,
            fset_name="all_static",
            task_names=("adverse_vs_healthy_no_cs", "adverse_vs_healthy_cs"),
            models=("logistic_l2",),
        )
        for fam in STATIC_FAMILIES:
            fcols = [c for c in feature_sets.get(fam, []) if c in sub_seg.columns]
            _eval_slice(
                sub_seg,
                fcols,
                mode="window_0_5h",
                win_label=wlbl,
                center_h=center,
                fset_name=fam,
                task_names=("adverse_vs_healthy",),
                models=("logistic_l2",),
            )

    # 2. Matched early (>=2h) vs late (0-1h) cohort control on identical GUIDs.
    matched_summary: Dict[str, Any] = {}
    m_early = np.isfinite(hours) & (hours >= 2.0)
    m_late = np.isfinite(hours) & (hours < 1.0)
    g_early = set(seg_df.loc[m_early, "guid"])
    g_late = set(seg_df.loc[m_late, "guid"])
    matched_guids = sorted(g_early & g_late)
    if len(matched_guids) >= 10:
        matched_oofs_early = _eval_slice(
            seg_df[m_early],
            static_cols,
            mode="matched_early_late",
            win_label="early_ge2h",
            center_h=0.5 * (2.0 + horizon_h),
            fset_name="all_static",
            task_names=("adverse_vs_healthy", "hie_vs_healthy"),
            restrict_guids=matched_guids,
        )
        matched_oofs_late = _eval_slice(
            seg_df[m_late],
            static_cols,
            mode="matched_early_late",
            win_label="late_0_1h",
            center_h=0.5,
            fset_name="all_static",
            task_names=("adverse_vs_healthy", "hie_vs_healthy"),
            restrict_guids=matched_guids,
        )
        # Paired bootstrap difference of AUROC on identical GUIDs.
        w_m = features_df[features_df["guid"].isin(set(matched_guids))].sort_values("guid").reset_index(drop=True)
        mtasks = _build_task_targets(w_m)
        rng = np.random.default_rng(seed + 99)
        for tname in ("adverse_vs_healthy", "hie_vs_healthy"):
            if (tname, "logistic_l2") in matched_oofs_early and (tname, "logistic_l2") in matched_oofs_late and tname in mtasks:
                ym = mtasks[tname]["y"]
                pe, pl = matched_oofs_early[(tname, "logistic_l2")], matched_oofs_late[(tname, "logistic_l2")]
                if len(pe) == len(ym) and len(pl) == len(ym):
                    ae, al = _fast_auc(ym, pe), _fast_auc(ym, pl)
                    by_c = [np.flatnonzero(ym == c) for c in (0, 1)]
                    deltas = []
                    for _ in range(max(int(n_boot), 1)):
                        idx = np.concatenate([rng.choice(ci, size=len(ci), replace=True) for ci in by_c])
                        d_b = _fast_auc(ym[idx], pl[idx]) - _fast_auc(ym[idx], pe[idx])
                        if np.isfinite(d_b):
                            deltas.append(float(d_b))
                    matched_summary[tname] = {
                        "n_matched_recordings": int(len(ym)),
                        "early_auroc": ae,
                        "late_auroc": al,
                        "delta_late_minus_early": al - ae,
                        "delta_ci_lo": float(np.percentile(deltas, 2.5)) if deltas else float("nan"),
                        "delta_ci_hi": float(np.percentile(deltas, 97.5)) if deltas else float("nan"),
                    }

    # 3. Causal cumulative horizons (segments >= cutoff_h only).
    for c_h in cutoffs_h:
        cm = np.isfinite(hours) & (hours >= float(c_h))
        if not cm.any():
            continue
        sub_seg = seg_df[cm]
        w_df = sub_seg.groupby("guid")[static_cols].mean().join(meta, how="inner")
        guids_c = list(w_df.index)
        _eval_slice(
            sub_seg,
            static_cols,
            mode="cumulative_causal",
            win_label=f"up_to_{c_h:g}h",
            center_h=float(c_h),
            fset_name="cumulative_static",
            task_names=("adverse_vs_healthy", "hie_vs_healthy"),
            models=("logistic_l2",),
        )
        t_df = _build_trajectory_features(sub_seg, guids_c, TRAJECTORY_CORE_COLUMNS, cutoff_h=float(c_h))
        if not t_df.empty:
            t_usable, _ = select_usable_columns(
                t_df, list(t_df.columns), {c: "trajectory" for c in t_df.columns}
            )
            t_cols = t_usable.get("trajectory", [])
            comb = pd.concat([w_df[static_cols], t_df[t_cols]], axis=1).join(meta, how="inner").reset_index()
            comb_cols = [*static_cols, *t_cols]
            ctasks = _build_task_targets(comb)
            for tname in ("adverse_vs_healthy", "hie_vs_healthy"):
                if tname not in ctasks:
                    continue
                m, y = ctasks[tname]["mask"], ctasks[tname]["y"]
                X = np.asarray(comb.loc[m, comb_cols], dtype=np.float64)
                col_ok = np.isfinite(X).mean(axis=0) >= 0.5
                if not col_ok.any():
                    continue
                c_models = ("logistic_l2", "random_forest") if tname == "adverse_vs_healthy" else ("logistic_l2",)
                for mname in c_models:
                    res = _evaluate_cv(
                        X[:, col_ok],
                        y,
                        mname,
                        n_splits=n_splits,
                        n_repeats=n_repeats,
                        n_boot=n_boot,
                        seed=seed,
                        is_multiclass=False,
                    )
                    if res is None:
                        continue
                    ttd_rows.append(
                        {
                            "mode": "cumulative_causal",
                            "window_label": f"up_to_{c_h:g}h",
                            "center_h": float(c_h),
                            "task": tname,
                            "feature_set": "cumulative_trajectory",
                            "model": mname,
                            "n_recordings": int(len(y)),
                            "n_positive": int((y == 1).sum()),
                            "n_negative": int((y == 0).sum()),
                            "auroc": float(res["auroc"]),
                            "auroc_ci_lo": float(res["auroc_ci_lo"]),
                            "auroc_ci_hi": float(res["auroc_ci_hi"]),
                            "auprc": float(res["auprc"]),
                            "balanced_accuracy": float(res["balanced_accuracy"]),
                        }
                    )

    ttd_df = pd.DataFrame(ttd_rows)
    return ttd_df, {
        "skipped": False,
        "max_hours": float(horizon_h),
        "bin_hours": float(TTD_BIN_HOURS),
        "matched_early_late": matched_summary,
    }


# =================================================================================================
# Figures
# =================================================================================================
def _note_empty(ax: Any, title: str) -> None:
    """Stamp ``EMPTY_NOTE`` on an axes with no plottable data."""
    ax.text(
        0.5,
        0.5,
        figures.EMPTY_NOTE,
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=figures.FONT_NOTE,
        color=figures.PAPER_PALETTE["COLOR_GRAY"],
    )
    ax.set_title(title)
    figures.style_axes(ax)


def build_unsupervised_figure(
    clusters_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    unsup_summary: Dict[str, Any],
) -> Any:
    """2x2 PCA, cluster composition, and silhouette/stability/NMI sweep across K."""
    fig, axes = figures.new_figure(2, 2, height_per_row=figures.PANEL_HEIGHT + 0.3)
    if unsup_summary.get("skipped") or "pc1" not in clusters_df.columns or "pc2" not in clusters_df.columns:
        for ax, t in zip(axes.ravel(), ("PCA by clinical class", "PCA by discovered cluster", "Cluster composition", "Silhouette & stability vs. K")):
            _note_empty(ax, t)
        figures.caveat_note(fig, SHORT_FOOTNOTE)
        return fig

    vr = unsup_summary.get("pca_variance_ratio") or [0.0, 0.0]
    px, py = np.asarray(clusters_df["pc1"], float), np.asarray(clusters_df["pc2"], float)
    xl = f"PC1 ({100 * vr[0]:.1f}% var.)"
    yl = f"PC2 ({100 * vr[1]:.1f}% var.)" if len(vr) > 1 else "PC2"

    # (a) PCA colored by clinical class
    ax = axes[0, 0]
    cls_vals = [str(v) if pd.notna(v) else "unknown" for v in clusters_df[labels.CLASS_COLUMN]]
    groups = cohort.ordered_groups(sorted(set(cls_vals)), labels.CLASS_COLUMN)
    colours = figures.group_colors(groups)
    for g in groups:
        m = np.array([v == g for v in cls_vals], dtype=bool)
        ax.scatter(px[m], py[m], s=26, alpha=0.82, color=colours[g], edgecolors="white", linewidths=0.4, label=f"{g} (n={int(m.sum())})")
    ax.axhline(0.0, color=figures.PAPER_PALETTE["COLOR_LIGHT_GRAY"], lw=0.7, zorder=0)
    ax.axvline(0.0, color=figures.PAPER_PALETTE["COLOR_LIGHT_GRAY"], lw=0.7, zorder=0)
    ax.set_xlabel(px_lbl := xl)
    ax.set_ylabel(yl)
    ax.set_title(f"PCA ({unsup_summary.get('primary_space', '')}): clinical classes")
    ax.legend(fontsize=figures.FONT_TINY, loc="best")
    figures.style_axes(ax)

    # (b) PCA colored by cluster, delivery mode by marker
    ax = axes[0, 1]
    cids = sorted({int(c) for c in clusters_df["cluster"] if pd.notna(c) and int(c) >= 0})
    cl_pal = figures.PAPER_LINE_PALETTE
    dms = [str(v) if pd.notna(v) else "unknown" for v in clusters_df["delivery_mode"]]
    markers = {"no_cs": "o", "cs": "^", "unknown": "s"}
    for idx_c, cid in enumerate(cids):
        clr = cl_pal[idx_c % len(cl_pal)]
        for dm_k, mk in markers.items():
            m = (np.asarray(clusters_df["cluster"]) == cid) & np.array([d == dm_k for d in dms], dtype=bool)
            if not m.any():
                continue
            lbl = f"C{cid} ({dm_k})" if dm_k != "unknown" else f"C{cid}"
            ax.scatter(px[m], py[m], s=28, marker=mk, alpha=0.85, color=clr, edgecolors="white", linewidths=0.4, label=lbl)
    ax.set_xlabel(px_lbl)
    ax.set_ylabel(yl)
    ax.set_title(f"{unsup_summary.get('primary_algorithm', '')} (K={unsup_summary.get('primary_k', '?')}, sil={unsup_summary.get('primary_silhouette', float('nan')):.2f})")
    ax.legend(fontsize=figures.FONT_TINY, loc="best", ncol=2)
    figures.style_axes(ax)

    # (c) Cluster clinical composition
    ax = axes[1, 0]
    comp = unsup_summary.get("composition") or []
    if comp:
        xs = np.arange(len(comp))
        bottom = np.zeros(len(comp), dtype=float)
        all_cls = cohort.ordered_groups(
            sorted({k for row in comp for k in row["clinical_class_counts"]}), labels.CLASS_COLUMN
        )
        ccol = figures.group_colors(all_cls)
        for g in all_cls:
            vals = np.array([row["clinical_class_counts"].get(g, 0) for row in comp], dtype=float)
            ax.bar(xs, vals, bottom=bottom, color=ccol[g], width=0.6, label=g)
            bottom += vals
        ax.set_xticks(xs, [f"C{row['cluster']}\n(n={row['n_recordings']})" for row in comp])
        ax.set_ylabel("Recordings")
        ax.set_title("Cluster clinical composition")
        ax.legend(fontsize=figures.FONT_TINY, loc="best")
        figures.integer_counts(ax)
        figures.style_axes(ax)
    else:
        _note_empty(ax, "Cluster composition")

    # (d) Metric sweep across K
    ax = axes[1, 1]
    sp = unsup_summary.get("primary_space")
    sub_m = metrics_df[(metrics_df["space"] == sp) & (metrics_df["algorithm"] == unsup_summary.get("primary_algorithm"))]
    if not sub_m.empty:
        sub_m = sub_m.sort_values("k")
        ks = np.asarray(sub_m["k"], float)
        ax.plot(ks, sub_m["silhouette"], "-o", color=figures.PAPER_PALETTE["COLOR_BLUE"], label="Silhouette")
        ax.plot(ks, sub_m["stability_ari"], "--s", color=figures.PAPER_PALETTE["COLOR_GREEN"], label="Stability ARI")
        ax.plot(ks, sub_m["nmi_adverse_vs_healthy"], ":^", color=figures.PAPER_PALETTE["COLOR_VERMILLION"], label="NMI (adverse vs. healthy)")
        ax.axhline(0.0, color=figures.PAPER_PALETTE["COLOR_LIGHT_GRAY"], lw=0.7)
        ax.set_xticks(ks, [str(int(k)) for k in ks])
        ax.set_xlabel("Number of clusters K")
        ax.set_ylabel("Score")
        ax.set_title("Cluster quality & clinical alignment vs. K")
        ax.legend(fontsize=figures.FONT_TINY, loc="best")
        figures.style_axes(ax)
    else:
        _note_empty(ax, "Cluster sweep vs. K")

    figures.caveat_note(fig, SHORT_FOOTNOTE)
    return fig


def build_cluster_profiles_figure(unsup_summary: Dict[str, Any]) -> Any:
    """Heatmap of standardized cluster centroids across top separating readout features."""
    hm = unsup_summary.get("centroid_heatmap") or {}
    feats = hm.get("features") or []
    z = np.asarray(hm.get("zscores") or [], dtype=float)
    if unsup_summary.get("skipped") or not feats or z.size == 0:
        fig, axes = figures.new_figure(1, 1, height_per_row=figures.PANEL_HEIGHT)
        _note_empty(axes[0, 0], "Cluster readout profiles")
        figures.caveat_note(fig, SHORT_FOOTNOTE)
        return fig

    fig, axes = figures.new_figure(1, 1, height_per_row=max(3.0, 0.24 * len(feats) + 1.0))
    ax = axes[0, 0]
    lim = max(1.0, float(np.nanpercentile(np.abs(z), 98)))
    im = ax.imshow(z.T, origin="upper", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
    cids = hm.get("clusters") or list(range(z.shape[0]))
    fams = hm.get("families") or [""] * len(feats)
    ax.set_xticks(np.arange(len(cids)), [f"Cluster {c}" for c in cids])
    ax.set_yticks(np.arange(len(feats)), [f"[{FAMILY_DISPLAY.get(f, f)}] {col}" for col, f in zip(feats, fams)])
    ax.set_title(f"Standardised cluster centroids ({unsup_summary.get('primary_space', '')})")
    figures.style_axes(ax, grid="none")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label="Mean z-score")
    figures.caveat_note(fig, SHORT_FOOTNOTE)
    return fig


def build_family_ablation_figure(cls_df: pd.DataFrame) -> Any:
    """1x2: Feature-family ablation AUROC across models; clinical vs within-mode vs placebo tasks."""
    fig, axes = figures.new_figure(1, 2, height_per_row=figures.PANEL_HEIGHT + 0.6)
    if cls_df.empty:
        _note_empty(axes[0, 0], "Feature-family ablation (AUROC)")
        _note_empty(axes[0, 1], "Clinical, within-mode & negative-control tasks")
        figures.caveat_note(fig, SHORT_FOOTNOTE)
        return fig

    # (a) Ablation on primary clinical task
    ax = axes[0, 0]
    prim_task = "adverse_vs_healthy" if "adverse_vs_healthy" in set(cls_df["task"]) else cls_df["task"].iloc[0]
    sub = cls_df[cls_df["task"] == prim_task]
    sets_present = [fs for fs in FEATURE_SET_ORDER if fs in set(sub["feature_set"])]
    models_present = [m for m in ("logistic_l2", "random_forest", "hist_gbdt") if m in set(sub["model"])]
    if sets_present and models_present:
        ys = np.arange(len(sets_present))[::-1]
        offsets = np.linspace(-0.22, 0.22, len(models_present)) if len(models_present) > 1 else [0.0]
        for mi, mname in enumerate(models_present):
            sub_m = sub[sub["model"] == mname].set_index("feature_set")
            clr = MODEL_COLORS.get(mname, figures.PAPER_PALETTE["COLOR_BLUE"])
            for yi, fs in zip(ys, sets_present):
                if fs not in sub_m.index:
                    continue
                row = sub_m.loc[fs]
                auc = float(row["auroc"])
                lo, hi = float(row["auroc_ci_lo"]), float(row["auroc_ci_hi"])
                xerr = [[max(0.0, auc - lo)], [max(0.0, hi - auc)]] if np.isfinite(lo) and np.isfinite(hi) else None
                ax.errorbar(
                    auc, yi + offsets[mi], xerr=xerr, fmt="o", ms=4.5, elinewidth=1.2, capsize=2.2,
                    color=clr, label=MODEL_DISPLAY.get(mname, mname) if yi == ys[0] else None,
                )
        ax.axvline(0.5, color=figures.PAPER_PALETTE["COLOR_GRAY"], ls="--", lw=0.8)
        ax.set_yticks(ys, [FAMILY_DISPLAY.get(fs, fs) for fs in sets_present])
        ax.set_xlim(0.35, 1.03)
        ax.set_xlabel("Out-of-fold AUROC (95% CI)")
        ax.set_title(f"Readout family ablation ({prim_task})")
        ax.legend(fontsize=figures.FONT_TINY, loc="lower right")
        figures.style_axes(ax, grid="x")
    else:
        _note_empty(ax, "Feature-family ablation (AUROC)")

    # (b) Task audit (clinical + within-mode + negative control) for all_with_trajectory / all_static
    ax = axes[0, 1]
    avail_fs = set(cls_df["feature_set"])
    best_fs = (
        "all_with_trajectory"
        if "all_with_trajectory" in avail_fs
        else ("all_static" if "all_static" in avail_fs else str(cls_df["feature_set"].iloc[0]))
    )
    sub_b = cls_df[(cls_df["feature_set"] == best_fs) & (cls_df["model"] == "logistic_l2")]
    if sub_b.empty:
        sub_b = cls_df[cls_df["feature_set"] == best_fs]
    if not sub_b.empty:
        sub_b = sub_b.drop_duplicates("task").reset_index(drop=True)
        ys = np.arange(len(sub_b))[::-1]
        kind_clr = {
            "clinical": figures.PAPER_PALETTE["COLOR_BLUE"],
            "within_mode": figures.PAPER_PALETTE["COLOR_GREEN"],
            "negative_control": figures.PAPER_PALETTE["COLOR_GRAY"],
            "confounder": figures.PAPER_PALETTE["COLOR_VERMILLION"],
        }
        for yi, (_, row) in zip(ys, sub_b.iterrows()):
            auc = float(row["auroc"])
            lo, hi = float(row["auroc_ci_lo"]), float(row["auroc_ci_hi"])
            xerr = [[max(0.0, auc - lo)], [max(0.0, hi - auc)]] if np.isfinite(lo) and np.isfinite(hi) else None
            ax.errorbar(auc, yi, xerr=xerr, fmt="o", ms=5.0, elinewidth=1.4, capsize=2.5, color=kind_clr.get(str(row["task_kind"]), figures.PAPER_PALETTE["COLOR_BLUE"]))
        ax.axvline(0.5, color=figures.PAPER_PALETTE["COLOR_GRAY"], ls="--", lw=0.8)
        ax.set_yticks(ys, [f"{r['task']} (n={int(r['n_recordings'])})" for _, r in sub_b.iterrows()])
        ax.set_xlim(0.35, 1.03)
        ax.set_xlabel("Logistic (L2) OOF AUROC (95% CI)")
        ax.set_title(f"Clinical vs. within-mode & placebo controls ({best_fs})")
        figures.style_axes(ax, grid="x")
    else:
        _note_empty(ax, "Task audit")

    figures.caveat_note(fig, SHORT_FOOTNOTE)
    return fig


def build_roc_pr_figure(sup_summary: Dict[str, Any]) -> Any:
    """2x2 ROC and PR curves for ``adverse_vs_healthy`` and ``hie_vs_healthy``."""
    fig, axes = figures.new_figure(2, 2, height_per_row=figures.PANEL_HEIGHT + 0.15)
    curves = sup_summary.get("roc_pr_curves") or {}
    task_pair = [("adverse_vs_healthy", "Adverse vs. Healthy"), ("hie_vs_healthy", "HIE vs. Healthy")]
    for ci, (tname, ttitle) in enumerate(task_pair):
        ax_roc, ax_pr = axes[0, ci], axes[1, ci]
        drawn = False
        prev = None
        for fs, lbl, clr, ls in (
            ("all_with_trajectory", "All + Trajectory", figures.PAPER_PALETTE["COLOR_BLACK"], "-"),
            ("all_static", "All static", figures.PAPER_PALETTE["COLOR_VERMILLION"], "--"),
            ("forecast", "Forecast only", figures.PAPER_PALETTE["COLOR_BLUE"], ":"),
        ):
            payload = curves.get(f"{tname}|{fs}")
            if not payload:
                continue
            drawn = True
            prev = payload["prevalence"]
            ax_roc.plot(payload["fpr"], payload["tpr"], ls=ls, color=clr, label=f"{lbl} ({payload['auroc']:.2f})")
            ax_pr.plot(payload["recall"], payload["precision"], ls=ls, color=clr, label=f"{lbl} ({payload['auprc']:.2f})")
        if drawn:
            ax_roc.plot([0, 1], [0, 1], ls="--", lw=0.7, color=figures.PAPER_PALETTE["COLOR_LIGHT_GRAY"])
            ax_roc.set_xlabel("False positive rate")
            ax_roc.set_ylabel("True positive rate")
            ax_roc.set_title(f"{ttitle}: ROC")
            ax_roc.legend(fontsize=figures.FONT_TINY, loc="lower right")
            figures.style_axes(ax_roc)

            if prev is not None:
                ax_pr.axhline(prev, ls="--", lw=0.7, color=figures.PAPER_PALETTE["COLOR_LIGHT_GRAY"], label=f"Chance ({prev:.2f})")
            ax_pr.set_xlabel("Recall")
            ax_pr.set_ylabel("Precision")
            ax_pr.set_title(f"{ttitle}: Precision-Recall")
            ax_pr.legend(fontsize=figures.FONT_TINY, loc="best")
            figures.style_axes(ax_pr)
        else:
            _note_empty(ax_roc, f"{ttitle}: ROC")
            _note_empty(ax_pr, f"{ttitle}: Precision-Recall")
    figures.caveat_note(fig, SHORT_FOOTNOTE)
    return fig


def build_ttd_trajectory_figure(ttd_df: pd.DataFrame, ttd_summary: Dict[str, Any]) -> Any:
    """2x2 delivery-horizon classification trajectory flowing left -> right toward delivery."""
    fig, axes = figures.new_figure(2, 2, height_per_row=figures.PANEL_HEIGHT + 0.25)
    titles = (
        "0.5-h window AUROC toward delivery",
        "Within delivery-mode AUROC (no_cs vs. cs)",
        "Causal cumulative horizon AUROC",
        "Per-family AUROC toward delivery",
    )
    if ttd_summary.get("skipped") or ttd_df.empty:
        for ax, t in zip(axes.ravel(), titles):
            _note_empty(ax, t)
        figures.caveat_note(fig, SHORT_FOOTNOTE)
        return fig

    w = ttd_df[(ttd_df["mode"] == "window_0_5h") & (ttd_df["model"] == "logistic_l2")]
    if w.empty:
        w = ttd_df[(ttd_df["mode"] == "window_1h") & (ttd_df["model"] == "logistic_l2")]

    # (a) Adverse vs healthy and HIE vs healthy across 0.5-h windows
    ax = axes[0, 0]
    drawn = False
    for tname, lbl, clr in (
        ("adverse_vs_healthy", "Adverse vs. Healthy", figures.PAPER_PALETTE["COLOR_BLUE"]),
        ("hie_vs_healthy", "HIE vs. Healthy", figures.PAPER_PALETTE["COLOR_VERMILLION"]),
    ):
        sub = w[(w["task"] == tname) & (w["feature_set"] == "all_static")].sort_values("center_h", ascending=False)
        if not sub.empty:
            drawn = True
            xv = -np.asarray(sub["center_h"], dtype=float)
            ax.plot(xv, sub["auroc"], "-o", color=clr, label=lbl)
            lo, hi = np.asarray(sub["auroc_ci_lo"], float), np.asarray(sub["auroc_ci_hi"], float)
            if (np.isfinite(lo) & np.isfinite(hi)).any():
                ax.fill_between(xv, lo, hi, color=clr, alpha=0.14, lw=0.0)
    matched = ttd_summary.get("matched_early_late") or {}
    if "adverse_vs_healthy" in matched:
        m = matched["adverse_vs_healthy"]
        early_x = -0.5 * (2.0 + float(ttd_summary.get("max_hours") or DEFAULT_TTD_MAX_HOURS))
        ax.plot([early_x, -0.5], [m["early_auroc"], m["late_auroc"]], "--s", color=figures.PAPER_PALETTE["COLOR_BLACK"], label=f"Matched GUIDs (n={m['n_matched_recordings']})")
    if drawn:
        ax.axhline(0.5, color=figures.PAPER_PALETTE["COLOR_GRAY"], ls="--", lw=0.8)
        ax.set_xlabel("Hours relative to delivery (furthest -> delivery)")
        ax.set_ylabel("OOF AUROC")
        ax.set_ylim(0.35, 1.03)
        ax.set_title(titles[0])
        ax.legend(fontsize=figures.FONT_TINY, loc="best")
        figures.style_axes(ax)
    else:
        _note_empty(ax, titles[0])

    # (b) Within-mode TTD AUROC
    ax = axes[0, 1]
    drawn_b = False
    for tname, lbl, clr in (
        ("adverse_vs_healthy_no_cs", "Vaginal (no_cs)", figures.PAPER_PALETTE["COLOR_GREEN"]),
        ("adverse_vs_healthy_cs", "Caesarean (cs)", figures.PAPER_PALETTE["COLOR_ORANGE"]),
    ):
        sub = w[(w["task"] == tname) & (w["feature_set"] == "all_static")].sort_values("center_h", ascending=False)
        if not sub.empty:
            drawn_b = True
            ax.plot(-np.asarray(sub["center_h"], float), sub["auroc"], "-o", color=clr, label=lbl)
    if drawn_b:
        ax.axhline(0.5, color=figures.PAPER_PALETTE["COLOR_GRAY"], ls="--", lw=0.8)
        ax.set_xlabel("Hours relative to delivery")
        ax.set_ylabel("OOF AUROC")
        ax.set_ylim(0.35, 1.03)
        ax.set_title(titles[1])
        ax.legend(fontsize=figures.FONT_TINY, loc="best")
        figures.style_axes(ax)
    else:
        _note_empty(ax, titles[1])

    # (c) Causal cumulative horizon AUROC
    ax = axes[1, 0]
    cum = ttd_df[(ttd_df["mode"] == "cumulative_causal") & (ttd_df["model"] == "logistic_l2") & (ttd_df["task"] == "adverse_vs_healthy")]
    drawn_c = False
    for fs, lbl, clr, ls in (
        ("cumulative_trajectory", "Cumulative + Trajectory", figures.PAPER_PALETTE["COLOR_BLACK"], "-"),
        ("cumulative_static", "Cumulative static", figures.PAPER_PALETTE["COLOR_BLUE"], "--"),
    ):
        sub = cum[cum["feature_set"] == fs].sort_values("center_h", ascending=False)
        if not sub.empty:
            drawn_c = True
            ax.plot(-np.asarray(sub["center_h"], float), sub["auroc"], ls=ls, marker="o", color=clr, label=lbl)
    if drawn_c:
        ax.axhline(0.5, color=figures.PAPER_PALETTE["COLOR_GRAY"], ls="--", lw=0.8)
        ax.set_xlabel("Decision cutoff (h before delivery; >= cutoff observed)")
        ax.set_ylabel("OOF AUROC")
        ax.set_ylim(0.35, 1.03)
        ax.set_title(titles[2])
        ax.legend(fontsize=figures.FONT_TINY, loc="best")
        figures.style_axes(ax)
    else:
        _note_empty(ax, titles[2])

    # (d) Per-family AUROC vs TTD
    ax = axes[1, 1]
    drawn_d = False
    for fam in STATIC_FAMILIES:
        sub = w[(w["task"] == "adverse_vs_healthy") & (w["feature_set"] == fam)].sort_values("center_h", ascending=False)
        if not sub.empty:
            drawn_d = True
            ax.plot(-np.asarray(sub["center_h"], float), sub["auroc"], "-o", color=FAMILY_COLORS[fam], label=FAMILY_DISPLAY[fam])
    if drawn_d:
        ax.axhline(0.5, color=figures.PAPER_PALETTE["COLOR_GRAY"], ls="--", lw=0.8)
        ax.set_xlabel("Hours relative to delivery")
        ax.set_ylabel("OOF AUROC")
        ax.set_ylim(0.35, 1.03)
        ax.set_title(titles[3])
        ax.legend(fontsize=figures.FONT_TINY, loc="best")
        figures.style_axes(ax)
    else:
        _note_empty(ax, titles[3])

    figures.caveat_note(fig, SHORT_FOOTNOTE)
    return fig


def build_feature_importance_figure(imp_df: pd.DataFrame) -> Any:
    """1x2: Top features by OOF permutation importance & signed standardized logistic coefficients."""
    fig, axes = figures.new_figure(1, 2, height_per_row=figures.PANEL_HEIGHT + 1.0)
    if imp_df.empty:
        _note_empty(axes[0, 0], "OOF permutation importance")
        _note_empty(axes[0, 1], "Standardised logistic coefficients")
        figures.caveat_note(fig, SHORT_FOOTNOTE)
        return fig

    prim_task = "adverse_vs_healthy" if "adverse_vs_healthy" in set(imp_df["task"]) else imp_df["task"].iloc[0]
    sub = imp_df[(imp_df["task"] == prim_task) & (imp_df["model"] == "logistic_l2")]
    if sub.empty:
        sub = imp_df[imp_df["task"] == prim_task]
    use_auroc = bool(np.nanmax(np.abs(np.asarray(sub["perm_delta_auroc_mean"], dtype=float))) > 1e-6) if not sub.empty else True
    if use_auroc:
        top = sub.sort_values(["perm_delta_auroc_mean", "perm_delta_brier_mean"], ascending=[False, False]).head(15)
    else:
        top = sub.sort_values(["perm_delta_brier_mean", "univariate_auroc"], ascending=[False, False]).head(15)
    if top.empty:
        _note_empty(axes[0, 0], "OOF permutation importance")
        _note_empty(axes[0, 1], "Standardised logistic coefficients")
        figures.caveat_note(fig, SHORT_FOOTNOTE)
        return fig

    top = top.iloc[::-1].reset_index(drop=True)
    ys = np.arange(len(top))
    clrs = [FAMILY_COLORS.get(str(f), figures.PAPER_PALETTE["COLOR_GRAY"]) for f in top["family"]]

    ax = axes[0, 0]
    if use_auroc:
        ax.barh(ys, top["perm_delta_auroc_mean"], xerr=top["perm_delta_auroc_std"], color=clrs, alpha=0.88, capsize=2.0)
        ax.set_xlabel("OOF permutation importance (delta AUROC)")
    else:
        ax.barh(ys, top["perm_delta_brier_mean"], color=clrs, alpha=0.88)
        ax.set_xlabel("OOF permutation importance (delta Brier; AUROC saturated)")
    ax.axvline(0.0, color=figures.PAPER_PALETTE["COLOR_GRAY"], lw=0.8)
    ax.set_yticks(ys, [f"{r['feature']} (AUC {r['univariate_auroc']:.2f})" for _, r in top.iterrows()])
    ax.set_title(f"Top features ({prim_task})")
    figures.style_axes(ax, grid="x")

    ax = axes[0, 1]
    coefs = np.asarray(top["logistic_coef"], dtype=float)
    if np.isfinite(coefs).any():
        ax.barh(ys, np.nan_to_num(coefs), color=clrs, alpha=0.88)
        ax.axvline(0.0, color=figures.PAPER_PALETTE["COLOR_GRAY"], lw=0.8)
        ax.set_yticks(ys, [f"[{FAMILY_DISPLAY.get(str(f), str(f))}]" for f in top["family"]])
        ax.set_xlabel("Standardised L2 logistic coefficient (+ = adverse)")
        ax.set_title("Signed effect direction")
        figures.style_axes(ax, grid="x")
    else:
        _note_empty(ax, "Signed effect direction")

    figures.caveat_note(fig, SHORT_FOOTNOTE)
    return fig


# =================================================================================================
# Entry point
# =================================================================================================
def _skip(reason: str, n_segments: int) -> Dict[str, Any]:
    """Protocol-compliant skip block when inputs cannot support readout ML."""
    logger.warning(f"{ANALYSIS_DIRNAME}: skipped -- {reason}")
    return {
        "n_samples": None,
        "composition": {},
        "plan": {"capped": False, "skipped": True, "reason": reason},
        "skipped": True,
        "reason": reason,
        "n_segments": int(n_segments),
        "axis_caveat": GROUP_DELAY_CAVEAT,
        "files": [],
    }


def run_readout_ml_analysis(
    context: Any,
    *,
    eval_config: Dict[str, Any],
    output_dir: Any,
    probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run unsupervised clustering, supervised classification, and TTD trajectories on model readouts."""
    collection = context.collection
    per_sample = cohort.within_horizon(
        collection.per_sample, eval_config.get("max_hours_before_delivery")
    )
    if per_sample.empty or "guid" not in per_sample.columns:
        return _skip("per-sample table was empty or lacked 'guid'", len(per_sample))

    directory = Path(output_dir) / ANALYSIS_DIRNAME
    directory.mkdir(parents=True, exist_ok=True)
    seed = int(eval_config.get("seed", 0))
    n_splits = int(eval_config.get("readout_ml_cv_splits", 5))
    n_repeats = int(eval_config.get("readout_ml_cv_repeats", 2))
    n_boot = int(eval_config.get("readout_ml_bootstrap", 150))
    n_perm = int(eval_config.get("readout_ml_permutations", 25))
    lag_meta = dict(dict(getattr(collection, "results", None) or {}).get("lag") or {})
    n_lags = int(lag_meta.get("n_lags") or 0)
    delay_steps = int(lag_meta.get("delay_steps") or 0)

    features_df, seg_df, feature_family, _, joined = build_feature_table(
        per_sample,
        per_anchor=getattr(collection, "per_anchor", None),
        vectors=getattr(collection, "vectors", None),
        n_lags=n_lags,
        delay_steps=delay_steps,
        output_dir=Path(output_dir),
    )

    candidate_cols = [c for c in features_df.columns if c in feature_family and c not in FORBIDDEN_FEATURE_COLUMNS]
    feature_sets, catalog_df = select_usable_columns(features_df, candidate_cols, feature_family)

    # Run the three analytical pillars.
    unsup_metrics_df, clusters_df, unsup_summary = fit_unsupervised_analysis(
        features_df, seg_df, feature_sets, feature_family, seed=seed
    )
    cls_df, pred_df, imp_df, sup_summary = fit_supervised_analysis(
        features_df,
        feature_sets,
        feature_family,
        seed=seed,
        n_splits=n_splits,
        n_repeats=n_repeats,
        n_boot=n_boot,
        n_perm=n_perm,
    )
    ttd_df, ttd_summary = fit_ttd_classification(
        seg_df,
        features_df,
        feature_sets,
        feature_family,
        seed=seed,
        n_splits=n_splits,
        n_repeats=n_repeats,
        n_boot=n_boot,
        max_hours=eval_config.get("max_hours_before_delivery"),
    )

    # Persist tabular artifacts.
    features_df.to_csv(directory / FEATURES_FILENAME, index=False)
    catalog_df.to_csv(directory / CATALOG_FILENAME, index=False)
    unsup_metrics_df.to_csv(directory / UNSUPERVISED_METRICS_FILENAME, index=False)
    clusters_df.to_csv(directory / CLUSTERS_FILENAME, index=False)
    cls_df.to_csv(directory / CLASSIFICATION_FILENAME, index=False)
    pred_df.to_csv(directory / PREDICTIONS_FILENAME, index=False)
    imp_df.to_csv(directory / IMPORTANCE_FILENAME, index=False)
    ttd_df.to_csv(directory / TTD_CLASSIFICATION_FILENAME, index=False)

    written_figs = [
        str(figures.render_figure(build_unsupervised_figure(clusters_df, unsup_metrics_df, unsup_summary), directory / UNSUPERVISED_FIGURE).name),
        str(figures.render_figure(build_cluster_profiles_figure(unsup_summary), directory / CLUSTER_PROFILES_FIGURE).name),
        str(figures.render_figure(build_family_ablation_figure(cls_df), directory / FAMILY_ABLATION_FIGURE).name),
        str(figures.render_figure(build_roc_pr_figure(sup_summary), directory / ROC_PR_FIGURE).name),
        str(figures.render_figure(build_ttd_trajectory_figure(ttd_df, ttd_summary), directory / TTD_TRAJECTORY_FIGURE).name),
        str(figures.render_figure(build_feature_importance_figure(imp_df), directory / FEATURE_IMPORTANCE_FIGURE).name),
    ]

    def _lookup_auroc(task: str, fset: str, model: str = "logistic_l2") -> Optional[float]:
        if cls_df.empty:
            return None
        sub = cls_df[(cls_df["task"] == task) & (cls_df["feature_set"] == fset) & (cls_df["model"] == model)]
        if sub.empty:
            return None
        val = float(sub["auroc"].iloc[0])
        return val if np.isfinite(val) else None

    def _lookup_ttd(win: str, task: str = "adverse_vs_healthy") -> Optional[float]:
        if ttd_df.empty:
            return None
        sub = ttd_df[(ttd_df["mode"] == "window_0_5h") & (ttd_df["window_label"] == win) & (ttd_df["task"] == task) & (ttd_df["model"] == "logistic_l2") & (ttd_df["feature_set"] == "all_static")]
        if sub.empty:
            return None
        val = float(sub["auroc"].iloc[0])
        return val if np.isfinite(val) else None

    matched_adv = (ttd_summary.get("matched_early_late") or {}).get("adverse_vs_healthy") or {}
    headline = {
        "n_recordings": int(len(features_df)),
        "n_usable_features": int(len(feature_sets.get("all_with_trajectory", []))),
        "unsupervised_silhouette": unsup_summary.get("primary_silhouette"),
        "unsupervised_ari_clinical_class": unsup_summary.get("primary_ari_clinical_class"),
        "adverse_vs_healthy_all_auroc": _lookup_auroc("adverse_vs_healthy", "all_with_trajectory"),
        "adverse_vs_healthy_static_auroc": _lookup_auroc("adverse_vs_healthy", "all_static"),
        "hie_vs_healthy_all_auroc": _lookup_auroc("hie_vs_healthy", "all_with_trajectory"),
        "adverse_vs_healthy_no_cs_auroc": _lookup_auroc("adverse_vs_healthy_no_cs", "all_with_trajectory"),
        "adverse_vs_healthy_cs_auroc": _lookup_auroc("adverse_vs_healthy_cs", "all_with_trajectory"),
        "placebo_healthy_bg_vs_no_bg_auroc": _lookup_auroc("placebo_healthy_bg_vs_no_bg", "all_with_trajectory"),
        "ttd_late_0_1h_auroc": matched_adv.get("late_auroc"),
        "ttd_final_0_5h_auroc": _lookup_ttd("0-0.5h"),
        "ttd_matched_delta_auroc": matched_adv.get("delta_late_minus_early"),
    }

    summary_payload = json_safe(
        {
            "headline": headline,
            "feature_counts_by_family": {k: len(v) for k, v in feature_sets.items()},
            "optional_sources_joined": joined,
            "unsupervised": {k: v for k, v in unsup_summary.items() if k != "pca_loadings"},
            "supervised": {"tasks_evaluated": sup_summary.get("tasks_evaluated", [])},
            "ttd": ttd_summary,
            "axis_caveat": GROUP_DELAY_CAVEAT,
        }
    )
    (directory / SUMMARY_JSON_FILENAME).write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    files = [
        FEATURES_FILENAME,
        CATALOG_FILENAME,
        UNSUPERVISED_METRICS_FILENAME,
        CLUSTERS_FILENAME,
        CLASSIFICATION_FILENAME,
        PREDICTIONS_FILENAME,
        IMPORTANCE_FILENAME,
        TTD_CLASSIFICATION_FILENAME,
        SUMMARY_JSON_FILENAME,
        *written_figs,
    ]
    cls_counts = (
        features_df[labels.CLASS_COLUMN].value_counts(dropna=False).to_dict()
        if labels.CLASS_COLUMN in features_df.columns
        else {}
    )
    scored = scored_sample_count(per_sample, "source_conditioned_kl_raw")
    return json_safe(
        {
            "n_samples": scored if scored is not None else int(len(per_sample)),
            "composition": {
                "n_recordings": int(len(features_df)),
                "clinical_classes": {str(k): int(v) for k, v in cls_counts.items()},
            },
            "plan": {
                "capped": False,
                "seed": seed,
                "n_usable_features": int(len(feature_sets.get("all_with_trajectory", []))),
            },
            **summary_payload,
            "files": files,
        }
    )
