r"""Tests for classical-ML clustering, classification, and delivery-horizon trajectory analysis of model readouts."""
from __future__ import annotations

import json
import types
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
import pytest

from teb_vae.lag_attn_cfs.eval.analyses import REQUIRED_RESULT_KEYS
from teb_vae.lag_attn_cfs.eval.analyses import readout_ml as analysis


def _strict_json_load(path: Path) -> Dict[str, Any]:
    """Parse JSON while refusing non-standard NaN / Infinity tokens."""
    def _refuse(tok: str) -> None:
        raise ValueError(f"Non-strict JSON token: {tok!r}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=_refuse)


def _synthetic_collection(
    tmp_path: Path,
    *,
    n_per_subgroup: int = 4,
    seed: int = 0,
    signal_mode: str = "lag_only",
    healthy_only: bool = False,
    with_sidecars: bool = True,
) -> Tuple[Any, Path]:
    """Build a synthetic multi-recording collection without touching torch or a checkpoint."""
    rng = np.random.default_rng(seed)
    if healthy_only:
        subgroups = ["healthy_bg_no_cs", "healthy_bg_cs", "healthy_no_bg_no_cs", "healthy_no_bg_cs"]
    else:
        subgroups = [
            "healthy_no_bg_no_cs", "healthy_no_bg_cs",
            "healthy_bg_no_cs", "healthy_bg_cs",
            "acidosis_no_cs", "acidosis_cs",
            "hie_no_cs", "hie_cs",
        ]

    hours_grid = np.arange(5.75, 0.0, -0.5)
    seg_rows = []
    kld_dim_list, kld_head_list = [], []
    lag_prof_list, attn_prof_list, lag_null_list = [], [], []
    aeh_list, gap_ch_list, sq_ch_list = [], [], []
    anchor_rows = []
    rec_hk_rows, rec_sp_rows = [], []

    n_lags, d_z, n_heads, n_ch = 12, 8, 2, 4
    sample_idx = 0
    guid_counter = 0

    for sub in subgroups:
        cls = "hie" if sub.startswith("hie") else ("acidosis" if sub.startswith("acidosis") else "healthy")
        is_adv = cls in ("hie", "acidosis")
        cs_lbl = 1 if sub.endswith("_cs") and not sub.endswith("_no_cs") else 0
        bg_lbl = 0 if "no_bg" in sub else 1

        for _ in range(n_per_subgroup):
            guid = f"REC_{guid_counter:03d}"
            guid_counter += 1
            rec_shift_adv = 1.0 if is_adv else 0.0

            rec_hk_rows.append(
                {
                    "guid": guid,
                    "high_anchor_frac": rng.uniform(0.3, 0.5) + (0.25 if (is_adv and signal_mode in ("all", "lag_only")) else 0.0),
                    "top_anchor_frac": rng.uniform(0.08, 0.14) + (0.12 if (is_adv and signal_mode in ("all", "lag_only")) else 0.0),
                    "seg_top_anchor_frac": 0.10,
                    "high_lag_centroid_kl_s": 16.0 + (12.0 if (is_adv and signal_mode in ("all", "lag_only")) else 0.0) + rng.normal(0.0, 1.5),
                    "top_lag_centroid_kl_s": 18.0 + (14.0 if (is_adv and signal_mode in ("all", "lag_only")) else 0.0) + rng.normal(0.0, 1.5),
                    "seg_top_lag_centroid_kl_s": 18.0 + (12.0 if (is_adv and signal_mode in ("all", "lag_only")) else 0.0),
                    "rest_lag_centroid_kl_s": 10.0 + rng.normal(0.0, 1.0),
                    "top_lag_centroid_attn_s": 16.0 + (10.0 if (is_adv and signal_mode in ("all", "lag_only")) else 0.0),
                    "hot_lag_share_kl": 0.4 + rng.normal(0.0, 0.05),
                    "high_pred_gap": 0.2,
                    "top_pred_gap": 0.3,
                }
            )
            rec_sp_rows.append(
                {
                    "guid": guid,
                    "pred_gap_slow_baseline": rng.normal(0.1, 0.03),
                    "pred_gap_deceleration": rng.normal(0.2, 0.04) + (0.15 if (is_adv and signal_mode == "all") else 0.0),
                    "pred_gap_variability": rng.normal(0.15, 0.04),
                    "pred_gap_beat_to_beat": rng.normal(0.05, 0.02),
                }
            )

            for h in hours_grid:
                epoch = -float(h) * 3600.0
                if signal_mode == "ttd_late":
                    # Identical distributions for h >= 2h; sharp divergence toward h -> 0.
                    late_ramp = max(0.0, 1.5 - h) / 1.5 if is_adv else 0.0
                    kl_raw = 0.5 + 1.8 * late_ramp + rng.normal(0.0, 0.08)
                    gap_val = 0.1 + 0.9 * late_ramp + rng.normal(0.0, 0.05)
                    ent_val = 1.6 - 0.6 * late_ramp + rng.normal(0.0, 0.05)
                    lag_peak_idx = int(np.clip(round(3 + 6 * late_ramp), 0, n_lags - 1))
                elif signal_mode == "slope_only_matched_mean":
                    # Matched overall mean (~1.2), only slope rises in adverse vs falls in healthy.
                    centered_h = -(h - 3.0)  # positive closer to delivery
                    slope_term = 0.6 * centered_h if is_adv else -0.6 * centered_h
                    kl_raw = 1.2 + slope_term + rng.normal(0.0, 0.05)
                    gap_val = 0.3 + 0.3 * slope_term + rng.normal(0.0, 0.04)
                    ent_val = 1.5 + rng.normal(0.0, 0.1)
                    lag_peak_idx = 4
                elif signal_mode == "lag_only":
                    kl_raw = 0.6 + rng.normal(0.0, 0.15)
                    gap_val = 0.15 + rng.normal(0.0, 0.08)
                    ent_val = 1.1 + (0.85 * rec_shift_adv) + rng.normal(0.0, 0.12)
                    lag_peak_idx = 8 if is_adv else 2
                else:  # "all" separable clusters
                    kl_raw = 0.5 + 1.4 * rec_shift_adv + rng.normal(0.0, 0.12)
                    gap_val = 0.1 + 0.8 * rec_shift_adv + rng.normal(0.0, 0.08)
                    ent_val = 1.8 - 0.7 * rec_shift_adv + rng.normal(0.0, 0.1)
                    lag_peak_idx = 8 if is_adv else 2

                row = {
                    "sample_index": sample_idx,
                    "guid": guid,
                    "epoch": epoch,
                    "clinical_class": cls,
                    "subgroup": sub,
                    "cs_label": cs_lbl,
                    "bg_label": bg_lbl,
                    "n_anchors": 8,
                    "n_segments_in_guid": len(hours_grid),
                    "nll_base_block": 10.0 + rng.normal(0.0, 0.2),
                    "nll_full_block": 10.0 - gap_val + (-0.5 * rec_shift_adv if signal_mode == "all" else rng.normal(0.0, 0.2)),
                    "mc_nll_base_block": 10.0 + rng.normal(0.0, 0.2),
                    "mc_nll_full_block": 10.0 - gap_val,
                    "mean_nll_base_block": 10.0 + rng.normal(0.0, 0.2),
                    "mean_nll_full_block": 10.0 - gap_val,
                    "nll_persistence_block": 10.5 + rng.normal(0.0, 0.2),
                    "sq_error_base": 0.9 + rng.normal(0.0, 0.05),
                    "sq_error_full": 0.8 - (0.3 * rec_shift_adv if signal_mode == "all" else 0.0) + rng.normal(0.0, 0.05),
                    "abs_error_base": 0.7 + rng.normal(0.0, 0.04),
                    "abs_error_full": 0.65 + rng.normal(0.0, 0.04),
                    "signed_error_base": rng.normal(0.0, 0.04),
                    "signed_error_full": rng.normal(0.0, 0.04),
                    "forecast_difference_sq": 0.15 + (0.25 * rec_shift_adv if signal_mode == "all" else 0.0) + rng.normal(0.0, 0.03),
                    "mean_logvar_full": -0.5 + rng.normal(0.0, 0.08),
                    "logvar_full_floor_frac": rng.uniform(0.0, 0.05),
                    "logvar_full_ceil_frac": rng.uniform(0.0, 0.05),
                    "source_conditioned_kl_raw": max(0.01, kl_raw),
                    "kld_source_null": 0.2 + rng.normal(0.0, 0.04),
                    "coupling_minus_clock": max(0.01, kl_raw) - 0.2,
                    "pred_gap": gap_val,
                    "mc_pred_gap": gap_val,
                    "mean_pred_gap": gap_val,
                    "pred_gap_st": 0.6 * gap_val,
                    "pred_gap_ph": 0.4 * gap_val,
                    "pred_gap_warm_lo": 0.2 * gap_val,
                    "pred_gap_warm_mid": 0.3 * gap_val,
                    "pred_gap_warm_hi": 0.5 * gap_val,
                    "source_conditioned_kl_shuffled_raw": 0.25 + rng.normal(0.0, 0.03),
                    "prior_rate": 0.3 + rng.normal(0.0, 0.04),
                    "mu_prior_rms": 0.4 + rng.normal(0.0, 0.05),
                    "delta_mu_sq": 0.2 + (0.5 * rec_shift_adv if signal_mode == "all" else 0.0) + rng.normal(0.0, 0.04),
                    "mu_post_prior_gap_sq": 0.4 + (0.9 * rec_shift_adv if signal_mode == "all" else 0.0) + rng.normal(0.0, 0.06),
                    "mean_logvar_prior": -1.0 + rng.normal(0.0, 0.05),
                    "mean_logvar_post": -1.5 + rng.normal(0.0, 0.05),
                    "logvar_prior_floor_frac": rng.uniform(0.0, 0.03),
                    "mu_prior_sat_frac_masked": rng.uniform(0.0, 0.02),
                    "delta_mu_sat_frac_masked": rng.uniform(0.0, 0.02),
                    "attention_entropy_nats": ent_val,
                    "attention_entropy_attainable_nats": float(np.log(n_lags)),
                }
                seg_rows.append(row)

                kd = rng.uniform(0.05, 0.2, size=d_z)
                kld_dim_list.append(kd)
                kld_head_list.append(np.array([0.8 * max(0.01, kl_raw), 0.2 * max(0.01, kl_raw)]))
                lp = np.full(n_lags, 0.02, dtype=float)
                lp[lag_peak_idx] += 1.0
                lp = lp / lp.sum() * max(0.01, kl_raw)
                lag_prof_list.append(lp)
                ap = lp / max(0.01, kl_raw)
                attn_prof_list.append(ap)
                nl = np.full(n_lags, 0.02, dtype=float)
                nl[1] += 1.0
                lag_null_list.append(nl / nl.sum() * 0.2)
                aeh_list.append(np.array([ent_val, ent_val * 0.9]))
                gap_ch_list.append(rng.normal(gap_val / n_ch, 0.02, size=n_ch))
                sq_ch_list.append(rng.uniform(0.1, 0.4, size=n_ch))

                for a_i in range(4):
                    anchor_rows.append(
                        {
                            "sample_index": sample_idx,
                            "guid": guid,
                            "kld_per_t": max(0.01, kl_raw * (2.5 if a_i == 0 else 0.5)),
                            "pred_gap": gap_val,
                            "seconds_since_contraction": 20.0 if a_i == 0 else 240.0,
                            "argmax_lag": lag_peak_idx,
                            "event_gate": 0.85 if a_i == 0 else 0.2,
                            "event_gate_learned": 0.9 if a_i == 0 else 0.25,
                        }
                    )
                sample_idx += 1

    per_sample = pd.DataFrame(seg_rows)
    per_anchor = pd.DataFrame(anchor_rows)
    vectors = {
        "sample_index": per_sample["sample_index"].to_numpy(dtype=np.int64),
        "kld_per_dim": np.asarray(kld_dim_list, dtype=np.float32),
        "kld_per_head": np.asarray(kld_head_list, dtype=np.float32),
        "lag_profile": np.asarray(lag_prof_list, dtype=np.float32),
        "attention_profile": np.asarray(attn_prof_list, dtype=np.float32),
        "lag_profile_null": np.asarray(lag_null_list, dtype=np.float32),
        "attention_entropy_per_head": np.asarray(aeh_list, dtype=np.float32),
        "gap_per_channel": np.asarray(gap_ch_list, dtype=np.float32),
        "sq_error_per_channel_full": np.asarray(sq_ch_list, dtype=np.float32),
    }

    if with_sidecars:
        hk_dir = tmp_path / "lag_high_kl"
        sp_dir = tmp_path / "spectral_skill"
        hk_dir.mkdir(parents=True, exist_ok=True)
        sp_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rec_hk_rows).to_csv(hk_dir / "lag_high_kl_recordings.csv", index=False)
        pd.DataFrame(rec_sp_rows).to_csv(sp_dir / "spectral_skill_per_recording.csv", index=False)

    collection = types.SimpleNamespace(
        per_sample=per_sample,
        per_anchor=per_anchor,
        vectors=vectors if with_sidecars else {},
        results={"lag": {"n_lags": n_lags, "delay_steps": 0}},
    )
    return types.SimpleNamespace(collection=collection), tmp_path


def test_feature_table_builds_all_families_and_excludes_leakage_columns(tmp_path) -> None:
    """All 5 readout families plus optional upstream joins populate with zero leakage columns."""
    ctx, out_dir = _synthetic_collection(tmp_path, n_per_subgroup=2, seed=1, signal_mode="all")
    c = ctx.collection
    features_df, _seg_df, fam, _, joined = analysis.build_feature_table(
        c.per_sample,
        per_anchor=c.per_anchor,
        vectors=c.vectors,
        n_lags=12,
        delay_steps=0,
        output_dir=out_dir,
    )
    cand = [col for col in features_df.columns if col in fam and col not in analysis.FORBIDDEN_FEATURE_COLUMNS]
    sets, catalog = analysis.select_usable_columns(features_df, cand, fam)

    assert len(features_df) == 16
    assert joined == {"lag_high_kl": True, "spectral_skill": True}
    for fam_name in analysis.FAMILY_ORDER:
        assert len(sets[fam_name]) >= 4, (fam_name, sets[fam_name])
    assert not (set(sets["all_with_trajectory"]) & set(analysis.FORBIDDEN_FEATURE_COLUMNS))
    assert {"hk_top_minus_rest_centroid_s", "spec_pred_gap_variability"}.issubset(set(sets["all_static"]))
    assert not catalog.empty and catalog["usable"].any()


def test_unsupervised_recovers_separable_clusters_and_audits_confounders(tmp_path) -> None:
    """Unsupervised PCA + K-Means recovers clinical separation cleanly without aligning to delivery mode."""
    ctx, out_dir = _synthetic_collection(tmp_path, n_per_subgroup=4, seed=2, signal_mode="all")
    c = ctx.collection
    fdf, seg, fam, _, _ = analysis.build_feature_table(
        c.per_sample, per_anchor=c.per_anchor, vectors=c.vectors, n_lags=12, output_dir=out_dir
    )
    cand = [col for col in fdf.columns if col in fam and col not in analysis.FORBIDDEN_FEATURE_COLUMNS]
    sets, _ = analysis.select_usable_columns(fdf, cand, fam)
    metrics_df, clusters_df, summary = analysis.fit_unsupervised_analysis(fdf, seg, sets, fam, seed=2)

    assert not summary["skipped"]
    assert summary["primary_silhouette"] > 0.30
    assert summary["primary_ari_adverse_vs_healthy"] > 0.65
    assert summary["primary_ari_delivery_mode"] < 0.25
    assert {"kmeans", "ward", "gmm"}.issubset(set(metrics_df["algorithm"]))
    assert {"cluster", "pc1", "pc2"}.issubset(set(clusters_df.columns))


def test_supervised_family_ablation_and_permutation_importance_isolate_planted_signal(tmp_path) -> None:
    """Planted signal in ``lag_attention`` only elevates that family and ranks lag features first."""
    ctx, out_dir = _synthetic_collection(tmp_path, n_per_subgroup=4, seed=3, signal_mode="lag_only")
    c = ctx.collection
    fdf, _seg, fam, _, _ = analysis.build_feature_table(
        c.per_sample, per_anchor=c.per_anchor, vectors=c.vectors, n_lags=12, output_dir=out_dir
    )
    cand = [col for col in fdf.columns if col in fam and col not in analysis.FORBIDDEN_FEATURE_COLUMNS]
    sets, _ = analysis.select_usable_columns(fdf, cand, fam)
    cls_df, _pred_df, imp_df, _sup = analysis.fit_supervised_analysis(
        fdf, sets, fam, seed=3, n_splits=3, n_repeats=1, n_boot=40, n_perm=19
    )

    adv_log = cls_df[(cls_df["task"] == "adverse_vs_healthy") & (cls_df["model"] == "logistic_l2")].set_index("feature_set")
    assert float(adv_log.loc["lag_attention", "auroc"]) > 0.85
    assert float(adv_log.loc["all_static", "auroc"]) > 0.85
    assert float(adv_log.loc["forecast", "auroc"]) < 0.72
    assert float(adv_log.loc["all_static", "perm_pvalue"]) < 0.1

    # Negative-control healthy BG vs no-BG should sit near chance.
    plc = cls_df[(cls_df["task"] == "placebo_healthy_bg_vs_no_bg") & (cls_df["feature_set"] == "all_static") & (cls_df["model"] == "logistic_l2")]
    assert not plc.empty and float(plc["auroc"].iloc[0]) < 0.75

    # OOF permutation importance ranks lag/attention features (and their trajectory derivatives) on top,
    # with zero forecast/latent/kld noise in top 5 and lag_attention strictly owning the top static features.
    assert "perm_delta_brier_mean" in imp_df.columns
    imp_adv = imp_df[(imp_df["task"] == "adverse_vs_healthy") & (imp_df["model"] == "logistic_l2")]
    top5 = imp_adv.head(5)
    assert set(top5["family"]).issubset({"lag_attention", "trajectory"})
    assert all(
        any(tok in str(feat) for tok in ("lag", "attn", "attention", "hk_"))
        for feat in top5["feature"]
    ), list(top5["feature"])
    top3_static = imp_adv[imp_adv["family"] != "trajectory"].head(3)
    assert (top3_static["family"] == "lag_attention").all(), top3_static[["feature", "family"]].to_dict("records")


def test_ttd_classification_detects_late_divergence_and_trajectory_slope(tmp_path) -> None:
    """Late divergence yields rising TTD AUROC, matched delta > 0.25, and trajectory slope separation."""
    # Case 1: Late divergence absent early (>= 2h), strong in 0-1h.
    ctx1, out1 = _synthetic_collection(tmp_path / "late", n_per_subgroup=4, seed=4, signal_mode="ttd_late")
    c1 = ctx1.collection
    fdf1, seg1, fam1, _, _ = analysis.build_feature_table(
        c1.per_sample, per_anchor=c1.per_anchor, vectors=c1.vectors, n_lags=12, output_dir=out1
    )
    sets1, _ = analysis.select_usable_columns(
        fdf1, [col for col in fdf1.columns if col in fam1 and col not in analysis.FORBIDDEN_FEATURE_COLUMNS], fam1
    )
    ttd_df, ttd_sum = analysis.fit_ttd_classification(
        seg1, fdf1, sets1, fam1, seed=4, n_splits=3, n_repeats=1, n_boot=40
    )
    w6 = analysis.make_ttd_windows(6.0)
    w8 = analysis.make_ttd_windows(8.0)
    assert len(w6) == 12 and len(w8) == 16
    assert all(np.isclose(hi - lo, 0.5) for _, lo, hi in w8)

    w_adv = ttd_df[
        (ttd_df["mode"] == "window_0_5h")
        & (ttd_df["task"] == "adverse_vs_healthy")
        & (ttd_df["feature_set"] == "all_static")
        & (ttd_df["model"] == "logistic_l2")
    ].set_index("window_label")
    early_bins = ("5.5-6h", "5-5.5h", "4.5-5h", "4-4.5h")
    early_05h_mean = float(np.mean([float(w_adv.loc[lbl, "auroc"]) for lbl in early_bins]))
    assert early_05h_mean < 0.68
    assert float(ttd_sum["matched_early_late"]["adverse_vs_healthy"]["early_auroc"]) < 0.65
    assert float(w_adv.loc["0-0.5h", "auroc"]) > 0.85
    assert float(ttd_sum["matched_early_late"]["adverse_vs_healthy"]["delta_late_minus_early"]) > 0.25

    cum = ttd_df[
        (ttd_df["mode"] == "cumulative_causal")
        & (ttd_df["task"] == "adverse_vs_healthy")
        & (ttd_df["feature_set"] == "cumulative_trajectory")
        & (ttd_df["model"] == "logistic_l2")
    ].set_index("window_label")
    assert float(cum.loc["up_to_0h", "auroc"]) > float(cum.loc["up_to_5.5h", "auroc"]) + 0.15

    # Case 2: Matched whole-recording mean, opposite trajectory slope.
    ctx2, out2 = _synthetic_collection(tmp_path / "slope", n_per_subgroup=4, seed=5, signal_mode="slope_only_matched_mean", with_sidecars=False)
    c2 = ctx2.collection
    fdf2, seg2, fam2, _, _ = analysis.build_feature_table(c2.per_sample, vectors=None, n_lags=12, output_dir=out2)
    sets2, _ = analysis.select_usable_columns(
        fdf2, [col for col in fdf2.columns if col in fam2 and col not in analysis.FORBIDDEN_FEATURE_COLUMNS], fam2
    )
    cls2, _, _, _ = analysis.fit_supervised_analysis(
        fdf2, sets2, fam2, seed=5, n_splits=3, n_repeats=1, n_boot=40, n_perm=0
    )
    traj_auc = cls2[(cls2["task"] == "adverse_vs_healthy") & (cls2["feature_set"] == "trajectory") & (cls2["model"] == "logistic_l2")]["auroc"].iloc[0]
    assert float(traj_auc) > 0.85


def test_end_to_end_outputs_manifest_protocol_and_edge_cases(tmp_path) -> None:
    """Writes all 9 data artifacts + 6 PDFs matching manifest, passes strict JSON, and handles edge cases."""
    ctx, out_dir = _synthetic_collection(tmp_path / "full", n_per_subgroup=3, seed=6, signal_mode="all")
    record = analysis.run_readout_ml_analysis(
        ctx,
        eval_config={
            "seed": 6,
            "readout_ml_cv_splits": 3,
            "readout_ml_cv_repeats": 1,
            "readout_ml_bootstrap": 40,
            "readout_ml_permutations": 10,
        },
        output_dir=out_dir,
        probe=None,
    )

    assert set(record) >= set(REQUIRED_RESULT_KEYS)
    assert record["plan"]["capped"] is False
    ml_dir = out_dir / analysis.ANALYSIS_DIRNAME

    expected_files = {
        analysis.FEATURES_FILENAME, analysis.CATALOG_FILENAME,
        analysis.UNSUPERVISED_METRICS_FILENAME, analysis.CLUSTERS_FILENAME,
        analysis.CLASSIFICATION_FILENAME, analysis.PREDICTIONS_FILENAME,
        analysis.IMPORTANCE_FILENAME, analysis.TTD_CLASSIFICATION_FILENAME,
        analysis.SUMMARY_JSON_FILENAME,
        f"{analysis.UNSUPERVISED_FIGURE}.pdf", f"{analysis.CLUSTER_PROFILES_FIGURE}.pdf",
        f"{analysis.FAMILY_ABLATION_FIGURE}.pdf", f"{analysis.ROC_PR_FIGURE}.pdf",
        f"{analysis.TTD_TRAJECTORY_FIGURE}.pdf", f"{analysis.FEATURE_IMPORTANCE_FIGURE}.pdf",
    }
    assert set(record["files"]) == expected_files
    for name in expected_files:
        assert (ml_dir / name).is_file() and (ml_dir / name).stat().st_size > 0

    summary_json = _strict_json_load(ml_dir / analysis.SUMMARY_JSON_FILENAME)
    assert summary_json["headline"]["adverse_vs_healthy_all_auroc"] is not None

    manifest_path = Path(analysis.__file__).resolve().parents[1] / "figure_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert set(manifest["figures"]["readout_ml"]) == {f for f in expected_files if f.endswith(".pdf")}

    # Edge case 1: empty input cleanly skips.
    empty_ctx = types.SimpleNamespace(
        collection=types.SimpleNamespace(per_sample=pd.DataFrame(), per_anchor=pd.DataFrame(), vectors={}, results={})
    )
    skip_rec = analysis.run_readout_ml_analysis(empty_ctx, eval_config={"seed": 0}, output_dir=tmp_path / "empty")
    assert skip_rec["skipped"] is True and set(skip_rec) >= set(REQUIRED_RESULT_KEYS)

    # Edge case 2: healthy-only cohort with no sidecars runs unsupervised cleanly and emits empty/clean supervised & TTD.
    hl_ctx, hl_dir = _synthetic_collection(
        tmp_path / "hl_only", n_per_subgroup=4, seed=7, signal_mode="all", healthy_only=True, with_sidecars=False
    )
    hl_rec = analysis.run_readout_ml_analysis(
        hl_ctx,
        eval_config={
            "seed": 7,
            "readout_ml_cv_splits": 3,
            "readout_ml_cv_repeats": 1,
            "readout_ml_bootstrap": 40,
            "readout_ml_permutations": 0,
        },
        output_dir=hl_dir,
    )
    assert not hl_rec["unsupervised"]["skipped"]
    assert hl_rec["headline"]["adverse_vs_healthy_all_auroc"] is None
