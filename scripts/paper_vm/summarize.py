"""Collect curated headline metrics from the paper analyses of several runs into one table.

    python scripts/paper_vm/summarize.py --runs LABEL=DIR [LABEL=DIR ...] --out OUTDIR

Each DIR holds <analysis>/results.json for any subset of population_te, lag_te, contraction_te, clinical_te,
latent_geometry. Writes OUTDIR/headline_long.csv, headline_wide.csv and headline_wide.md.

To add a metric, append a row to METRICS: (analysis, json path, metric name, group[, ci path]).
The path is '/'-separated; '{g}' is filled from the group. A path may end at
  - a number: CI from a sibling 'ci_<name>' or '<name>_lo'/'<name>_hi', n from a sibling 'n'/'n_rec';
  - a dict: value from the first of VALUE_KEYS, CI from the first of CI_KEYS or 'lo'/'hi', n from 'n'/'n_rec';
  - a list [value, lo, hi(, n)].
An optional 5th element is an explicit path to a [lo, hi] list. Missing paths give NaN.
"""
import argparse
import json
import math
import os

import pandas as pd

CLS = ("healthy", "acidosis", "hie")
ALL = ("all",) + CLS
POOLED = ("pooled",) + CLS


def each(analysis, path, metric, groups, ci=None):
    return [(analysis, path.format(g=g), metric, g, ci and ci.format(g=g)) for g in groups]


P, L, C, K, G = "population_te", "lag_te", "contraction_te", "clinical_te", "latent_geometry"
METRICS = [
    # population_te: recording-level effective TE (median over anchors, mean over windows; n_win > 1 only)
    *each(P, "recording_level/dPG/{g}", "dPG = PG - null PG (nats/anchor)", ALL),
    *each(P, "recording_level/dPG/{g}/share_pos", "share rec. dPG > 0", ALL),
    *each(P, "recording_level/dK/{g}", "dK = K - null K (nats/anchor)", ALL),
    *each(P, "recording_level/dK/{g}/share_pos", "share rec. dK > 0", ALL),
    (P, "recording_level/PG/all", "PG real (nats/anchor)", "all"),
    (P, "recording_level/nPG/all", "PG null (nats/anchor)", "all"),
    (P, "recording_level/nPG/all/share_pos", "share rec. null PG > 0", "all"),
    (P, "recording_level/K/all", "K real (nats/anchor)", "all"),
    (P, "recording_level/nK/all", "K null (nats/anchor)", "all"),
    (P, "class_contrast/dPG/pairwise/acidosis_vs_healthy/cliffs_delta", "Cliff d dPG vs healthy", "acidosis"),
    (P, "class_contrast/dPG/pairwise/hie_vs_healthy/cliffs_delta", "Cliff d dPG vs healthy", "hie"),
    (P, "class_contrast/dK/pairwise/acidosis_vs_healthy/cliffs_delta", "Cliff d dK vs healthy", "acidosis"),
    (P, "class_contrast/dK/pairwise/hie_vs_healthy/cliffs_delta", "Cliff d dK vs healthy", "hie"),
    (P, "class_contrast/dPG/kruskal_p", "Kruskal p dPG (3 classes)", "all"),
    (P, "k_vs_pg/all/rho_real", "Spearman K~PG across rec., real", "all"),
    (P, "k_vs_pg/all/rho_null", "Spearman K~PG across rec., null", "all"),
    (P, "k_vs_pg/all/rho_dK_dPG", "Spearman dK~dPG across rec.", "all"),
    (P, "k_vs_pg/all/within/median_rho_real", "within-rec. Spearman K~PG, real", "all", "k_vs_pg/all/within/ci_real"),
    (P, "k_vs_pg/all/within/median_rho_null", "within-rec. Spearman K~PG, null", "all", "k_vs_pg/all/within/ci_null"),
    (P, "signflip/pg/share_q05", "share rec. sign-flip BH q<0.05 (PG)", "all"),
    (P, "signflip/pg/bh_within_m_ge8/all/share_q05", "share rec. q<0.05 (PG), >=8 windows", "all"),
    (P, "signflip/pg/storey_m_ge5/share_nonnull", "Storey non-null share (PG), >=5 windows", "all"),
    (P, "local_te/all/pg/share_pos", "share anchors local PG > 0, real", "all"),
    (P, "local_te/all/null_pg/share_pos", "share anchors local PG > 0, null", "all"),
    # lag_te
    (L, "effective/total_K", "eff. K total (nats/anchor)", "all"),
    (L, "effective/lag0_fraction_of_excess_ratio_of_means", "share of eff. K at lag 0", "all"),
    (L, "effective/lags1_4_fraction_of_excess_ratio_of_means", "share of eff. K at lags 1-4", "all"),
    (L, "effective/lags17_37_fraction_of_excess_ratio_of_means", "share of eff. K at lags 17-37", "all"),
    (L, "corr_real_null_pooled_lags1_37", "corr real vs null lag profile (1-37)", "all"),
    (L, "tvd_real_null_lags1_37", "TVD real vs null lag profile", "all"),
    *each(L, "heads/by_class/{g}/head1", "head-1 share of K", CLS),
    *each(L, "summary/lag0_share/by_class/{g}/real_minus_null", "lag-0 share real - null", CLS),
    (L, "effective_kw_total/pairwise/healthy_vs_acidosis/cliffs_delta", "Cliff d eff. K, healthy vs class", "acidosis"),
    (L, "effective_kw_total/pairwise/healthy_vs_hie/cliffs_delta", "Cliff d eff. K, healthy vs class", "hie"),
    (L, "summary/mean_lag/kw_real/pairwise/healthy_vs_acidosis/cliffs_delta", "Cliff d mean lag, healthy vs class", "acidosis"),
    (L, "summary/mean_lag/kw_real/pairwise/healthy_vs_hie/cliffs_delta", "Cliff d mean lag, healthy vs class", "hie"),
    (L, "summary/mean_lag/kw_real_minus_null/p", "Kruskal p mean lag real - null", "all"),
    # contraction_te
    *each(C, "peri_vs_inter/{g}_eff", "peri/inter ratio eff. TE", POOLED),
    (C, "peri_vs_inter/pooled_dK", "peri/inter ratio dK", "pooled"),
    *each(C, "latency_rel_UA_peak/{g}/eff", "eff. TE peak latency (s)", POOLED),
    *each(C, "latency_rel_UA_peak/{g}/fhr_nadir", "FHR nadir latency (s)", POOLED),
    (C, "latency_rel_UA_peak/pooled/fhr_nadir/depth_bpm_vs_-60s", "FHR nadir depth (bpm)", "pooled"),
    *each(C, "burst_by_class/eff_burst/{g}", "eff. TE burst +-16 s (nats)", POOLED),
    *each(C, "burst_by_class/dK_burst/{g}", "dK burst +-16 s (nats)", POOLED),
    (C, "class_contrasts/eff_peri/acidosis_vs_healthy/cliffs_delta", "Cliff d eff. TE peri vs healthy", "acidosis"),
    (C, "class_contrasts/eff_peri/hie_vs_healthy/cliffs_delta", "Cliff d eff. TE peri vs healthy", "hie"),
    (C, "class_contrasts/dK_burst/acidosis_vs_healthy/cliffs_delta", "Cliff d dK burst vs healthy", "acidosis"),
    (C, "class_contrasts/dK_burst/hie_vs_healthy/cliffs_delta", "Cliff d dK burst vs healthy", "hie"),
    *each(C, "phenotype_spearman/{g}|eff_peri|late_frac/rho", "rho eff. TE peri ~ late_frac", POOLED),
    (C, "specificity_checks_pooled/eff_peri~late_frac|nll_base/rho", "rho eff. TE peri ~ late_frac given base NLL", "pooled"),
    (C, "specificity_checks_pooled/nll_base~late_frac/rho", "rho base NLL ~ late_frac", "pooled"),
    (C, "rate_confound/pooled|eff_peri~late_frac|rate/rho", "rho eff. TE peri ~ late_frac given rate", "pooled"),
    (C, "late_frac_tertiles/pooled|eff_peri/T3_vs_T1/cliffs_delta", "Cliff d eff. TE peri, late_frac T3 vs T1", "pooled"),
    # clinical_te: per-recording OLS slopes (per h toward delivery), stage, outcome
    *each(K, "slopes/dK|ols_per_h|{g}", "slope dK per h", ALL),
    (K, "slopes/K_mean|ols_per_h|all", "slope K per h", "all"),
    (K, "slopes/null_K_mean|ols_per_h|all", "slope null K per h", "all"),
    (K, "slopes/dPG|ols_per_h|all", "slope dPG per h", "all"),
    (K, "slopes/null_pg_mean|ols_per_h|all", "slope null PG per h", "all"),
    *each(K, "lmm_t_h_coef_per_h/dK+sig|{g}", "LMM slope dK per h, adj. signal stats", CLS),
    (K, "stage/paired_s2_minus_s1/dK|all", "stage 2 - stage 1 dK (paired)", "all"),
    (K, "stage/paired_s2_minus_s1/null_K_mean|all", "stage 2 - stage 1 null K (paired)", "all"),
    (K, "stage/paired_s2_minus_s1/dPG|all", "stage 2 - stage 1 dPG (paired)", "all"),
    (K, "stage/lmm_stage2_coef_adj_t_h/dK/stage2", "LMM stage-2 effect on dK, adj. time", "all"),
    *[(K, f"outcome/all/feat/{f}/{c}_vs_healthy/cliff", f"Cliff d {f} (window means) vs healthy", c)
      for f in ("K_mean", "dK", "dPG", "mean_lag", "fhr_sd") for c in ("acidosis", "hie")],
    *[(K, f"outcome/all/feat/{f}/auc_adverse_{s}", f"AUC adverse vs healthy: {f}", g)
      for f in ("K_mean", "dK", "dPG", "mean_lag", "fhr_sd", "fhr_mean") for s, g in (("all", "all"), ("cs0", "no CS"), ("cs1", "CS"))],
    *[(K, f"outcome/last1h/feat/{f}/auc_adverse_all", f"AUC adverse vs healthy, last 1 h: {f}", "all")
      for f in ("K_mean", "dK", "fhr_sd")],
    *[(K, f"outcome_by_stage/stage{s}|dK/auc_adverse_all", "AUC adverse vs healthy: dK within stage", f"stage {s}")
      for s in (1, 2)],
    *[(K, f"cv_logreg/{h}|{s}/{m}", f"CV AUC {m}" + ("" if h == "all" else f", {h}"), g)
      for h in ("all", "last1h") for s, g in (("all", "all"), ("cs0", "no CS"), ("cs1", "CS"))
      for m in ("TE", "baseline", "combined", "combined_minus_baseline")],
    # latent_geometry: probes (5-fold GroupKFold, t-interval over folds)
    *[(G, f"probes/{f}|adverse vs healthy (AUC)/recording", f"probe AUC adverse: {f}", "all")
      for f in ("mu (96)", "mu group1 (24)", "FHR signal (2)", "signal (4)", "mu + signal")],
    *[(G, f"probes/{f}|UA sd (R2)/window", f"probe R2 UA sd: {f}", "all") for f in ("mu (96)", "FHR signal (2)")],
    (G, "probes/mu (96)|t_h (R2)/window", "probe R2 time to delivery: mu", "all"),
    (G, "spearman/PC1|fhr_std/rec_rho", "rho PC1 ~ FHR sd (rec.)", "all", "spearman/PC1|fhr_std/rec_ci"),
    (G, "within_rec_spearman_pc_t/PC1", "within-rec. rho PC1 ~ t", "all"),
    (G, "pca_explained_var/0", "PC1 explained variance", "all"),
]

VALUE_KEYS = ("median", "auc", "coef", "mean", "value", "rho", "rec_rho", "ratio_of_medians", "peak_s", "nadir_s")
CI_KEYS = ("ci", "ci95", "rec_ci", "ratio_ci", "ci_s")
NAN = float("nan")


def get(d, path):
    for k in path.split("/"):
        if isinstance(d, list) and k.isdigit() and int(k) < len(d):
            d = d[int(k)]
        elif isinstance(d, dict) and k in d:
            d = d[k]
        else:
            return None
    return d


def num(x):
    return NAN if x is None else float(x)


def extract(res, path, ci_path=None):
    """-> (value, lo, hi, n); NaN where missing."""
    node = get(res, path)
    lo = hi = n = None
    if isinstance(node, dict):
        v = next((node[k] for k in VALUE_KEYS if k in node), None)
        ci = next((node[k] for k in CI_KEYS if k in node), None) or (
            [node["lo"], node["hi"]] if "lo" in node and "hi" in node else None)
        n = node.get("n", node.get("n_rec"))
    elif isinstance(node, list) and len(node) in (3, 4) and not isinstance(node[0], (list, dict)):
        v, ci, n = node[0], node[1:3], node[3] if len(node) == 4 else None
    else:
        v, ci = node, None
        parent, name = (get(res, path.rsplit("/", 1)[0]), path.rsplit("/", 1)[1]) if "/" in path else (res, path)
        if isinstance(parent, dict):
            ci = parent.get("ci_" + name) or (
                [parent[name + "_lo"], parent[name + "_hi"]] if name + "_lo" in parent else None)
            n = parent.get("n", parent.get("n_rec"))
    if ci_path:
        ci = get(res, ci_path)
    if isinstance(ci, list) and len(ci) == 2:
        lo, hi = ci
    if isinstance(n, list):  # two-sample n: report the smaller group
        n = min(n)
    if isinstance(v, (list, dict)) or isinstance(v, bool):
        v = None
    return num(v), num(lo), num(hi), num(n)


def fmt(v, lo, hi):
    if math.isnan(v):
        return ""
    f = lambda x: f"{x:.3g}"
    return f(v) if math.isnan(lo) else f"{f(v)} [{f(lo)}, {f(hi)}]"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", nargs="+", required=True, help="LABEL=DIR")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for spec in a.runs:
        label, d = spec.split("=", 1)
        cache = {}
        for analysis, path, metric, group, *ci in METRICS:
            if analysis not in cache:
                f = os.path.join(d, analysis, "results.json")
                cache[analysis] = json.load(open(f)) if os.path.exists(f) else None
            if cache[analysis] is None:
                continue
            v, lo, hi, n = extract(cache[analysis], path, ci[0] if ci else None)
            rows.append(dict(label=label, analysis=analysis, metric=metric, group=group,
                             value=v, ci_lo=lo, ci_hi=hi, n=n))
    os.makedirs(a.out, exist_ok=True)
    long = pd.DataFrame(rows, columns=["label", "analysis", "metric", "group", "value", "ci_lo", "ci_hi", "n"])
    long.to_csv(os.path.join(a.out, "headline_long.csv"), index=False)
    long["cell"] = [fmt(*r) for r in long[["value", "ci_lo", "ci_hi"]].itertuples(index=False)]
    labels = [s.split("=", 1)[0] for s in a.runs]
    wide = long.pivot_table(index=["analysis", "metric", "group"], columns="label", values="cell",
                            aggfunc="first", sort=False).reindex(columns=labels).reset_index().fillna("")
    wide.to_csv(os.path.join(a.out, "headline_wide.csv"), index=False)
    cols = list(wide.columns)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(x) for x in r) + " |" for r in wide.itertuples(index=False)]
    with open(os.path.join(a.out, "headline_wide.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(f"{len(long)} values ({long.value.isna().sum()} missing) from {len(labels)} runs -> {a.out}")


if __name__ == "__main__":
    main()
