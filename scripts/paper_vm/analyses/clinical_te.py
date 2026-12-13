"""clinical_te: does UA->FHR coupling (K, effective TE) change toward delivery, with labour stage, and by outcome?

Run from the repo root (works unchanged on the 12-h dump):
  systemd-run --user --scope -q -p MemoryMax=3G -p MemorySwapMax=0 .venv/bin/python scripts/paper_vm/analyses/clinical_te.py \
      --dump tmp/guid_studies/06_population/dump_last4h_laptop
Writes OUT/results.json, timecourse.csv, slopes.csv, rec_features.csv and figures fig_{a,b,c,d}.{pdf,png}.
Unit = recording (guid). Null / dK / dPG are set NaN on recordings with n_win == 1 (null == real there).
"""
import argparse, json, os, time, warnings
T0 = time.time()
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_curve

warnings.filterwarnings("ignore")
p = argparse.ArgumentParser()
p.add_argument("--dump", required=True)
p.add_argument("--out")
args = p.parse_args()
OUT = args.out or f"tmp/paper/analyses/{os.path.basename(os.path.normpath(args.dump))}/clinical_te"
os.makedirs(OUT, exist_ok=True)
B, RNG = 2000, np.random.default_rng(0)
CLS = ["healthy", "acidosis", "hie"]
COL = {"healthy": "#0072B2", "acidosis": "#D55E00", "hie": "#009E73", "null": "#7F7F7F"}
MIN_REC = 20  # bins with fewer recordings are masked in the time course
R = {}  # results.json


def boot_median(x):
    """median + 95 % bootstrap CI; resample counts via bincount and read order statistics off the cumsum (no per-draw sort)."""
    x = np.sort(np.asarray(x, float)); x = x[np.isfinite(x)]; n = len(x)
    if n < 2:
        return [float(x[0]) if n else np.nan, np.nan, np.nan, n]
    c = np.bincount((np.arange(B)[:, None] * n + RNG.integers(0, n, (B, n))).ravel(), minlength=B * n).reshape(B, n).cumsum(1)
    o = lambda j: x[(c >= j).argmax(1)]  # noqa: E731  j-th order statistic (1-based) of each draw
    m = o((n + 1) // 2) if n % 2 else (o(n // 2) + o(n // 2 + 1)) / 2
    return [float(np.median(x)), *map(float, np.percentile(m, [2.5, 97.5])), n]


def cliff(a, b):
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    return 2 * stats.mannwhitneyu(a, b).statistic / (len(a) * len(b)) - 1


def paired(dif):
    """median paired difference + CI, Wilcoxon p, matched-pairs rank-biserial."""
    dif = dif[np.isfinite(dif)]
    r = stats.rankdata(np.abs(dif)); rb = (r[dif > 0].sum() - r[dif < 0].sum()) / r.sum()
    return dict(zip(["median", "lo", "hi", "n"], boot_median(dif)), p=float(stats.wilcoxon(dif).pvalue), rank_biserial=float(rb))


def auc_boot(y, S):
    """AUC (positive = adverse scores higher) for each column of S, with shared recording-bootstrap CIs; also returns boot draws."""
    n = len(y); idx = np.vstack([np.arange(n), RNG.integers(0, n, (B, n))]); yb = y[idx]; n1 = yb.sum(1); n0 = n - n1
    out = []
    for s in S.T:
        r = stats.rankdata(s[idx], axis=1)
        out.append(((r * yb).sum(1) - n1 * (n1 + 1) / 2) / (n1 * n0))
    return np.array(out)  # (n_scores, B+1), col 0 = point estimate


def ci(v):
    return {"auc": float(v[0]), "lo": float(np.percentile(v[1:], 2.5)), "hi": float(np.percentile(v[1:], 97.5))}


# ---------------------------------------------------------------- load
d = pd.read_parquet(f"{args.dump}/windows.parquet")
A = np.load(f"{args.dump}/arrays.npz")
d["cls"] = d.subgroup.str.split("_").str[0]
nulls = [c for c in d if c.startswith("null_")]
d.loc[d.n_win == 1, nulls] = np.nan
d["dK"] = d.K_mean - d.null_K_mean
d["dPG"] = d.pg_mean - d.null_pg_mean
d["dS"] = d.S_mean - d.null_S_mean
# non-model baseline features per window; FHR only on scored anchors (unscored = FHR dropout, zero-filled before z-scoring)
ok = np.isfinite(A["pred_gap"]); fhr = np.where(ok, A["fhr"].astype(float), np.nan); ua = A["ua"].astype(float)
with warnings.catch_warnings():
    d["fhr_mean"], d["fhr_sd"] = np.nanmean(fhr, 1), np.nanstd(fhr, 1)
d["ua_mean"], d["ua_sd"] = ua.mean(1), ua.std(1)
step = A["step"]; a0, a1 = 60 + 4 * step.min(), 60 + 4 * step.max()  # scored anchors, s after window start
rec = d.groupby("guid").agg(cls=("cls", "first"), cs=("cs_label", "first"), n_win=("n_win", "first"))
rec["ss0"] = (d.epoch - d.second_stage_onset).groupby(d.guid).first() / 3600  # second-stage onset, h rel. delivery
rec["lo0"] = (d.epoch - d.time_from_labor_onset).groupby(d.guid).first() / 3600  # labour onset, h rel. delivery
R["n"] = {"windows": len(d), "recordings": len(rec), "by_class_cs": {f"{c}_cs{s}": int(n) for (c, s), n in rec.groupby(["cls", "cs"]).size().items()},
          "n_win1_recordings": int((rec.n_win == 1).sum())}
R["meta_fields"] = {
    "second_stage_onset": "per window: window start epoch - second-stage onset time (s); >0 = window starts in 2nd stage; constant offset per guid",
    "time_from_labor_onset": "per window: window start epoch - labour onset time (s)",
    "check_constant_offset_per_guid": bool(((d.epoch - d.second_stage_onset).groupby(d.guid).nunique() <= 1).all()),
    "ss_onset_after_delivery": int((rec.ss0 > 0).sum()), "ss_before_labour_onset": int((rec.ss0 < rec.lo0).sum())}
R["labour_timing_h_rel_delivery"] = {f"{c}_cs{s}": {"n": len(g), "ss_avail": float(g.ss0.notna().mean()), "ss_onset_median": boot_median(g.ss0)[:3],
                                                     "lo_avail": float(g.lo0.notna().mean()), "labour_onset_median": boot_median(g.lo0)[:3]}
                                     for (c, s), g in rec.groupby(["cls", "cs"])}

print("--------------------------- 1.", round(time.time() - T0), flush=True)
# ---------------------------------------------------------------- 1. time course
BA = ["ua_mean", "ua_sd", "fhr_mean", "fhr_sd"]
TC = ["K_mean", "null_K_mean", "dK", "pg_mean", "null_pg_mean", "dPG", "S_mean", "mean_lag", "gate_mean"]
edges = np.arange(np.floor(d.t_h.min() * 2) / 2, 1e-9, 0.5)
d["bin"] = np.clip(np.digitize(d.t_h, edges) - 1, 0, len(edges) - 2)
rb = d.groupby(["guid", "bin"])[TC].mean().join(rec[["cls", "cs"]], on="guid").reset_index()
rows = []
for keys, g in list(rb.groupby(["cls", "bin"])) + list(rb.groupby(["cls", "cs", "bin"])):
    cls, cs, b = (keys[0], "all", keys[1]) if len(keys) == 2 else keys
    for m in TC:
        med, lo, hi, n = boot_median(g[m])
        rows.append(dict(cls=cls, cs=cs, bin=b, t_mid=edges[b] + 0.25, metric=m, median=med, lo=lo, hi=hi, n=n))
tc = pd.DataFrame(rows); tc.to_csv(f"{OUT}/timecourse.csv", index=False)
R["timecourse"] = {f"{r.cls}|{r.metric}|{r.t_mid:+.2f}": [r.median, r.lo, r.hi, r.n] for r in tc[tc.cs == "all"].itertuples()}

# within-recording slopes vs t_h (units per hour; t_h -> 0 at delivery, so slope > 0 = rises toward delivery)
SL = []
for m in TC:
    g = d[["guid", "t_h", m]].dropna(); g = g[g.groupby("guid")[m].transform("size") >= 4]
    for kind, x, y in [("ols_per_h", g.t_h, g[m]), ("spearman", g.groupby("guid").t_h.rank(), g.groupby("guid")[m].rank())]:
        xc, yc = x - x.groupby(g.guid).transform("mean"), y - y.groupby(g.guid).transform("mean")
        sxy, sxx, syy = (xc * yc).groupby(g.guid).sum(), (xc ** 2).groupby(g.guid).sum(), (yc ** 2).groupby(g.guid).sum()
        v = sxy / sxx if kind == "ols_per_h" else sxy / np.sqrt(sxx * syy)
        SL.append(pd.DataFrame({"guid": v.index, "metric": m, "kind": kind, "value": v.values}))
sl = pd.concat(SL).join(rec[["cls", "cs"]], on="guid"); sl.to_csv(f"{OUT}/slopes.csv", index=False)
R["slopes"] = {}
for (m, kind), g in sl.groupby(["metric", "kind"]):
    for cls, gg in [("all", g)] + list(g.groupby("cls")):
        v = gg.value.values; v = v[np.isfinite(v)]
        R["slopes"][f"{m}|{kind}|{cls}"] = dict(zip(["median", "lo", "hi", "n"], boot_median(v)), frac_pos=float((v > 0).mean()),
                                                 p_wilcoxon=float(stats.wilcoxon(v).pvalue))
    R["slopes"][f"{m}|{kind}|KW_class_p"] = float(stats.kruskal(*[g.value[g.cls == c].dropna() for c in CLS]).pvalue)

print("# linear mixed model", round(time.time() - T0), flush=True)
# linear mixed model, random intercept per guid, winsorised 0.5/99.5 %; t_h:C(cls)[c] = class c's slope per hour.
# "+sig" adds the window's own signal stats (ua_sd, ua_mean, fhr_sd, fhr_mean): is the rise just more/bigger contractions?
LMM = lambda df, rhs: smf.mixedlm("y ~ " + rhs, df, groups=df.guid).fit(reml=True)  # noqa: E731
R["lmm_t_h_coef_per_h"] = {}
for m in ["K_mean", "null_K_mean", "dK", "pg_mean", "null_pg_mean", "dPG"]:
    g = d[["guid", "t_h", "cs_label", "cls", m] + BA].dropna().rename(columns={m: "y"})
    g["y"] = g.y.clip(*g.y.quantile([0.005, 0.995]))
    for tag, rhs in [("", "C(cls) + t_h:C(cls) + cs_label"), ("+sig", "C(cls) + t_h:C(cls) + cs_label + " + " + ".join(BA))]:
        if tag and m not in ("K_mean", "dK", "dPG"):
            continue
        f = LMM(g, rhs); c = f.conf_int()
        for k in [k for k in f.params.index if k.startswith("t_h:")] + (BA if tag else []):
            R["lmm_t_h_coef_per_h"][f"{m}{tag}|{k.split('[')[-1].rstrip(']')}"] = {
                "coef": float(f.params[k]), "lo": float(c.loc[k, 0]), "hi": float(c.loc[k, 1]), "p": float(f.pvalues[k]),
                "n_rec": int(g.guid.nunique()), "n_win": len(g)}

print("--------------------------- 2.", round(time.time() - T0), flush=True)
# ---------------------------------------------------------------- 2. labour stage (windows wholly in one stage, by scored anchors)
ss = d.second_stage_onset
d["stage2"] = np.where(ss + a0 >= 0, 1.0, np.where(ss + a1 <= 0, 0.0, np.nan))
st = d.dropna(subset=["stage2"])
ps = st.groupby(["guid", "stage2"])[TC].mean().unstack("stage2")
both = ps.dropna(subset=[("K_mean", 0.0), ("K_mean", 1.0)]).index
R["stage"] = {"n_rec_with_stage": int(st.guid.nunique()), "n_rec_both_stages": len(both),
              "n_rec_both_by_class": rec.loc[both].cls.value_counts().to_dict(), "paired_s2_minus_s1": {}}
pv = []
for m in TC:
    dif = (ps[(m, 1.0)] - ps[(m, 0.0)]).loc[both]
    for cls in ["all"] + CLS:
        r = paired(dif[rec.loc[both].cls.values == cls].values if cls != "all" else dif.values)
        R["stage"]["paired_s2_minus_s1"][f"{m}|{cls}"] = r; pv.append((f"{m}|{cls}", r["p"]))
for (k, _), h in zip(pv, multipletests([p for _, p in pv], method="holm")[1]):
    R["stage"]["paired_s2_minus_s1"][k]["p_holm"] = float(h)
R["stage"]["lmm_stage2_coef_adj_t_h"] = {}
for m in ["K_mean", "null_K_mean", "dK", "pg_mean", "null_pg_mean", "dPG"]:
    g = st[["guid", "t_h", "cs_label", "cls", "stage2", m]].dropna().rename(columns={m: "y"})
    g["y"] = g.y.clip(*g.y.quantile([0.005, 0.995]))
    f = smf.mixedlm("y ~ stage2 + t_h + cs_label + C(cls)", g, groups=g.guid).fit(reml=True)
    R["stage"]["lmm_stage2_coef_adj_t_h"][m] = {k: float(f.params[k]) for k in f.params.index if k in ("stage2", "t_h") or k.startswith("C(cls)")} | {
        "stage2_lo": float(f.conf_int().loc["stage2", 0]), "stage2_hi": float(f.conf_int().loc["stage2", 1]),
        "stage2_p": float(f.pvalues.stage2), "t_h_p": float(f.pvalues.t_h), "n_rec": int(g.guid.nunique())}

print("--------------------------- 3.", round(time.time() - T0), flush=True)
# ---------------------------------------------------------------- 3. outcome
FE = ["K_mean", "dK", "pg_mean", "dPG", "S_mean", "lag0_share", "mean_lag", "gate_mean"]
NL = ["nll_base_mean", "nll_full_mean", "null_nll_full_mean"]
HZ = {"last1h": -1.0, "last2h": -2.0, "all": -np.inf}
F = {h: d[d.t_h >= lim].groupby("guid")[FE + BA + NL].mean().join(rec[["cls", "cs"]]) for h, lim in HZ.items()}
pd.concat(F, names=["horizon"]).to_csv(f"{OUT}/rec_features.csv")
R["outcome"] = {}
for h, f in F.items():
    o = R["outcome"][h] = {"n": f.groupby(["cls", "cs"]).size().pipe(lambda z: {f"{c}_cs{k}": int(v) for (c, k), v in z.items()}), "feat": {}}
    kw, pw = [], []
    for m in FE + BA + NL:
        e = o["feat"][m] = {"median_by_class": {c: boot_median(f[m][f.cls == c]) for c in CLS}}
        e["kw_p"] = float(stats.kruskal(*[f[m][f.cls == c].dropna() for c in CLS]).pvalue); kw.append(e)
        for a_, b_ in [("acidosis", "healthy"), ("hie", "healthy"), ("hie", "acidosis")]:
            x, y = f[m][f.cls == a_].dropna(), f[m][f.cls == b_].dropna()
            e[f"{a_}_vs_{b_}"] = {"cliff": float(cliff(x.values, y.values)), "p": float(stats.mannwhitneyu(x, y).pvalue)}; pw.append(e[f"{a_}_vs_{b_}"])
        for s_name, sel in [("all", f.cs >= 0), ("cs0", f.cs == 0), ("cs1", f.cs == 1)]:
            g = f[sel & f[m].notna()]
            e[f"auc_adverse_{s_name}"] = ci(auc_boot((g.cls != "healthy").values.astype(int), g[[m]].values)[0]) | {"n": len(g)}
    for e, ph in zip(kw, multipletests([e["kw_p"] for e in kw], method="holm")[1]):
        e["kw_p_holm"] = float(ph)
    for e, ph in zip(pw, multipletests([e["p"] for e in pw], method="holm")[1]):
        e["p_holm"] = float(ph)

# outcome within one labour stage (removes the longer-2nd-stage-in-adverse confound), recording means over that stage's windows
R["outcome_by_stage"] = {}
for sv, sname in [(0.0, "stage1"), (1.0, "stage2")]:
    f = st[st.stage2 == sv].groupby("guid")[FE + BA].mean().join(rec[["cls", "cs"]])
    for m in FE + BA:
        e = R["outcome_by_stage"][f"{sname}|{m}"] = {"n": f[m].notna().groupby(f.cls).sum().astype(int).to_dict(),
                                                      "median_by_class": {c: boot_median(f[m][f.cls == c])[:3] for c in CLS}}
        for c in ["acidosis", "hie"]:
            e[f"cliff_{c}_vs_healthy"] = float(cliff(f[m][f.cls == c].values, f[m][f.cls == "healthy"].values))
        for s_name, sel in [("all", f.cs >= 0), ("cs0", f.cs == 0)]:
            g = f[sel & f[m].notna()]
            e[f"auc_adverse_{s_name}"] = ci(auc_boot((g.cls != "healthy").values.astype(int), g[[m]].values)[0]) | {"n": len(g)}

print("# cross-validated", round(time.time() - T0), flush=True)
# cross-validated logistic regression, adverse vs healthy; OOF probability averaged over 10 repeats of 5-fold
SETS = {"TE": FE, "baseline": BA, "combined": FE + BA}
R["cv_logreg"], ROC = {}, {}
for h, f in F.items():
    for s_name, sel in [("all", f.cs >= 0), ("cs0", f.cs == 0), ("cs1", f.cs == 1)]:
        g = f[sel]; y = (g.cls != "healthy").values.astype(int); P, rep = {}, {}
        if min(y.sum(), (1 - y).sum()) < 5:                      # too few of a class for 5-fold CV (small subsets)
            R["cv_logreg"][f"{h}|{s_name}"] = {"n": len(y), "n_adverse": int(y.sum()), "skipped": "fewer than 5 of a class"}; continue
        for name, cols in SETS.items():
            X = g[cols].values; oof = np.zeros((10, len(y)))
            for i, (tr, te) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=10, random_state=0).split(X, y)):
                mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=2000))
                oof[i // 5, te] = mdl.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            P[name] = oof.mean(0)
            rep[name] = [float(stats.mannwhitneyu(o[y == 1], o[y == 0]).statistic / (y.sum() * (1 - y).sum())) for o in oof]
        bt = auc_boot(y, np.column_stack(list(P.values())))
        r = R["cv_logreg"][f"{h}|{s_name}"] = {"n": len(y), "n_adverse": int(y.sum())}
        for i, name in enumerate(SETS):
            r[name] = ci(bt[i]) | {"repeat_auc_mean": float(np.mean(rep[name])), "repeat_auc_sd": float(np.std(rep[name]))}
        for a_, b_ in [(0, 1), (2, 1), (2, 0)]:
            r[f"{list(SETS)[a_]}_minus_{list(SETS)[b_]}"] = ci(bt[a_] - bt[b_])
        ROC[(h, s_name)] = (y, P)

print("--------------------------- 4.", round(time.time() - T0), flush=True)
# ---------------------------------------------------------------- 4. fit check: nll by class, raw and adjusted for signal stats
f = F["all"].dropna(subset=["nll_base_mean"] + BA)
R["fit_check"] = {}
for m in ["nll_base_mean", "nll_full_mean"]:
    res = smf.ols(f"{m} ~ " + " + ".join(BA) + " + cs", f).fit().resid
    R["fit_check"][m] = {"raw_median_by_class": {c: boot_median(f[m][f.cls == c]) for c in CLS},
                         "resid_median_by_class": {c: boot_median(res[f.cls == c]) for c in CLS},
                         "cliff_adverse_vs_healthy_raw": float(cliff(f[m][f.cls != "healthy"].values, f[m][f.cls == "healthy"].values)),
                         "cliff_adverse_vs_healthy_resid": float(cliff(res[f.cls != "healthy"].values, res[f.cls == "healthy"].values))}
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

print("---------------------- figures", round(time.time() - T0), flush=True)
# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "lines.linewidth": 0.9, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})


def save(fig, name):
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)
    plt.close(fig)


def band(ax, cls, metric, color, ls="-", label=None):
    g = tc[(tc.cls == cls) & (tc.cs == "all") & (tc.metric == metric) & (tc.n >= MIN_REC)]
    ax.plot(g.t_mid, g["median"], ls, color=color, label=label, marker="o", ms=2)
    ax.fill_between(g.t_mid, g.lo, g.hi, color=color, alpha=0.2, lw=0)


def tc_fig(real, null, dlt, ylab, dlab, name):
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 1.9))
    for i, c in enumerate(CLS):
        band(ax[i], c, real, COL[c], label=f"{c} real"); band(ax[i], c, null, COL["null"], "--", label="UA-swap null")
        ax[i].set_ylabel(ylab if i == 0 else ""); ax[i].legend(fontsize=6, loc="upper left")
    ax[1].sharey(ax[0]); ax[2].sharey(ax[0])
    for c in CLS:
        band(ax[3], c, dlt, COL[c], label=c)
    ax[3].axhline(0, color="k", lw=0.4); ax[3].set_ylabel(dlab); ax[3].legend(fontsize=6)
    for i, a_ in enumerate(ax):
        a_.set_xlabel("time to delivery (h)"); a_.text(-0.25, 1.02, "abcd"[i], transform=a_.transAxes, fontweight="bold", fontsize=8)
    save(fig, name)


tc_fig("K_mean", "null_K_mean", "dK", "K (nats/anchor)", "ΔK = real − null", "fig_a_timecourse_K")
tc_fig("pg_mean", "null_pg_mean", "dPG", "pred_gap (nats/anchor)", "ΔPG = real − null", "fig_b_timecourse_PG")

KEY = [("K_mean", "K"), ("dK", "ΔK"), ("pg_mean", "pred_gap"), ("dPG", "ΔPG"), ("mean_lag", "mean lag (steps)"), ("gate_mean", "gate")]
fig, ax = plt.subplots(2, 3, figsize=(7.2, 3.6)); f = F["all"]
for i, (m, lab) in enumerate(KEY):
    a_ = ax.flat[i]; data, pos, cols = [], [], []
    for j, c in enumerate(CLS):
        for k, s in enumerate([0, 1]):
            data.append(f[m][(f.cls == c) & (f.cs == s)].dropna()); pos.append(j * 2.5 + k); cols.append(COL[c])
    bp = a_.boxplot(data, positions=pos, widths=0.8, showfliers=False, patch_artist=True, medianprops={"color": "k", "lw": 0.8},
                    whiskerprops={"lw": 0.5}, capprops={"lw": 0.5}, boxprops={"lw": 0.5})
    for patch, c, k in zip(bp["boxes"], cols, [0, 1] * 3):
        patch.set_facecolor(c); patch.set_alpha(0.85 if k == 0 else 0.4)
    a_.set_xticks([j * 2.5 + 0.5 for j in range(3)], CLS); a_.set_ylabel(lab)
    a_.text(-0.2, 1.02, "abcdef"[i], transform=a_.transAxes, fontweight="bold", fontsize=8)
    if m in ("dK", "dPG"):
        a_.axhline(0, color="k", lw=0.4)
save(fig, "fig_c_class_boxplots")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
for i, s_name in enumerate(["all", "cs0", "cs1"]):
    if ("all", s_name) not in ROC:
        ax[i].set_title(f"{s_name}: skipped (too few of a class)"); continue
    y, P = ROC[("all", s_name)]; r = R["cv_logreg"][f"all|{s_name}"]
    for name, c in zip(SETS, ["#CC79A7", COL["null"], "k"]):
        fp, tp, _ = roc_curve(y, P[name])
        ax[i].plot(fp, tp, color=c, label=f"{name} {r[name]['auc']:.2f} [{r[name]['lo']:.2f}, {r[name]['hi']:.2f}]")
    ax[i].plot([0, 1], [0, 1], color="k", lw=0.3, ls=":"); ax[i].set_aspect("equal")
    ax[i].set_xlabel("1 − specificity"); ax[i].set_ylabel("sensitivity" if i == 0 else ""); ax[i].legend(fontsize=5.5, loc="lower right")
    ax[i].text(-0.2, 1.02, "abc"[i], transform=ax[i].transAxes, fontweight="bold", fontsize=8)
save(fig, "fig_d_roc")
print("done", OUT)
