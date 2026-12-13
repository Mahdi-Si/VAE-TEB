"""Window-level geometry of the posterior latent mean (mu_post_mean, 96 = 4 head groups x 24 dims).

PCA, PC-vs-readout Spearman (window and recording level, recording-bootstrap CIs), per-head-group variance and
head_K link, GroupKFold(guid) linear probes vs simple signal features, example PC trajectories.
  python scripts/paper_vm/analyses/latent_geometry.py --dump DUMP --out OUT
"""
import argparse, json, os
os.environ.setdefault("OMP_NUM_THREADS", "8")  # oversubscribed BLAS threads doubled the runtime
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

p = argparse.ArgumentParser(); p.add_argument("--dump", required=True); p.add_argument("--out", required=True)
args = p.parse_args(); os.makedirs(args.out, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                     "lines.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
COL = {"healthy": "#0072B2", "acidosis": "#D55E00", "hie": "#009E73"}
d = pd.read_parquet(f"{args.dump}/windows.parquet"); a = np.load(f"{args.dump}/arrays.npz")
d["cls"] = d.subgroup.str.split("_").str[0]; d["adverse"] = (d.cls != "healthy").astype(int)
mu = a["mu_post_mean"].astype(np.float64); hk = a["head_K"].astype(np.float64)
ua, fhr = a["ua"].astype(np.float64), a["fhr"].astype(np.float64)
d["ua_mean"], d["ua_std"] = np.nanmean(ua, 1), np.nanstd(ua, 1)
d["fhr_mean"], d["fhr_std"] = np.nanmean(fhr, 1), np.nanstd(fhr, 1)
g_codes, guids = pd.factorize(d.guid); G = len(guids)
R = {"n_windows": len(d), "n_recordings": G, "n_rec_per_class": d.groupby("cls").guid.nunique().to_dict()}
rng = np.random.default_rng(0); B = 2000


def save(fig, name):
    fig.savefig(f"{args.out}/{name}.pdf"); fig.savefig(f"{args.out}/{name}.png", dpi=300); plt.close(fig)


# ---------- 1. PCA ----------
Z = StandardScaler().fit_transform(mu)
pca = PCA(10).fit(Z); PC = pca.transform(Z); NPC = 5
R["pca_explained_var"] = pca.explained_variance_ratio_.round(4).tolist()
R["pca_cum_var_5"] = float(pca.explained_variance_ratio_[:5].sum())
R["pca_n_for_80pct"] = int(np.searchsorted(np.cumsum(PCA().fit(Z).explained_variance_ratio_), 0.8) + 1)
load = pca.components_[:NPC] ** 2  # loading mass per head group
R["pc_loading_share_by_group"] = {f"PC{i+1}": load[i].reshape(4, 24).sum(1).round(3).tolist() for i in range(NPC)}
for i in range(NPC): d[f"PC{i+1}"] = PC[:, i]
VARS = ["t_h", "K_mean", "pg_mean", "gate_mean", "adverse", "cs_label", "fhr_mean", "fhr_std", "ua_mean", "ua_std"]
PCS = [f"PC{i+1}" for i in range(NPC)]


def wspear_boot(x, y, codes):
    G = codes.max() + 1
    """Spearman of x,y (window level) + recording-bootstrap CI (ranks fixed on the full sample)."""
    ok = np.isfinite(x) & np.isfinite(y); rx, ry, c = stats.rankdata(x[ok]), stats.rankdata(y[ok]), codes[ok]
    rho = stats.spearmanr(x[ok], y[ok])[0]; out = []
    for lo in range(0, B, 250):
        w = rng.multinomial(G, np.full(G, 1 / G), size=250)[:, c].astype(float)  # (250, n) cluster weights
        sw = w.sum(1, keepdims=True); mx, my = (w * rx).sum(1, keepdims=True) / sw, (w * ry).sum(1, keepdims=True) / sw
        out.append((w * (rx - mx) * (ry - my)).sum(1) / np.sqrt((w * (rx - mx) ** 2).sum(1) * (w * (ry - my) ** 2).sum(1)))
    return rho, np.percentile(np.concatenate(out), [2.5, 97.5])


rec = d.groupby("guid")[PCS + VARS].mean()
win_rho, rec_rho, rec_p = (pd.DataFrame(index=PCS, columns=VARS, dtype=float) for _ in range(3))
R["spearman"] = {}
for pc in PCS:
    for v in VARS:
        r, ci = wspear_boot(d[pc].values, d[v].values.astype(float), g_codes)
        x = rec[[pc, v]].dropna(); rr, pp = stats.spearmanr(x[pc], x[v])
        _, rci = wspear_boot(x[pc].values, x[v].values, np.arange(len(x)))
        win_rho.loc[pc, v], rec_rho.loc[pc, v], rec_p.loc[pc, v] = r, rr, pp
        R["spearman"][f"{pc}|{v}"] = {"window_rho": round(r, 3), "window_ci": ci.round(3).tolist(), "rec_rho": round(rr, 3),
                                      "rec_ci": rci.round(3).tolist(), "rec_p": pp, "n_rec": len(x)}
order = np.argsort(rec_p.values.ravel()); m = len(order); holm = np.empty(m)
holm[order] = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * rec_p.values.ravel()[order]))
for k, (pc, v) in enumerate([(pc, v) for pc in PCS for v in VARS]): R["spearman"][f"{pc}|{v}"]["rec_p_holm"] = holm[k]

# recording-level class tests on PC1..PC5 (Kruskal over 3 classes; Cliff's delta adverse vs healthy)
rcls = d.groupby("guid").cls.first()
R["class_tests"] = {}
for pc in PCS:
    grp = [rec.loc[rcls == c, pc].values for c in COL]; H, pk = stats.kruskal(*grp)
    h, ad = rec.loc[rcls == "healthy", pc].values, rec.loc[rcls != "healthy", pc].values
    U = stats.mannwhitneyu(ad, h).statistic; R["class_tests"][pc] = {"kruskal_H": H, "p": pk, "cliff_adverse_vs_healthy": 2 * U / (len(ad) * len(h)) - 1,
                                                                    "median_by_class": {c: float(np.median(x)) for c, x in zip(COL, grp)}}

# ---------- 2. head groups ----------
logK = np.log(hk + 1e-6); R["head_groups"] = {}
gvar = np.array([mu[:, 24 * m:24 * m + 24].var(0).sum() for m in range(4)])
cvR2 = np.zeros((4, 4))  # rows: latent group used, cols: head_K target
gkf = GroupKFold(5)
for gi in range(4):
    X = mu[:, 24 * gi:24 * gi + 24]
    for t in range(4):
        pr = np.zeros(len(d))
        for tr, te in gkf.split(X, groups=g_codes):
            pr[te] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 6))).fit(X[tr], logK[tr, t]).predict(X[te])
        cvR2[gi, t] = r2_score(logK[:, t], pr)
for m_ in range(4):
    X = mu[:, 24 * m_:24 * m_ + 24]; nrm = np.linalg.norm(X - X.mean(0), axis=1)
    R["head_groups"][f"group{m_}"] = {"total_var": gvar[m_], "var_share": gvar[m_] / gvar.sum(), "head_K_mean": hk[:, m_].mean(),
                                      "head_K_share": hk[:, m_].mean() / hk.sum(1).mean(),
                                      "spearman_norm_vs_headK": stats.spearmanr(nrm, hk[:, m_])[0],
                                      "cvR2_logheadK_from_own_group": cvR2[m_, m_]}
R["cvR2_logheadK_group_x_target"] = cvR2.round(3).tolist()

# ---------- 3. probes (GroupKFold by guid) ----------
FEATS = {"mu (96)": mu, "mu group1 (24)": mu[:, 24:48], "mu groups 0,2,3 (72)": np.delete(mu, np.s_[24:48], 1),
         "FHR signal (2)": d[["fhr_mean", "fhr_std"]].values, "signal (4)": d[["ua_mean", "ua_std", "fhr_mean", "fhr_std"]].values,
         "mu + signal": np.c_[mu, d[["ua_mean", "ua_std", "fhr_mean", "fhr_std"]].values]}
TASKS = {"t_h (R2)": d.t_h.values, "UA sd (R2)": d.ua_std.values, "adverse vs healthy (AUC)": d.adverse.values,
         "CS (AUC)": d.cs_label.values}  # UA sd: does the latent carry UA information beyond FHR (FHR-only baseline)?
R["probes"] = {}
for fn, X in FEATS.items():
    for tn, y in TASKS.items():
        if tn.startswith("UA") and fn in ("signal (4)", "mu + signal"): continue  # target is an input
        sc_w, sc_r = [], []
        for tr, te in gkf.split(X, groups=g_codes):
            if "(R2)" in tn:
                pr = make_pipeline(StandardScaler(), RidgeCV(np.logspace(-2, 3, 6))).fit(X[tr], y[tr]).predict(X[te])
                sc_w.append(r2_score(y[te], pr))
            else:
                pr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000)).fit(X[tr], y[tr]).decision_function(X[te])
                sc_w.append(roc_auc_score(y[te], pr))
                rr = pd.DataFrame({"g": g_codes[te], "p": pr, "y": y[te]}).groupby("g").mean()  # recording = mean window score
                sc_r.append(roc_auc_score(rr.y, rr.p))
        f = lambda s: {"mean": float(np.mean(s)), "ci95": (np.mean(s) + np.array([-1, 1]) * stats.t.ppf(.975, 4) * np.std(s, ddof=1) / np.sqrt(5)).tolist(), "folds": np.round(s, 4).tolist()}  # noqa: E731
        R["probes"][f"{fn}|{tn}"] = {"window": f(sc_w), **({"recording": f(sc_r)} if sc_r else {})}

# ---------- figures ----------
o = rng.permutation(len(d))
fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
for c in ["healthy", "acidosis", "hie"]:
    s = d.cls.values[o] == c
    ax[0].scatter(PC[o][s, 0], PC[o][s, 1], s=0.6, lw=0, alpha=0.35, c=COL[c], label=f"{c} (n={R['n_rec_per_class'][c]})", rasterized=True)
ax[0].legend(markerscale=8, loc="best", fontsize=6)
sc = ax[1].scatter(PC[o, 0], PC[o, 1], s=0.6, lw=0, alpha=0.5, c=d.t_h.values[o], cmap="viridis", rasterized=True)
fig.colorbar(sc, ax=ax[1], label="t (h rel. delivery)", shrink=0.8)
for i, x in enumerate(ax):
    x.set_xlabel(f"PC1 ({100 * R['pca_explained_var'][0]:.1f} %)"); x.set_ylabel(f"PC2 ({100 * R['pca_explained_var'][1]:.1f} %)")
    x.text(-0.15, 1.02, "ab"[i], transform=x.transAxes, fontweight="bold", fontsize=8)
lim0, lim1 = np.percentile(PC[:, 0], [0.2, 99.8]), np.percentile(PC[:, 1], [0.2, 99.8])
for x in ax: x.set_xlim(lim0); x.set_ylim(lim1)
save(fig, "fig_a_pca_scatter")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), constrained_layout=True)
for i, (v, lab) in enumerate([("K_mean", "K (nats/anchor)"), ("pg_mean", "pred_gap (nats)"), ("gate_mean", "gate")]):
    lo, hi = np.nanpercentile(d[v], [2, 98])
    sc = ax[i].scatter(PC[o, 0], PC[o, 1], s=0.5, lw=0, alpha=0.5, c=d[v].values[o], vmin=lo, vmax=hi, cmap="viridis", rasterized=True)
    fig.colorbar(sc, ax=ax[i], label=lab, shrink=0.8); ax[i].set_xlim(lim0); ax[i].set_ylim(lim1)
    ax[i].set_xlabel("PC1"); ax[i].set_ylabel("PC2"); ax[i].text(-0.2, 1.02, "abc"[i], transform=ax[i].transAxes, fontweight="bold", fontsize=8)
save(fig, "fig_a2_pca_scatter_readouts")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.2), constrained_layout=True)
lbl = ["t", "K", "pred_gap", "gate", "adverse", "CS", "FHR mean", "FHR sd", "UA mean", "UA sd"]
for i, (M, nm) in enumerate([(win_rho, "window"), (rec_rho, "recording mean")]):
    im = ax[i].imshow(M.values.astype(float), cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for (r, c), v in np.ndenumerate(M.values.astype(float)): ax[i].text(c, r, f"{v:.2f}", ha="center", va="center", fontsize=5)
    ax[i].set_xticks(range(len(lbl)), lbl, rotation=45, ha="right"); ax[i].set_yticks(range(NPC), PCS)
    ax[i].text(-0.12, 1.04, "ab"[i], transform=ax[i].transAxes, fontweight="bold", fontsize=8)
fig.colorbar(im, ax=ax, label="Spearman ρ", shrink=0.8)
save(fig, "fig_b_pc_correlations")

fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.5), layout="constrained")
fc = ["#000000", "#CC79A7", "#999999", "#F0E442", "#E69F00", "#56B4E9"]
for i, tn in enumerate(TASKS):
    for j, fn in enumerate(FEATS):
        if f"{fn}|{tn}" not in R["probes"]: continue
        e = R["probes"][f"{fn}|{tn}"]; e = e.get("recording", e["window"])
        ax[i].bar(j, e["mean"], color=fc[j], width=0.7, label=fn)
        ax[i].errorbar(j, e["mean"], yerr=np.abs(np.array(e["ci95"]) - e["mean"])[:, None], color="k", lw=0.6, capsize=1.5)
    ax[i].set_xticks([]); ax[i].set_ylabel(["R² (window)", "R² (window)", "AUC (recording)", "AUC (recording)"][i])
    ax[i].set_xlabel(["t rel. delivery", "UA sd", "adverse vs healthy", "caesarean"][i])
    if i > 1: ax[i].axhline(0.5, color="#7F7F7F", lw=0.5, ls="--"); ax[i].set_ylim(0.45, None)
    ax[i].text(-0.2, 1.02, "abcd"[i], transform=ax[i].transAxes, fontweight="bold", fontsize=8)
fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=6, fontsize=6)
save(fig, "fig_c_probes")

top = d.groupby("guid").agg(n=("n_win", "first"), cls=("cls", "first")).reset_index().sort_values(["n", "guid"], ascending=[False, True])
pick = top.groupby("cls").head(2).set_index("cls").loc[["healthy", "acidosis", "hie"]]
R["trajectory_guids"] = pick.reset_index()[["cls", "guid", "n"]].values.tolist()
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.2), constrained_layout=True, sharex=True, sharey=True)
for k, (c, row) in enumerate(pick.iterrows()):
    x = ax[k % 2, ["healthy", "acidosis", "hie"].index(c)]; s = d[d.guid == row.guid].sort_values("t_h")
    x.hexbin(PC[:, 0], PC[:, 1], gridsize=60, cmap="Greys", bins="log", extent=(*lim0, *lim1), linewidths=0, alpha=0.5)
    x.plot(s.PC1, s.PC2, color=COL[c], lw=0.6)
    sc = x.scatter(s.PC1, s.PC2, c=s.t_h, cmap="viridis", vmin=-4, vmax=0, s=10, zorder=3, edgecolors="k", linewidths=0.2)
    x.text(0.02, 0.95, f"{c} {row.guid[:8]} ({row.n} win)", transform=x.transAxes, fontsize=6, va="top")
    x.set_xlim(lim0); x.set_ylim(lim1)
    if k % 2: x.set_xlabel("PC1")
    x.text(-0.1, 1.02, "abcdef"[k], transform=x.transAxes, fontweight="bold", fontsize=8)
for x in ax[:, 0]: x.set_ylabel("PC2")
fig.colorbar(sc, ax=ax, label="t (h rel. delivery)", shrink=0.6)
save(fig, "fig_d_trajectories")

# within- vs between-recording PC variance (does PC position track time inside a recording or identify the recording?)
R["pc_between_rec_var_share"] = {pc: float(d.groupby("guid")[pc].transform("mean").var() / d[pc].var()) for pc in PCS}
R["within_rec_spearman_pc_t"] = {}
for pc in PCS:  # per recording rho(PC, t_h), recordings with >= 5 windows; median + bootstrap CI
    r = d[d.n_win >= 5].groupby("guid").apply(lambda s: stats.spearmanr(s[pc], s.t_h)[0], include_groups=False).dropna().values
    bs = np.median(r[rng.integers(0, len(r), (B, len(r)))], 1)
    R["within_rec_spearman_pc_t"][pc] = {"median": float(np.median(r)), "ci95": np.percentile(bs, [2.5, 97.5]).tolist(),
                                         "wilcoxon_p": stats.wilcoxon(r).pvalue, "n_rec": len(r)}
# is the PC1 link to K / pred_gap more than FHR variability? partial Spearman given window FHR sd
def partial(x, y, z):
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z); x, y, z = (stats.rankdata(v[ok]) for v in (x, y, z))
    res = lambda v: v - np.polyval(np.polyfit(z, v, 1), z)  # noqa: E731
    return float(np.corrcoef(res(x), res(y))[0, 1])
R["partial_PC1_given_fhr_std"] = {v: partial(PC[:, 0], d[v].values.astype(float), d.fhr_std.values) for v in ["K_mean", "pg_mean", "t_h"]}
R["spearman_fhr_std_vs"] = {v: float(stats.spearmanr(d.fhr_std, d[v], nan_policy="omit")[0]) for v in ["K_mean", "pg_mean", "t_h"]}
json.dump(R, open(f"{args.out}/results.json", "w"), indent=1, default=float)
print(json.dumps(R, indent=1, default=float)[:6000])
