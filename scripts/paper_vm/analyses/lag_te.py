"""lag_te: where along the UA lag axis does the information enter, and is it UA-specific (real vs UA-swap null)?

Unit = recording (guid). Real-vs-null statistics use recordings with n_win > 1 only.
Lag l is in 4-s steps of stored-coefficient time (not corrected for filter group delay or the -20 s UA shift).
Usage: python scripts/paper_vm/analyses/lag_te.py --dump DUMP --out OUT
"""
import argparse, json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats, optimize
from statsmodels.stats.multitest import multipletests

p = argparse.ArgumentParser(); p.add_argument("--dump", required=True); p.add_argument("--out", required=True)
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "lines.linewidth": 0.8, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "legend.frameon": False, "pdf.fonttype": 42})
CLS = ["healthy", "acidosis", "hie"]; COL = {"healthy": "#0072B2", "acidosis": "#D55E00", "hie": "#009E73"}; GREY = "#7F7F7F"
L = 38; LAGS = np.arange(L); NA = 136; LONG = slice(17, 38)

w = pd.read_parquet(f"{a.dump}/windows.parquet"); z = np.load(f"{a.dump}/arrays.npz")
lp, nlp, hk = z["lag_prof"].astype(float), z["null_lag_prof"].astype(float), z["head_K"].astype(float)
assert len(w) == len(lp) and (np.isfinite(z["K_t"]).sum(1) == NA).all()
w["cls"] = w.subgroup.str.split("_").str[0]
code, guids = pd.factorize(w.guid); G = len(guids)
gsum = lambda X: np.add.at(o := np.zeros((G,) + X.shape[1:]), code, X) or o  # noqa: E731
rec = w.groupby(code).agg(cls=("cls", "first"), n_win=("n_win", "first"), cs=("cs_label", "first")).reindex(range(G))
assert (w.groupby(code).cls.nunique() == 1).all()
nw = np.bincount(code, minlength=G); multi = rec.n_win.values > 1; assert (nw <= rec.n_win.values).all()  # subsets keep the full dump n_win
R, N = gsum(lp), gsum(nlp)  # per-recording summed K~ over windows and anchors


def boot_med(X, B=2000, seed=0, chunk=100):
    """median over rows + 95 % recording-bootstrap CI, per column."""
    X = np.atleast_2d(np.asarray(X, float).T).T; rng = np.random.default_rng(seed); out = []
    for s in range(0, B, chunk):
        idx = rng.integers(0, len(X), (min(chunk, B - s), len(X))); out.append(np.median(X[idx], 1))
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5], 0)
    return np.median(X, 0), lo, hi


def mc(x):  # median + CI dict for a scalar series
    m, lo, hi = boot_med(np.asarray(x)[:, None]); return {"median": m[0], "ci": [lo[0], hi[0]], "n": int(len(x))}


def wil(d):  # paired Wilcoxon vs 0 with matched-pairs rank-biserial
    d = np.asarray(d, float); d = d[d != 0]; r = stats.rankdata(np.abs(d)); wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return {"p": stats.wilcoxon(d).pvalue, "rank_biserial": (wp - wm) / (wp + wm), "n": int(len(d))}


def kw(vals):  # Kruskal-Wallis across classes, epsilon^2, pairwise Cliff's delta
    gs = [np.asarray(v) for v in vals.values()]; H, pv = stats.kruskal(*gs); n = sum(map(len, gs))
    pair = {}
    for i, a_ in enumerate(vals):
        for b_ in list(vals)[i + 1:]:
            u = stats.mannwhitneyu(vals[a_], vals[b_]); pair[f"{a_}_vs_{b_}"] = {
                "cliffs_delta": 2 * u.statistic / (len(vals[a_]) * len(vals[b_])) - 1, "p": u.pvalue}
    ph = multipletests([v["p"] for v in pair.values()], method="holm")[1]
    for v, q in zip(pair.values(), ph): v["p_holm"] = q
    return {"H": H, "p": pv, "epsilon2": (H - len(gs) + 1) / (n - len(gs)), "pairwise": pair}


norm = lambda X: X / X.sum(1, keepdims=True)  # noqa: E731
res = {"n_windows": len(w), "n_recordings": G, "n_rec_multi": int(multi.sum()),
       "n_rec_by_class": rec.cls.value_counts().to_dict(), "n_rec_multi_by_class": rec.cls[multi].value_counts().to_dict(),
       "lag_seconds_note": "tau = 4*l s, stored-coefficient time; not corrected for filter group delays (up to hundreds of s) "
                           "nor the -20 s UA shift of the build"}

# ---------- 1. normalised lag profiles, real vs null, by class ----------
P0, Pn0 = norm(R), norm(N); P1, Pn1 = norm(R[:, 1:]), norm(N[:, 1:])
prof = {}
for c in CLS + ["all"]:
    m = multi & ((rec.cls == c).values if c != "all" else True)
    prof[c] = {k: boot_med(X[m]) for k, X in {"real_0": P0, "null_0": Pn0, "real_1": P1, "null_1": Pn1}.items()}
    res.setdefault("profile", {})[c] = {k: {"median": v[0].tolist(), "lo": v[1].tolist(), "hi": v[2].tolist()}
                                        for k, v in prof[c].items()} | {"n": int(m.sum())}
pool = lambda X: X[multi].sum(0) / X[multi].sum()  # noqa: E731
res["pooled_share_real"], res["pooled_share_null"] = pool(R).tolist(), pool(N).tolist()
res["corr_real_null_pooled_lags1_37"] = np.corrcoef(pool(R)[1:], pool(N)[1:])[0, 1]
# per-recording real-vs-null shape difference over lags 1..37: total variation distance
tvd = 0.5 * np.abs(P1 - Pn1).sum(1)[multi]; res["tvd_real_null_lags1_37"] = mc(tvd)

# ---------- 2. effective lag-resolved TE (nats / anchor / lag) ----------
E = (R - N) / (NA * nw[:, None]); Em = E[multi]
eff = boot_med(Em); pw = [stats.wilcoxon(Em[:, l]).pvalue for l in LAGS]; ph = multipletests(pw, method="holm")[1]
res["effective"] = {"median": eff[0].tolist(), "lo": eff[1].tolist(), "hi": eff[2].tolist(), "p": pw, "p_holm": ph.tolist(),
                    "rank_biserial": [wil(Em[:, l])["rank_biserial"] for l in LAGS], "n": int(multi.sum()),
                    "total_K": mc(Em.sum(1)), "lag0": mc(Em[:, 0]), "lags1_37": mc(Em[:, 1:].sum(1)),
                    "lags1_4": mc(Em[:, 1:5].sum(1)), "lags5_16": mc(Em[:, 5:17].sum(1)), "lags17_37": mc(Em[:, LONG].sum(1)),
                    "sig_lags_holm05_pos": [int(l) for l in LAGS if ph[l] < .05 and eff[0][l] > 0],
                    "sig_lags_holm05_neg": [int(l) for l in LAGS if ph[l] < .05 and eff[0][l] < 0]}
# ratio of means: share of the population's total excess in each lag band (bootstrap CI)
rng = np.random.default_rng(0); idx = rng.integers(0, len(Em), (2000, len(Em))); tot = Em.sum(1)
for nm, sl in {"lag0": slice(0, 1), "lags1_4": slice(1, 5), "lags5_16": slice(5, 17), "lags17_37": LONG}.items():
    xb = Em[:, sl].sum(1); bt = xb[idx].sum(1) / tot[idx].sum(1)
    res["effective"][f"{nm}_fraction_of_excess_ratio_of_means"] = {"value": xb.sum() / tot.sum(), "ci": np.percentile(bt, [2.5, 97.5]).tolist()}
res["K_per_anchor_real"] = mc((R.sum(1) / (NA * nw))[multi]); res["K_per_anchor_null"] = mc((N.sum(1) / (NA * nw))[multi])
res["corr_effective_vs_null_pooled_lags1_37"] = np.corrcoef(Em[:, 1:].mean(0), pool(N)[1:])[0, 1]
res["effective_by_class"] = {}
for c in CLS:
    X = E[multi & (rec.cls == c).values]; b = boot_med(X)
    res["effective_by_class"][c] = {"median": b[0].tolist(), "lo": b[1].tolist(), "hi": b[2].tolist(), "n": len(X),
                                    "total_K": mc(X.sum(1)), "lag0": mc(X[:, 0]), "lags1_37": mc(X[:, 1:].sum(1))}
res["effective_kw_total"] = kw({c: E[multi & (rec.cls == c).values].sum(1) for c in CLS})
res["effective_kw_lags1_37"] = kw({c: E[multi & (rec.cls == c).values, 1:].sum(1) for c in CLS})

# ---------- 3. summary statistics per recording ----------
def summ(X):
    return {"lag0_share": X[:, 0] / X.sum(1), "mean_lag": (X[:, 1:] * LAGS[1:]).sum(1) / X[:, 1:].sum(1),
            "peak_lag": 1 + X[:, 1:].argmax(1), "long_share": X[:, LONG].sum(1) / X[:, 1:].sum(1)}
Sr, Sn = summ(R), summ(N); res["summary"] = {}
for k in Sr:
    d = {"real_vs_null_all": wil((Sr[k] - Sn[k])[multi]), "by_class": {}}
    for c in CLS:
        m = multi & (rec.cls == c).values
        d["by_class"][c] = {"real": mc(Sr[k][m]), "null": mc(Sn[k][m]), "real_minus_null": mc((Sr[k] - Sn[k])[m]),
                            "wilcoxon": wil((Sr[k] - Sn[k])[m])}
    d["kw_real"] = kw({c: Sr[k][multi & (rec.cls == c).values] for c in CLS})
    d["kw_real_minus_null"] = kw({c: (Sr[k] - Sn[k])[multi & (rec.cls == c).values] for c in CLS})
    res["summary"][k] = d
pk = Sr["peak_lag"][multi]; res["summary"]["peak_lag"]["mode_counts_real"] = dict(zip(*map(lambda v: v.tolist(), np.unique(pk, return_counts=True))))
res["summary"]["peak_lag"]["mode_counts_null"] = dict(zip(*map(lambda v: v.tolist(), np.unique(Sn["peak_lag"][multi], return_counts=True))))
res["summary"]["peak_lag"]["same_peak_real_null_frac"] = float((Sr["peak_lag"] == Sn["peak_lag"])[multi].mean())
# real-only lag0/mean_lag over every recording (incl. n_win == 1)
res["summary_all_recordings_real"] = {k: {c: mc(Sr[k][(rec.cls == c).values]) for c in CLS} for k in ("lag0_share", "mean_lag")}

# ---------- 4. heads (real only; lag per head is not in the dump) ----------
H = gsum(hk); Hs = H / H.sum(1, keepdims=True); res["heads"] = {"by_class": {}, "kw": {}}
for c in CLS:
    m = (rec.cls == c).values; res["heads"]["by_class"][c] = {f"head{j}": mc(Hs[m, j]) for j in range(4)}
for j in range(4):
    res["heads"]["kw"][f"head{j}"] = kw({c: Hs[(rec.cls == c).values, j] for c in CLS})
res["heads"]["dominant_head_counts"] = np.bincount(Hs.argmax(1), minlength=4).tolist()
res["heads"]["corr_head_share_vs_mean_lag_spearman"] = {
    f"head{j}": stats.spearmanr(Hs[:, j], Sr["mean_lag"]).statistic for j in range(4)}
# approximate deconvolution: lag_prof[w,l] ~ sum_m (NA*head_K[w,m]) * A[m,l]  (ASSUMES each head's mean attention
# profile is the same in every window; allocation is not identifiable from the dump otherwise)
Xh = NA * hk; A = np.stack([optimize.nnls(Xh, lp[:, l])[0] for l in LAGS], 1)
fit = Xh @ A; r2 = 1 - ((lp - fit) ** 2).sum() / ((lp - lp.mean(0)) ** 2).sum()
res["heads"]["nnls_head_lag_profiles_ASSUMPTION_stationary_attention"] = {
    "A_rows_sum": A.sum(1).tolist(), "A_norm": (A / np.maximum(A.sum(1, keepdims=True), 1e-12)).tolist(), "r2": r2,
    "mean_lag_ge1": [(A[j, 1:] * LAGS[1:]).sum() / max(A[j, 1:].sum(), 1e-12) for j in range(4)],
    "lag0_share": [A[j, 0] / max(A[j].sum(), 1e-12) for j in range(4)]}

# ---------- 5. within-recording pg contrast (top vs bottom quartile of window pg_mean), real; null as control ----------
pg = w.pg_mean.values; top = np.zeros(len(w), bool); bot = top.copy()
for g, ix in w[np.isfinite(pg)].groupby(code[np.isfinite(pg)]).indices.items():
    ix = np.flatnonzero(np.isfinite(pg))[ix]
    if len(ix) < 4: continue
    q1, q3 = np.percentile(pg[ix], [25, 75]); top[ix[pg[ix] >= q3]] = True; bot[ix[pg[ix] <= q1]] = True
both = (gsum(top[:, None].astype(float))[:, 0] > 0) & (gsum(bot[:, None].astype(float))[:, 0] > 0)
cond = {}
for nm, X in {"real": lp, "null": nlp}.items():
    T, B_ = gsum(X * top[:, None])[both], gsum(X * bot[:, None])[both]
    T1, B1 = norm(T[:, 1:]), norm(B_[:, 1:]); D = T1 - B1
    pw = [stats.wilcoxon(D[:, l]).pvalue for l in range(L - 1)]
    cond[nm] = {"top": boot_med(T1), "bot": boot_med(B1), "diff": boot_med(D)}
    lsT, lsB = T[:, LONG].sum(1) / T[:, 1:].sum(1), B_[:, LONG].sum(1) / B_[:, 1:].sum(1)
    res.setdefault("pg_contrast", {})[nm] = {
        "n": int(both.sum()), "diff_median": cond[nm]["diff"][0].tolist(), "diff_lo": cond[nm]["diff"][1].tolist(),
        "diff_hi": cond[nm]["diff"][2].tolist(), "p_holm_lags1_37": multipletests(pw, method="holm")[1].tolist(),
        "long_share_17_37_top": mc(lsT), "long_share_17_37_bot": mc(lsB), "long_share_diff": mc(lsT - lsB),
        "long_share_wilcoxon": wil(lsT - lsB),
        "lag0_share_top": mc(T[:, 0] / T.sum(1)), "lag0_share_bot": mc(B_[:, 0] / B_.sum(1)),
        "lag0_share_wilcoxon": wil(T[:, 0] / T.sum(1) - B_[:, 0] / B_.sum(1)),
        "mean_lag_diff": mc((T1 * LAGS[1:]).sum(1) - (B1 * LAGS[1:]).sum(1)),
        "mean_lag_wilcoxon": wil((T1 * LAGS[1:]).sum(1) - (B1 * LAGS[1:]).sum(1)),
        "by_class_long_share_diff": {c: mc((lsT - lsB)[(rec.cls.values[both] == c)]) for c in CLS}}
# confounds of the split: K, time to delivery
mean_in = lambda v, s: gsum((v * s)[:, None])[both, 0] / gsum(s[:, None].astype(float))[both, 0]  # noqa: E731
res["pg_contrast"]["confounds"] = {
    "K_mean_top_minus_bot": mc(mean_in(w.K_mean.values, top) - mean_in(w.K_mean.values, bot)),
    "t_h_top_minus_bot": mc(mean_in(w.t_h.values, top) - mean_in(w.t_h.values, bot)),
    "pg_top_minus_bot": mc(mean_in(np.nan_to_num(pg), top) - mean_in(np.nan_to_num(pg), bot))}
# effective (real - null) K~ per anchor in top vs bottom windows, by lag band (UA-specific part of the shift)
for nm, sl in {"lag0": slice(0, 1), "lags1_4": slice(1, 5), "lags5_16": slice(5, 17), "lags17_37": LONG}.items():
    e = (lp - nlp)[:, sl].sum(1) / NA; d = mean_in(e, top) - mean_in(e, bot)
    res["pg_contrast"][f"effective_{nm}_top_minus_bot"] = mc(d) | {"wilcoxon": wil(d), "top": mc(mean_in(e, top)), "bot": mc(mean_in(e, bot))}

# ---------- figures ----------
def save(fig, n):
    fig.savefig(f"{a.out}/{n}.pdf"); fig.savefig(f"{a.out}/{n}.png", dpi=300); plt.close(fig)


def band(ax, x, b, c, lab, ls="-"):
    ax.plot(x, b[0], color=c, ls=ls, label=lab); ax.fill_between(x, b[1], b[2], color=c, alpha=.25, lw=0)


sec = lambda ax: ax.secondary_xaxis("top", functions=(lambda l: 4 * l, lambda s: s / 4)).set_xlabel("lag (s, uncorrected)")  # noqa: E731
# a) profiles lags 1..37
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.2), sharey=True)
for i, (ax, c) in enumerate(zip(axs, CLS)):
    band(ax, LAGS[1:], prof[c]["null_1"], GREY, "UA-swap null", "--"); band(ax, LAGS[1:], prof[c]["real_1"], COL[c], f"{c} real")
    ax.set_yscale("log"); ax.set_xlabel("lag l (4-s steps)"); sec(ax); ax.legend(loc="upper right")
    ax.text(-.12 if i == 0 else -.05, 1.12, "abc"[i], transform=ax.transAxes, fontweight="bold", fontsize=8)
    ax.text(.03, .04, f"n={res['profile'][c]['n']}", transform=ax.transAxes)
axs[0].set_ylabel("share of lag≥1 KL (median)"); fig.tight_layout(); save(fig, "fig_a_lag_profiles")
# b) effective lag profile
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.2), gridspec_kw={"width_ratios": [1, 2.2]})
for c in CLS:
    b = res["effective_by_class"][c]; axs[0].errorbar(np.arange(3) + .2 * CLS.index(c) - .2,
        [b["lag0"]["median"], b["lags1_37"]["median"], b["total_K"]["median"]],
        yerr=np.abs(np.array([[b[k]["median"] - b[k]["ci"][0], b[k]["ci"][1] - b[k]["median"]] for k in ("lag0", "lags1_37", "total_K")]).T),
        fmt="o", ms=2.5, color=COL[c], label=c, elinewidth=.6)
axs[0].set_xticks(range(3), ["lag 0", "lags 1-37", "total"]); axs[0].axhline(0, color="k", lw=.4)
axs[0].set_ylabel("effective K (nats/anchor)"); axs[0].legend()
band(axs[1], LAGS[1:], [np.array(v)[1:] for v in (eff[0], eff[1], eff[2])], "k", "all")
for c in CLS:
    b = res["effective_by_class"][c]; axs[1].plot(LAGS[1:], b["median"][1:], color=COL[c], lw=.6, label=c)
sig = [l for l in res["effective"]["sig_lags_holm05_pos"] if l > 0]
axs[1].plot(sig, np.full(len(sig), .04), "k*", ms=3, label="Holm p<.05, >0"); neg = res["effective"]["sig_lags_holm05_neg"]
axs[1].plot(neg, np.full(len(neg), -2e-4), "kv", ms=2.5, label="Holm p<.05, <0")
axs[1].axhline(0, color="k", lw=.4); axs[1].set_yscale("symlog", linthresh=1e-4); axs[1].set_xlabel("lag l (4-s steps)"); sec(axs[1])
axs[1].set_ylabel("real − null K̃ (nats/anchor)"); axs[1].legend(ncol=2, fontsize=6)
for i, ax in enumerate(axs): ax.text(-.15 if i == 0 else -.08, 1.1, "ab"[i], transform=ax.transAxes, fontweight="bold", fontsize=8)
fig.tight_layout(); save(fig, "fig_b_effective_lag")
# c) lag0_share and mean lag by class, real vs null
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.0))
for i, (ax, k, lab) in enumerate(zip(axs, ("lag0_share", "mean_lag", "long_share"),
                                     ("lag-0 share of K", "KL-weighted mean lag (l≥1)", "share of lag≥1 KL at l=17–37"))):
    for j, c in enumerate(CLS):
        for o, (nm, colr) in enumerate((("real", COL[c]), ("null", GREY))):
            b = res["summary"][k]["by_class"][c][nm]
            ax.errorbar(j + .15 * (2 * o - 1), b["median"], yerr=[[b["median"] - b["ci"][0]], [b["ci"][1] - b["median"]]],
                        fmt="o" if o == 0 else "s", ms=3, color=colr, elinewidth=.6, mfc=colr if o == 0 else "none")
    ax.set_xticks(range(3), CLS); ax.set_ylabel(lab); ax.set_xlim(-.5, 2.5)
    ax.text(-.2, 1.04, "abc"[i], transform=ax.transAxes, fontweight="bold", fontsize=8)
axs[0].plot([], [], "ko", ms=3, label="real"); axs[0].plot([], [], "s", color=GREY, mfc="none", ms=3, label="UA-swap null")
axs[0].legend(); fig.tight_layout(); save(fig, "fig_c_summary_by_class")
# d) head shares
fig, ax = plt.subplots(figsize=(3.5, 2.0))
for j, c in enumerate(CLS):
    b = res["heads"]["by_class"][c]; med = [b[f"head{h}"]["median"] for h in range(4)]
    err = np.array([[b[f"head{h}"]["median"] - b[f"head{h}"]["ci"][0], b[f"head{h}"]["ci"][1] - b[f"head{h}"]["median"]] for h in range(4)]).T
    ax.bar(np.arange(4) + .27 * (j - 1), med, .27, color=COL[c], label=f"{c} (n={int((rec.cls == c).sum())})", yerr=err,
           error_kw={"elinewidth": .6, "capsize": 0})
ax.set_xticks(range(4), [f"head {h}" for h in range(4)]); ax.set_ylabel("share of K (median)"); ax.set_yscale("log"); ax.legend()
fig.tight_layout(); save(fig, "fig_d_head_shares")
# e) high- vs low-pg windows
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.2))
band(axs[0], LAGS[1:], cond["real"]["bot"], "#56B4E9", "bottom-quartile pred_gap windows")
band(axs[0], LAGS[1:], cond["real"]["top"], "#CC79A7", "top-quartile pred_gap windows")
axs[0].set_yscale("log"); axs[0].set_ylabel("share of lag≥1 KL (median)")
band(axs[1], LAGS[1:], cond["null"]["diff"], GREY, "UA-swap null (same split)", "--")
band(axs[1], LAGS[1:], cond["real"]["diff"], "k", "real")
axs[1].axhline(0, color="k", lw=.4); axs[1].axvspan(16.5, 37.5, color="0.9", lw=0, zorder=0)
axs[1].set_ylabel("top − bottom share (median)")
for i, ax in enumerate(axs):
    ax.set_xlabel("lag l (4-s steps)"); sec(ax); ax.legend(fontsize=6)
    ax.text(-.1, 1.1, "ab"[i], transform=ax.transAxes, fontweight="bold", fontsize=8)
fig.tight_layout(); save(fig, "fig_e_pg_contrast")


def js(o):
    if isinstance(o, dict): return {str(k): js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [js(v) for v in o]
    if isinstance(o, np.ndarray): return js(o.tolist())
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(f"{o:.6g}")
    if isinstance(o, np.integer): return int(o)
    return o


json.dump(js(res), open(f"{a.out}/results.json", "w"), indent=1)
print("done", a.out)
