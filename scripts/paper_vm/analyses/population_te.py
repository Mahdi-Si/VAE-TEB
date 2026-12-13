"""Population effective TE (UA->FHR): real vs within-recording UA-swap null, ckpt 199.

python scripts/paper_vm/analyses/population_te.py --dump tmp/guid_studies/06_population/dump_last4h_laptop \
    --out tmp/paper/analyses/dump_last4h_laptop/population_te
Unit = recording (guid); n_win == 1 recordings excluded (null == real there).
"""
import argparse, json, os, warnings
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", r"(All-NaN|Mean of empty|invalid value|Degrees of freedom)")
p = argparse.ArgumentParser(); p.add_argument("--dump", required=True); p.add_argument("--out", required=True)
args = p.parse_args(); os.makedirs(args.out, exist_ok=True)
CLS = ["healthy", "acidosis", "hie"]; COL = dict(healthy="#0072B2", acidosis="#D55E00", hie="#009E73"); GREY = "#7F7F7F"
SUBS = ["healthy_no_bg_no_cs", "healthy_no_bg_cs", "healthy_bg_no_cs", "healthy_bg_cs",
        "acidosis_no_cs", "acidosis_cs", "hie_no_cs", "hie_cs"]
plt.rcParams.update({"font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "legend.fontsize": 6.5, "axes.linewidth": 0.6, "lines.linewidth": 0.8, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
R = {}
rng0 = lambda: np.random.default_rng(0)  # noqa: E731

# ---------------------------------------------------------------- load
w = pd.read_parquet(f"{args.dump}/windows.parquet")
A = np.load(args.dump + "/arrays.npz")
PG, NPG, KT, NKT = (A[k].astype(np.float64) for k in ("pred_gap", "null_pred_gap", "K_t", "null_K_t"))
w["cls"] = w.subgroup.str.split("_").str[0]
w["fin"] = np.isfinite(PG).mean(1)
w["m_pg"], w["m_npg"] = np.nanmedian(PG, 1), np.nanmedian(NPG, 1)
w["m_K"], w["m_nK"] = np.median(KT, 1), np.median(NKT, 1)
w["d_pg"], w["d_K"] = w.pg_mean - w.null_pg_mean, w.K_mean - w.null_K_mean      # window-level means
# null partner (as population_dump.py): within file+guid, epoch-sorted, position (i + n//2) % n
w["partner_epoch"] = np.nan
for _, g in w.groupby(["file", "guid"]):
    g = g.sort_values("epoch"); n = len(g)
    if n != g.n_win.iloc[0]:
        continue                     # horizon subset of a larger dump: the partner may lie outside it (stays NaN)
    w.loc[g.index, "partner_epoch"] = g.epoch.values[(np.arange(n) + n // 2) % n]
w["dt_partner_h"] = (w.partner_epoch - w.epoch) / 3600          # signed: >0 partner later (closer to delivery)
keep = (w.n_win > 1).values
R["n_windows_total"], R["n_rec_total"] = len(w), int(w.guid.nunique())
R["n_rec_nwin1_excluded"] = int(w[~keep].guid.nunique())


def rec_table(ww):
    r = ww.groupby("guid").agg(cls=("cls", "first"), subgroup=("subgroup", "first"), cs=("cs_label", "first"),
                               n_win=("n_win", "first"), PG=("m_pg", "mean"), nPG=("m_npg", "mean"),
                               K=("m_K", "mean"), nK=("m_nK", "mean"), PGmean=("pg_mean", "mean"),
                               nPGmean=("null_pg_mean", "mean"), Kmean=("K_mean", "mean"), nKmean=("null_K_mean", "mean"))
    r["dPG"], r["dK"], r["dPGmean"], r["dKmean"] = r.PG - r.nPG, r.K - r.nK, r.PGmean - r.nPGmean, r.Kmean - r.nKmean
    return r[np.isfinite(r.PG)]


def boot(x, f=np.median, B=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 3: return [np.nan, np.nan]
    return list(np.percentile(f(x[rng0().integers(0, len(x), (B, len(x)))], axis=1), [2.5, 97.5]))


def onesample(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) < 5: return dict(n=len(x))
    rk = stats.rankdata(np.abs(x)); rb = (rk[x > 0].sum() - rk[x < 0].sum()) / rk.sum()
    return dict(n=len(x), median=float(np.median(x)), ci=boot(x), mean=float(x.mean()), ci_mean=boot(x, np.mean),
                share_pos=float((x > 0).mean()), ci_share_pos=boot(x > 0, np.mean),
                wilcoxon_p=float(stats.wilcoxon(x).pvalue), rank_biserial=float(rb))


def holm(d, key="wilcoxon_p"):
    ks = [k for k in d if key in d[k]]; ps = np.array([d[k][key] for k in ks]); o = np.argsort(ps)
    adj = np.minimum(1, np.maximum.accumulate((len(ps) - np.arange(len(ps))) * ps[o]))
    for k, a in zip(np.array(ks)[o], adj): d[k][key + "_holm"] = float(a)


def by_group(r, col):
    out = {"all": onesample(r[col])}
    out.update({c: onesample(r.loc[r.cls == c, col]) for c in CLS})
    out.update({s: onesample(r.loc[r.subgroup == s, col]) for s in SUBS})
    holm(out); return out


def cliff(a, b):
    a, b = np.sort(a), np.sort(b)
    return float((np.searchsorted(b, a, "left").sum() - (len(b) - np.searchsorted(b, a, "right")).sum()) / (len(a) * len(b)))


# ---------------------------------------------------------------- 1. recording level
rec = rec_table(w[keep]); R["n_rec_analysed"] = len(rec)
R["n_rec_by_class"] = rec.cls.value_counts().to_dict(); R["n_rec_by_subgroup"] = rec.subgroup.value_counts().to_dict()
R["recording_level"] = {}
for col in ["PG", "nPG", "K", "nK", "dPG", "dK", "dPGmean", "dKmean"]:
    R["recording_level"][col] = by_group(rec, col)
cc = {}
for col in ["dPG", "dK"]:
    g = [rec.loc[rec.cls == c, col].values for c in CLS]
    pw = {f"{CLS[i]}_vs_{CLS[j]}": dict(mw_p=float(stats.mannwhitneyu(g[i], g[j]).pvalue), cliffs_delta=cliff(g[i], g[j]))
          for i, j in [(1, 0), (2, 0), (2, 1)]}
    holm(pw, "mw_p"); cc[col] = dict(kruskal_p=float(stats.kruskal(*g).pvalue), pairwise=pw)
    cs = {}
    for c in CLS:
        a, b = rec.loc[(rec.cls == c) & (rec.cs == 1), col], rec.loc[(rec.cls == c) & (rec.cs == 0), col]
        cs[c] = dict(n_cs=len(a), n_nocs=len(b), med_cs=float(a.median()), med_nocs=float(b.median()),
                     mw_p=float(stats.mannwhitneyu(a, b).pvalue), cliffs_delta=cliff(a.values, b.values))
    cc[col]["cs_vs_nocs"] = cs
R["class_contrast"] = cc

# ---------------------------------------------------------------- 2. per-recording sign-flip test over windows
def signflip(ww, col):
    grp = ww.dropna(subset=[col]).groupby("guid")[col].apply(np.asarray)
    grp = grp[grp.map(len) >= 2]
    res = pd.Series(np.nan, index=grp.index); mm = grp.map(len)
    for m in sorted(mm.unique()):
        ids = mm.index[mm == m]; D = np.stack(grp[ids].values).astype(np.float64)  # (r, m)
        if m <= 12:                                                                  # exact: all 2^m sign patterns
            S = 1 - 2 * ((np.arange(2 ** m)[:, None] >> np.arange(m)) & 1)
        else:                                                                        # Monte Carlo: identity + 4095 random
            S = np.vstack([np.ones((1, m)), 1 - 2 * np.random.default_rng(m).integers(0, 2, (4095, m))])
        T = D @ S.T; obs = D.sum(1, keepdims=True)
        res[ids] = (T >= obs - 1e-9 * (1 + np.abs(obs))).mean(1)                                       # one-sided (real > null)
    return pd.DataFrame(dict(p=res, m=mm))


sf = {}
for name, col in [("pg", "d_pg"), ("K", "d_K")]:
    t = signflip(w[keep], col); t["q"] = stats.false_discovery_control(t.p.values)
    t["cls"] = w.groupby("guid").cls.first().reindex(t.index)
    d = {"n_rec": len(t), "share_q05": float((t.q < 0.05).mean()), "share_p05": float((t.p < 0.05).mean())}
    for c in CLS:
        tc = t[t.cls == c]
        d[c] = dict(n=len(tc), share_q05=float((tc.q < 0.05).mean()), share_p05=float((tc.p < 0.05).mean()),
                    n_m_ge6=int((tc.m >= 6).sum()), share_q05_m_ge6=float((tc[tc.m >= 6].q < 0.05).mean()))
    big = t[t.m >= 8].copy(); big["q"] = stats.false_discovery_control(big.p.values)   # BH within m>=8 only
    d["bh_within_m_ge8"] = {c: dict(n=int((big.cls == c).sum()), share_q05=float((big[big.cls == c].q < 0.05).mean())) for c in CLS}
    d["bh_within_m_ge8"]["all"] = dict(n=len(big), share_q05=float((big.q < 0.05).mean()))
    t5 = t[t.m >= 5]; pi0 = min(1.0, float((t5.p > 0.5).mean() / 0.5))                  # Storey, lambda = 0.5
    d["storey_m_ge5"] = dict(n=len(t5), pi0=pi0, share_nonnull=1 - pi0)
    d["min_q_all"] = float(t.q.min())
    d["share_q05_by_m"] = {int(m): float((g.q < 0.05).mean()) for m, g in t.groupby("m")}
    d["n_by_m"] = {int(m): int(len(g)) for m, g in t.groupby("m")}
    d["share_p05_by_m"] = {int(m): float((g.p < 0.05).mean()) for m, g in t.groupby("m")}
    sf[name] = d
R["signflip"] = sf; R["signflip"]["min_p_by_m"] = {m: max(2.0 ** -m, 1 / 4096) for m in range(2, 41)}

# ---------------------------------------------------------------- 3. local TE (anchor level)
wk = w[keep].reset_index(drop=False); ix = wk["index"].values
loc = {}; lor = {}


def conc(x):
    x = np.sort(x)[::-1]; c = np.cumsum(x) / len(x); k = int(round(0.1 * len(x)))
    return c, float(c[k - 1]), float(c[-1])


for c in ["all"] + CLS:
    sel = ix if c == "all" else ix[wk.cls.values == c]
    pg, npg = PG[sel].ravel(), NPG[sel].ravel(); f = np.isfinite(pg); pg, npg = pg[f], npg[f]
    K, nK = KT[sel][np.isfinite(PG[sel])], NKT[sel][np.isfinite(PG[sel])]
    d = dict(n_anchors=int(f.sum()))
    for nm, x in [("pg", pg), ("null_pg", npg), ("K", K), ("null_K", nK)]:
        d[nm] = dict(mean=float(x.mean()), median=float(np.median(x)), share_pos=float((x > 0).mean()),
                     q=dict(zip(["p01", "p10", "p25", "p75", "p90", "p99"], np.percentile(x, [1, 10, 25, 75, 90, 99]).tolist())))
        cv, top, tot = conc(x); d[nm].update(top10_nats_per_anchor=top, total_nats_per_anchor=tot,
                                              top10_share=top / tot if tot > 0 else None)
        lor[(c, nm)] = cv
    # effective-TE decile split: sorted real minus sorted null (quantile functions), share of difference in top decile
    for a, b in [("pg", "null_pg"), ("K", "null_K")]:
        diff = lor[(c, a)] - lor[(c, b)]; k = int(round(0.1 * len(diff)))
        d[f"eff_{a}_top10_share"] = float(diff[k - 1] / diff[-1])
    for nm, x in [("K", K), ("null_K", nK)]:
        xs = np.sort(x); n = len(xs); d[nm]["gini"] = float(1 + 1 / n - 2 * (np.cumsum(xs).sum() / (n * xs.sum())))
    d["share_pg_gt_K"] = float((pg > K).mean()); d["share_null_pg_gt_null_K"] = float((npg > nK).mean())
    loc[c] = d
# per-recording share of anchors with pred_gap > 0
sp = pd.DataFrame(dict(guid=np.repeat(wk.guid.values, PG.shape[1]), cls=np.repeat(wk.cls.values, PG.shape[1]),
                       pos=(PG[ix] > 0).ravel(), npos=(NPG[ix] > 0).ravel(), f=np.isfinite(PG[ix]).ravel()))
sp = sp[sp.f].groupby("guid").agg(cls=("cls", "first"), pos=("pos", "mean"), npos=("npos", "mean"))
sp["d"] = sp.pos - sp.npos
loc["rec_share_pos"] = {c: dict(n=int((sp.cls == c).sum()) if c != "all" else len(sp),
                                real=float(sp.pos[sp.cls == c].median() if c != "all" else sp.pos.median()),
                                null=float(sp.npos[sp.cls == c].median() if c != "all" else sp.npos.median()),
                                diff=onesample(sp.d[sp.cls == c] if c != "all" else sp.d)) for c in ["all"] + CLS}
R["local_te"] = loc

# ---------------------------------------------------------------- 4. K vs pred_gap coupling
def sp_boot(a, b, c, d, B=2000):
    i = rng0().integers(0, len(a), (B, len(a)))
    r = lambda x, y: np.array([stats.spearmanr(x[k], y[k]).statistic for k in i])  # noqa: E731
    return list(np.percentile(r(a, b) - r(c, d), [2.5, 97.5]))


co = {}
for c in ["all"] + CLS:
    r = rec if c == "all" else rec[rec.cls == c]
    co[c] = dict(n=len(r), rho_real=float(stats.spearmanr(r.K, r.PG).statistic),
                 rho_null=float(stats.spearmanr(r.nK, r.nPG).statistic),
                 rho_dK_dPG=float(stats.spearmanr(r.dK, r.dPG).statistic),
                 ci_diff=sp_boot(r.K.values, r.PG.values, r.nK.values, r.nPG.values, B=500))
# within recording: Spearman over anchors (all windows of the recording pooled)
gid = np.repeat(wk.guid.values, PG.shape[1])
fl = np.isfinite(PG[ix]).ravel()
df = pd.DataFrame(dict(g=gid[fl], K=KT[ix].ravel()[fl], pg=PG[ix].ravel()[fl], nK=NKT[ix].ravel()[fl], npg=NPG[ix].ravel()[fl]))
rk = df.groupby("g")[["K", "pg", "nK", "npg"]].rank()
rk["g"] = df.g; rk = rk.join(rk.groupby("g")[["K", "pg", "nK", "npg"]].transform("mean").add_suffix("_m"))
for a in ["K", "pg", "nK", "npg"]: rk[a] -= rk[a + "_m"]
agg = rk.assign(rp=rk.K * rk.pg, rn=rk.nK * rk.npg, kk=rk.K ** 2, pp=rk.pg ** 2, nkk=rk.nK ** 2, npp=rk.npg ** 2,
                cnt=1).groupby("g")[["rp", "rn", "kk", "pp", "nkk", "npp", "cnt"]].sum()
agg = agg[agg.cnt >= 20]
wr = pd.DataFrame(dict(real=agg.rp / np.sqrt(agg.kk * agg.pp), null=agg.rn / np.sqrt(agg.nkk * agg.npp)))
wr["cls"] = rec.cls.reindex(wr.index)
for c in ["all"] + CLS:
    x = wr if c == "all" else wr[wr.cls == c]
    co[c]["within"] = dict(n=len(x), median_rho_real=float(x.real.median()), ci_real=boot(x.real),
                           median_rho_null=float(x.null.median()), ci_null=boot(x.null), diff=onesample(x.real - x.null))
R["k_vs_pg"] = co
del df, rk

# ---------------------------------------------------------------- 5. sanity
sn = {}
sn["windows_nll_base_nan"] = int(w.nll_base_mean.isna().sum()); sn["rec_all_unscored"] = int(w.groupby("guid").nll_base_mean.apply(lambda s: s.isna().all()).sum())
sn["windows_nll_base_gt0"] = int((w.nll_base_mean > 0).sum())
sn["nll_base_window_pct"] = np.nanpercentile(w.nll_base_mean, [0, 1, 50, 99, 100]).tolist()
sn["anchors_K_gt100"] = int((KT > 100).sum()); sn["windows_K_gt100"] = int((KT > 100).any(1).sum())
sn["max_K_t"], sn["max_null_K_t"] = float(KT.max()), float(NKT.max())
sn["window_finite_share_pct"] = np.percentile(w.fin, [5, 10, 25, 50]).tolist()
base = R["recording_level"]
for nm, m in [("fin_ge_0.5", w.fin >= 0.5), ("fin_ge_0.9", w.fin >= 0.9), ("nll_base_le_0", w.nll_base_mean <= 0),
              ("K_mean_le_10", w.K_mean <= 10)]:
    r = rec_table(w[keep & m.values])
    sn[f"robust_{nm}"] = {col: {c: onesample(r[col] if c == "all" else r.loc[r.cls == c, col]) for c in ["all"] + CLS}
                          for col in ["dPG", "dK"]}
# partner distance
wkk = w[keep & np.isfinite(w.d_pg).values]
sn["abs_dt_partner_h_pct"] = np.percentile(wkk.dt_partner_h.abs(), [0, 10, 50, 90, 100]).tolist()
sn["window_spearman_dpg_absdt"] = float(stats.spearmanr(wkk.d_pg, wkk.dt_partner_h.abs()).statistic)
sn["window_spearman_dpg_signed_dt"] = float(stats.spearmanr(wkk.d_pg, wkk.dt_partner_h).statistic)
sn["window_spearman_dK_absdt"] = float(stats.spearmanr(wkk.d_K, wkk.dt_partner_h.abs()).statistic)
rec["absdt"] = wkk.groupby("guid").dt_partner_h.apply(lambda s: s.abs().mean()).reindex(rec.index)
sn["rec_spearman_dPG_absdt"] = float(stats.spearmanr(rec.dPG, rec.absdt, nan_policy="omit").statistic)
sn["dPG_by_nwin"] = {str(k): onesample(g.dPG) for k, g in rec.groupby(pd.cut(rec.n_win, [1, 2, 4, 7, 12]))}
sn["dK_by_nwin"] = {str(k): onesample(g.dK) for k, g in rec.groupby(pd.cut(rec.n_win, [1, 2, 4, 7, 12]))}
# within recording: partner later vs earlier (mean window d per direction), recordings with both
dirs = wkk.assign(later=wkk.dt_partner_h > 0).groupby(["guid", "later"])[["d_pg", "d_K"]].mean().unstack()
dirs = dirs.dropna()
sn["partner_later_minus_earlier"] = {k: onesample(dirs[(k, True)] - dirs[(k, False)]) for k in ["d_pg", "d_K"]}
sn["partner_later_minus_earlier"]["note"] = "later-partner windows are the earlier half of the recording (confounded with own t_h)"
R["sanity"] = sn
with open(f"{args.out}/results.json", "w") as f:
    json.dump(R, f, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
rec.to_csv(f"{args.out}/recordings.csv")

# ---------------------------------------------------------------- figures
def save(fig, name):
    fig.savefig(f"{args.out}/{name}.pdf", bbox_inches="tight"); fig.savefig(f"{args.out}/{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def letter(ax, s): ax.text(-0.18, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=8, va="bottom")


symlog = dict(linthresh=1, linscale=0.5)
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.3), gridspec_kw=dict(wspace=0.38, width_ratios=[1.4, 1, 1]))
rng = rng0()
for i, c in enumerate(CLS):
    r = rec[rec.cls == c]
    for j, (col, cl) in enumerate([("nPG", GREY), ("PG", COL[c])]):
        x = i * 2.4 + j
        v = ax[0].violinplot(r[col], [x], widths=0.8, showextrema=False)
        for b in v["bodies"]: b.set_facecolor(cl); b.set_alpha(0.35); b.set_edgecolor("none")
        ax[0].plot([x - 0.25, x + 0.25], [r[col].median()] * 2, color="k", lw=1)
    s = r.sample(min(60, len(r)), random_state=0)
    ax[0].plot(np.c_[np.full(len(s), i * 2.4), np.full(len(s), i * 2.4 + 1)].T, np.c_[s.nPG, s.PG].T, color=COL[c], lw=0.3, alpha=0.5)
ax[0].set_yscale("symlog", **symlog); ax[0].axhline(0, color="k", lw=0.4, ls=":")
ax[0].set_xticks([0, 1, 2.4, 3.4, 4.8, 5.8]); ax[0].set_xticklabels(["null", "real"] * 3)
for i, c in enumerate(CLS): ax[0].text(i * 2.4 + 0.5, -0.2, f"{c}\nn={int((rec.cls == c).sum())}", transform=ax[0].get_xaxis_transform(), ha="center", va="top", fontsize=6.5)
ax[0].set_ylabel("recording pred_gap (nats / anchor)")
for k, col, lab in [(1, "dPG", "ΔPG = real − null (nats)"), (2, "dK", "ΔK = real − null (nats)")]:
    for i, c in enumerate(CLS):
        v = ax[k].violinplot(rec.loc[rec.cls == c, col], [i], widths=0.8, showextrema=False)
        for b in v["bodies"]: b.set_facecolor(COL[c]); b.set_alpha(0.5); b.set_edgecolor("none")
        q = rec.loc[rec.cls == c, col].quantile([0.25, 0.5, 0.75]).values
        ax[k].plot([i, i], q[[0, 2]], color="k", lw=1.2); ax[k].plot(i, q[1], "o", color="w", mec="k", ms=3, mew=0.6)
    ax[k].set_yscale("symlog", **symlog); ax[k].axhline(0, color="k", lw=0.4, ls=":")
    ax[k].set_xticks(range(3)); ax[k].set_xticklabels(CLS); ax[k].set_ylabel(lab)
for a, s in zip(ax, "abc"): letter(a, s)
save(fig, "fig1_recording_level")

fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0), gridspec_kw=dict(wspace=0.55))
sel = np.isfinite(PG[ix])
for k, (re, nu, lab) in enumerate([(PG[ix][sel], NPG[ix][sel], "local pred_gap (nats)"), (KT[ix][sel], NKT[ix][sel], "local K_t (nats)")]):
    if k == 0: bins = np.r_[-np.logspace(3, 0, 40), np.linspace(-1, 1, 14)[1:-1], np.logspace(0, 3.6, 48)]  # ~equal width on the symlog axis
    else: bins = np.logspace(-3, 3.6, 70); re, nu = np.clip(re, 1e-3, None), np.clip(nu, 1e-3, None)
    for x, cl, nm in [(nu, GREY, "null"), (re, "k", "real")]:
        ax[k].hist(x, bins, histtype="step", color=cl, weights=np.full(len(x), 1 / len(x)), lw=0.8); ax[k].plot([], [], color=cl, label=nm)
    ax[k].set_yscale("log"); ax[k].set_xlabel(lab); ax[k].set_ylabel("fraction of anchors")
    if k == 0:
        ax[k].set_xscale("symlog", **symlog); t = [-1000, -10, 0, 10, 1000]
        ax[k].set_xticks(t); ax[k].set_xticklabels(["−10³", "−10", "0", "10", "10³"]); ax[k].minorticks_off()
    else: ax[k].set_xscale("log"); ax[k].set_xticks([1e-3, 1e-1, 1e1, 1e3])
    ax[k].legend(frameon=False, loc="lower center" if k == 0 else "lower right", handlelength=1.2)
for k, (a, b, lab) in enumerate([("pg", "null_pg", "cumulative pred_gap (nats)"), ("K", "null_K", "cumulative K_t (nats)")]):
    axx = ax[2 + k]
    for c in CLS:
        cv = lor[(c, a)]; xs = np.linspace(0, 1, len(cv)); st = max(1, len(cv) // 2000)
        axx.plot(xs[::st], cv[::st], color=COL[c], label=c)
        cv = lor[(c, b)]; xs = np.linspace(0, 1, len(cv)); axx.plot(xs[::st], cv[::st], color=GREY, lw=0.6, ls="--", label="null" if c == "hie" else None)
    axx.axvline(0.1, color="k", lw=0.4, ls=":"); axx.axhline(0, color="k", lw=0.4)
    axx.set_xlabel("anchor fraction, largest first"); axx.set_ylabel(lab)
ax[2].legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.55, 0.16), ncol=2, handlelength=1.2, columnspacing=0.8)
for a, s in zip(ax, "abcd"): letter(a, s)
save(fig, "fig2_local_te")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2), gridspec_kw=dict(wspace=0.4))
for k, (kc, pc, lab) in enumerate([("K", "PG", "real"), ("nK", "nPG", "UA-swap null")]):
    for c in CLS:
        r = rec[rec.cls == c]; ax[k].scatter(r[kc], r[pc], s=1.5, color=COL[c] if k == 0 else GREY, alpha=0.35, lw=0, rasterized=True)
    ax[k].set_xscale("log"); ax[k].set_yscale("symlog", **symlog); ax[k].set_xlabel(f"recording K ({lab}, nats)")
    ax[k].set_ylabel(f"recording pred_gap ({lab}, nats)")
    ax[k].text(0.03, 0.97, f"ρ = {co['all']['rho_real' if k == 0 else 'rho_null']:.2f}", transform=ax[k].transAxes, va="top")
ax[1].set_xlim(ax[0].get_xlim()); ax[1].set_ylim(ax[0].get_ylim())
b = sn["dPG_by_nwin"]; ks = list(b)
ax[2].errorbar(range(len(ks)), [b[k]["median"] for k in ks], yerr=np.abs(np.array([b[k]["ci"] for k in ks]).T - [b[k]["median"] for k in ks]),
               fmt="o", color="k", ms=3, capsize=2, lw=0.8)
ax[2].set_xticks(range(len(ks))); ax[2].set_xticklabels([f"{lab}\n{b[k]['n']}" for lab, k in zip(["2", "3-4", "5-7", "8-12"], ks)])
ax[2].set_xlabel("windows per recording (n recordings)"); ax[2].set_ylabel("median ΔPG (nats)"); ax[2].axhline(0, color="k", lw=0.4, ls=":")
for a, s in zip(ax, "abc"): letter(a, s)
save(fig, "fig3_k_vs_pg_partner")
print(json.dumps({k: R["recording_level"][k]["all"] for k in ["dPG", "dK"]}, indent=1))
