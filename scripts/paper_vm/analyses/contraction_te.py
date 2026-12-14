"""contraction_te: is UA->FHR information transfer concentrated around contractions, when, and does it track the
deceleration phenotype?

Contractions: the repo detector teb_vae/lag_attn_cfs/eval/events.detect_contractions, run once per recording on the
de-normalised per-anchor UA (raw = ua*std+mean of 'up' in the training stats), linearly upsampled from 4-s anchors to
4 Hz; the recording's windows are concatenated with 60-s invalid separators, so sigma (prominence 0.5 sigma) is
recording-level as in the decel screen, and any event whose onset/end walk reaches a separator is dropped.
Anchors whose raw UA is ~0 (stored gap) are invalid. Events used for locking: peak >= 60 s after the window's first
decoded anchor and >= 120 s before its last. Unit = recording; recordings with n_win == 1 are excluded throughout.
Usage: python scripts/paper_vm/analyses/contraction_te.py --dump DUMP --out OUT [--screen CSV] [--stats HDF5]
"""
import argparse, json, os, sys
import h5py, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, os.getcwd())
from teb_vae.lag_attn_cfs.eval.events import detect_contractions

p = argparse.ArgumentParser(); p.add_argument("--dump", required=True); p.add_argument("--out", required=True)
p.add_argument("--screen", default="tmp/guid_studies/00_screens/decel_screen_last12h/guid_screen.csv")
p.add_argument("--stats", default="tmp/server_stats_2026-11-18/server_stats_2026-11-18.hdf5")
a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
plt.rcParams.update({"font.size": 7, "axes.linewidth": 0.5, "lines.linewidth": 0.8, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "legend.frameon": False, "pdf.fonttype": 42})
CLS = ["healthy", "acidosis", "hie"]; COL = {"healthy": "#0072B2", "acidosis": "#D55E00", "hie": "#009E73"}; GREY = "#7F7F7F"
NA, UP, SEP = 136, 16, 240           # anchors/window, 4-Hz samples per anchor, separator samples (60 s)
PRE, POST = 15, 30                   # locking window in anchors: -60 .. +120 s
OFF = np.arange(-PRE, POST + 1); TS = 4 * OFF   # seconds rel. UA peak
BURST = np.abs(OFF) <= 4             # +-16 s around the peak
INTER_LO, INTER_HI, INTER_D = 30, NA - 1 - 30, 30   # inter anchors: +-120 s inside span, >120 s from any peak

# ---------------------------------------------------------------- load
w = pd.read_parquet(f"{a.dump}/windows.parquet"); z = np.load(f"{a.dump}/arrays.npz")
keep = (w.n_win > 1).to_numpy(); w = w[keep].reset_index(drop=True)
V = {k: z[k][keep].astype(float) for k in ("ua", "fhr", "K_t", "null_K_t", "pred_gap", "null_pred_gap", "event_gate")}
V["eff"] = V["pred_gap"] - V["null_pred_gap"]; V["dK"] = V["K_t"] - V["null_K_t"]
with h5py.File(a.stats, "r") as f:
    um, us, fm, fsd = (float(f[k][s][()]) for k in ("up", "fhr") for s in ("mean", "std"))
raw = V["ua"] * us + um; V["ua_raw"] = raw; V["fhr_bpm"] = V["fhr"] * fsd + fm
valid = raw > 0.5
w["cls"] = w.subgroup.str.split("_").str[0]
code, guids = pd.factorize(w.guid); G = len(guids)
rec = w.groupby(code).agg(guid=("guid", "first"), cls=("cls", "first"), cs=("cs_label", "first")).reindex(range(G))
gcls = rec.cls.to_numpy()

# ---------------------------------------------------------------- detection, one concatenated trace per recording
x4 = np.arange(NA * UP); xc = UP * np.arange(NA) + (UP - 1) / 2
peaks_w, peaks_i = [], []           # every detected peak (window row, anchor index)
for g, rows in pd.Series(np.arange(len(w))).groupby(code):
    rows = rows.to_numpy()[np.argsort(w.epoch.to_numpy()[rows])]
    seg = NA * UP + SEP
    tr = np.zeros(len(rows) * seg - SEP); vv = np.zeros(tr.size, bool)
    for k, r in enumerate(rows):
        tr[k * seg:k * seg + NA * UP] = np.interp(x4, xc, raw[r]); vv[k * seg:k * seg + NA * UP] = np.repeat(valid[r], UP)
    pk = detect_contractions(tr, fs=4.0, valid=vv)["peak_raw"]
    k, o = pk // seg, pk % seg
    assert (o < NA * UP).all()
    peaks_w.append(rows[k]); peaks_i.append(np.clip(np.round((o - (UP - 1) / 2) / UP).astype(int), 0, NA - 1))
peaks_w, peaks_i = np.concatenate(peaks_w), np.concatenate(peaks_i)
lock = (peaks_i >= PRE) & (peaks_i <= NA - 1 - POST)
ew, ei = peaks_w[lock], peaks_i[lock]; eg = code[ew]
n_events = np.bincount(eg, minlength=G)
rate = np.bincount(code[peaks_w], minlength=G) / (np.bincount(code, minlength=G) * NA * 4 / 3600)   # peaks / decoded h

# ---------------------------------------------------------------- event-locked per-recording curves
cols = ei[:, None] + OFF[None, :]
def rec_mean(M):  # (E, L) event rows -> (G, L) per-recording nanmean (NaN where none)
    s = np.zeros((G, M.shape[1])); c = np.zeros_like(s); ok = np.isfinite(M)
    np.add.at(s, eg, np.where(ok, M, 0)); np.add.at(c, eg, ok); return np.where(c > 0, s / np.maximum(c, 1), np.nan)
VARS = ["ua_raw", "fhr_bpm", "K_t", "null_K_t", "pred_gap", "null_pred_gap", "eff", "dK", "event_gate"]
C = {k: rec_mean(V[k][ew[:, None], cols]) for k in VARS}
has = n_events > 0

# peri / inter anchors per window
peri = np.zeros((len(w), NA), bool); np.add.at(peri, (np.repeat(ew, len(OFF)), cols.ravel()), True)
near = np.zeros((len(w), NA), bool)
for d in range(-INTER_D, INTER_D + 1):
    ii = peaks_i + d; m = (ii >= 0) & (ii < NA); near[peaks_w[m], ii[m]] = True
inter = ~near; inter[:, :INTER_LO] = False; inter[:, INTER_HI + 1:] = False
def rec_anchor_mean(X, M):
    ok = M & np.isfinite(X); s = np.zeros(G); c = np.zeros(G)
    np.add.at(s, code, np.where(ok, X, 0).sum(1)); np.add.at(c, code, ok.sum(1)); return np.where(c > 0, s / np.maximum(c, 1), np.nan)
R = pd.DataFrame({"guid": rec.guid, "cls": gcls, "cs": rec.cs, "n_events": n_events, "rate_per_h": rate,
                  "eff_peri": rec_anchor_mean(V["eff"], peri), "eff_inter": rec_anchor_mean(V["eff"], inter),
                  "dK_peri": rec_anchor_mean(V["dK"], peri), "dK_inter": rec_anchor_mean(V["dK"], inter),
                  "eff_all": rec_anchor_mean(V["eff"], np.ones_like(peri)), "dK_all": rec_anchor_mean(V["dK"], np.ones_like(peri)),
                  "eff_burst": np.nanmean(C["eff"][:, BURST], 1), "dK_burst": np.nanmean(C["dK"][:, BURST], 1),
                  "K_burst": np.nanmean(C["K_t"][:, BURST], 1), "nullK_burst": np.nanmean(C["null_K_t"][:, BURST], 1)})


# ---------------------------------------------------------------- stats helpers
def boot_med(X, B=2000, seed=0, chunk=50):
    X = np.atleast_2d(np.asarray(X, float).T).T; rng = np.random.default_rng(seed); out = []
    med = np.median if np.isfinite(X).all() else np.nanmedian
    for s in range(0, B, chunk):
        idx = rng.integers(0, len(X), (min(chunk, B - s), len(X))); out.append(med(X[idx], 1))
    out = np.concatenate(out); lo, hi = np.percentile(out, [2.5, 97.5], 0)
    return np.nanmedian(X, 0), lo, hi, out


def mc(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]; m, lo, hi, _ = boot_med(x[:, None])
    return {"median": float(m[0]), "ci": [float(lo[0]), float(hi[0])], "n": int(len(x))}


def wil(d):
    d = np.asarray(d, float); d = d[np.isfinite(d) & (d != 0)]; r = stats.rankdata(np.abs(d))
    wp, wm = r[d > 0].sum(), r[d < 0].sum()
    return {"p": float(stats.wilcoxon(d).pvalue), "rank_biserial": float((wp - wm) / (wp + wm)), "n": int(len(d))}


def mwu(x, y):
    x, y = (np.asarray(v, float)[np.isfinite(v)] for v in (x, y)); u = stats.mannwhitneyu(x, y)
    return {"p": float(u.pvalue), "cliffs_delta": float(2 * u.statistic / (len(x) * len(y)) - 1), "n": [len(x), len(y)]}


def spear(x, y):
    m = np.isfinite(x) & np.isfinite(y); r = stats.spearmanr(x[m], y[m])
    return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(m.sum())}


def pspear(x, y, c):  # partial Spearman: rank-residualise on c
    m = np.isfinite(x) & np.isfinite(y) & np.isfinite(c); rx, ry, rc = (stats.rankdata(v[m]) for v in (x, y, c))
    res = lambda v: v - np.polyval(np.polyfit(rc, v, 1), rc)  # noqa: E731
    r = stats.pearsonr(res(rx), res(ry)); return {"rho": float(r.statistic), "p": float(r.pvalue), "n": int(m.sum())}


def holm(d):  # in-place p_holm over a flat dict of {name: {"p": ..}}
    for v, q in zip(d.values(), multipletests([v["p"] for v in d.values()], method="holm")[1]): v["p_holm"] = float(q)
    return d


GRP = {c: (gcls == c) & has for c in CLS}; GRP["pooled"] = has
res = {"n_recordings_multiwindow": G, "n_single_window_excluded": int((~keep).sum()), "n_windows": int(len(w)),
       "n_peaks_detected": int(len(peaks_w)), "n_events_locked": int(len(ew)),
       "n_recordings_with_events": {k: int(v.sum()) for k, v in GRP.items()},
       "events_per_recording": {c: mc(n_events[GRP[c]]) for c in GRP}, "rate_per_decoded_h": {c: mc(rate[gcls == c]) for c in CLS}}

# ---------------------------------------------------------------- 2. curves, latencies, peri vs inter
curves, lat = {}, {}
for gname, m in GRP.items():
    curves[gname] = {}; lat[gname] = {}
    for k in VARS:
        med, lo, hi, bs = boot_med(C[k][m]); curves[gname][k] = (med, lo, hi)
        if k in ("K_t", "null_K_t", "eff", "dK", "pred_gap", "event_gate"):
            am = TS[np.argmax(bs, 1)]
            lat[gname][k] = {"peak_s": int(TS[np.nanargmax(med)]), "ci_s": [float(np.percentile(am, 2.5)), float(np.percentile(am, 97.5))],
                             "peak_value": float(np.nanmax(med)), "value_at_-60s": float(med[0]), "n": int(m.sum())}
    am = TS[np.argmin(boot_med(C["fhr_bpm"][m])[3], 1)]
    lat[gname]["fhr_nadir"] = {"nadir_s": int(TS[np.nanargmin(curves[gname]["fhr_bpm"][0])]),
                               "ci_s": [float(np.percentile(am, 2.5)), float(np.percentile(am, 97.5))],
                               "depth_bpm_vs_-60s": float(np.nanmin(curves[gname]["fhr_bpm"][0]) - curves[gname]["fhr_bpm"][0][0])}
res["latency_rel_UA_peak"] = lat
pi = {}
for gname in GRP:
    m = (gcls == gname) if gname != "pooled" else np.ones(G, bool)
    for q in ("eff", "dK"):
        both = m & np.isfinite(R[f"{q}_peri"]) & np.isfinite(R[f"{q}_inter"])
        P, I = R[f"{q}_peri"][both].to_numpy(), R[f"{q}_inter"][both].to_numpy()
        _, _, _, bp = boot_med(P[:, None]); _, _, _, bi = boot_med(I[:, None])
        rat = bp[:, 0] / bi[:, 0]
        pi[f"{gname}_{q}"] = {"peri": mc(P), "inter": mc(I), "diff": mc(P - I), "wilcoxon_peri_vs_inter": wil(P - I),
                              "ratio_of_medians": float(np.median(P) / np.median(I)),
                              "ratio_ci": [float(np.percentile(rat, 2.5)), float(np.percentile(rat, 97.5))]}
res["peri_vs_inter"] = pi
res["peri_vs_inter_holm"] = {k: v["p_holm"] for k, v in holm({k: dict(p=v["wilcoxon_peri_vs_inter"]["p"]) for k, v in pi.items()}).items()}
res["burst_by_class"] = {q: {c: mc(R[q][GRP[c]]) for c in GRP} for q in ("eff_burst", "dK_burst", "K_burst", "nullK_burst", "eff_peri", "dK_peri")}
res["burst_vs_zero"] = {f"{c}_{q}": wil(R[q][GRP[c]]) for c in GRP for q in ("eff_burst", "dK_burst")}
res["class_contrasts"] = {q: {f"{x}_vs_{y}": mwu(R[q][GRP[x]], R[q][GRP[y]]) for x, y in (("acidosis", "healthy"), ("hie", "healthy"))}
                          for q in ("eff_peri", "eff_burst", "dK_burst")}

# ---------------------------------------------------------------- 3. deceleration phenotype
S = pd.read_csv(a.screen)[["guid", "late_frac", "mean_resp_nadir_bpm", "n_prolonged", "contr_per_h", "n_scored"]]
R = R.merge(S, on="guid", how="left"); res["n_merged_screen"] = int(R.late_frac.notna().sum())
ph = {}
for gname in GRP:
    m = (R.cls == gname).to_numpy() if gname != "pooled" else np.ones(len(R), bool)
    for q in ("eff_peri", "eff_burst", "dK_burst"):
        for t in ("late_frac", "mean_resp_nadir_bpm", "n_prolonged"):
            ph[f"{gname}|{q}|{t}"] = spear(R[q].to_numpy()[m], R[t].to_numpy()[m])
res["phenotype_spearman"] = holm(ph)
cut = R.late_frac.quantile([1 / 3, 2 / 3]).to_numpy(); res["late_frac_tertile_cuts"] = cut.tolist()
R["tert"] = np.where(R.late_frac.isna(), np.nan, np.digitize(R.late_frac, cut))
tt = {}
for gname in GRP:
    m = ((R.cls == gname) if gname != "pooled" else R.cls.notna()) & R.tert.notna()
    for q in ("eff_peri", "eff_burst", "dK_burst"):
        grp = [R[q][m & (R.tert == k)].dropna().to_numpy() for k in range(3)]
        tt[f"{gname}|{q}"] = {"T1_T2_T3": [mc(g_) for g_ in grp], "kruskal_p": float(stats.kruskal(*grp).pvalue),
                              "T3_vs_T1": mwu(grp[2], grp[0])}
res["late_frac_tertiles"] = tt
# timing by tertile (pooled) and specificity checks
R["nll_base"] = w.groupby(code).nll_base_mean.mean().reindex(range(G)).to_numpy()
tcurves, tlat = {}, {}
for k in range(3):
    m = has & (R.tert == k).to_numpy(); tcurves[k] = {}
    for q in ("eff", "dK", "fhr_bpm", "ua_raw"):
        med, lo, hi, bs = boot_med(C[q][m]); tcurves[k][q] = (med, lo, hi)
        f_ = np.argmin if q == "fhr_bpm" else np.argmax; am = TS[f_(bs, 1)]
        tlat[f"T{k + 1}|{q}"] = {"extremum_s": int(TS[f_(med)]), "ci_s": [float(np.percentile(am, 2.5)), float(np.percentile(am, 97.5))],
                                 "extremum_value": float(med[f_(med)]), "value_at_-60s": float(med[0]), "n": int(m.sum())}
res["tertile_locked_timing_pooled"] = tlat
lf, d_pi = R.late_frac.to_numpy(), (R.eff_peri - R.eff_inter).to_numpy()
res["specificity_checks_pooled"] = {"eff_inter~late_frac": spear(R.eff_inter.to_numpy(), lf),
                                    "eff_peri_minus_inter~late_frac": spear(d_pi, lf),
                                    "dK_peri_minus_inter~late_frac": spear((R.dK_peri - R.dK_inter).to_numpy(), lf),
                                    "nullK_burst~late_frac": spear(R.nullK_burst.to_numpy(), lf),
                                    "eff_peri~late_frac|nll_base": pspear(R.eff_peri.to_numpy(), lf, R.nll_base.to_numpy()),
                                    "nll_base~late_frac": spear(R.nll_base.to_numpy(), lf)}
res["late_frac_tertiles_holm"] = {k: v["p_holm"] for k, v in holm({k: dict(p=v["T3_vs_T1"]["p"]) for k, v in tt.items()}).items()}
# 4. rate confound
rc = {}
for gname in GRP:
    m = (R.cls == gname).to_numpy() if gname != "pooled" else np.ones(len(R), bool)
    for q in ("eff_all", "dK_all", "eff_peri", "eff_burst"):
        rc[f"{gname}|rate~{q}"] = spear(R.rate_per_h.to_numpy()[m], R[q].to_numpy()[m])
    rc[f"{gname}|rate~late_frac"] = spear(R.rate_per_h.to_numpy()[m], R.late_frac.to_numpy()[m])
    for q in ("eff_peri", "eff_burst"):
        rc[f"{gname}|{q}~late_frac|rate"] = pspear(R[q].to_numpy()[m], R.late_frac.to_numpy()[m], R.rate_per_h.to_numpy()[m])
res["rate_confound"] = rc
res["rate_vs_screen_rate"] = spear(R.rate_per_h.to_numpy(), R.contr_per_h.to_numpy())
R.to_csv(f"{a.out}/per_recording.csv", index=False)
np.savez_compressed(f"{a.out}/curves.npz", t_s=TS, **{f"{g}__{k}": np.stack(v) for g in curves for k, v in curves[g].items()})
json.dump(res, open(f"{a.out}/results.json", "w"), indent=1, default=float)


# ---------------------------------------------------------------- figures
def band(ax, g, k, col, ls="-", lab=None):
    med, lo, hi = curves[g][k]; ax.fill_between(TS, lo, hi, color=col, alpha=0.2, lw=0); ax.plot(TS, med, ls, color=col, label=lab)


def fin(ax, yl=None, xl=True, letter=None):
    ax.axvline(0, color="k", lw=0.4, ls=":"); ax.set_xlim(TS[0], TS[-1]); ax.spines[["top", "right"]].set_visible(False)
    if yl: ax.set_ylabel(yl)
    if xl: ax.set_xlabel("time from UA peak (s)")
    if letter: ax.text(-0.22, 1.02, letter, transform=ax.transAxes, fontweight="bold", fontsize=8)


def save(fig, name):
    fig.tight_layout(pad=0.3)
    for e in ("pdf", "png"): fig.savefig(f"{a.out}/{name}.{e}", dpi=300)
    plt.close(fig)


fig, ax = plt.subplots(3, 3, figsize=(7.2, 5.0), sharex=True)
for j, c in enumerate(CLS):
    band(ax[0, j], c, "ua_raw", COL[c]); band(ax[1, j], c, "fhr_bpm", COL[c])
    band(ax[2, j], c, "K_t", COL[c], lab="real UA"); band(ax[2, j], c, "null_K_t", GREY, "--", "UA-swap null")
    for i, (yl, k) in enumerate((("UA (raw units)", 0), ("FHR (bpm)", 1), ("$K_t$ (nats)", 2))):
        fin(ax[i, j], yl if j == 0 else None, i == 2, "abcdefghi"[3 * i + j])
    ax[0, j].text(0.98, 0.95, f"{c} (n={GRP[c].sum()})", transform=ax[0, j].transAxes, ha="right", va="top", color=COL[c])
ax[2, 0].legend(loc="upper left", fontsize=6); save(fig, "fig_a_locked_ua_fhr_K")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.2))
for c in CLS:
    band(ax[0], c, "eff", COL[c], lab=f"{c} (n={GRP[c].sum()})"); band(ax[1], c, "dK", COL[c])
    band(ax[2], c, "pred_gap", COL[c]); band(ax[2], c, "null_pred_gap", GREY, "--")
for i, yl in enumerate(("effective TE (nats)", "$K_t$ real−null (nats)", "pred_gap (nats)")):
    fin(ax[i], yl, True, "abc"[i]); ax[i].axhline(0, color="k", lw=0.3)
ax[0].legend(fontsize=6, loc="upper right"); ax[2].text(0.98, 0.95, "solid: real UA\ndashed: UA-swap null", transform=ax[2].transAxes, ha="right", va="top", fontsize=6)
save(fig, "fig_b_locked_effective_te")

fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.3))
for i, q in enumerate(("eff", "dK")):
    for j, c in enumerate(CLS):
        both = (gcls == c) & np.isfinite(R[f"{q}_peri"]) & np.isfinite(R[f"{q}_inter"])
        for s, kind in enumerate(("peri", "inter")):
            d = pi[f"{c}_{q}"][kind]; xpos = j * 3 + s
            ax[i].boxplot(R[f"{q}_{kind}"][both], positions=[xpos], widths=0.6, showfliers=False,
                          medianprops=dict(color=COL[c] if kind == "peri" else GREY), boxprops=dict(lw=0.5),
                          whiskerprops=dict(lw=0.5), capprops=dict(lw=0.5))
            ax[i].errorbar(xpos, d["median"], yerr=[[d["median"] - d["ci"][0]], [d["ci"][1] - d["median"]]], fmt="o", ms=2,
                           color=COL[c] if kind == "peri" else GREY, lw=0.8)
    ax[i].set_xticks([0, 1, 3, 4, 6, 7]); ax[i].set_xticklabels(["peri", "inter"] * 3)
    for j, c in enumerate(CLS):
        ax[i].text(j * 3 + 0.5, 1.0, c, transform=ax[i].get_xaxis_transform(), ha="center", va="bottom", color=COL[c])
    ax[i].axhline(0, color="k", lw=0.3); ax[i].spines[["top", "right"]].set_visible(False)
    ax[i].set_ylabel(("effective TE (nats/anchor)", "$K_t$ real−null (nats)")[i])
    ax[i].text(-0.15, 1.04, "ab"[i], transform=ax[i].transAxes, fontweight="bold", fontsize=8)
save(fig, "fig_c_peri_vs_inter")

fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})
yv = R.eff_peri.to_numpy(); lo_, hi_ = np.nanpercentile(yv, [1, 99])
for c in CLS:
    m = (R.cls == c).to_numpy()
    ax[0].scatter(R.late_frac[m], yv[m], s=1.5, color=COL[c], alpha=0.35, lw=0, label=f"{c} (rho={ph[f'{c}|eff_peri|late_frac']['rho']:.2f})")
ax[0].set_ylim(lo_, hi_); ax[0].set_xlabel("late-deceleration fraction (screen, last 12 h)"); ax[0].set_ylabel("peri-contraction eff. TE (nats)")
ax[0].axhline(0, color="k", lw=0.3); ax[0].legend(fontsize=6, markerscale=4)
for j, c in enumerate(CLS):
    d = tt[f"{c}|eff_peri"]["T1_T2_T3"]
    ax[1].errorbar(np.arange(3) + (j - 1) * 0.15, [x["median"] for x in d], yerr=np.array([[x["median"] - x["ci"][0], x["ci"][1] - x["median"]] for x in d]).T,
                   fmt="o-", ms=2.5, color=COL[c], lw=0.8, label=c)
ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"T1\n<{cut[0]:.2f}", f"T2", f"T3\n>{cut[1]:.2f}"]); ax[1].set_xlabel("late_frac tertile")
ax[1].set_ylabel("median peri eff. TE (nats)")
for k, cc in zip(range(3), ("#BBBBBB", "#777777", "#000000")):
    med, lo, hi = tcurves[k]["eff"]; ax[2].fill_between(TS, lo, hi, color=cc, alpha=0.2, lw=0)
    ax[2].plot(TS, med, color=cc, label=f"T{k + 1} (n={tlat[f'T{k + 1}|eff']['n']})")
ax[2].legend(fontsize=6); fin(ax[2], "effective TE (nats)", True); ax[2].axhline(0, color="k", lw=0.3)
for i in range(3):
    ax[i].spines[["top", "right"]].set_visible(False); ax[i].text((-0.17, -0.25, -0.25)[i], 1.02, "abc"[i], transform=ax[i].transAxes, fontweight="bold", fontsize=8)
save(fig, "fig_d_effective_te_vs_late_frac")
print(json.dumps({k: res[k] for k in ("n_recordings_multiwindow", "n_events_locked", "n_recordings_with_events")}, default=float))
