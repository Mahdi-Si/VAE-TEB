"""Screen every GUID of the minimal export for delayed (late-type) and prolonged decelerations.

Per GUID: the stored pre-fill segments (gap = 0) are stitched over the last 12 h; contractions on UP and
decelerations on FHR come from the eval's own detectors (teb_vae/lag_attn_cfs/eval/events.py, gaps masked).
Each contraction (onset o, peak p, end e) is matched to the deceleration with the earliest nadir in
[o, e + 90 s]. For a matched pair: lag = nadir - UA peak (s), descent = nadir - decel onset (s),
duration = decel end - onset (s), depth (bpm, detector prominence).
  (v2) Contraction-locked response: r(tau) = 10-s mean FHR at UA peak + tau minus the median FHR of the 60 s
before contraction onset, tau in [-60, 180] s. Per contraction: drop = min r over tau in [0, 120] s and its
time. late: drop <= -15 bpm with time >= 20 s; early: drop <= -15 bpm with time < 20 s. Per GUID: the mean
response curve, its nadir (bpm) and nadir time. Prolonged: FHR >= 15 bpm below a 10-min rolling median
baseline for >= 120 s (interruptions < 10 s merged).
Writes guid_screen.csv. Run: python scripts/paper_vm/analyses/decel_screen.py --minimal-dir DIR --out guid_screen.csv [--limit N]
"""
import argparse, os, sys, time
sys.path.insert(0, os.getcwd())
import h5py, numpy as np, pandas as pd
from teb_vae.lag_attn_cfs.eval import events as ev

HERE = os.path.dirname(os.path.abspath(__file__))
FS, L, LAST_S = 4, 5280, 12 * 3600
p = argparse.ArgumentParser(); p.add_argument("--limit", type=int)
p.add_argument("--minimal-dir", default="tmp/dataset", help="acidosis/healthy/hie.hdf5 in the minimal-export format")
p.add_argument("--out", help="output csv; default: guid_screen*.csv beside this script")
p.add_argument("--guids", nargs="*", help="only these GUIDs; also save their contraction-locked curves")
args = p.parse_args()


def stitch(f, rows, epoch):
    sel = rows[epoch[rows] >= -LAST_S]
    if len(sel) == 0:
        return None
    e = epoch[sel].astype(float); e0 = e[0]
    n = int(round((e[-1] - e0) * FS)) + L
    fhr, up = np.zeros(n, np.float32), np.zeros(n, np.float32)
    a, b = sel[0], sel[-1] + 1
    F, U = f["fhr_pre"][a:b], f["up_pre"][a:b]
    for k, r in enumerate(sel):
        s = int(round((e[k] - e0) * FS))
        x, y = F[r - a], U[r - a]
        # union over overlaps: keep existing signal, fill where it is still 0
        fhr[s:s + L] = np.where(fhr[s:s + L] == 0, x, fhr[s:s + L])
        up[s:s + L] = np.where(up[s:s + L] == 0, y, up[s:s + L])
    return fhr, up, e0


def rolling_baseline(fhr, valid):
    """10-min centred rolling median of valid FHR, on a 1 Hz grid, back to 4 Hz."""
    x = np.where(valid, fhr, np.nan).reshape(-1, FS) if len(fhr) % FS == 0 else np.where(valid, fhr, np.nan)[: len(fhr) // FS * FS].reshape(-1, FS)
    with np.errstate(all="ignore"):
        import warnings; warnings.simplefilter("ignore")
        x1 = np.nanmean(x, 1) if x.size else x
    base = pd.Series(x1).rolling(600, center=True, min_periods=120).median().to_numpy()
    out = np.repeat(base, FS)
    return np.pad(out, (0, len(fhr) - len(out)), constant_values=np.nan)


def runs(mask):
    e = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return np.flatnonzero(e == 1), np.flatnonzero(e == -1)


LAST, CURVES = {}, {}


def score(fhr, up):
    vf, vu = fhr > 0, up > 0
    c = ev.detect_contractions(up, fs=FS, valid=vu)
    nc = len(c["peak_raw"])
    tau = np.arange(-60 * FS, 180 * FS + 1)
    R, drops, tmins = [], [], []
    sm = pd.Series(np.where(vf, fhr, np.nan)).rolling(40, center=True, min_periods=20).mean().to_numpy()  # 10 s
    for o, pk in zip(c["onset_raw"], c["peak_raw"]):
        b0 = max(0, o - 60 * FS)
        pre = fhr[b0:o][vf[b0:o]]
        if len(pre) < 30 * FS or pk + tau[-1] >= len(fhr) or pk + tau[0] < 0:
            continue
        r = sm[pk + tau] - np.median(pre)
        if np.isnan(r[tau >= 0][: 120 * FS]).mean() > 0.2:
            continue
        R.append(r)
        w = r[(tau >= 0) & (tau <= 120 * FS)]
        j = np.nanargmin(w); drops.append(w[j]); tmins.append(j / FS)
    R, drops, tmins = np.array(R), np.array(drops), np.array(tmins)
    LAST.update(tau=tau / FS, R=R, drops=drops, tmins=tmins)
    late = (drops <= -15) & (tmins >= 20)
    early = (drops <= -15) & (tmins < 20)
    mean_r = np.nanmean(R, 0) if len(R) else np.full(len(tau), np.nan)
    pos = tau >= 0
    jn = np.nanargmin(mean_r[pos]) if len(R) else 0
    base = rolling_baseline(fhr, vf)
    below = vf & (fhr < base - 15)
    st, en = runs(below)
    # merge interruptions shorter than 10 s
    keep_s, keep_e = [], []
    for s0, e0 in zip(st, en):
        if keep_e and s0 - keep_e[-1] < 10 * FS:
            keep_e[-1] = e0
        else:
            keep_s.append(s0); keep_e.append(e0)
    durs = (np.array(keep_e) - np.array(keep_s)) / FS if keep_s else np.zeros(0)
    hours = len(fhr) / FS / 3600
    return dict(hours=hours, fhr_valid=vf.mean(), up_valid=vu.mean(), n_contr=nc, contr_per_h=nc / hours,
                n_scored=len(R), late_frac=late.mean() if len(R) else np.nan,
                early_frac=early.mean() if len(R) else np.nan,
                median_drop_bpm=float(np.median(drops)) if len(R) else np.nan,
                median_tmin_late_s=float(np.median(tmins[late])) if late.any() else np.nan,
                mean_resp_nadir_bpm=float(mean_r[pos][jn]) if len(R) else np.nan,
                mean_resp_nadir_s=float(jn / FS) if len(R) else np.nan,
                mean_resp_at_peak_bpm=float(mean_r[tau == 0][0]) if len(R) else np.nan,
                n_prolonged=int((durs >= 120).sum()), max_below15_s=float(durs.max()) if len(durs) else 0.0,
                min_below15_s_total=float(durs[durs >= 120].sum() / 60) if len(durs) else 0.0,
                fhr_median=float(np.median(fhr[vf])) if vf.any() else np.nan)


rows_out, t0, done = [], time.time(), 0
for cls in ("acidosis", "healthy", "hie"):
    path = f"{args.minimal_dir}/{cls}.hdf5"
    with h5py.File(path, "r") as f:
        g = f["guid"].asstr()[:]; epoch = f["epoch"][:]
        cl, cs, bg = f["class_label"][:], f["cs_label"][:], f["bg_label"][:]
        cuts = np.flatnonzero(np.r_[True, g[1:] != g[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            if args.guids and g[a] not in args.guids:
                continue
            rows = np.arange(a, b)
            st = stitch(f, rows, epoch)
            if st is None:
                continue
            fhr, up, e0 = st
            try:
                s = score(fhr, up)
            except Exception as err:  # noqa: BLE001 - one GUID is not worth the screen
                s = dict(error=f"{type(err).__name__}: {err}")
            if args.guids:
                CURVES[g[a]] = dict(LAST)
            rows_out.append(dict(guid=g[a], file=cls, class_label=int(cl[a]), cs=int(cs[a]), bg=int(bg[a]),
                                 start_h=e0 / 3600, **s))
            done += 1
            if done % 500 == 0:
                print(f"{done} GUIDs, {time.time() - t0:.0f} s", flush=True)
            if args.limit and done >= args.limit:
                break
    if args.limit and done >= args.limit:
        break
df = pd.DataFrame(rows_out)
out = args.out or os.path.join(HERE, "guid_screen_test.csv" if args.limit else "guid_screen_selected.csv" if args.guids else "guid_screen.csv")
if args.guids:
    np.savez(os.path.join(HERE, "curves_selected.npz"), **{f"{k}__{n}": v for k, c in CURVES.items() for n, v in c.items()})
df.to_csv(out, index=False)
print("wrote", out, len(df), "GUIDs in", f"{time.time() - t0:.0f} s")
