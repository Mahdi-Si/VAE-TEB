"""Population dataset for the paper evals of checkpoint 199: every recording of the minimal export, windows re-cut at a
chosen overlap, healthy optionally subsampled to the adverse count with its subgroup mix kept.

Step 1, re-cut (CPU). Per GUID, the stored 22-min segments that the export's pre-fill gate kept (kept_prefill) are
stitched onto one 4 Hz grid. Stored neighbours overlap by 2 min; inside an overlap a channel is taken from the segment
that has signal there, and the raw fields (fhr_pre, up_pre, fhr_repaired) must agree (> 1 % disagreeing samples drops
the GUID, logged). 5280-sample windows are cut every round(5280 * (1 - overlap) / 16) * 16 samples, anchored at the
end of the GUID's last stored segment and going back. A window is kept when every sample is covered (no window spans
a gap between stored segments: "overlap when possible"), it starts within --last-hours of delivery, its mean MIMO
weight is >= --min-weight (the export's gate), and at most --max-gap-fraction of its fhr_pre and of its up_pre lie in
straight runs (the stock builder's gate, same function).
  overlap 0.5    -> stride 2640 samples = 660 s; the decoded steps 134..269 (544 s) of neighbours leave 116 s gaps.
  overlap 0.5879 -> stride 2176 samples = 544 s; the decoded steps of neighbours tile the recording exactly.
Step 2, balance (--balance-healthy, default on). n_adv = acidosis + HIE GUIDs with >= 1 kept window. If healthy has
more, it is cut to n_adv by largest-remainder allocation over the four healthy subgroups (bg x cs) in their current
proportions; within a subgroup a seeded shuffle picks the GUIDs.
Step 3. The stock builder hdf5_dataset.minimal_to_split_hdf5.main: quality v5, everything in test/, no stats
(normalise checkpoint 199 with its training stats).

Outputs in --output-dir: minimal/<file> (re-cut, export format), selection.csv (one row per GUID: class, subgroup,
windows, chosen, reason), test/<subgroup>.hdf5, dataset_files.yaml, segments.csv, split_guids.csv.
Run from the repo root (a commit that has hdf5_dataset/minimal_to_split_hdf5.py, e.g. a2450c7f):
  python scripts/paper_vm/build_population.py --minimal-paths acidosis.hdf5 healthy.hdf5 hie.hdf5 \
      --output-dir tmp/dataset/pop_last12h_ov50_bal --last-hours 12 --overlap 0.5
"""
import argparse, logging, os, random, sys, time

sys.path.insert(0, os.getcwd())
import h5py
import numpy as np
import pandas as pd

from hdf5_dataset import minimal_to_split_hdf5 as mts

FS, L, W16 = 4, 5280, 16
SAMPLE = ("fhr", "up", "fhr_pre", "up_pre", "fhr_repaired")
RAW = ("fhr_pre", "up_pre", "fhr_repaired")
RECORD = ("class_label", "cs_label", "bg_label", "fhr_repair_exact", "fhr_raw_match")
CLASS = {1: "healthy", 2: "acidosis", 3: "hie"}
log = logging.getLogger("build_population")


def recut(f, meta, r, a, stride):
    """Kept windows of one GUID (rows r of file f, sorted by epoch): (dict of arrays or None, reason)."""
    lo, hi = int(r.min()), int(r.max()) + 1
    blk = {k: f[k][lo:hi] for k in SAMPLE + ("weight",)}
    ep = meta["epoch"][r].astype(np.float64)
    e0 = ep[0]
    n = int(round((ep[-1] - e0) * FS)) + L
    grid = {k: np.zeros(n, blk[k].dtype) for k in SAMPLE}
    wg = np.zeros(n // W16, np.float32)
    have = np.zeros(n, bool)
    for j, e in zip(r - lo, ep):
        s = int(round((e - e0) * FS))
        if s % W16:
            return None, "segment start off the 16-sample grid"
        ov = have[s:s + L]
        later = {c: ov & (grid[c + "_pre"][s:s + L] == 0) for c in ("fhr", "up")}
        for k in SAMPLE:
            seg, old = blk[k][j], grid[k][s:s + L]
            if k in RAW and ov.any() and ((ov & (old != 0) & (seg != 0) & (old != seg)).sum() > 0.01 * ov.sum()):
                return None, f"{k} disagrees inside a stored overlap"
            grid[k][s:s + L] = np.where(~ov | later["fhr" if k.startswith("fhr") else "up"], seg, old)
        wg[s // W16:(s + L) // W16] = np.maximum(wg[s // W16:(s + L) // W16], blk["weight"][j])
        have[s:s + L] = True
    starts = np.arange(n - L, -1, -stride)[::-1]
    gaps = np.concatenate([[0], np.cumsum(~have)])
    wep = e0 + starts / FS
    ok = ((gaps[starts + L] - gaps[starts]) == 0) & (wep >= -a.last_hours * 3600.0)
    ok &= np.array([wg[s // W16:(s + L) // W16].mean() >= a.min_weight for s in starts], bool)
    starts, wep = starts[ok], wep[ok]
    if not len(starts):
        return None, "no covered window in range"
    out = {k: np.stack([grid[k][s:s + L] for s in starts]) for k in SAMPLE}
    keep = (mts.gap_fraction(out["fhr_pre"]) <= a.max_gap_fraction) & (mts.gap_fraction(out["up_pre"]) <= a.max_gap_fraction)
    if not keep.any():
        return None, "every window fails the gap gate"
    starts, wep = starts[keep], wep[keep]
    out = {k: v[keep] for k, v in out.items()}
    out["weight"] = np.stack([wg[s // W16:(s + L) // W16] for s in starts])
    out["epoch"] = wep
    r0 = r[0]
    out["time_from_labor_onset"] = wep - (e0 - float(meta["time_from_labor_onset"][r0]))
    out["second_stage_onset"] = wep - (e0 - float(meta["second_stage_onset"][r0]))
    for k in RECORD:
        out[k] = np.full(len(starts), meta[k][r0])
    out["kept_prefill"] = np.ones(len(starts), np.uint8)
    out["kept_filled"] = np.full(len(starts), meta["kept_filled"][r].all(), np.uint8)
    out["guid"] = np.array([meta["guid"][r0]] * len(starts), dtype=object)
    return out, "ok"


def index_file(f):
    meta = {k: f[k][:] for k in ("epoch", "kept_prefill", "kept_filled", "time_from_labor_onset", "second_stage_onset") + RECORD}
    meta["guid"] = f["guid"].asstr()[:]
    rows = {}
    for i in np.flatnonzero(meta["kept_prefill"].astype(bool)):
        rows.setdefault(meta["guid"][i], []).append(i)
    return meta, {g: np.array(sorted(v, key=lambda i: meta["epoch"][i])) for g, v in rows.items()}


def append(d, out, src):
    for k, v in out.items():
        if k not in d:
            if k == "guid":
                d.create_dataset(k, data=v, maxshape=(None,), dtype=h5py.string_dtype(), chunks=True)
            else:
                d.create_dataset(k, data=v.astype(src[k].dtype), maxshape=(None,) + v.shape[1:], chunks=(1,) + v.shape[1:]
                                 if v.ndim > 1 else True, compression="gzip", shuffle=True)
        else:
            m = d[k].shape[0]
            d[k].resize(m + len(v), axis=0)
            d[k][m:] = v


def balance(sel, seed):
    ok = sel["n_windows"] > 0
    n_adv = int((ok & (sel["class"] != "healthy")).sum())
    h = sel[ok & (sel["class"] == "healthy")]
    chosen = set(sel.loc[ok, "tracing_guid"])
    if len(h) <= n_adv:
        log.info(f"balance: healthy {len(h)} <= adverse {n_adv}; nothing to cut")
        return chosen
    sizes = h.groupby("subgroup").size()
    exact = sizes * n_adv / sizes.sum()
    quota = np.floor(exact).astype(int)
    quota[(exact - quota).sort_values(ascending=False).index[:n_adv - quota.sum()]] += 1
    for sg, q in quota.items():
        order = sorted(h.loc[h["subgroup"] == sg, "tracing_guid"])
        random.Random(f"{seed}:{sg}").shuffle(order)
        chosen -= set(order[q:])
    log.info("balance: adverse %d, healthy cut %d -> %d: %s", n_adv, len(h), n_adv, quota.to_dict())
    return chosen


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--minimal-paths", nargs="+", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--last-hours", type=float, default=12.0)
    p.add_argument("--overlap", type=float, default=0.5, help="window overlap share in [0, 1); 0.5879 tiles the decoded steps")
    p.add_argument("--balance-healthy", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-gap-fraction", type=float, default=0.10)
    p.add_argument("--min-weight", type=float, default=0.90)
    p.add_argument("--quality", default="v5")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--recut-only", action="store_true", help="stop after writing minimal/ and selection.csv")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not 0 <= a.overlap < 1:
        p.error("--overlap must be in [0, 1)")
    stride = max(W16, int(round(L * (1 - a.overlap) / W16)) * W16)
    log.info(f"stride {stride} samples = {stride / FS:.0f} s (overlap {1 - stride / L:.3f})")
    os.makedirs(os.path.join(a.output_dir, "minimal"), exist_ok=True)
    srcs = [os.path.abspath(x) for x in a.minimal_paths]
    t0 = time.time()
    rows = []                                                     # pass 1: what survives, no samples kept
    for src in srcs:
        with h5py.File(src, "r") as f:
            meta, guids = index_file(f)
            for g, r in guids.items():
                out, why = recut(f, meta, r, a, stride)
                c, cs, bg = CLASS[int(meta["class_label"][r[0]])], int(meta["cs_label"][r[0]]), int(meta["bg_label"][r[0]])
                sg = f"{c}_{'cs' if cs else 'no_cs'}" if c != "healthy" else f"healthy_{'bg' if bg else 'no_bg'}_{'cs' if cs else 'no_cs'}"
                rows.append(dict(tracing_guid=g, file=os.path.basename(src), **{"class": c}, subgroup=sg,
                                 n_windows=0 if out is None else len(out["epoch"]), reason=why))
        log.info(f"pass 1 {os.path.basename(src)} done, {time.time() - t0:.0f} s")
    sel = pd.DataFrame(rows)
    chosen = balance(sel, a.seed) if a.balance_healthy else set(sel.loc[sel["n_windows"] > 0, "tracing_guid"])
    sel["chosen"] = sel["tracing_guid"].isin(chosen)
    sel.to_csv(os.path.join(a.output_dir, "selection.csv"), index=False)
    log.info("chosen GUIDs / windows per subgroup:\n" + sel[sel.chosen].groupby("subgroup")["n_windows"].agg(["count", "sum"]).to_string())
    paths = []                                                    # pass 2: write the chosen GUIDs
    for src in srcs:
        dst = os.path.join(os.path.abspath(a.output_dir), "minimal", os.path.basename(src))
        with h5py.File(src, "r") as f, h5py.File(dst, "w") as d:
            for k, v in f.attrs.items():
                d.attrs[k] = v
            d.attrs["recut_stride_samples"] = stride
            d.attrs["recut_note"] = "re-cut by scripts/paper_vm/build_population.py"
            meta, guids = index_file(f)
            for g, r in guids.items():
                if g in chosen:
                    out, _ = recut(f, meta, r, a, stride)
                    append(d, out, f)
            n = d["epoch"].shape[0] if "epoch" in d else 0
        log.info(f"pass 2 {os.path.basename(dst)}: {n} windows, {time.time() - t0:.0f} s")
        if n:
            paths.append(dst)
    if a.recut_only:
        return 0
    return mts.main(paths, a.output_dir, last_hours=a.last_hours, max_gap_fraction=a.max_gap_fraction, test_fraction=1.0,
                    seed=a.seed, quality=a.quality, device=a.device, trim_minutes=1.0, compute_stats=False,
                    leg_alignment="envelope", phase_operator="integer_harmonic_v1")


if __name__ == "__main__":
    sys.exit(main())
