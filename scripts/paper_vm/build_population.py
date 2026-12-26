r"""Population dataset for the paper evals of checkpoint 199: every recording of the minimal export,
windows re-cut at a chosen overlap, healthy optionally subsampled to the adverse count with its
subgroup mix kept.

Step 1, re-cut (CPU, parallelised across workers). Per GUID, the stored 22-min segments that the
export's pre-fill gate kept (``kept_prefill``) are stitched onto one 4 Hz grid. Stored neighbours
overlap by 2 min; inside an overlap a channel is taken from the segment that has signal there,
and the raw fields (``fhr_pre``, ``up_pre``, ``fhr_repaired``) must agree ($> 1\,\%$ disagreeing
samples drops the GUID, logged). 5280-sample windows are cut every
$\operatorname{round}(5280 (1 - \text{overlap}) / 16) \times 16$ samples, anchored at the end of
the GUID's last stored segment and going back.

Step 2, balance (``--balance-healthy``, default on). $n_{\mathrm{adv}}$ = acidosis + HIE GUIDs
with $\ge 1$ kept window. If healthy has more, it is cut to $n_{\mathrm{adv}}$ by
largest-remainder allocation over the four healthy subgroups in their current proportions.

Step 3. The stock builder ``hdf5_dataset.minimal_to_split_hdf5.main``: quality v5, everything in
``test/``, no stats (normalise checkpoint 199 with its training stats), with GPU causal
scattering overlapped with background CPU compaction.

Outputs in ``--output-dir``: ``minimal/<file>``, ``selection.csv``, ``test/<subgroup>.hdf5``,
``dataset_files.yaml``, ``segments.csv``, ``split_guids.csv``.

Run from the repo root:
  python scripts/paper_vm/build_population.py --minimal-paths acidosis.hdf5 healthy.hdf5 hie.hdf5 \
      --output-dir tmp/dataset/pop_last12h_ov50_bal --last-hours 12 --overlap 0.5
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _compression_kwargs(compression: str) -> Dict[str, Any]:
    """Return ``h5py.create_dataset`` compression kwargs for ``compression``."""
    if compression == "none":
        return {}
    if compression == "lzf":
        return {"compression": "lzf", "shuffle": True}
    return {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def recut(f, meta, r, a, stride: int):
    """Kept windows of one GUID (rows ``r`` of file ``f``, sorted by epoch): ``(dict or None, reason)``."""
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
    """Index kept-prefill rows per GUID sorted by epoch from an open minimal HDF5 file."""
    meta = {k: f[k][:] for k in ("epoch", "kept_prefill", "kept_filled", "time_from_labor_onset", "second_stage_onset") + RECORD}
    meta["guid"] = f["guid"].asstr()[:]
    rows: Dict[str, List[int]] = {}
    for i in np.flatnonzero(meta["kept_prefill"].astype(bool)):
        rows.setdefault(meta["guid"][i], []).append(int(i))
    return meta, {g: np.array(sorted(v, key=lambda i: meta["epoch"][i])) for g, v in rows.items()}


def _scan_guid_chunk(
    args: Tuple[str, List[str], Dict[str, Any], int]
) -> List[Dict[str, Any]]:
    """Worker: run pass-1 ``recut`` over a chunk of GUIDs from one minimal HDF5 file."""
    src, guid_chunk, params, stride = args
    a = SimpleNamespace(**params)
    basename = os.path.basename(src)
    out_rows: List[Dict[str, Any]] = []
    with h5py.File(src, "r") as f:
        meta, guids = index_file(f)
        for g in guid_chunk:
            r = guids[g]
            out, why = recut(f, meta, r, a, stride)
            c = CLASS[int(meta["class_label"][r[0]])]
            cs = int(meta["cs_label"][r[0]])
            bg = int(meta["bg_label"][r[0]])
            sg = (
                f"{c}_{'cs' if cs else 'no_cs'}"
                if c != "healthy"
                else f"healthy_{'bg' if bg else 'no_bg'}_{'cs' if cs else 'no_cs'}"
            )
            out_rows.append(
                dict(
                    tracing_guid=g,
                    file=basename,
                    **{"class": c},
                    subgroup=sg,
                    n_windows=0 if out is None else len(out["epoch"]),
                    reason=why,
                )
            )
    return out_rows


def _write_minimal_file(
    args: Tuple[str, str, Sequence[str], int, Dict[str, Any], int, str]
) -> Tuple[str, int]:
    """Worker: write one pre-allocated re-cut minimal HDF5 file for all chosen GUIDs."""
    src, dst, chosen_guids, total_windows, params, stride, compression = args
    a = SimpleNamespace(**params)
    ckw = _compression_kwargs(compression)
    chosen_set = set(chosen_guids)
    if total_windows <= 0:
        return dst, 0

    with h5py.File(src, "r") as f, h5py.File(dst, "w") as d:
        for k, v in f.attrs.items():
            d.attrs[k] = v
        d.attrs["recut_stride_samples"] = stride
        d.attrs["recut_note"] = "re-cut by scripts/paper_vm/build_population.py"
        meta, guids = index_file(f)

        datasets: Dict[str, Any] = {}
        cursor = 0
        for g, r in guids.items():
            if g not in chosen_set:
                continue
            out, _ = recut(f, meta, r, a, stride)
            if out is None:
                continue
            m = len(out["epoch"])
            if not datasets:
                # Pre-allocate exact final shapes once to avoid per-GUID HDF5 resize overhead.
                for k, v in out.items():
                    if k == "guid":
                        datasets[k] = d.create_dataset(
                            k, shape=(total_windows,), dtype=h5py.string_dtype(), chunks=True
                        )
                    else:
                        chunks = (1,) + v.shape[1:] if v.ndim > 1 else True
                        datasets[k] = d.create_dataset(
                            k,
                            shape=(total_windows,) + v.shape[1:],
                            dtype=f[k].dtype,
                            chunks=chunks,
                            **ckw,
                        )
            for k, v in out.items():
                datasets[k][cursor:cursor + m] = v if k == "guid" else v.astype(f[k].dtype)
            cursor += m
        # Sanity check: trim only if a mismatch ever arose (should match ``total_windows`` exactly).
        assert cursor == total_windows, f"{dst}: wrote {cursor} windows, expected {total_windows}"
    return dst, cursor


def balance(sel: pd.DataFrame, seed: int) -> set:
    """Subsample healthy GUIDs to the adverse count while preserving healthy subgroup proportions."""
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


def main(argv=None) -> int:
    """Re-cut, balance, and build the quality-v5 causal population dataset."""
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
    p.add_argument("--scatter-batch-size", type=int, default=256)
    p.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    p.add_argument("--workers", type=int, default=min(8, max(1, os.cpu_count() or 1)))
    p.add_argument("--recut-only", action="store_true", help="stop after writing minimal/ and selection.csv")
    a = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if not 0 <= a.overlap < 1:
        p.error("--overlap must be in [0, 1)")
    stride = max(W16, int(round(L * (1 - a.overlap) / W16)) * W16)
    log.info(f"stride {stride} samples = {stride / FS:.0f} s (overlap {1 - stride / L:.3f})")
    os.makedirs(os.path.join(a.output_dir, "minimal"), exist_ok=True)
    srcs = [os.path.abspath(x) for x in a.minimal_paths]
    params = dict(
        last_hours=a.last_hours,
        min_weight=a.min_weight,
        max_gap_fraction=a.max_gap_fraction,
    )
    t0 = time.time()

    # Pass 1: parallelised GUID re-cut scan across CPU workers.
    scan_tasks: List[Tuple[str, List[str], Dict[str, Any], int]] = []
    n_workers = max(1, int(a.workers))
    for src in srcs:
        with h5py.File(src, "r") as f:
            _, guids = index_file(f)
        g_list = list(guids.keys())
        if not g_list:
            continue
        chunk_sz = max(16, (len(g_list) + n_workers * 2 - 1) // (n_workers * 2))
        for lo in range(0, len(g_list), chunk_sz):
            scan_tasks.append((src, g_list[lo:lo + chunk_sz], params, stride))

    rows: List[Dict[str, Any]] = []
    if n_workers > 1 and len(scan_tasks) > 1:
        with ProcessPoolExecutor(max_workers=min(n_workers, len(scan_tasks)), mp_context=mp.get_context("spawn")) as pool:
            for chunk_rows in pool.map(_scan_guid_chunk, scan_tasks):
                rows.extend(chunk_rows)
    else:
        for task in scan_tasks:
            rows.extend(_scan_guid_chunk(task))
    log.info(f"pass 1 done ({len(rows)} GUIDs), {time.time() - t0:.0f} s")

    sel = pd.DataFrame(rows)
    chosen = balance(sel, a.seed) if a.balance_healthy else set(sel.loc[sel["n_windows"] > 0, "tracing_guid"])
    sel["chosen"] = sel["tracing_guid"].isin(chosen)
    sel.to_csv(os.path.join(a.output_dir, "selection.csv"), index=False)
    log.info("chosen GUIDs / windows per subgroup:\n" + sel[sel.chosen].groupby("subgroup")["n_windows"].agg(["count", "sum"]).to_string())

    # Pass 2: parallelised pre-allocated writes of the chosen GUIDs (up to 1 worker per class file).
    write_tasks = []
    for src in srcs:
        base = os.path.basename(src)
        sub_sel = sel[(sel["file"] == base) & sel["chosen"]]
        dst = os.path.join(os.path.abspath(a.output_dir), "minimal", base)
        total_w = int(sub_sel["n_windows"].sum())
        write_tasks.append((src, dst, sub_sel["tracing_guid"].tolist(), total_w, params, stride, a.compression))

    paths: List[str] = []
    w_workers = min(n_workers, len(write_tasks))
    if w_workers > 1 and len(write_tasks) > 1:
        with ProcessPoolExecutor(max_workers=w_workers, mp_context=mp.get_context("spawn")) as pool:
            written = list(pool.map(_write_minimal_file, write_tasks))
    else:
        written = [_write_minimal_file(t) for t in write_tasks]
    for dst, n in written:
        log.info(f"pass 2 {os.path.basename(dst)}: {n} windows, {time.time() - t0:.0f} s")
        if n:
            paths.append(dst)

    if a.recut_only:
        return 0
    return mts.main(
        paths,
        a.output_dir,
        last_hours=a.last_hours,
        max_gap_fraction=a.max_gap_fraction,
        test_fraction=1.0,
        seed=a.seed,
        quality=a.quality,
        device=a.device,
        scatter_batch_size=a.scatter_batch_size,
        trim_minutes=1.0,
        compute_stats=False,
        leg_alignment="envelope",
        phase_operator="integer_harmonic_v1",
        compression=a.compression,
    )


if __name__ == "__main__":
    sys.exit(main())
