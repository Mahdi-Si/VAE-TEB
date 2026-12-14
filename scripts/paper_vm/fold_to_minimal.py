r"""Turn built fold shards (create_new_pipeline / build_fold_datasets layout, quality build) into minimal-export files
(acidosis.hdf5, healthy.hdf5, hie.hdf5) that build_population.py re-cuts exactly like the real minimal export.

Field map, checked on the laptop against the real export (2026-12-12): the shards' ``fhr_raw`` / ``up_raw`` ARE the
export's ``fhr_pre`` / ``up_pre`` (bit-identical), ``weight`` is identical, the ``REPAIRED`` bit of ``fhr_quality`` IS
``fhr_repaired``, and the quality build reads none of the export's gap-filled ``fhr`` / ``up`` (outputs bit-identical
when they are replaced), so ``fhr`` / ``up`` are written as the pre-fill signals. ``class_label`` comes from the shard's
file name (``healthy*``, ``acidosis*``, ``hie*``). Every stored window passed the build's gates, so
``kept_prefill = kept_filled = 1``. A GUID found in two shards is kept once (first shard in sorted order) and listed in
``fold_to_minimal_duplicates.csv``.

Parallelises the three class exports across CPU processes and reads/writes in contiguous row chunks.

Run:
  python scripts/paper_vm/fold_to_minimal.py --shards ".../fold_1/train/*.hdf5" ".../fold_1/val/*.hdf5" --out DIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd

CLASS = {"healthy": 1, "acidosis": 2, "hie": 3}
COPY = (
    "epoch",
    "cs_label",
    "bg_label",
    "time_from_labor_onset",
    "second_stage_onset",
    "fhr_repair_exact",
    "fhr_raw_match",
    "weight",
)
READ_CHUNK = 512


def _compression_kwargs(compression: str) -> Dict[str, Any]:
    """Return ``h5py.create_dataset`` compression keyword arguments for ``compression``."""
    if compression == "none":
        return {}
    if compression == "lzf":
        return {"compression": "lzf", "shuffle": True}
    return {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _write_class_file(
    args: Tuple[str, pd.DataFrame, str, str]
) -> str:
    """Write one class minimal HDF5 file from its sorted shard-row table.

    Args:
        args: Tuple ``(cls, grp, out_dir, compression)``.

    Returns:
        Summary log line for the written file.
    """
    cls, grp, out_dir, compression = args
    dst = os.path.join(out_dir, f"{cls}.hdf5")
    order = grp.reset_index(drop=True)
    n = len(order)
    ckw = _compression_kwargs(compression)

    with h5py.File(dst, "w") as d:
        d.attrs["class_label_names"] = "1=healthy, 2=acidosis, 3=hie"
        d.attrs["sampling_rate_hz"] = 4.0
        d.attrs["fold_to_minimal_sources"] = json.dumps(sorted(order.path.unique()))
        mk = lambda k, shape, dt: d.create_dataset(  # noqa: E731
            k, (n,) + shape, dt, chunks=(1,) + shape if shape else True, **ckw
        )
        out = {k: mk(k, (5280,), "f4") for k in ("fhr", "up", "fhr_pre", "up_pre")}
        out["fhr_repaired"] = mk("fhr_repaired", (5280,), "u1")

        meta: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {k: [] for k in COPY}
        paths_arr = order.path.to_numpy()
        rows_arr = order.row.to_numpy()
        for path in pd.unique(order.path):
            pos = np.flatnonzero(paths_arr == path)
            src = rows_arr[pos]
            with h5py.File(path, "r") as f:
                assert "fhr_raw" in f and "fhr_quality" in f, (
                    f"{path}: not a quality build (no fhr_raw / fhr_quality)"
                )
                rep = json.loads(f["fhr_quality"].attrs["bits"])["REPAIRED"]
                # Read source rows in sorted chunks to minimise random HDF5 decompression seeks.
                sort_ord = np.argsort(src, kind="stable")
                src_sorted = src[sort_ord]
                pos_sorted = pos[sort_ord]
                for lo in range(0, len(src_sorted), READ_CHUNK):
                    s_blk = src_sorted[lo:lo + READ_CHUNK]
                    p_blk = pos_sorted[lo:lo + READ_CHUNK]
                    # Contiguous slice when dense, fancy index otherwise.
                    span = int(s_blk[-1] - s_blk[0] + 1)
                    if span <= len(s_blk) * 2:
                        rel = s_blk - s_blk[0]
                        fr = f["fhr_raw"][s_blk[0]:s_blk[-1] + 1][rel].astype(np.float32)
                        ur = f["up_raw"][s_blk[0]:s_blk[-1] + 1][rel].astype(np.float32)
                        fq = f["fhr_quality"][s_blk[0]:s_blk[-1] + 1][rel]
                    else:
                        fr = f["fhr_raw"][s_blk].astype(np.float32)
                        ur = f["up_raw"][s_blk].astype(np.float32)
                        fq = f["fhr_quality"][s_blk]
                    rep_blk = ((fq & rep) > 0).astype(np.uint8)
                    for k_i, dpos in enumerate(p_blk):
                        out["fhr"][dpos] = fr[k_i]
                        out["fhr_pre"][dpos] = fr[k_i]
                        out["up"][dpos] = ur[k_i]
                        out["up_pre"][dpos] = ur[k_i]
                        out["fhr_repaired"][dpos] = rep_blk[k_i]
                n_ep = len(f["epoch"])
                m = {
                    k: (
                        f[k][:]
                        if k in f
                        else np.full(
                            n_ep,
                            np.nan if k == "fhr_raw_match" else 0,
                            np.float32 if k == "fhr_raw_match" else np.uint8,
                        )
                    )
                    for k in COPY
                }
            for k in COPY:
                meta[k].append((pos, m[k][src]))

        for k in COPY:
            first = meta[k][0][1]
            v = np.zeros((n,) + first.shape[1:], first.dtype)
            for pos, val in meta[k]:
                v[pos] = val
            d.create_dataset(k, data=v, **ckw)
        d.create_dataset("guid", data=order.guid.to_numpy().astype(object), dtype=h5py.string_dtype())
        d.create_dataset("class_label", data=np.full(n, CLASS[cls], np.uint8))
        d.create_dataset("kept_prefill", data=np.ones(n, np.uint8))
        d.create_dataset("kept_filled", data=np.ones(n, np.uint8))
    return f"{dst}: {n} windows, {order.guid.nunique()} GUIDs from {order.path.nunique()} shards"


def main(argv=None) -> int:
    """Parse arguments and convert built fold shards into minimal-export files."""
    p = argparse.ArgumentParser()
    p.add_argument("--shards", nargs="+", required=True, help="shard files or globs (quoted)")
    p.add_argument("--out", required=True)
    p.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    p.add_argument("--workers", type=int, default=min(3, max(1, os.cpu_count() or 1)))
    a = p.parse_args(argv)

    paths = sorted({os.path.abspath(x) for g in a.shards for x in glob.glob(g)})
    assert paths, f"no shard matches {a.shards}"
    os.makedirs(a.out, exist_ok=True)
    rows, seen, dup = [], {}, []
    for path in paths:
        name = os.path.basename(path)                 # k-fold: <subgroup>.hdf5; pretraining: <subgroup>/shard_000.hdf5
        cls = (os.path.basename(os.path.dirname(path)) if name.startswith("shard_") else name).split("_")[0]
        assert cls in CLASS, f"cannot tell the class of {path}"
        with h5py.File(path, "r") as f:
            guids = f["guid"].asstr()[:]
            epochs = f["epoch"][:]
        for g in pd.unique(guids):
            if g in seen and seen[g] != path:
                dup.append(dict(tracing_guid=g, kept=seen[g], dropped=path))
            seen.setdefault(g, path)
        rows.append(pd.DataFrame(dict(path=path, cls=cls, row=np.arange(len(epochs)), guid=guids, epoch=epochs)))
    rows_df = pd.concat(rows, ignore_index=True)
    rows_df = rows_df[rows_df.path == rows_df.guid.map(seen)].sort_values(["guid", "epoch"])
    pd.DataFrame(dup).to_csv(os.path.join(a.out, "fold_to_minimal_duplicates.csv"), index=False)

    tasks = [(cls, grp.copy(), a.out, a.compression) for cls, grp in rows_df.groupby("cls")]
    n_workers = min(max(1, int(a.workers)), len(tasks))
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for msg in pool.map(_write_class_file, tasks):
                print(msg, flush=True)
    else:
        for t in tasks:
            print(_write_class_file(t), flush=True)
    print(f"duplicates dropped: {len(dup)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
