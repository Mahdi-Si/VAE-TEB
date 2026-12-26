r"""Copy the windows of a built ``test/`` folder that start within the last $H$ hours
($\mathrm{epoch} \ge -3600 H$) into a new folder.

Every per-window dataset (first axis = windows) is row-filtered in chunks; everything else and
all attributes are copied as is. Processes shards in parallel across CPU workers.

Run:
  python scripts/paper_vm/subset_shards.py --src DATA/test --hours 4 --out DATA_last4h/test
"""
from __future__ import annotations

import argparse
import glob
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Tuple

import h5py
import numpy as np

CHUNK_ROWS = 1024


def _compression_kwargs(compression: str) -> Dict[str, Any]:
    """Return ``h5py.create_dataset`` compression kwargs."""
    if compression == "none":
        return {}
    if compression == "lzf":
        return {"compression": "lzf", "shuffle": True}
    return {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _subset_one(args: Tuple[str, str, float, str]) -> str:
    """Filter one shard HDF5 file to windows with ``epoch >= -hours * 3600``.

    Args:
        args: Tuple ``(src_path, dst_path, hours, compression)``.

    Returns:
        Summary log line.
    """
    path, dst_path, hours, compression = args
    ckw = _compression_kwargs(compression)
    with h5py.File(path, "r") as f, h5py.File(dst_path, "w") as d:
        n = len(f["epoch"])
        keep = np.flatnonzero(f["epoch"][:] >= -hours * 3600.0)
        m = len(keep)
        for k, v in f.attrs.items():
            d.attrs[k] = v
        for k, ds in f.items():
            if not isinstance(ds, h5py.Dataset):
                f.copy(ds, d, name=k)
            elif ds.shape[:1] == (n,):
                is_str = ds.dtype.kind == "O"
                if is_str:
                    data = ds.asstr()[:][keep]
                    new_ds = d.create_dataset(k, data=data, dtype=h5py.string_dtype())
                else:
                    chunks = (1,) + ds.shape[1:] if ds.ndim > 1 else True
                    new_ds = d.create_dataset(
                        k, shape=(m,) + ds.shape[1:], dtype=ds.dtype, chunks=chunks, **ckw
                    )
                    for lo in range(0, m, CHUNK_ROWS):
                        sel = keep[lo:lo + CHUNK_ROWS]
                        span = int(sel[-1] - sel[0] + 1)
                        if span <= len(sel) * 2:
                            blk = ds[sel[0]:sel[-1] + 1][sel - sel[0]]
                        else:
                            blk = ds[sel]
                        new_ds[lo:lo + len(sel)] = blk
                for ak, av in ds.attrs.items():
                    new_ds.attrs[ak] = av
            else:
                f.copy(ds, d, name=k)
    return f"{os.path.basename(path)}: kept {m} of {n} windows"


def main(argv=None) -> int:
    """Parse arguments and subset all HDF5 shards in parallel."""
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--compression", choices=("lzf", "gzip", "none"), default="lzf")
    p.add_argument("--workers", type=int, default=min(8, max(1, os.cpu_count() or 1)))
    a = p.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(a.src, "*.hdf5")))
    tasks = [(path, os.path.join(a.out, os.path.basename(path)), a.hours, a.compression) for path in paths]
    n_workers = min(max(1, int(a.workers)), max(1, len(tasks)))
    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for msg in pool.map(_subset_one, tasks):
                print(msg, flush=True)
    else:
        for t in tasks:
            print(_subset_one(t), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
