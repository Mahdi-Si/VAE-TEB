r"""Check a re-cut build against the shards it was made from: every rebuilt window whose
``(guid, epoch)`` is also a source window must carry the same features, quality masks and weight,
and both must carry the same build settings (``causal_*`` / ``quality_*`` / ``gammatone_*`` /
``transform`` attributes). Exit 1 when they do not agree, so no eval runs on a dataset that
differs from the fold build in anything but window placement.

Float16 storage on either side leaves a rounding difference; the tolerance is on the 99.9th
percentile of $|a - b| / (|b| + 0.01)$ per field. Groups sampled windows by ``(rebuilt, source)``
file pair so each HDF5 file pair is opened once instead of once per window.

Run:
  python scripts/paper_vm/check_rebuild.py --rebuilt DATA/test --source "FOLD/.../*.hdf5" ... [--out report.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Tuple

import h5py
import numpy as np

FIELDS = ("fhr_st", "fhr_ph", "up_st", "up_ph", "weight", "fhr_raw", "up_raw")
BITS = ("fhr_quality", "up_quality")


def main(argv=None) -> int:
    """Compare sampled rebuilt windows against their matching source fold windows."""
    p = argparse.ArgumentParser()
    p.add_argument("--rebuilt", required=True)
    p.add_argument("--source", nargs="+", required=True)
    p.add_argument("--out")
    p.add_argument("--max-windows", type=int, default=400)
    p.add_argument("--rtol", type=float, default=1e-2)
    a = p.parse_args(argv)

    src: Dict[Tuple[str, float], Tuple[str, int]] = {}
    src_paths = sorted({x for g in a.source for x in glob.glob(g)})
    for path in src_paths:
        with h5py.File(path, "r") as f:
            for i, (g, e) in enumerate(zip(f["guid"].asstr()[:], f["epoch"][:])):
                src[(g, float(e))] = (path, i)

    keyattr = lambda f: {  # noqa: E731
        k: (v.tolist() if hasattr(v, "tolist") else v)
        for k, v in f.attrs.items()
        if k.startswith(("causal_", "quality_", "gammatone_")) or k == "transform"
    }
    with h5py.File(src_paths[0], "r") as f:
        ref_attrs = keyattr(f)

    pairs, attr_diff = [], {}
    for path in sorted(glob.glob(os.path.join(a.rebuilt, "*.hdf5"))):
        with h5py.File(path, "r") as f:
            for k, v in keyattr(f).items():
                if k not in ("quality_kernel_digest",) and json.dumps(v, default=str) != json.dumps(ref_attrs.get(k), default=str):
                    attr_diff[k] = {"rebuilt": str(v), "source": str(ref_attrs.get(k))}
            pairs += [
                (path, i, src[(g, float(e))])
                for i, (g, e) in enumerate(zip(f["guid"].asstr()[:], f["epoch"][:]))
                if (g, float(e)) in src
            ]

    rng = np.random.default_rng(0)
    pick = [pairs[i] for i in sorted(rng.choice(len(pairs), min(a.max_windows, len(pairs)), replace=False))] if pairs else []

    # Group sampled windows by ``(rebuilt_path, source_path)`` to avoid reopening HDF5 files 400x.
    grouped: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for path, i, (sp, j) in pick:
        grouped[(path, sp)].append((i, j))

    err: Dict[str, List[np.ndarray]] = {k: [] for k in FIELDS}
    same_bits: Dict[str, List[float]] = {k: [] for k in BITS}
    for (path, sp), ij_list in grouped.items():
        with h5py.File(path, "r") as f, h5py.File(sp, "r") as s:
            for i, j in ij_list:
                for k in FIELDS:
                    if k in f and k in s:
                        x, y = f[k][i].astype(np.float64), s[k][j].astype(np.float64)
                        ok = np.isfinite(x) & np.isfinite(y)
                        err[k].append((np.abs(x - y) / (np.abs(y) + 0.01))[ok].ravel())
                for k in BITS:
                    if k in f and k in s:
                        same_bits[k].append(float((f[k][i] == s[k][j]).mean()))

    rep = {
        "source_shards": len(src_paths),
        "rebuilt_windows_on_a_source_window": len(pairs),
        "checked": len(pick),
        "attribute_differences": attr_diff,
        "rel_err_p999": {k: float(np.percentile(np.concatenate(v), 99.9)) for k, v in err.items() if v},
        "rel_err_max": {k: float(np.concatenate(v).max()) for k, v in err.items() if v},
        "quality_bits_equal_share": {k: float(np.mean(v)) for k, v in same_bits.items() if v},
    }
    bad = (
        not pick
        or bool(attr_diff)
        or any(v > a.rtol for v in rep["rel_err_p999"].values())
        or any(v < 0.999 for v in rep["quality_bits_equal_share"].values())
    )
    rep["verdict"] = "FAIL" if bad else "PASS"
    print(json.dumps(rep, indent=1))
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
