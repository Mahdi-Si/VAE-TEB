"""Turn built fold shards (create_new_pipeline / build_fold_datasets layout, quality build) into minimal-export files
(acidosis.hdf5, healthy.hdf5, hie.hdf5) that build_population.py re-cuts exactly like the real minimal export.

Field map, checked on the laptop against the real export (2026-12-12): the shards' fhr_raw / up_raw ARE the export's
fhr_pre / up_pre (bit-identical), weight is identical, the REPAIRED bit of fhr_quality IS fhr_repaired, and the
quality build reads none of the export's gap-filled fhr / up (outputs bit-identical when they are replaced), so
fhr / up are written as the pre-fill signals. class_label comes from the shard's file name (healthy*, acidosis*, hie*).
Every stored window passed the build's gates, so kept_prefill = kept_filled = 1.
A GUID found in two shards is kept once (first shard in sorted order) and listed in fold_to_minimal_duplicates.csv.
Run: python scripts/paper_vm/fold_to_minimal.py --shards ".../fold_1/train/*.hdf5" ".../fold_1/val/*.hdf5" ".../test/*.hdf5" --out DIR
"""
import argparse, glob, json, os
import h5py, numpy as np, pandas as pd

CLASS = {"healthy": 1, "acidosis": 2, "hie": 3}
COPY = ("epoch", "cs_label", "bg_label", "time_from_labor_onset", "second_stage_onset", "fhr_repair_exact", "fhr_raw_match", "weight")

p = argparse.ArgumentParser()
p.add_argument("--shards", nargs="+", required=True, help="shard files or globs (quoted)")
p.add_argument("--out", required=True)
a = p.parse_args()
paths = sorted({os.path.abspath(x) for g in a.shards for x in glob.glob(g)})
assert paths, f"no shard matches {a.shards}"
os.makedirs(a.out, exist_ok=True)
rows, seen, dup = [], {}, []
for path in paths:
    name = os.path.basename(path)                     # k-fold: <subgroup>.hdf5; pretraining: <subgroup>/shard_000.hdf5
    cls = (os.path.basename(os.path.dirname(path)) if name.startswith("shard_") else name).split("_")[0]
    assert cls in CLASS, f"cannot tell the class of {path}"
    with h5py.File(path, "r") as f:
        for g in pd.unique(f["guid"].asstr()[:]):
            if g in seen and seen[g] != path:
                dup.append(dict(tracing_guid=g, kept=seen[g], dropped=path))
            seen.setdefault(g, path)
        rows.append(pd.DataFrame(dict(path=path, cls=cls, row=np.arange(len(f["epoch"])), guid=f["guid"].asstr()[:], epoch=f["epoch"][:])))
rows = pd.concat(rows, ignore_index=True)
rows = rows[rows.path == rows.guid.map(seen)].sort_values(["guid", "epoch"])
pd.DataFrame(dup).to_csv(os.path.join(a.out, "fold_to_minimal_duplicates.csv"), index=False)
for cls, grp in rows.groupby("cls"):
    dst = os.path.join(a.out, f"{cls}.hdf5")
    n = len(grp)
    with h5py.File(dst, "w") as d:
        d.attrs["class_label_names"] = "1=healthy, 2=acidosis, 3=hie"
        d.attrs["sampling_rate_hz"] = 4.0
        d.attrs["fold_to_minimal_sources"] = json.dumps(sorted(grp.path.unique()))
        mk = lambda k, shape, dt: d.create_dataset(k, (n,) + shape, dt, chunks=(1,) + shape if shape else True,  # noqa: E731
                                                   compression="gzip", shuffle=True)
        out = {k: mk(k, (5280,), "f4") for k in ("fhr", "up", "fhr_pre", "up_pre")}
        out["fhr_repaired"] = mk("fhr_repaired", (5280,), "u1")
        # rows in final (guid, epoch) order, read shard by shard
        order = grp.reset_index(drop=True)
        meta = {k: [] for k in COPY}
        for path in pd.unique(order.path):
            pos = np.flatnonzero(order.path.to_numpy() == path)
            src = order.row.to_numpy()[pos]
            with h5py.File(path, "r") as f:
                rep = json.loads(f["fhr_quality"].attrs["bits"])["REPAIRED"]
                for dpos, i in zip(pos, src):
                    fr, ur = f["fhr_raw"][i].astype(np.float32), f["up_raw"][i].astype(np.float32)
                    out["fhr"][dpos] = fr; out["fhr_pre"][dpos] = fr
                    out["up"][dpos] = ur; out["up_pre"][dpos] = ur
                    out["fhr_repaired"][dpos] = (f["fhr_quality"][i] & rep) > 0
                assert "fhr_raw" in f and "fhr_quality" in f, f"{path}: not a quality build (no fhr_raw / fhr_quality)"
                m = {k: (f[k][:] if k in f else np.full(len(f["epoch"]), np.nan if k == "fhr_raw_match" else 0,
                                                         np.float32 if k == "fhr_raw_match" else np.uint8)) for k in COPY}
            for k in COPY:
                meta[k].append((pos, m[k][src]))
        for k in COPY:
            first = meta[k][0][1]
            v = np.zeros((n,) + first.shape[1:], first.dtype)
            for pos, val in meta[k]:
                v[pos] = val
            d.create_dataset(k, data=v, compression="gzip", shuffle=True)
        d.create_dataset("guid", data=order.guid.to_numpy().astype(object), dtype=h5py.string_dtype())
        d.create_dataset("class_label", data=np.full(n, CLASS[cls], np.uint8))
        d.create_dataset("kept_prefill", data=np.ones(n, np.uint8))
        d.create_dataset("kept_filled", data=np.ones(n, np.uint8))
    print(f"{dst}: {n} windows, {order.guid.nunique()} GUIDs from {order.path.nunique()} shards")
print(f"duplicates dropped: {len(dup)}")
