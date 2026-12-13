"""Copy the windows of a built test/ folder that start within the last H hours (epoch >= -H*3600) into a new folder.
Every per-window dataset (first axis = windows) is row-filtered, everything else and all attributes are copied as is.
Run: python scripts/paper_vm/subset_shards.py --src DATA/test --hours 4 --out DATA_last4h/test
"""
import argparse, glob, os
import h5py, numpy as np

p = argparse.ArgumentParser()
p.add_argument("--src", required=True); p.add_argument("--hours", type=float, required=True); p.add_argument("--out", required=True)
a = p.parse_args()
os.makedirs(a.out, exist_ok=True)
for path in sorted(glob.glob(os.path.join(a.src, "*.hdf5"))):
    with h5py.File(path, "r") as f, h5py.File(os.path.join(a.out, os.path.basename(path)), "w") as d:
        n = len(f["epoch"])
        keep = np.flatnonzero(f["epoch"][:] >= -a.hours * 3600.0)
        for k, v in f.attrs.items():
            d.attrs[k] = v
        for k, ds in f.items():
            if not isinstance(ds, h5py.Dataset):
                f.copy(ds, d, name=k)
            elif ds.shape[:1] == (n,):
                d.create_dataset(k, data=ds[:][keep] if ds.dtype.kind != "O" else ds.asstr()[:][keep],
                                 dtype=ds.dtype if ds.dtype.kind != "O" else h5py.string_dtype(),
                                 chunks=(1,) + ds.shape[1:] if ds.ndim > 1 else True, compression="gzip", shuffle=True)
                for ak, av in ds.attrs.items():
                    d[k].attrs[ak] = av
            else:
                f.copy(ds, d, name=k)
    print(f"{os.path.basename(path)}: kept {len(keep)} of {n} windows")
