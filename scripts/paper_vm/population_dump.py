"""Population GPU pass (ckpt 199) over every window of a split build: real UA and the UA-swap null.

Null = the same window with the UA stream (and its validity masks) taken from the window of the same GUID
about half its recording away (as dump.py). GUIDs with one window get null == real: flag n_win == 1.
Reads every *.hdf5 under --data/*/ alike (evaluation data, no split meaning).

Writes <out>/windows.parquet, one row per window:
  file, subgroup, row, guid, epoch, n_win, cs_label, bg_label, time_from_labor_onset, second_stage_onset,
  t_h (h rel. delivery of the window's last decoded anchor), and per forward (prefix '' real, 'null_'):
  K_mean, S_mean (sum_{l>=1} K~), lag0_share, mean_lag (KL-weighted, l>=1), gate_mean, pg_mean, pg_pos,
  nll_full_mean; plus nll_base_mean.
and <out>/arrays.npz:
  lag_prof, null_lag_prof (W,38): sum over anchors of K~(t,l);  head_K (W,4): mean K per head
  mu_post_mean (W,96) f16: mean posterior mean over anchors
  per anchor (W,136): K_t, null_K_t, pred_gap, null_pred_gap, nll_full, event_gate, ua, fhr  (f16 except pred_gap/K)
    ua / fhr = mean of the window's 'up' / 'fhr' over the 16 raw samples (4 Hz) of the anchor's 4-s step.
  step (136,): anchor step index (time = epoch + 60 + 4*step s, as dump.py).
Run from the repo root:
  python scripts/paper_vm/population_dump.py --stats tmp/server_stats_2026-11-18/server_stats_2026-11-18.hdf5 \
      --data tmp/dataset/split_last12h_gap10_all --out tmp/guid_studies/06_population/dump_last12h [--limit 32]
"""
import argparse, glob, os, sys, time
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import h5py, numpy as np, pandas as pd, torch
from hdf5_dataset.hdf5_dataset import attribute_dict_collate
from teb_vae.lag_attn_cfs.eval.metrics import DENSE_ANCHOR_GEOMETRY, forward_kwargs, model_inputs
from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import core
import forecast_score as fs

p = argparse.ArgumentParser()
p.add_argument("--stats", required=True)
p.add_argument("--checkpoint", default="tmp/checkpoint199/lag-attn-trf-cfs-epoch=199 - Copy.ckpt")
p.add_argument("--config", help="resolved_config.yaml; default: beside the checkpoint")
p.add_argument("--data", required=True)
p.add_argument("--out", required=True)
p.add_argument("--batch", type=int, default=16)
p.add_argument("--limit", type=int, help="windows per file (smoke test)")
args = p.parse_args()
dev = torch.device("cuda")
task = core.load_task(args.checkpoint, dev); model = task.orig_model
cfg = core.dataset_config(args.config or os.path.join(os.path.dirname(args.checkpoint), "resolved_config.yaml"), None)["dataloader_config"]
lik = str(task.hparams.get("likelihood", "gaussian_nll"))
G = DENSE_ANCHOR_GEOMETRY
rows, arr = [], {}
add = lambda k, v: arr.setdefault(k, []).append(v)  # noqa: E731
step = None


def fwd(b, u, fk, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        return model(*model_inputs(task, b)[:2], u, anchor_phase=G[0], anchor_stride=G[1], **fk)


def summ(o, sc, a, j, pre):
    K = o["kld_per_t"][j, a].float().cpu().numpy(); M = o["source_kl_lag_map"][j, a].float().cpu().numpy()
    S = M[:, 1:].sum(-1); pg = sc["pred_gap"][j]; ok = np.isfinite(pg).any()
    return {f"{pre}K_mean": K.mean(), f"{pre}S_mean": S.mean(), f"{pre}lag0_share": M[:, 0].sum() / K.sum(),
            f"{pre}mean_lag": (M[:, 1:] * np.arange(1, M.shape[1])).sum() / max(S.sum(), 1e-12),
            f"{pre}gate_mean": o["event_gate"][j, a, 0].float().mean().item(),
            f"{pre}pg_mean": np.nanmean(pg) if ok else np.nan, f"{pre}pg_pos": np.nanmean(pg > 0) if ok else np.nan,
            f"{pre}nll_full_mean": np.nanmean(sc["nll_full"][j]) if ok else np.nan}, K, M.sum(0)


t0 = time.time(); done = 0
for path in sorted(glob.glob(f"{args.data}/test/*.hdf5")):
    ds = core.open_dataset(cfg, [path], args.stats)
    with h5py.File(path, "r") as f:
        gl, ep = f["guid"].asstr()[:], f["epoch"][:].astype(float)
        meta = {k: f[k][:] for k in ("cs_label", "bg_label", "time_from_labor_onset", "second_stage_onset") if k in f}
    n = len(gl) if not args.limit else min(args.limit, len(gl))
    partner, nwin = np.arange(len(gl)), np.ones(len(gl), int)
    for g in pd.unique(gl[:n]):
        idx = np.flatnonzero(gl[:n] == g); idx = idx[np.argsort(ep[idx])]
        partner[idx] = idx[(np.arange(len(idx)) + len(idx) // 2) % len(idx)]; nwin[idx] = len(idx)
    for lo in range(0, n, args.batch):
        ii = np.arange(lo, min(lo + args.batch, n)); pp = partner[ii]
        b = task.transfer_batch_to_device(attribute_dict_collate([ds[int(i)] for i in ii]), dev, 0)
        bp = task.transfer_batch_to_device(attribute_dict_collate([ds[int(i)] for i in pp]), dev, 0)
        _, _, u, tf, wt = model_inputs(task, b); up_ = model_inputs(task, bp)[2]
        o = fwd(b, u, forward_kwargs(task, b, u), lo); on = fwd(b, up_, forward_kwargs(task, bp, up_), lo)
        sr, sn = fs.scores(model, o, wt, tf, lik), fs.scores(model, on, wt, tf, lik)
        a = o["anchor_index"][0]; assert (on["anchor_index"][0] == a).all()
        sa = a.cpu().numpy(); step = sa
        raw = lambda k: b[k].float().cpu().numpy().reshape(len(ii), -1, 16).mean(-1)[:, sa]  # noqa: E731
        ua, fhr = raw("up"), raw("fhr")
        mu = o["mu_post"][:, a].float().mean(1).cpu().numpy().astype(np.float16)
        hk = o["kld_per_t_per_head"][:, a].float().mean(1).cpu().numpy()
        for j, i in enumerate(ii):
            assert str(b.guid[j]) == gl[i]
            r, K, lp = summ(o, sr, a, j, ""); rn, Kn, lpn = summ(on, sn, a, j, "null_")
            rows.append(dict(file=os.path.relpath(path, args.data), subgroup=os.path.basename(path)[:-5], row=int(i), guid=gl[i],
                             epoch=ep[i], n_win=int(nwin[i]), **{k: v[i].item() for k, v in meta.items()},
                             t_h=(ep[i] + 60 + 4 * sa[-1]) / 3600, nll_base_mean=np.nanmean(sr["nll_base"][j]), **r, **rn))
            add("lag_prof", lp); add("null_lag_prof", lpn); add("K_t", K); add("null_K_t", Kn)
        add("head_K", hk); add("mu_post_mean", mu)
        add("pred_gap", sr["pred_gap"].astype(np.float32)); add("null_pred_gap", sn["pred_gap"].astype(np.float32))
        add("nll_full", sr["nll_full"].astype(np.float16)); add("event_gate", o["event_gate"][:, a, 0].float().cpu().numpy().astype(np.float16))
        add("ua", ua.astype(np.float16)); add("fhr", fhr.astype(np.float16))
        done += len(ii)
        if done % 2048 < args.batch:
            print(f"{done} windows {time.time() - t0:.0f} s", flush=True)
os.makedirs(args.out, exist_ok=True)
w = pd.DataFrame(rows); w.to_parquet(f"{args.out}/windows.parquet")
res = {k: (np.stack(v) if v[0].ndim == 1 and k in ("lag_prof", "null_lag_prof", "K_t", "null_K_t") else np.concatenate(v)) for k, v in arr.items()}
assert all(len(v) == len(w) for v in res.values()), {k: v.shape for k, v in res.items()}
assert np.allclose(res["lag_prof"].sum(1), res["K_t"].sum(1), rtol=1e-3, atol=1e-3)
np.savez_compressed(f"{args.out}/arrays.npz", step=step, **res)
print("windows", len(w), "guids", w.guid.nunique(), f"{time.time() - t0:.0f} s", {k: v.shape for k, v in res.items()})
