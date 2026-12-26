r"""Population GPU pass (ckpt 199) over every window of a split build: real UA and the UA-swap null.

Null = the same window with the UA stream (and its validity masks) taken from the window of the same GUID
about half its recording away (as ``dump.py``). GUIDs with one window get null == real: flag ``n_win == 1``.
Reads every ``*.hdf5`` under ``--data/test/``.

Writes ``<out>/windows.parquet``, one row per window:
  file, subgroup, row, guid, epoch, n_win, cs_label, bg_label, time_from_labor_onset, second_stage_onset,
  t_h (h rel. delivery of the window's last decoded anchor), and per forward (prefix '' real, 'null_'):
  K_mean, S_mean ($\sum_{l\ge 1} \tilde{K}$), lag0_share, mean_lag (KL-weighted, $l\ge 1$), gate_mean,
  pg_mean, pg_pos, nll_full_mean; plus nll_base_mean.
and ``<out>/arrays.npz``:
  lag_prof, null_lag_prof (W, 38): sum over anchors of $\tilde{K}(t, l)$; head_K (W, 4): mean K per head
  mu_post_mean (W, 96) f16: mean posterior mean over anchors
  per anchor (W, 136): K_t, null_K_t, pred_gap, null_pred_gap, nll_full, event_gate, ua, fhr (f16 except pred_gap/K)
    ua / fhr = mean of the window's 'up' / 'fhr' over the 16 raw samples (4 Hz) of the anchor's 4-s step.
  step (136,): anchor step index (time = epoch + 60 + 4*step s, as ``dump.py``).

Run from the repo root:
  python scripts/paper_vm/population_dump.py --stats tmp/server_stats_2026-11-18/server_stats_2026-11-18.hdf5 \
      --data tmp/dataset/split_last12h_gap10_all --out tmp/guid_studies/06_population/dump_last12h [--limit 32]
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time
import warnings
from typing import Dict, List, Tuple

sys.path.insert(0, os.getcwd())
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from hdf5_dataset.hdf5_dataset import attribute_dict_collate
from teb_vae.lag_attn_cfs.eval.metrics import DENSE_ANCHOR_GEOMETRY, forward_kwargs, model_inputs
from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import core
import forecast_score as fs


class _PairDataset(Dataset):
    """Dataset returning ``(row_idx, real_sample, partner_sample)`` for async DataLoader prefetching."""

    def __init__(self, ds, n: int, partner: np.ndarray) -> None:
        self.ds = ds
        self.n = int(n)
        self.partner = partner.tolist()

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int):
        r = self.ds[i]
        p = int(self.partner[i])
        return i, r, (r if p == i else self.ds[p])


def _collate_pairs(items):
    """Collate ``(idx, real, partner)`` tuples into ``(indices, batch_real, batch_partner)``."""
    ii = np.asarray([it[0] for it in items], dtype=np.int64)
    return ii, attribute_dict_collate([it[1] for it in items]), attribute_dict_collate([it[2] for it in items])


def _summarize_batch(
    o: Dict[str, torch.Tensor],
    sc: Dict[str, np.ndarray],
    anchors: torch.Tensor,
    pre: str,
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    r"""Vectorised batch reduction of forward outputs and forecast scores on GPU/NumPy.

    Eliminates per-sample GPU $\to$ CPU transfers inside the inner loop by reducing all $B$ rows
    at once before copying to host memory.

    Args:
        o: Forward output dict from ``model(...)``.
        sc: Per-anchor forecast score dict from :func:`forecast_score.scores`.
        anchors: 1-D anchor index tensor $(A,)$ on device.
        pre: Column-name prefix (``""`` for real UA, ``"null_"`` for UA-swap null).

    Returns:
        Tuple ``(cols, K_t, lag_prof)`` where ``cols`` maps summary column names to length-$B$
        arrays, ``K_t`` has shape $(B, A)$, and ``lag_prof`` has shape $(B, L)$.
    """
    K_t_gpu = o["kld_per_t"][:, anchors].float()                                # (B, A)
    M_gpu = o["source_kl_lag_map"][:, anchors].float()                          # (B, A, L)
    gate_mean_gpu = o["event_gate"][:, anchors, 0].float().mean(dim=1)          # (B,)
    lags_pos = torch.arange(1, M_gpu.shape[-1], device=M_gpu.device, dtype=M_gpu.dtype)
    S_gpu = M_gpu[:, :, 1:].sum(dim=-1)                                         # (B, A)
    K_sum = K_t_gpu.sum(dim=1)                                                  # (B,)
    S_sum = S_gpu.sum(dim=1)                                                    # (B,)
    lag0_sum = M_gpu[:, :, 0].sum(dim=1)                                        # (B,)
    weighted_lag = (M_gpu[:, :, 1:] * lags_pos).sum(dim=(1, 2))                 # (B,)

    K_mean = K_t_gpu.mean(dim=1).cpu().numpy()
    S_mean = S_gpu.mean(dim=1).cpu().numpy()
    lag0_share = (lag0_sum / K_sum).cpu().numpy()
    mean_lag = (weighted_lag / S_sum.clamp_min(1e-12)).cpu().numpy()
    gate_mean = gate_mean_gpu.cpu().numpy()
    K_np = K_t_gpu.cpu().numpy()
    lag_prof = M_gpu.sum(dim=1).cpu().numpy()                                   # (B, L)

    pg = sc["pred_gap"]                                                         # (B, A)
    nll_full = sc["nll_full"]                                                   # (B, A)
    has_fin = np.isfinite(pg).any(axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        pg_mean = np.where(has_fin, np.nanmean(pg, axis=1), np.nan)
        pg_pos = np.where(has_fin, np.nanmean(pg > 0, axis=1), np.nan)
        nll_full_mean = np.where(has_fin, np.nanmean(nll_full, axis=1), np.nan)

    cols = {
        f"{pre}K_mean": K_mean,
        f"{pre}S_mean": S_mean,
        f"{pre}lag0_share": lag0_share,
        f"{pre}mean_lag": mean_lag,
        f"{pre}gate_mean": gate_mean,
        f"{pre}pg_mean": pg_mean,
        f"{pre}pg_pos": pg_pos,
        f"{pre}nll_full_mean": nll_full_mean,
    }
    return cols, K_np, lag_prof


def main(argv=None) -> int:
    """Run the population GPU pass over all shards in ``--data/test/*.hdf5``."""
    p = argparse.ArgumentParser()
    p.add_argument("--stats", required=True)
    p.add_argument("--checkpoint", default="tmp/checkpoint199/lag-attn-trf-cfs-epoch=199 - Copy.ckpt")
    p.add_argument("--config", help="resolved_config.yaml; default: beside the checkpoint")
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=min(4, max(1, (os.cpu_count() or 2) // 2)))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--compress", action=argparse.BooleanOptionalAction, default=False,
                   help="gzip-compress arrays.npz (slower; default False writes uncompressed .npz)")
    p.add_argument("--limit", type=int, help="windows per file (smoke test)")
    args = p.parse_args(argv)

    dev = torch.device(args.device)
    task = core.load_task(args.checkpoint, dev)
    model = task.orig_model
    cfg = core.dataset_config(
        args.config or os.path.join(os.path.dirname(args.checkpoint), "resolved_config.yaml"), None
    )["dataloader_config"]
    lik = str(task.hparams.get("likelihood", "gaussian_nll"))
    G = DENSE_ANCHOR_GEOMETRY
    table_chunks: List[pd.DataFrame] = []
    arr: Dict[str, List[np.ndarray]] = {}
    add = lambda k, v: arr.setdefault(k, []).append(v)  # noqa: E731
    step = None

    def fwd(b, u, fk, seed: int):
        torch.manual_seed(seed)
        with torch.no_grad():
            return model(*model_inputs(task, b)[:2], u, anchor_phase=G[0], anchor_stride=G[1], **fk)

    t0 = time.time()
    done = 0
    for path in sorted(glob.glob(f"{args.data}/test/*.hdf5")):
        ds = core.open_dataset(cfg, [path], args.stats)
        with h5py.File(path, "r") as f:
            gl = f["guid"].asstr()[:]
            ep = f["epoch"][:].astype(float)
            meta = {
                k: f[k][:]
                for k in ("cs_label", "bg_label", "time_from_labor_onset", "second_stage_onset")
                if k in f
            }
        n = len(gl) if not args.limit else min(args.limit, len(gl))
        partner = np.arange(len(gl))
        nwin = np.ones(len(gl), int)
        for g in pd.unique(gl[:n]):
            idx = np.flatnonzero(gl[:n] == g)
            idx = idx[np.argsort(ep[idx])]
            partner[idx] = idx[(np.arange(len(idx)) + len(idx) // 2) % len(idx)]
            nwin[idx] = len(idx)

        use_workers = int(args.num_workers) if n >= 128 else 0
        loader = DataLoader(
            _PairDataset(ds, n, partner),
            batch_size=int(args.batch),
            shuffle=False,
            num_workers=use_workers,
            collate_fn=_collate_pairs,
            multiprocessing_context="spawn" if use_workers else None,
            prefetch_factor=2 if use_workers else None,
            persistent_workers=False,
            pin_memory=dev.type == "cuda",
        )
        rel_file = os.path.relpath(path, args.data)
        subgroup = os.path.basename(path)[:-5]

        for ii, b_cpu, bp_cpu in loader:
            lo = int(ii[0])
            b = task.transfer_batch_to_device(b_cpu, dev, 0)
            bp = task.transfer_batch_to_device(bp_cpu, dev, 0)
            _, _, u, tf, wt = model_inputs(task, b)
            up_ = model_inputs(task, bp)[2]
            o = fwd(b, u, forward_kwargs(task, b, u), lo)
            on = fwd(b, up_, forward_kwargs(task, bp, up_), lo)
            sr = fs.scores(model, o, wt, tf, lik)
            sn = fs.scores(model, on, wt, tf, lik)
            a = o["anchor_index"][0]
            assert (on["anchor_index"][0] == a).all()
            sa = a.cpu().numpy()
            step = sa

            # Reduce raw traces on GPU before transferring only the $A$-step averages.
            ua = b["up"].float().reshape(len(ii), -1, 16).mean(-1)[:, a].cpu().numpy().astype(np.float16)
            fhr = b["fhr"].float().reshape(len(ii), -1, 16).mean(-1)[:, a].cpu().numpy().astype(np.float16)
            mu = o["mu_post"][:, a].float().mean(1).cpu().numpy().astype(np.float16)
            hk = o["kld_per_t_per_head"][:, a].float().mean(1).cpu().numpy()
            eg = o["event_gate"][:, a, 0].float().cpu().numpy().astype(np.float16)

            for j, i in enumerate(ii):
                assert str(b.guid[j]) == gl[i]

            cols_r, K_r, lp_r = _summarize_batch(o, sr, a, "")
            cols_n, K_n, lp_n = _summarize_batch(on, sn, a, "null_")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                nll_base_mean = np.nanmean(sr["nll_base"], axis=1)

            batch_df = pd.DataFrame({
                "file": rel_file,
                "subgroup": subgroup,
                "row": ii.astype(int),
                "guid": gl[ii],
                "epoch": ep[ii],
                "n_win": nwin[ii].astype(int),
                **{k: v[ii] for k, v in meta.items()},
                "t_h": (ep[ii] + 60.0 + 4.0 * float(sa[-1])) / 3600.0,
                "nll_base_mean": nll_base_mean,
                **cols_r,
                **cols_n,
            })
            table_chunks.append(batch_df)

            add("lag_prof", lp_r)
            add("null_lag_prof", lp_n)
            add("K_t", K_r)
            add("null_K_t", K_n)
            add("head_K", hk)
            add("mu_post_mean", mu)
            add("pred_gap", sr["pred_gap"].astype(np.float32))
            add("null_pred_gap", sn["pred_gap"].astype(np.float32))
            add("nll_full", sr["nll_full"].astype(np.float16))
            add("event_gate", eg)
            add("ua", ua)
            add("fhr", fhr)

            done += len(ii)
            if done % 2048 < len(ii):
                print(f"{done} windows {time.time() - t0:.0f} s", flush=True)

    os.makedirs(args.out, exist_ok=True)
    w = pd.concat(table_chunks, ignore_index=True) if table_chunks else pd.DataFrame()
    w.to_parquet(f"{args.out}/windows.parquet")
    res = {k: np.concatenate(v, axis=0) for k, v in arr.items()}
    assert all(len(v) == len(w) for v in res.values()), {k: v.shape for k, v in res.items()}
    assert np.allclose(res["lag_prof"].sum(1), res["K_t"].sum(1), rtol=1e-3, atol=1e-3)
    saver = np.savez_compressed if args.compress else np.savez
    saver(f"{args.out}/arrays.npz", step=step, **res)
    print("windows", len(w), "guids", w.guid.nunique(), f"{time.time() - t0:.0f} s", {k: v.shape for k, v in res.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
