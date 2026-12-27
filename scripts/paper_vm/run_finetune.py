r"""Fine-tune the pretrained core model on fold 1 (healthy + acidosis + HIE), then compare it with the original.

Edit ``RUN_ARGS`` at the bottom and press Run (PyCharm), or run ``python scripts/paper_vm/run_finetune.py``.
No classifier and no labels: the model, its loss and its statistics are those of pretraining; only the data change.

Strategy: the whole model trains at once at the learning rate pretraining had reached at that epoch (4e-6; it
starts at 4e-5 and drops x0.1 at epoch 80), with large updates. The first run used 2e-5 with 10x smaller updates:
its validation loss was worse at that rate and recovered only when the rate dropped. Also: a warm-up (the optimizer
starts cold), a decay, early stopping, and a 50/50 weight average of original and fine-tuned as a second candidate.

Steps (a finished step is skipped, so pressing Run again resumes; new training settings need a new ``out``):
  1. check the inputs: paths, window spacing, the same signal processing as the pretraining shards, no recording shared
     between train, val and test, and no val/test recording in the training data of any checkpoint used here or of the
     checkpoints those started from;
  2. validation loss of the original, before any training -> ``out``/scores/val_loss_original.csv;
  3. fine-tune on the ``train_subgroups`` of fold_<k>/train, keep the epoch with the best loss on ALL subgroups of
     fold_<k>/val (``adverse_finetune.run_finetune``) -> ``out``/core/core_model.ckpt. The original is only read;
  4. average original and fine-tuned weights -> ``out``/core_avg50/core_model.ckpt;
  5. score every model on every subgroup of ``score_splits``, on the same windows with the same noise
     -> ``out``/scores/*.csv and ``out``/scores/summary_<split>.csv;
  6. pack ``out``/send_to_claude.tar (no weights, no signals).

Reading the summary, per class, change against the original with a 95 % interval over recordings. Period ``all`` is a
random sample of each recording's windows, ``last2h`` is every window that starts in the last 2 h before delivery.
  full, base           forecast NLL with and without UA, nats per anchor; negative = better forecast.
  full_mean, base_mean the same without sampling noise (the latent at its mean).
  mse_full, mse_base   squared error of that forecast. If only the NLL improves, the model learned the spread, not
                       the FHR course; ``logvar_full`` is that spread.
  gap                  base - full, gain from the recording's own UA; it also rises when ``base`` gets worse.
  wrong                the same gain with another recording's UA.
  specific             gap - wrong = how much worse the forecast is with the wrong UA. Coupling improved only if
                       ``specific`` rises while ``full`` does not get worse; read ``wrong`` beside it.
  clock                KL caused by the UA values, without the part caused by UA availability alone.
"""
from __future__ import annotations

import glob
import os
import sys
import tarfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "paper_vm")]

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")   # a tracking server that is down cost 8 min of retries
COLS = ["base", "full", "gap", "wrong", "specific", "base_mean", "full_mean", "mse_base", "mse_full", "logvar_full", "clock"]
NOT_TRAINING = {"score_splits", "windows_per_recording", "score_batch", "score_device", "also_score", "workers"}


def trained_on(ckpt: str) -> dict:
    """{checkpoint: its training shards} for a checkpoint and every one it was started from, from their configs."""
    from teb_vae.lag_attn_transformer_cfs.adverse_finetune import checkpoint_config_path
    files = {}
    while ckpt:
        try:
            with open(checkpoint_config_path(Path(ckpt))) as f:
                cfg = yaml.safe_load(f)
        except FileNotFoundError:
            print(f"WARNING: no config for {ckpt}, so its training recordings were NOT checked", flush=True)
            files[ckpt] = []
            break
        own = cfg["dataset_config"]["vae_train_datasets"]
        found = [p for p in own if os.path.isfile(p)]
        print(f"trained on {len(own)} shards ({len(own) - len(found)} not found, NOT checked): {ckpt}", flush=True)
        files[ckpt] = found
        ckpt = cfg["model_config"].get("core_model_checkpoint")
    return files


def build_rules(path: str) -> dict:
    """The signal processing a shard was built with; fine-tuning data must match the pretraining data."""
    with h5py.File(path, "r") as h:
        return {k: str(h.attrs.get(k)) for k in ("transform", "causal_leg_alignment", "causal_phase_operator",
                                                 "quality_version", "quality_box_valid")}


def check_inputs(a) -> pd.DataFrame:
    """Fail before any GPU work: missing files, wrong window spacing, or leaked recordings. Returns the counts."""
    need = [a["ckpt"], os.path.join(os.path.dirname(a["ckpt"]), "resolved_config.yaml"), a["stats"], a["pretrain_guids"],
            *a["also_score"].values()]
    missing = [p for p in need if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"not found: {missing}")
    guids, rows, steps = {}, [], []
    for split in ("train", "val", "test"):
        files = sorted(glob.glob(f"{a['kfold_root']}/fold_{a['fold']}/{split}/*.hdf5"))
        if not files:
            raise SystemExit(f"no shards in {a['kfold_root']}/fold_{a['fold']}/{split}")
        lacking = set(a["train_subgroups"]) - {os.path.basename(p)[:-5] for p in files}
        if lacking:
            raise SystemExit(f"{split} has no file for {sorted(lacking)}; is the dataset build finished?")
        guids[split] = set()
        for p in files:
            with h5py.File(p, "r") as h:
                g, e = h["guid"].asstr()[:], h["epoch"][:]
            o = np.lexsort((e, g))
            steps.append(np.diff(e[o])[g[o][1:] == g[o][:-1]])
            guids[split] |= set(g)
            rows.append(dict(split=split, subgroup=os.path.basename(p)[:-5], recordings=len(set(g)), segments=len(g)))
    for s, t in (("train", "val"), ("train", "test"), ("val", "test")):
        if guids[s] & guids[t]:
            raise SystemExit(f"{len(guids[s] & guids[t])} recordings are in both {s} and {t}")
    seen = set(pd.read_csv(a["pretrain_guids"], dtype=str)["guid"]) & (guids["val"] | guids["test"])
    if seen:
        raise SystemExit(f"{len(seen)} val/test recordings were in the pretraining set: not the folds of that build")
    sources = {k: v for c in (a["ckpt"], *a["also_score"].values()) for k, v in trained_on(c).items()}
    with open(f"{a['out']}/training_shards_checked.yaml", "w") as f:       # 0 = that checkpoint could not be checked
        yaml.safe_dump({k: len(v) for k, v in sources.items()}, f)
    for ckpt, shards in sources.items():
        for p in shards:
            with h5py.File(p, "r") as h:
                seen = set(h["guid"].asstr()[:]) & (guids["val"] | guids["test"])
            if seen:
                raise SystemExit(f"{len(seen)} val/test recordings are in {p}, which trained {ckpt}")
    for p in sources.get(a["ckpt"], [])[:1]:                   # shards of one build agree with each other
        if build_rules(p) != build_rules(files[0]):
            raise SystemExit(f"{p} and {files[0]} were built differently: {build_rules(p)} / {build_rules(files[0])}")
    step, n = np.unique(np.concatenate(steps), return_counts=True)
    print(f"most common window spacing: {step[n.argmax()]:g} s", flush=True)
    if step[n.argmax()] != a["window_step_s"]:
        raise SystemExit(f"expected {a['window_step_s']} s: wrong dataset folder?")
    df = pd.DataFrame(rows)
    df.to_csv(f"{a['out']}/counts.csv", index=False)
    df["class"] = df.subgroup.str.split("_").str[0]
    print(df.groupby(["split", "class"])[["recordings", "segments"]].sum().to_string(), flush=True)
    return df


def gpu_list(a) -> list:
    """The training GPUs: ``gpus``, else the pretraining GPUs that exist here, else GPU 0."""
    with open(os.path.join(os.path.dirname(a["ckpt"]), "resolved_config.yaml")) as f:
        own = yaml.safe_load(f)["general_config"]["cuda_devices"]
    return a["gpus"] or [d for d in own if d < torch.cuda.device_count()] or [0]


def finetune(a) -> str:
    """Write the config delta and run the existing driver. Returns the fine-tuned checkpoint."""
    from teb_vae.lag_attn_transformer_cfs.adverse_finetune import main as driver

    core = f"{a['out']}/core/core_model.ckpt"
    if os.path.isfile(core):
        return core
    gpus = gpu_list(a)
    accum = max(1, round(a["effective_batch"] / (a["batch_per_gpu"] * len(gpus))))
    print(f"GPUs {gpus}, {a['batch_per_gpu']} per GPU x {accum} accumulation steps = "
          f"{a['batch_per_gpu'] * len(gpus) * accum} segments per update", flush=True)
    delta = {
        "general_config": {"lr_milestone": a["lr_decay_epochs"], "accumulate_grad_batches": accum,
                           "batch_size": {"train": a["batch_per_gpu"], "test": a["batch_per_gpu"]}},
        "model_config": {"VAE_model": {"freeze_target_path": False}},      # every module trains
        "dataset_config": {"stat_path": a["stats"],
                           # all subgroups, also when train_subgroups leaves some out
                           "vae_test_datasets": sorted(glob.glob(f"{a['kfold_root']}/fold_{a['fold']}/val/*.hdf5")),
                           "dataloader_config": {"num_workers": a["workers"]}},
    }
    path = f"{a['out']}/finetune_overrides.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(delta, f, sort_keys=False)
    driver(steps=["finetune"], pretrained_checkpoint=a["ckpt"], kfold_root=a["kfold_root"], fold=a["fold"],
           subgroups=a["train_subgroups"], output_dir=a["out"], lr=a["lr"], lr_warmup_steps=a["lr_warmup_steps"], patience=a["patience"],
           max_epochs=a["max_epochs"], cuda_devices=gpus, finetune_overrides=path)
    return core


def average(a, tuned: str) -> str:
    """Original and fine-tuned weights, half each, as a normal checkpoint with its config beside it."""
    path = f"{a['out']}/core_avg50/core_model.ckpt"
    if os.path.isfile(path):
        return path
    old = torch.load(a["ckpt"], map_location="cpu", weights_only=False)["state_dict"]
    blob = torch.load(tuned, map_location="cpu", weights_only=False)
    new = blob["state_dict"]
    if set(old) != set(new):
        raise RuntimeError("the two checkpoints hold different weights")
    moved = [k for k in new if new[k].is_floating_point() and not torch.equal(new[k], old[k])]
    if not moved:
        raise RuntimeError("fine-tuning changed no weight")
    for k in moved:
        new[k] = 0.5 * (old[k] + new[k])
    blob["optimizer_states"], blob["lr_schedulers"] = [], []   # for evaluation or a new warm start, not for resuming
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{os.path.dirname(tuned)}/resolved_config.yaml") as f, \
            open(f"{os.path.dirname(path)}/resolved_config.yaml", "w") as g:
        g.write(f.read())
    torch.save(blob, path)
    return path


def open_split(a, ckpt: str, split: str):
    """The model on the scoring GPU, the split's windows as a table, and a loader over chosen rows of it."""
    from torch.utils.data import DataLoader, Subset

    from hdf5_dataset.hdf5_dataset import attribute_dict_collate
    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import core

    dev = torch.device(a["score_device"])
    task = core.load_task(ckpt, dev)
    task.orig_model.eval()
    cfg = core.dataset_config(None, ckpt)["dataloader_config"]
    ds = core.open_dataset(cfg, sorted(glob.glob(f"{a['kfold_root']}/fold_{a['fold']}/{split}/*.hdf5")), a["stats"])
    ix = core.build_index(ds)

    def batches(rows, size):
        loader = DataLoader(Subset(ds, [int(i) for i in rows]), batch_size=size, num_workers=a["workers"],
                            collate_fn=attribute_dict_collate, multiprocessing_context="fork" if a["workers"] else None)
        for i, b in enumerate(loader):
            if i % 50 == 0:
                print(f"{split}: batch {i + 1}/{len(loader)}", flush=True)
            yield i, task.transfer_batch_to_device(b, dev, 0)

    return task, pd.DataFrame({k: ix[k] for k in ("guid", "epoch", "subgroup")}), batches


@torch.no_grad()
def val_loss(a, name: str, ckpt: str) -> pd.Series:
    """The training log's validation metrics for one checkpoint: same windows, same batches, so ``total_loss`` can be
    compared with ``val/total_loss`` of any epoch. (The loss is a mean per batch: other batches, another number.)"""
    path = f"{a['out']}/scores/val_loss_{name}.csv"
    if not os.path.isfile(path):
        from teb_vae.lag_attn_transformer_cfs.adverse_finetune import base_config, final_beta

        print(f"validation loss of {name}", flush=True)
        task, index, batches = open_split(a, ckpt, "val")
        # the KL weight at the end of pretraining: a schedule restarted at epoch 0 would score with weight 0
        task.hparams["beta_schedule"] = {"kind": "constant", "value": final_beta(base_config(Path(ckpt), None, False))}
        torch.manual_seed(0)
        rec, sizes = [], []
        ranks = len(gpu_list(a))
        order = np.resize(np.arange(len(index)), -(-len(index) // ranks) * ranks)        # torch's DistributedSampler
        for rank in range(ranks):
            for i, b in batches(order[rank::ranks], a["batch_per_gpu"]):
                metrics = task.compute_loss_and_metrics(b, i, "val")[1]
                rec.append({k: float(v) for k, v in metrics.items() if not torch.is_tensor(v) or v.numel() == 1})
                sizes.append(len(b.guid))
        df = pd.DataFrame(rec)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.mul(sizes, axis=0).sum(min_count=1).div(sum(sizes)).rename(name).to_csv(path, index_label="metric")
        torch.cuda.empty_cache()
    return pd.read_csv(path, index_col=0)[name]


def mean_readouts(model, out, u, target, weight, lik: str) -> dict:
    """Per window, without a latent draw: NLL and squared error of both forecasts, their spread, and the UA's KL."""
    from teb_vae.lag_attn_cfs.eval import metrics as M

    mask, _, support = M.anchor_support(model, weight, out)
    y, cells = model._build_forecast_target(target, out["anchor_index"]), M.forecast_likelihood_terms(model)["cell_mask"]
    fc = {}
    nll, used = M.mean_decoded_block(model, {"base": (out["mu_prior"], None), "full": (out["mu_post"], None)}, y, mask,
                                     anchors=out["anchor_index"], likelihood=lik, persistence=out.get("persistence"),
                                     forecasts=fc)
    res = {}
    for b in ("base", "full"):
        e = M.masked_raw_error_sums(fc[b][0], y, mask, cell_mask=cells)
        res[f"{b}_mean"], res[f"mse_{b}"] = M._per_sample_mean(nll[b], used), e["sum_sq"] / e["n_coefficients"]
    e = M.masked_raw_error_sums(fc["full"][1], torch.zeros_like(y), mask, cell_mask=cells)
    res["logvar_full"] = e["sum_residual"] / e["n_coefficients"]
    res["clock"] = (M._per_sample_mean(out["kld_per_t"], support)
                    - M.source_null_kld_per_sample(model, out, u, support)["kld_source_null"])
    return {k: torch.where(used.sum(1) > 0, v, torch.nan).cpu().numpy() for k, v in res.items()}


@torch.no_grad()
def score(a, name: str, ckpt: str, split: str) -> str:
    """Per-window forecast scores with the recording's own UA and with another recording's UA."""
    path = f"{a['out']}/scores/{name}_{split}.csv"
    if os.path.isfile(path):
        return path
    import forecast_score as fs

    from teb_vae.lag_attn.nets.controls import groups_can_derange, make_derangement
    from teb_vae.lag_attn_cfs.eval.metrics import DENSE_ANCHOR_GEOMETRY as G, forward_kwargs, model_inputs

    print(f"score {name} on {split}", flush=True)
    task, index, batches = open_split(a, ckpt, split)
    model, lik = task.orig_model, str(task.hparams["likelihood"])
    rng = np.random.default_rng(123)                           # the same windows, order and noise for every checkpoint
    pick = np.concatenate([rng.permutation(g.index.values)[:a["windows_per_recording"]]
                           for _, g in index.groupby("guid")])
    index["sampled"], index["last2h"] = index.index.isin(pick), index.epoch >= -7200
    rows = rng.permutation(index.index[index.sampled | index.last2h].values)
    mean = lambda x: np.array([v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan for v in x])  # noqa: E731
    rec = []
    for i, b in batches(rows, a["score_batch"]):
        y_st, y_ph, u, target, weight = model_inputs(task, b)
        kw, n = forward_kwargs(task, b, u), len(b.guid)
        torch.manual_seed(i)
        out = model(y_st, y_ph, u, anchor_phase=G[0], anchor_stride=G[1], **kw)
        own = fs.scores(model, out, weight, target, lik)
        row = dict(base=mean(own["nll_base"]), full=mean(own["nll_full"]), gap=mean(own["pred_gap"]),
                   wrong=np.full(n, np.nan), **mean_readouts(model, out, u, target, weight, lik))
        if groups_can_derange(list(b.guid)):                   # another recording's UA, with that UA's own masks
            perm = make_derangement(n, torch.Generator().manual_seed(i), u.device, groups=list(b.guid))
            kw_wrong = {k: v if k == "target_step_valid" else v[perm] for k, v in kw.items()}
            torch.manual_seed(i)
            oth = model(y_st, y_ph, u[perm], anchor_phase=G[0], anchor_stride=G[1], **kw_wrong)
            row["wrong"] = mean(fs.scores(model, oth, weight, target, lik)["pred_gap"])
        rec.append(pd.DataFrame(row))
    df = pd.concat([index.loc[rows].reset_index(drop=True), pd.concat(rec, ignore_index=True)], axis=1)
    df["specific"] = df.gap - df.wrong
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    torch.cuda.empty_cache()
    return path


def summarize(a, split: str, files) -> None:
    """Original level and paired change per period and class, with a bootstrap over recordings."""
    data = {name: pd.read_csv(path) for name, path in files.items()}
    rng, rows = np.random.default_rng(0), []
    for period, flag in (("all", "sampled"), ("last2h", "last2h")):
        per = {name: df[df[flag]].assign(cls=df.subgroup.str.split("_").str[0]).groupby(["cls", "guid"])[COLS].mean()
               for name, df in data.items()}
        for cls in per["original"].index.unique("cls"):
            ref = per["original"].loc[cls]
            for name in [n for n in per if n != "original"]:
                d = per[name].loc[cls] - ref
                for c in COLS:
                    x = d[c].dropna().to_numpy()
                    ci = np.percentile(x[rng.integers(0, len(x), (2000, len(x)))].mean(1), [2.5, 97.5]) if len(x) else [np.nan] * 2
                    rows.append({"period": period, "class": cls, "model": name, "score": c, "recordings": len(x),
                                 "original": ref[c].mean(), "change": x.mean() if len(x) else np.nan,
                                 "ci_low": ci[0], "ci_high": ci[1]})
    out = pd.DataFrame(rows)
    out.to_csv(f"{a['out']}/scores/summary_{split}.csv", index=False)
    print(f"\n{split}: change against the original; every score is in scores/summary_{split}.csv\n"
          + out[out.score.isin(["full", "mse_full", "wrong", "specific"])].round(4).to_string(index=False), flush=True)


def main(a) -> None:
    os.chdir(ROOT)
    a = dict(a, out=os.path.abspath(a["out"]))
    os.makedirs(a["out"], exist_ok=True)
    if os.path.isfile(f"{a['out']}/core/core_model.ckpt"):     # keep the record of how that model was trained
        with open(f"{a['out']}/run_args.yaml") as f:
            old = yaml.safe_load(f)
        changed = [k for k in a if k not in NOT_TRAINING and old.get(k) != a[k]]
        if changed:
            raise SystemExit(f"{a['out']} holds a model trained with other values of {changed}: use a new out")
    with open(f"{a['out']}/run_args.yaml", "w") as f:
        yaml.safe_dump(a, f, sort_keys=False)
    check_inputs(a)
    val_loss(a, "original", a["ckpt"])
    tuned = finetune(a)
    models = {"original": a["ckpt"], "finetuned": tuned, "avg50": average(a, tuned), **a["also_score"]}
    losses = pd.DataFrame({n: val_loss(a, n, c) for n, c in models.items()})
    print("\nvalidation loss, all val windows (lower = better)\n"
          + losses.loc[["total_loss", "nll_full_block", "nll_base_block"]].round(3).to_string(), flush=True)
    for split in a["score_splits"]:
        summarize(a, split, {n: score(a, n, c, split) for n, c in models.items()})
    pack = f"{a['out']}/send_to_claude.tar"
    keep = (".csv", ".yaml", ".json", ".jsonl", ".log", ".txt")
    with tarfile.open(pack, "w") as t:
        for p in sorted(glob.glob(f"{a['out']}/**/*", recursive=True)):
            if os.path.isfile(p) and p.endswith(keep):
                t.add(p, arcname=os.path.relpath(p, a["out"]))
    print(f"\nDONE. Send {pack} ({os.path.getsize(pack) / 1e6:.1f} MB)\nFine-tuned: {tuned}\nAveraged:   {models['avg50']}")


_DATA = "/data1/fetal-heart-tracing/HDF5_Datasets"
_BUILD, _STEP = "2026-11-18", 1200                # the data available now: a window every 20 min
# _BUILD, _STEP = "2026-12-26-overlap50", 660     # the 50 % overlap build, once it is finished: swap the two lines
RUN_ARGS = dict(
    # The original checkpoint (epoch 277) and what it was pretrained with. All only read.
    ckpt=f"{_DATA}/output_results/lag-attn-trf-cfs-epoch=277.ckpt",
    stats=f"{_DATA}/2026-11-18/stats.hdf5",                       # keep these for ANY fine-tuning dataset
    pretrain_guids=f"{_DATA}/2026-11-18/pretraining_guids.csv",   # val/test must not hold any of these
    kfold_root=f"{_DATA}/{_BUILD}/k_fold_cross_validation_dataset",
    window_step_s=_STEP,           # the script stops if the files differ
    fold=1,
    out=f"{_DATA}/output_results/out_finetune_lr4e6_{_BUILD}",
    # ---- training ----
    train_subgroups=["acidosis_cs", "acidosis_no_cs", "hie_cs", "hie_no_cs",
                     "healthy_bg_cs", "healthy_bg_no_cs", "healthy_no_bg_cs", "healthy_no_bg_no_cs"],
    lr=4e-6,                       # the rate pretraining had at epoch 277
    lr_warmup_steps=150,           # updates; about one epoch on the 20-min data
    lr_decay_epochs=[6, 10],       # x0.1 at each
    max_epochs=12,
    patience=5,
    effective_batch=1792,          # segments per update over all GPUs; accumulation is derived from it
    batch_per_gpu=64,
    gpus=[1, 2, 3, 4, 5, 6, 7],    # None: the pretraining GPUs that exist on this machine, else GPU 0
    workers=8,                     # loader processes per GPU
    # ---- comparison ----
    also_score={"run1_avg50": f"{_DATA}/output_results/out_finetune/core_avg50/core_model.ckpt"},   # best so far; {} for none
    score_splits=["val"],          # later: ["val", "test"], then press Run again; only the missing scores are computed
    windows_per_recording=8,       # random windows; every window of the last 2 h is scored as well
    score_batch=64,
    score_device="cuda:0",
)

if __name__ == "__main__":
    main(RUN_ARGS)
