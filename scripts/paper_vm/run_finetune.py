r"""Fine-tune the pretrained core model on fold 1 (healthy + acidosis + HIE), then compare it with the original.

Edit ``RUN_ARGS`` at the bottom and press Run (PyCharm), or run ``python scripts/paper_vm/run_finetune.py``.
No classifier and no labels: the model, its loss and its statistics are those of pretraining; only the data change.

Strategy: the whole model trains at once at a low learning rate. Gradual unfreezing protects pretrained layers
from the large gradients of a new random head; there is no new head here, and in the pilot every partly frozen
arm did worse. What protects the weights instead: a short warm-up, a learning rate that decays, early stopping,
and a 50/50 weight average of the original and the fine-tuned model as a second candidate.

Steps (a finished step is skipped, so pressing Run again resumes; use a new ``out`` for new settings):
  1. check the paths and the window spacing, count recordings per class, refuse a recording shared between train,
     val and test, or a val/test recording the checkpoint was pretrained on;
  2. fine-tune on the ``train_subgroups`` of fold_<k>/train, keep the epoch with the best loss on the same
     subgroups of fold_<k>/val
     (``adverse_finetune.run_finetune``) -> ``out``/core/core_model.ckpt. The original file is only read;
  3. average original and fine-tuned weights -> ``out``/core_avg50/core_model.ckpt;
  4. score original, fine-tuned and averaged on every subgroup of ``score_splits``, on the same windows with the same noise
     -> ``out``/scores/*.csv and ``out``/scores/summary_<split>.csv;
  5. pack ``out``/send_to_claude.tar (no weights, no signals).

Reading the summary, per class, change against the original with a 95 % interval over recordings:
  full      forecast NLL with UA, nats per anchor; negative = better forecast.
  base      the same without UA.
  specific  gain from the recording's own UA minus gain from another recording's UA; positive = more coupling
            detected. ``gap`` alone is not enough: it also rises when the base forecast gets worse.
"""
from __future__ import annotations

import glob
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts", "paper_vm")]

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")   # a tracking server that is down cost 8 min of retries
COLS = ["base", "full", "gap", "wrong", "specific"]


def check_inputs(a) -> pd.DataFrame:
    """Fail before any GPU work: missing files, wrong window spacing, or leaked recordings. Returns the counts."""
    need = [a["ckpt"], os.path.join(os.path.dirname(a["ckpt"]), "resolved_config.yaml"), a["stats"], a["pretrain_guids"]]
    missing = [p for p in need if not os.path.isfile(p)]
    if missing:
        raise SystemExit(f"not found: {missing}")
    guids, rows, steps = {}, [], []
    for split in ("train", "val", "test"):
        files = sorted(glob.glob(f"{a['kfold_root']}/fold_{a['fold']}/{split}/*.hdf5"))
        if not files and split != "test":
            raise SystemExit(f"no shards in {a['kfold_root']}/fold_{a['fold']}/{split}")
        lacking = set(a["train_subgroups"]) - {os.path.basename(p)[:-5] for p in files}
        if lacking and files:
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
    step, n = np.unique(np.concatenate(steps), return_counts=True)
    print(f"most common window spacing: {step[n.argmax()]:g} s", flush=True)
    if step[n.argmax()] != a["window_step_s"]:
        raise SystemExit(f"expected {a['window_step_s']} s: wrong dataset folder?")
    df = pd.DataFrame(rows)
    df.to_csv(f"{a['out']}/counts.csv", index=False)
    df["class"] = df.subgroup.str.split("_").str[0]
    print(df.groupby(["split", "class"])[["recordings", "segments"]].sum().to_string(), flush=True)
    return df


def finetune(a) -> str:
    """Write the config delta and run the existing driver. Returns the fine-tuned checkpoint."""
    from teb_vae.lag_attn_transformer_cfs.adverse_finetune import main as driver

    with open(os.path.join(os.path.dirname(a["ckpt"]), "resolved_config.yaml")) as f:
        own = yaml.safe_load(f)["general_config"]["cuda_devices"]
    n = torch.cuda.device_count()
    gpus = a["gpus"] or [d for d in own if d < n] or [0]       # the pretraining GPUs that exist here, else GPU 0
    accum = max(1, round(a["effective_batch"] / (a["batch_per_gpu"] * len(gpus))))
    print(f"GPUs {gpus}, {a['batch_per_gpu']} per GPU x {accum} accumulation steps = "
          f"{a['batch_per_gpu'] * len(gpus) * accum} segments per update", flush=True)
    delta = {
        "general_config": {"lr_milestone": a["lr_decay_epochs"], "accumulate_grad_batches": accum,
                           "batch_size": {"train": a["batch_per_gpu"], "test": a["batch_per_gpu"]}},
        "model_config": {"VAE_model": {"freeze_target_path": False}},      # every module trains
        "dataset_config": {"stat_path": a["stats"], "dataloader_config": {"num_workers": a["workers"]}},
    }
    path = f"{a['out']}/finetune_overrides.yaml"
    with open(path, "w") as f:
        yaml.safe_dump(delta, f, sort_keys=False)
    driver(steps=["finetune"], pretrained_checkpoint=a["ckpt"], kfold_root=a["kfold_root"], fold=a["fold"],
           subgroups=a["train_subgroups"], output_dir=a["out"], lr=a["lr"], lr_warmup_steps=a["lr_warmup_steps"], patience=a["patience"],
           max_epochs=a["max_epochs"], cuda_devices=gpus, finetune_overrides=path)
    return f"{a['out']}/core/core_model.ckpt"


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


@torch.no_grad()
def score(a, name: str, ckpt: str, split: str) -> str:
    """Per-window forecast scores with the recording's own UA and with another recording's UA."""
    path = f"{a['out']}/scores/{name}_{split}.csv"
    if os.path.isfile(path):
        return path
    import forecast_score as fs
    from torch.utils.data import DataLoader, Subset

    from hdf5_dataset.hdf5_dataset import attribute_dict_collate
    from teb_vae.lag_attn_cfs.eval.metrics import DENSE_ANCHOR_GEOMETRY as G, forward_kwargs, model_inputs
    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import core

    dev = torch.device(a["score_device"])
    task = core.load_task(ckpt, dev)
    model = task.orig_model.eval()
    cfg = core.dataset_config(os.path.join(os.path.dirname(ckpt), "resolved_config.yaml"), None)["dataloader_config"]
    ds = core.open_dataset(cfg, sorted(glob.glob(f"{a['kfold_root']}/fold_{a['fold']}/{split}/*.hdf5")), a["stats"])
    ix = core.build_index(ds)
    index = pd.DataFrame({k: ix[k] for k in ("guid", "epoch", "subgroup")})
    rng = np.random.default_rng(123)                           # the same windows, order and noise for every checkpoint
    rows = np.concatenate([rng.permutation(g.index.values)[:a["windows_per_recording"]]
                           for _, g in index.groupby("guid")])
    rows = rng.permutation(rows)
    loader = DataLoader(Subset(ds, [int(i) for i in rows]), batch_size=a["score_batch"], num_workers=a["workers"],
                        collate_fn=attribute_dict_collate, multiprocessing_context="fork" if a["workers"] else None)
    lik, rec = str(task.hparams["likelihood"]), []
    mean = lambda x: np.array([v[np.isfinite(v)].mean() if np.isfinite(v).any() else np.nan for v in x])  # noqa: E731
    for i, b in enumerate(loader):
        b = task.transfer_batch_to_device(b, dev, 0)
        y_st, y_ph, u, target, weight = model_inputs(task, b)
        kw, n = forward_kwargs(task, b, u), len(b.guid)
        perm = (torch.arange(n, device=dev) + n // 2) % n      # another recording's UA, with that UA's own masks
        kw_wrong = {k: v[perm] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v for k, v in kw.items()}
        torch.manual_seed(i)
        own = fs.scores(model, model(y_st, y_ph, u, anchor_phase=G[0], anchor_stride=G[1], **kw), weight, target, lik)
        torch.manual_seed(i)
        oth = fs.scores(model, model(y_st, y_ph, u[perm], anchor_phase=G[0], anchor_stride=G[1], **kw_wrong),
                        weight, target, lik)
        same = np.array([b.guid[j] == b.guid[int(perm[j])] for j in range(n)])
        rec.append(pd.DataFrame(dict(base=mean(own["nll_base"]), full=mean(own["nll_full"]), gap=mean(own["pred_gap"]),
                                     wrong=np.where(same, np.nan, mean(oth["pred_gap"])))))
        if i % 20 == 0:
            print(f"score {name} {split}: batch {i + 1}/{len(loader)}", flush=True)
    df = pd.concat([index.loc[rows].reset_index(drop=True), pd.concat(rec, ignore_index=True)], axis=1)
    df["specific"] = df.gap - df.wrong
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    del task, model
    torch.cuda.empty_cache()
    return path


def summarize(a, split: str, files) -> None:
    """Original level and paired change per class, with a bootstrap over recordings."""
    per = {}
    for name, path in files.items():
        df = pd.read_csv(path)
        df["class"] = df.subgroup.str.split("_").str[0]
        per[name] = df.groupby(["class", "guid"])[COLS].mean()
    rng, rows = np.random.default_rng(0), []
    for cls in per["original"].index.unique("class"):
        ref = per["original"].loc[cls]
        for name in [n for n in per if n != "original"]:
            d = per[name].loc[cls] - ref
            for c in COLS:
                x = d[c].dropna().to_numpy()
                ci = np.percentile(x[rng.integers(0, len(x), (2000, len(x)))].mean(1), [2.5, 97.5]) if len(x) else [np.nan] * 2
                rows.append({"class": cls, "model": name, "score": c, "recordings": len(x), "original": ref[c].mean(),
                             "change": x.mean() if len(x) else np.nan, "ci_low": ci[0], "ci_high": ci[1]})
    out = pd.DataFrame(rows)
    out.to_csv(f"{a['out']}/scores/summary_{split}.csv", index=False)
    print(f"\n{split}: change against the original (full/base: negative = better; specific: positive = better)\n"
          + out.round(3).to_string(index=False), flush=True)


def main(a) -> None:
    os.chdir(ROOT)
    a = dict(a, out=os.path.abspath(a["out"]))
    os.makedirs(a["out"], exist_ok=True)
    with open(f"{a['out']}/run_args.yaml", "w") as f:
        yaml.safe_dump(a, f, sort_keys=False)
    check_inputs(a)
    tuned = finetune(a)
    models = {"original": a["ckpt"], "finetuned": tuned, "avg50": average(a, tuned)}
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
RUN_ARGS = dict(
    # The checkpoint of the first fine-tuning run (epoch 277) and what it was pretrained with. All only read.
    ckpt=f"{_DATA}/output_results/lag-attn-trf-cfs-epoch=277.ckpt",
    stats=f"{_DATA}/2026-11-18/stats.hdf5",                       # keep these for ANY fine-tuning dataset
    pretrain_guids=f"{_DATA}/2026-11-18/pretraining_guids.csv",   # val/test must not hold any of these
    # When the 50 % overlap build is ready, change: kfold_root to its folder, window_step_s=660,
    # a new out, and (1.8x more updates per epoch) lr_decay_epochs=[2, 4], max_epochs=6, patience=4.
    kfold_root=f"{_DATA}/2026-11-18/k_fold_cross_validation_dataset",
    window_step_s=1200,            # window spacing of that build; the script stops if the files differ
    fold=1,
    out=f"{_DATA}/output_results/out_finetune_adverse37",
    # ---- training ----
    # Without healthy_no_bg_no_cs (58 % of the segments, and most of pretraining) the adverse share goes from
    # 15 % to 37 %. The comparison below still covers all eight subgroups.
    train_subgroups=["acidosis_cs", "acidosis_no_cs", "hie_cs", "hie_no_cs",
                     "healthy_bg_cs", "healthy_bg_no_cs", "healthy_no_bg_cs"],
    lr=1e-5,                       # the first run was flat at 2e-5 and gained only after the decay
    lr_warmup_steps=50,            # updates
    lr_decay_epochs=[3, 5],        # x0.1 at each: 1e-5, then 1e-6, then 1e-7
    max_epochs=7,
    patience=5,                    # longer than the first phase, so a flat start cannot stop the run before the decay
    effective_batch=448,           # segments per update over all GPUs; accumulation is derived from it
    batch_per_gpu=64,
    gpus=[1, 2, 3, 4, 5, 6, 7],    # None: the pretraining GPUs that exist on this machine, else GPU 0
    workers=8,                     # loader processes per GPU
    # ---- comparison ----
    score_splits=["val"],          # later: ["val", "test"], then press Run again; only the missing scores are computed
    windows_per_recording=8,
    score_batch=64,
    score_device="cuda:0",
)

if __name__ == "__main__":
    main(RUN_ARGS)
