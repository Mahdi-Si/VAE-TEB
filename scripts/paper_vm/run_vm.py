r"""Paper evals of checkpoint 199 on one GPU machine (tuned for 48 GB VRAM, strict FP32).

Edit ``RUN_ARGS`` at the bottom and press Run (PyCharm), or run ``python scripts/paper_vm/run_vm.py``.
Works from any working directory: it moves to the repo root itself.

Steps (each skipped when its output exists, so pressing Run again resumes):
 0. inputs: if the checkpoint, stats or minimal files are missing and ``inputs_tar`` exists, check
    its SHA-256 and unpack it at the repo root.
 1. ``build_population.py`` -> ``data`` (re-cut at ``overlap``, healthy balanced, stock builder,
    all in ``test/``, ``lzf`` scratch compression, CPU/GPU pipelined).
 2. per horizon $H$ in ``horizons``:
    - ``subset_shards.py`` ($H < \text{last\_hours}$) launched asynchronously on CPU as soon as the
      build completes, overlapping with the first GPU pass;
    - ``lag_analysis`` GPU pass (``--no-report``), followed immediately by ``--report-only``
      launched asynchronously on CPU while the GPU moves on to the main eval;
    - ``make_overrides.py`` + ``eval/run.py`` (pure-CPU analyses overlap with GPU analyses inside
      the runner) + ``verify`` asynchronously on CPU.
 3. ``population_dump.py`` over ``data`` (``run_dump``).
 4. Wait for all background CPU jobs, then pack ``out/send_to_claude.tar`` (tables only; no
    png/pdf/html).

Logs: ``out/logs/*.log``; one line per step in ``out/logs/run_vm.log``.
"""
from __future__ import annotations

import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Dict, List, Sequence

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = "scripts/paper_vm"


def sha256(path: str) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main(a: Dict[str, Any]) -> None:
    """Run the end-to-end paper evaluation pipeline with CPU/GPU step overlap."""
    os.chdir(ROOT)
    out, py = a["out"], sys.executable
    data = a["data"] or f"tmp/dataset/pop_last{a['last_hours']:g}h_ov{a['overlap']:g}"
    os.makedirs(f"{out}/logs", exist_ok=True)
    log_lock = threading.Lock()

    def log(msg: str) -> None:
        line = f"[{time.strftime('%F %T')}] {msg}"
        with log_lock:
            print(line, flush=True)
            with open(f"{out}/logs/run_vm.log", "a", encoding="utf-8") as lf:
                lf.write(line + "\n")

    def run(cmd: Sequence[str], name: str, check: bool = True, echo: bool = True) -> int:
        log(f"start {name}: {' '.join(cmd)}")
        with open(f"{out}/logs/{name}.log", "a", encoding="utf-8") as lf:
            p = subprocess.Popen(
                list(cmd),
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert p.stdout is not None
            for line in p.stdout:
                if echo:
                    sys.stdout.write(line)
                lf.write(line)
            rc = p.wait()
        log(f"end {name}: exit {rc}")
        if rc and check:
            raise SystemExit(
                f"{name} failed (exit {rc}); see {out}/logs/{name}.log. Fix and press Run again to resume."
            )
        return rc

    comp = str(a.get("compression", "lzf"))
    build_workers = int(a.get("build_workers", min(8, max(1, os.cpu_count() or 1))))
    scatter_batch = int(a.get("scatter_batch", 256))
    dump_batch = int(a.get("dump_batch", 256))
    dump_workers = int(a.get("dump_workers", min(8, max(1, os.cpu_count() or 1))))
    overlap_cpu = bool(a.get("overlap_cpu", True))

    if a["fold_shards"]:                              # minimal-format files made from built fold shards
        a = dict(a, minimal_dir=f"{out}/minimal_from_folds", inputs_tar=None)
        if not os.path.exists(f"{a['minimal_dir']}/hie.hdf5"):
            run(
                [
                    py, f"{HERE}/fold_to_minimal.py",
                    "--shards", *a["fold_shards"],
                    "--out", a["minimal_dir"],
                    "--compression", comp,
                    "--workers", str(min(3, build_workers)),
                ],
                "fold_to_minimal",
            )
    minimal = [f"{a['minimal_dir']}/{c}.hdf5" for c in ("acidosis", "healthy", "hie")]
    cfg = os.path.join(os.path.dirname(a["ckpt"]), "resolved_config.yaml")
    needed = [a["ckpt"], cfg, a["stats"], *minimal]
    if not all(map(os.path.exists, needed)) and a["inputs_tar"] and os.path.exists(a["inputs_tar"]):
        log(f"checking {a['inputs_tar']}")
        got = sha256(a["inputs_tar"])
        if got != a["inputs_sha256"]:
            raise SystemExit(f"{a['inputs_tar']}: SHA-256 {got}, expected {a['inputs_sha256']}; copy it again")
        with tarfile.open(a["inputs_tar"]) as t:
            try:
                t.extractall(ROOT, filter="data")
            except TypeError:                                 # Python without tar extraction filters
                t.extractall(ROOT)
        log("inputs unpacked")
    missing = [p for p in needed if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"missing inputs: {missing}")

    import torch

    gpu_info = (
        f"{torch.cuda.get_device_name(0)} ({torch.cuda.get_device_properties(0).total_memory / (1024**3):.0f} GB)"
        if torch.cuda.is_available()
        else "NONE"
    )
    log(
        f"repo {ROOT}; HEAD {subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}; "
        f"torch {torch.__version__}; GPU {gpu_info}; CPUs {os.cpu_count()}; "
        f"free disk {shutil.disk_usage(ROOT).free / 1e9:.0f} GB"
    )
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to this interpreter: pick the right Python interpreter in PyCharm")

    if not os.path.isdir(f"{data}/test"):
        run(
            [
                py, f"{HERE}/build_population.py",
                "--minimal-paths", *minimal,
                "--output-dir", data,
                "--last-hours", str(a["last_hours"]),
                "--overlap", str(a["overlap"]),
                "--balance-healthy" if a["balance_healthy"] else "--no-balance-healthy",
                "--device", a["device"],
                "--scatter-batch-size", str(scatter_batch),
                "--compression", comp,
                "--workers", str(build_workers),
            ],
            "build",
        )
    chk = f"{out}/check_rebuild.json"
    if a["fold_shards"] and not os.path.exists(chk):
        run(
            [py, f"{HERE}/check_rebuild.py", "--rebuilt", f"{data}/test", "--source", *a["fold_shards"], "--out", chk],
            "check_rebuild",
        )
    if a["build_only"]:
        log("build_only: stopping after the build")
        return

    # Background CPU pool: runs CPU-only steps (subset_shards, lag_analysis --report-only, verify)
    # concurrently while the single GPU executes lag_analysis / eval / population_dump.
    bg_futures: List[Future] = []
    subset_futures: Dict[float, Future] = {}
    bg_pool = ThreadPoolExecutor(max_workers=2) if overlap_cpu else None

    def submit_bg(cmd: Sequence[str], name: str, check: bool = True) -> Future | None:
        if bg_pool is None:
            run(cmd, name, check=check, echo=True)
            return None
        log(f"queue bg {name}")
        fut = bg_pool.submit(run, cmd, name, check, False)
        bg_futures.append(fut)
        return fut

    try:
        # Kick off all horizon shard subsets on CPU immediately so they finish while GPU runs h=12h.
        for h in a["horizons"]:
            if h != a["last_hours"]:
                test_h = f"{data}_last{h:g}h/test"
                if not os.path.isdir(test_h):
                    fut = submit_bg(
                        [
                            py, f"{HERE}/subset_shards.py",
                            "--src", f"{data}/test",
                            "--hours", str(h),
                            "--out", test_h,
                            "--compression", comp,
                            "--workers", str(min(8, build_workers)),
                        ],
                        f"subset_{h:g}h",
                    )
                    if fut is not None:
                        subset_futures[h] = fut

        for h in a["horizons"]:
            if h in subset_futures:
                subset_futures[h].result()
            test = f"{data}/test" if h == a["last_hours"] else f"{data}_last{h:g}h/test"
            lag = f"{out}/lag_analysis_last{h:g}h"
            if not os.path.isdir(lag + "_send"):
                lag_cmd = [
                    py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.lag_analysis",
                    "--checkpoint", a["ckpt"],
                    "--shards", f"{test}/*.hdf5",
                    "--stats", a["stats"],
                    "--out", lag,
                    "--max-hours", str(h),
                    "--max-guids", "0",
                    "--batch-size", str(a["lag_batch"]),
                    "--num-workers", str(a["lag_workers"]),
                    "--device", a["device"],
                ]
                if overlap_cpu:
                    run([*lag_cmd, "--no-report"], f"lag_analysis_{h:g}h")
                    submit_bg(
                        [
                            py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.lag_analysis",
                            "--report-only", "--out", lag,
                        ],
                        f"lag_report_{h:g}h",
                    )
                else:
                    run(lag_cmd, f"lag_analysis_{h:g}h")

            ev = f"{out}/eval_last{h:g}h"
            if not os.path.isdir(f"{ev}/eval_results_send"):
                ov = f"{out}/eval_overrides_last{h:g}h.yaml"
                run(
                    [
                        py, f"{HERE}/make_overrides.py",
                        "--test-dir", test,
                        "--stats", a["stats"],
                        "--out", ov,
                        "--batch-size", str(a["eval_batch"]),
                        "--oracle-cap", str(a["oracle_cap"]),
                        "--max-hours", str(h),
                    ],
                    f"overrides_{h:g}h",
                )
                run(
                    [
                        py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.run",
                        "--checkpoint", a["ckpt"],
                        "--overrides", ov,
                        "--output-dir", ev,
                        "--device", a["device"],
                    ],
                    f"eval_{h:g}h",
                )
                submit_bg(
                    [py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.verify", f"{ev}/eval_results/summary.json"],
                    f"verify_{h:g}h",
                    check=False,
                )

        if a["run_dump"] and not os.path.exists(f"{out}/population_dump/arrays.npz"):
            run(
                [
                    py, f"{HERE}/population_dump.py",
                    "--checkpoint", a["ckpt"],
                    "--stats", a["stats"],
                    "--data", data,
                    "--out", f"{out}/population_dump",
                    "--batch", str(dump_batch),
                    "--num-workers", str(dump_workers),
                    "--device", a["device"],
                ],
                "population_dump",
            )

        # Wait for every background CPU job (reports, verifies) before packing results.
        for fut in bg_futures:
            fut.result()
    finally:
        if bg_pool is not None:
            bg_pool.shutdown(wait=True)

    for f in ("selection.csv", "split_guids.csv", "dataset_files.yaml"):
        if os.path.exists(f"{data}/{f}"):
            shutil.copy(f"{data}/{f}", out)
    pack = f"{out}/send_to_claude.tar"
    items = sorted(
        glob.glob(f"{out}/*_send")
        + glob.glob(f"{out}/eval_last*/eval_results_send")
        + glob.glob(f"{out}/*.yaml")
        + glob.glob(f"{out}/*.csv")
        + glob.glob(f"{out}/*.json")
        + [p for p in (f"{out}/population_dump", f"{out}/logs") if os.path.exists(p)]
    )
    skip = lambda ti: None if ti.name.endswith((".png", ".pdf", ".html")) else ti  # noqa: E731
    with tarfile.open(pack, "w") as t:
        for p in items:
            t.add(p, arcname=os.path.relpath(p, out), filter=skip)
    log(f"DONE. Send {os.path.abspath(pack)} ({os.path.getsize(pack) / 1e6:.0f} MB), SHA-256 {sha256(pack)}")


RUN_ARGS = dict(
    # Data source A: built fold shards on this machine (quality build). All splits are used alike as evaluation data.
    # Use the k-fold set of the SAME build as the checkpoint's pretraining set (2026-11-18): its GUIDs are disjoint
    # from pretraining by construction. Set to None to use source B.
    fold_shards=[
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/fold_1/train/*.hdf5",
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/fold_1/val/*.hdf5",
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/fold_1/test/*.hdf5",
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/test/*.hdf5",  # holdout mode
    ],
    # Data source B: the minimal export (vm_inputs.tar at the repo root, unpacked once if inputs are missing).
    inputs_tar="vm_inputs.tar",                       # put the tar at the repo root; unpacked once if inputs are missing
    inputs_sha256="e9b14a4e058222fd53b7b702de1bc714ae61a59cc5c3dbb857a82096651a339c",
    ckpt="tmp/checkpoint199/lag-attn-trf-cfs-epoch=199 - Copy.ckpt",   # checkpoint 199; resolved_config.yaml beside it
    stats="/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/stats.hdf5",  # the TRAINING stats (stat_path of its config)
    minimal_dir="tmp/dataset",                        # acidosis.hdf5 healthy.hdf5 hie.hdf5
    last_hours=12,
    overlap=0.5,                                      # 0.5879 = decoded steps tile each recording exactly
    balance_healthy=True,
    horizons=[12, 4],                                 # each: lag analysis + main eval; [12] halves the time
    build_only=False,                                 # True: stop after the dataset build (step 1)
    data=None,                                        # None: tmp/dataset/pop_last12h_ov0.5
    out="tmp/paper_eval_vm",
    device="cuda:0",
    # Tuned for one 48 GB VRAM GPU in strict FP32:
    lag_batch=128, lag_workers=8,
    eval_batch=128,
    dump_batch=256, dump_workers=8,
    scatter_batch=256, build_workers=8,
    compression="lzf",                                # local scratch shards: lzf is 5-15x faster than gzip-4
    overlap_cpu=True,                                 # run subset_shards, lag --report-only and verify concurrently on CPU
    oracle_cap=16384,                                 # sufficiency probe cache: ~0.25 MB host RAM per segment
    run_dump=True,
)

if __name__ == "__main__":
    main(RUN_ARGS)
