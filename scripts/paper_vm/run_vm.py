r"""Paper runs on one GPU machine, for one or more checkpoints (tuned for 48 GB VRAM, strict FP32).

Edit ``RUN_ARGS`` at the bottom and press Run (PyCharm), or run ``python scripts/paper_vm/run_vm.py``.
Works from any working directory: it moves to the repo root itself.

Steps (each skipped when its output exists, so pressing Run again resumes; a new checkpoint added to
``checkpoints`` runs only its own steps). CPU-only steps run on a background pool (``overlap_cpu``)
while the single GPU moves on.
 shared, once:
  0. inputs: fold shards -> minimal format (``fold_shards``), or unpack ``inputs_tar`` (source B)
     after its SHA-256 check.
  1. ``build_population.py`` -> ``data`` (re-cut at ``overlap``, healthy balanced, stock builder,
     all in ``test/``, ``lzf`` scratch compression, CPU/GPU pipelined); ``check_rebuild``.
  2. per $H$ in ``horizons`` and ``analysis_horizons``: ``subset_shards.py``
     ($H < \text{last\_hours}$), in the background.
  3. decel screen of every recording (``analyses/decel_screen.py``) -> ``out``/decel_screen/, in
     the background.
 per checkpoint, in ``out``/<name>/:
  4. per $H$ in ``horizons``: ``lag_analysis`` GPU pass (``--no-report``, then ``--report-only`` in
     the background), ``make_overrides.py`` + ``eval/run.py``, then ``verify`` in the background.
  5. per $H$ in ``analysis_horizons``: population dump over the last-$H$-h windows (null partner
     inside $H$), then the five analyses (population_te, lag_te, contraction_te, clinical_te,
     latent_geometry) -> analyses/last<H>h/<analysis>/.
 6. ``summarize.py`` over every checkpoint x analysis horizon -> ``out``/summary/.
 7. Wait for all background jobs, then pack ``out``/send_to_claude.tar (no pdf/html; png only from
    the analyses). Send that file.

Logs: ``out``/logs/*.log; one line per step in ``out``/logs/run_vm.log. A failed analysis is logged
and skipped, the rest runs; the list of failures is printed at the end.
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
ANALYSES = ("population_te", "lag_te", "contraction_te", "clinical_te", "latent_geometry")
PER_CKPT = ("lag_analysis_last", "eval_last", "eval_overrides_last", "population_dump")  # names of step 4-5 outputs


def sha256(path: str) -> str:
    """Return the hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def stat_path_of(ckpt: str) -> str:
    """Return ``dataset_config.stat_path`` from the ``resolved_config.yaml`` beside ``ckpt``."""
    import yaml
    with open(os.path.join(os.path.dirname(ckpt), "resolved_config.yaml")) as f:
        return yaml.safe_load(f)["dataset_config"]["stat_path"]


def main(a: Dict[str, Any]) -> None:
    """Run the end-to-end paper pipeline for every checkpoint, with CPU/GPU step overlap."""
    os.chdir(ROOT)
    out, py = a["out"], sys.executable
    data = a["data"] or f"tmp/dataset/pop_last{a['last_hours']:g}h_ov{a['overlap']:g}"
    os.makedirs(f"{out}/logs", exist_ok=True)
    log_lock = threading.Lock()
    failed: List[str] = []

    def log(msg: str) -> None:
        line = f"[{time.strftime('%F %T')}] {msg}"
        with log_lock:
            print(line, flush=True)
            with open(f"{out}/logs/run_vm.log", "a", encoding="utf-8") as lf:
                lf.write(line + "\n")

    def run(cmd: Sequence[str], name: str, check: bool = True, echo: bool = True) -> bool:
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
        if rc:
            failed.append(name)
        return rc == 0

    comp = str(a.get("compression", "lzf"))
    build_workers = int(a.get("build_workers", min(8, max(1, os.cpu_count() or 1))))
    scatter_batch = int(a.get("scatter_batch", 256))
    dump_batch = int(a.get("dump_batch", 256))
    dump_workers = int(a.get("dump_workers", min(8, max(1, os.cpu_count() or 1))))
    overlap_cpu = bool(a.get("overlap_cpu", True))

    if a["run_analyses"]:                             # fail now, not after hours of GPU work
        miss = [m for m in ("statsmodels", "sklearn", "scipy", "pyarrow", "matplotlib", "yaml")
                if subprocess.run([py, "-c", f"import {m}"], capture_output=True).returncode]
        if miss:
            raise SystemExit(f"missing Python packages {miss}: pip install statsmodels scikit-learn scipy pyarrow "
                             "matplotlib pyyaml (PyCharm: Settings > Python Interpreter > +), then press Run again")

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
    cks = [dict(c) for c in a["checkpoints"]]
    names = [c["name"] for c in cks]
    if len(set(names)) != len(names) or any(n in ("logs", "summary", "decel_screen") or "/" in n for n in names):
        raise SystemExit(f"checkpoint names must be unique folder names: {names}")
    needed = [*minimal] + [p for c in cks for p in (c["ckpt"], os.path.join(os.path.dirname(c["ckpt"]), "resolved_config.yaml"))]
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
    for c in cks:                                     # default: the TRAINING stats named in the checkpoint's config
        if os.path.exists(c["ckpt"]):
            c["stats"] = c.get("stats") or stat_path_of(c["ckpt"])
            needed.append(c["stats"])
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
    for c in cks:
        log(f"checkpoint {c['name']}: {c['ckpt']} (SHA-256 {sha256(c['ckpt'])[:16]}), stats {c['stats']}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to this interpreter: pick the right Python interpreter in PyCharm")

    # ---------------------------------------------------------------- shared: dataset, horizon subsets, screen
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

    # Background CPU pool: runs CPU-only steps (subset_shards, decel screen, lag --report-only, verify)
    # concurrently while the single GPU executes lag_analysis / eval / population_dump.
    bg_futures: List[Future] = []
    bg_pool = ThreadPoolExecutor(max_workers=2) if overlap_cpu else None

    def submit_bg(cmd: Sequence[str], name: str, check: bool = True) -> Future | None:
        if bg_pool is None:
            run(cmd, name, check=check, echo=True)
            return None
        log(f"queue bg {name}")
        fut = bg_pool.submit(run, cmd, name, check, False)
        bg_futures.append(fut)
        return fut

    def wait(fut: Future | None) -> None:
        if fut is not None:
            fut.result()

    try:
        tests: Dict[float, str] = {}                  # windows ending in the last h hours; also the dump inputs
        subset_futures: Dict[float, Future | None] = {}
        for h in sorted(set(a["horizons"]) | set(a["analysis_horizons"] if a["run_analyses"] else [])):
            tests[h] = f"{data}/test" if h >= a["last_hours"] else f"{data}_last{h:g}h/test"
            if not os.path.isdir(tests[h]):
                subset_futures[h] = submit_bg(
                    [
                        py, f"{HERE}/subset_shards.py",
                        "--src", f"{data}/test",
                        "--hours", str(h),
                        "--out", tests[h],
                        "--compression", comp,
                        "--workers", str(min(8, build_workers)),
                    ],
                    f"subset_{h:g}h",
                )
        screen = f"{out}/decel_screen/guid_screen.csv"
        screen_future = None
        if a["run_analyses"] and not os.path.exists(screen):
            os.makedirs(os.path.dirname(screen), exist_ok=True)
            screen_future = submit_bg(
                [py, f"{HERE}/analyses/decel_screen.py", "--minimal-dir", a["minimal_dir"], "--out", screen],
                "decel_screen",
            )

        # runs of the single-checkpoint kit wrote steps 4-5 straight into `out`: move them to the first checkpoint's
        # folder (the lag analysis progress file stays valid: its key holds checkpoint, shards and stats, not the
        # output folder)
        old = [p for p in glob.glob(f"{out}/*") if os.path.basename(p).startswith(PER_CKPT)]
        if old and not os.path.isdir(f"{out}/{names[0]}"):
            os.makedirs(f"{out}/{names[0]}")
            for p in old:
                shutil.move(p, f"{out}/{names[0]}/")
            log(f"moved {len(old)} outputs of the earlier single-checkpoint run into {out}/{names[0]}/")

        # ---------------------------------------------------------------- per checkpoint
        runs = []
        for c in cks:
            d, n, ck, st = f"{out}/{c['name']}", c["name"], c["ckpt"], c["stats"]
            os.makedirs(d, exist_ok=True)
            for h in a["horizons"]:
                wait(subset_futures.get(h))
                lag = f"{d}/lag_analysis_last{h:g}h"
                if not os.path.isdir(lag + "_send"):
                    lag_cmd = [
                        py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.lag_analysis",
                        "--checkpoint", ck,
                        "--shards", f"{tests[h]}/*.hdf5",
                        "--stats", st,
                        "--out", lag,
                        "--max-hours", str(h),
                        "--max-guids", "0",
                        "--batch-size", str(a["lag_batch"]),
                        "--num-workers", str(a["lag_workers"]),
                        "--device", a["device"],
                    ]
                    if overlap_cpu:
                        run([*lag_cmd, "--no-report"], f"{n}_lag_analysis_{h:g}h")
                        submit_bg(
                            [py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.lag_analysis", "--report-only", "--out", lag],
                            f"{n}_lag_report_{h:g}h",
                        )
                    else:
                        run(lag_cmd, f"{n}_lag_analysis_{h:g}h")

                ev = f"{d}/eval_last{h:g}h"
                if not os.path.isdir(f"{ev}/eval_results_send"):
                    ov = f"{d}/eval_overrides_last{h:g}h.yaml"
                    run(
                        [
                            py, f"{HERE}/make_overrides.py",
                            "--test-dir", tests[h],
                            "--stats", st,
                            "--out", ov,
                            "--batch-size", str(a["eval_batch"]),
                            "--oracle-cap", str(a["oracle_cap"]),
                            "--max-hours", str(h),
                        ],
                        f"{n}_overrides_{h:g}h",
                    )
                    run(
                        [
                            py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.run",
                            "--checkpoint", ck,
                            "--overrides", ov,
                            "--output-dir", ev,
                            "--device", a["device"],
                        ],
                        f"{n}_eval_{h:g}h",
                    )
                    submit_bg(
                        [py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.verify", f"{ev}/eval_results/summary.json"],
                        f"{n}_verify_{h:g}h",
                        check=False,
                    )

            # one dump per analysis horizon, over that horizon's windows only: the UA-swap partner (window i + n//2 of
            # the same recording) then lies inside the horizon. Subsets of the 12-h dump would keep 12-h partners,
            # which lowers null K and inflates dK (tmp/paper/reports/horizon_comparison.md, section 3).
            for h in a["analysis_horizons"] if a["run_analyses"] else [a["last_hours"]] if a["run_dump"] else []:
                wait(subset_futures.get(h))
                dh = f"{d}/population_dump" if h >= a["last_hours"] else f"{d}/population_dump_last{h:g}h"
                if not os.path.exists(f"{dh}/arrays.npz"):
                    if not run(
                        [
                            py, f"{HERE}/population_dump.py",
                            "--checkpoint", ck,
                            "--stats", st,
                            "--data", os.path.dirname(tests.get(h, f"{data}/test")),
                            "--out", dh,
                            "--batch", str(dump_batch),
                            "--num-workers", str(dump_workers),
                            "--device", a["device"],
                        ],
                        f"{n}_population_dump_{h:g}h",
                        check=False,
                    ):
                        continue
                if not a["run_analyses"]:
                    continue
                wait(screen_future)
                ad = f"{d}/analyses/last{h:g}h"
                for an in ANALYSES:
                    if os.path.exists(f"{ad}/{an}/.done"):      # results.json is written before the figures
                        continue
                    extra = ["--screen", screen, "--stats", st] if an == "contraction_te" else []
                    if run([py, f"{HERE}/analyses/{an}.py", "--dump", dh, "--out", f"{ad}/{an}", *extra],
                           f"{n}_{an}_{h:g}h", check=False):
                        open(f"{ad}/{an}/.done", "w").close()
                runs.append(f"{n}_{h:g}h={ad}")

        if runs and os.path.exists(f"{HERE}/summarize.py"):
            run([py, f"{HERE}/summarize.py", "--runs", *runs, "--out", f"{out}/summary"], "summarize", check=False)

        # Wait for every background CPU job (reports, verifies) before packing results.
        for fut in bg_futures:
            fut.result()
    finally:
        if bg_pool is not None:
            bg_pool.shutdown(wait=True)

    # ---------------------------------------------------------------- pack
    for f in ("selection.csv", "split_guids.csv", "dataset_files.yaml"):
        if os.path.exists(f"{data}/{f}"):
            shutil.copy(f"{data}/{f}", out)
    pack = f"{out}/send_to_claude.tar"
    items = glob.glob(f"{out}/*.yaml") + glob.glob(f"{out}/*.csv") + glob.glob(f"{out}/*.json")
    for p in ("logs", "summary", "decel_screen"):
        items += glob.glob(f"{out}/{p}")
    for n in names:
        items += (glob.glob(f"{out}/{n}/*_send") + glob.glob(f"{out}/{n}/eval_last*/eval_results_send")
                  + glob.glob(f"{out}/{n}/*.yaml") + glob.glob(f"{out}/{n}/analyses"))
        if a["send_dump"]:
            items += glob.glob(f"{out}/{n}/population_dump")
    keep_png = lambda name: "/analyses/" in f"/{name}" or name.startswith("summary/")  # noqa: E731
    skip = lambda ti: None if ti.name.endswith((".pdf", ".html")) or (ti.name.endswith(".png") and not keep_png(ti.name)) else ti  # noqa: E731
    with tarfile.open(pack, "w") as t:
        for p in sorted(items):
            t.add(p, arcname=os.path.relpath(p, out), filter=skip)
    if failed:
        log(f"FAILED steps (see their logs; press Run again to retry them): {failed}")
    log(f"DONE. Send {os.path.abspath(pack)} ({os.path.getsize(pack) / 1e6:.0f} MB), SHA-256 {sha256(pack)}")


RUN_ARGS = dict(
    # Checkpoints to evaluate: one output folder `out`/<name> each. Add a new checkpoint as one more line and press Run:
    # the shared steps and the finished checkpoints are skipped. resolved_config.yaml must sit beside each .ckpt.
    # stats: the TRAINING stats; None = dataset_config.stat_path of that resolved_config.yaml.
    # Only lag_attn_transformer_cfs checkpoints (its IRF/hybrid variants included).
    checkpoints=[
        dict(name="ckpt199", ckpt="/data/deid/isilon/MS_model/q3_2026/lag_attn_transformer_cfs_new/2026-12-08--[21-17]-lag_attn_trf_cfs_s8_revised/model_checkpoints/lag-attn-trf-cfs-epoch=221 - Copy.ckpt",
             stats="/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/stats.hdf5"),
        # dict(name="ckpt249", ckpt="tmp/checkpoint249/lag-attn-trf-cfs-epoch=249.ckpt", stats=None),
    ],
    # Data source A: built fold shards on this machine (quality build). All splits are used alike as evaluation data.
    # Use the k-fold set of the SAME build as the checkpoints' pretraining set (2026-11-18): its GUIDs are disjoint
    # from pretraining by construction. Set to None to use source B.
    fold_shards=[
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/fold_1/train/*.hdf5",
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/fold_1/val/*.hdf5",
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/fold_1/test/*.hdf5",
        "/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/k_fold_cross_validation_dataset/test/*.hdf5",  # holdout mode
    ],
    # Data source B: the minimal export (vm_inputs.tar at the repo root, unpacked once if inputs are missing).
    inputs_tar="vm_inputs.tar",
    inputs_sha256="e9b14a4e058222fd53b7b702de1bc714ae61a59cc5c3dbb857a82096651a339c",
    # ckpt="/data/deid/isilon/MS_model/q3_2026/lag_attn_transformer_cfs_new/2026-12-08--[21-17]-lag_attn_trf_cfs_s8_revised/model_checkpoints/lag-attn-trf-cfs-epoch=199 - Copy.ckpt",   # checkpoint 199; resolved_config.yaml beside it
    stats="/data1/fetal-heart-tracing/HDF5_Datasets/2026-11-18/stats.hdf5",  # the TRAINING stats (stat_path of its config)
    minimal_dir="tmp/dataset",                        # acidosis.hdf5 healthy.hdf5 hie.hdf5
    last_hours=12,
    overlap=0.5,                                      # 0.5879 = decoded steps tile each recording exactly
    balance_healthy=True,
    horizons=[12, 4],                                 # each: lag analysis + main eval; [12] halves the time
    analysis_horizons=[12, 6, 4],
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
    overlap_cpu=True,                                 # run subset_shards, decel screen, lag --report-only, verify on CPU
    oracle_cap=16384,                                 # sufficiency probe cache: ~0.25 MB host RAM per segment
    run_dump=True,
    run_analyses=True,                                # decel screen, per-horizon dumps, five analyses, summary
    send_dump=True,                                   # pack each checkpoint's 12-h population dump (~240 MB each)
)

if __name__ == "__main__":
    main(RUN_ARGS)
