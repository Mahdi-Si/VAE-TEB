"""Paper runs on one GPU machine, for one or more checkpoints. Edit RUN_ARGS at the bottom and press Run (PyCharm), or
`python scripts/paper_vm/run_vm.py`. Works from any working directory: it moves to the repo root itself.

Steps (each skipped when its output exists, so pressing Run again resumes; a new checkpoint added to `checkpoints`
runs only its own steps):
 shared, once:
  0. inputs: fold shards -> minimal format (`fold_shards`), or unpack `inputs_tar` (source B).
  1. build_population.py -> `data` (re-cut at `overlap`, healthy balanced, stock builder, all in test/); check_rebuild.
  2. per H in `horizons` and `analysis_horizons`: subset_shards.py (H < last_hours).
  3. decel screen of every recording (analyses/decel_screen.py) -> `out`/decel_screen/guid_screen.csv.
 per checkpoint, in `out`/<name>/:
  4. per H in `horizons`: lag analysis, main eval + verify.
  5. per H in `analysis_horizons`: population dump over the last-H-h windows (null partner inside H), then the five
     analyses (population_te, lag_te, contraction_te, clinical_te, latent_geometry) -> analyses/last<H>h/<analysis>/.
 6. summarize.py over every checkpoint x analysis horizon -> `out`/summary/.
 7. `out`/send_to_claude.tar (no pdf/html; png only from the analyses). Send that file.
Logs: `out`/logs/*.log; one line per step in `out`/logs/run_vm.log. A failed analysis is logged and skipped, the rest
runs; the list of failures is printed at the end.
"""
import glob, hashlib, os, shutil, subprocess, sys, tarfile, time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HERE = "scripts/paper_vm"
ANALYSES = ("population_te", "lag_te", "contraction_te", "clinical_te", "latent_geometry")
PER_CKPT = ("lag_analysis_last", "eval_last", "eval_overrides_last", "population_dump")  # names of step 4-5 outputs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def stat_path_of(ckpt):
    import yaml
    with open(os.path.join(os.path.dirname(ckpt), "resolved_config.yaml")) as f:
        return yaml.safe_load(f)["dataset_config"]["stat_path"]


def main(a):
    os.chdir(ROOT)
    out, py = a["out"], sys.executable
    data = a["data"] or f"tmp/dataset/pop_last{a['last_hours']:g}h_ov{a['overlap']:g}"
    os.makedirs(f"{out}/logs", exist_ok=True)
    failed = []

    def log(msg):
        line = f"[{time.strftime('%F %T')}] {msg}"
        print(line, flush=True)
        open(f"{out}/logs/run_vm.log", "a").write(line + "\n")

    def run(cmd, name, check=True):
        log(f"start {name}: {' '.join(cmd)}")
        with open(f"{out}/logs/{name}.log", "a") as lf:
            p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                sys.stdout.write(line); lf.write(line)
            rc = p.wait()
        log(f"end {name}: exit {rc}")
        if rc and check:
            raise SystemExit(f"{name} failed (exit {rc}); see {out}/logs/{name}.log. Fix and press Run again to resume.")
        if rc:
            failed.append(name)
        return rc == 0

    if a["run_analyses"]:                             # fail now, not after hours of GPU work
        miss = [m for m in ("statsmodels", "sklearn", "scipy", "pyarrow", "matplotlib", "yaml")
                if subprocess.run([py, "-c", f"import {m}"], capture_output=True).returncode]
        if miss:
            raise SystemExit(f"missing Python packages {miss}: pip install statsmodels scikit-learn scipy pyarrow "
                             "matplotlib pyyaml (PyCharm: Settings > Python Interpreter > +), then press Run again")

    if a["fold_shards"]:                              # minimal-format files made from built fold shards
        a = dict(a, minimal_dir=f"{out}/minimal_from_folds", inputs_tar=None)
        if not os.path.exists(f"{a['minimal_dir']}/hie.hdf5"):
            run([py, f"{HERE}/fold_to_minimal.py", "--shards", *a["fold_shards"], "--out", a["minimal_dir"]], "fold_to_minimal")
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
    log(f"repo {ROOT}; HEAD {subprocess.run(['git', 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()}; "
        f"torch {torch.__version__}; GPU {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}; "
        f"free disk {shutil.disk_usage(ROOT).free / 1e9:.0f} GB")
    for c in cks:
        log(f"checkpoint {c['name']}: {c['ckpt']} (SHA-256 {sha256(c['ckpt'])[:16]}), stats {c['stats']}")
    if not torch.cuda.is_available():
        raise SystemExit("no CUDA GPU visible to this interpreter: pick the right Python interpreter in PyCharm")

    # ---------------------------------------------------------------- shared: dataset, horizon subsets, screen
    if not os.path.isdir(f"{data}/test"):
        run([py, f"{HERE}/build_population.py", "--minimal-paths", *minimal, "--output-dir", data,
             "--last-hours", str(a["last_hours"]), "--overlap", str(a["overlap"]),
             "--balance-healthy" if a["balance_healthy"] else "--no-balance-healthy", "--device", a["device"]], "build")
    chk = f"{out}/check_rebuild.json"
    if a["fold_shards"] and not os.path.exists(chk):
        run([py, f"{HERE}/check_rebuild.py", "--rebuilt", f"{data}/test", "--source", *a["fold_shards"], "--out", chk],
            "check_rebuild")
    if a["build_only"]:
        log("build_only: stopping after the build"); return
    tests = {}                                        # windows ending in the last h hours; also the dump inputs
    for h in sorted(set(a["horizons"]) | set(a["analysis_horizons"] if a["run_analyses"] else [])):
        tests[h] = f"{data}/test" if h >= a["last_hours"] else f"{data}_last{h:g}h/test"
        if not os.path.isdir(tests[h]):
            run([py, f"{HERE}/subset_shards.py", "--src", f"{data}/test", "--hours", str(h), "--out", tests[h]], f"subset_{h:g}h")
    screen = f"{out}/decel_screen/guid_screen.csv"
    if a["run_analyses"] and not os.path.exists(screen):
        os.makedirs(os.path.dirname(screen), exist_ok=True)
        run([py, f"{HERE}/analyses/decel_screen.py", "--minimal-dir", a["minimal_dir"], "--out", screen], "decel_screen")

    # runs of the single-checkpoint kit wrote steps 4-5 straight into `out`: move them to the first checkpoint's folder
    # (the lag analysis progress file stays valid: its key holds checkpoint, shards and stats, not the output folder)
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
            lag = f"{d}/lag_analysis_last{h:g}h"
            if not os.path.isdir(lag + "_send"):
                run([py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.lag_analysis", "--checkpoint", ck,
                     "--shards", f"{tests[h]}/*.hdf5", "--stats", st, "--out", lag, "--max-hours", str(h), "--max-guids", "0",
                     "--batch-size", str(a["lag_batch"]), "--num-workers", str(a["lag_workers"]), "--device", a["device"]],
                    f"{n}_lag_analysis_{h:g}h")
            ev = f"{d}/eval_last{h:g}h"
            if not os.path.isdir(f"{ev}/eval_results_send"):
                ov = f"{d}/eval_overrides_last{h:g}h.yaml"
                run([py, f"{HERE}/make_overrides.py", "--test-dir", tests[h], "--stats", st, "--out", ov,
                     "--batch-size", str(a["eval_batch"]), "--oracle-cap", str(a["oracle_cap"]), "--max-hours", str(h)],
                    f"{n}_overrides_{h:g}h")
                run([py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.run", "--checkpoint", ck, "--overrides", ov,
                     "--output-dir", ev, "--device", a["device"]], f"{n}_eval_{h:g}h")
                run([py, "-m", "teb_vae.lag_attn_transformer_cfs.eval.verify", f"{ev}/eval_results/summary.json"],
                    f"{n}_verify_{h:g}h", check=False)

        # one dump per analysis horizon, over that horizon's windows only: the UA-swap partner (window i + n//2 of
        # the same recording) then lies inside the horizon. Subsets of the 12-h dump would keep 12-h partners, which
        # lowers null K and inflates dK (tmp/paper/reports/horizon_comparison.md, section 3).
        for h in a["analysis_horizons"] if a["run_analyses"] else [a["last_hours"]] if a["run_dump"] else []:
            dh = f"{d}/population_dump" if h >= a["last_hours"] else f"{d}/population_dump_last{h:g}h"
            if not os.path.exists(f"{dh}/arrays.npz"):
                if not run([py, f"{HERE}/population_dump.py", "--checkpoint", ck, "--stats", st,
                            "--data", os.path.dirname(tests.get(h, f"{data}/test")), "--out", dh, "--batch", "64"],
                           f"{n}_population_dump_{h:g}h", check=False):
                    continue
            if not a["run_analyses"]:
                continue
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
        dict(name="ckpt199", ckpt="tmp/checkpoint199/lag-attn-trf-cfs-epoch=199 - Copy.ckpt", stats=None),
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
    minimal_dir="tmp/dataset",                        # acidosis.hdf5 healthy.hdf5 hie.hdf5
    last_hours=12,
    overlap=0.5,                                      # 0.5879 = decoded steps tile each recording exactly
    balance_healthy=True,
    horizons=[12, 4],                                 # lag analysis + main eval per checkpoint (GPU hours); [12] halves it
    analysis_horizons=[12, 6, 4],                     # per H: population dump (GPU) + five analyses (CPU, minutes)
    build_only=False,                                 # True: stop after the dataset build (step 1)
    data=None,                                        # None: tmp/dataset/pop_last12h_ov0.5
    out="tmp/paper_eval_vm",
    device="cuda:0",
    lag_batch=64, lag_workers=4,
    eval_batch=128,
    oracle_cap=16384,                                 # sufficiency probe cache: ~0.25 MB host RAM per segment
    run_dump=True,
    run_analyses=True,                                # decel screen, per-horizon dumps, five analyses, summary
    send_dump=True,                                   # pack each checkpoint's 12-h population dump (~240 MB each)
)

if __name__ == "__main__":
    main(RUN_ARGS)
