# VM kit: paper evals of checkpoint 199

This folder is tracked in the repo at `scripts/paper_vm/`; the VM needs a checkout that contains it.

## Data sources

**A. Built fold shards (default, `fold_shards` in `RUN_ARGS`).** These are the HDF5 files that `build_fold_datasets.py` writes; use fold 1, all splits, as evaluation data. Pick the k-fold set of the same build as the checkpoint's pretraining set (2026-11-18): its GUIDs are disjoint from pretraining by construction.

`fold_to_minimal.py` turns the shards into the minimal-export format:

- `fhr_raw`/`up_raw` become the pre-fill signals.
- The REPAIRED bit of `fhr_quality` becomes the repair mask.
- `weight`, labels and stage times are copied.

`build_population.py` then re-cuts them, and `check_rebuild.py` compares every rebuilt window that lands on a fold window against it: features, quality bits, weight and build attributes. If any of these differ, the run stops before the evals.

**B. The minimal export (`fold_shards=None`).** Put `vm_inputs.tar` at the repo root; it is unpacked once.

Either way the machine needs checkpoint 199 (with `resolved_config.yaml` beside it), the training stats, and a Python environment with CUDA torch and the repo requirements. Set `ckpt` and `stats` in `RUN_ARGS`.

## Run

Open `scripts/paper_vm/run_vm.py`, set `RUN_ARGS` at the bottom, and press Run. It moves to the repo root itself. From a terminal, `python scripts/paper_vm/run_vm.py` does the same.

The main settings in `RUN_ARGS`:

| Key | Default | Meaning |
|---|---|---|
| `fold_shards` | fold 1 train/val/test globs | Source A; `None` for source B. |
| `overlap` | 0.5 | Window overlap. 0.5879 makes the decoded steps tile each recording exactly. |
| `horizons` | `[12, 4]` | One lag analysis and one main eval per horizon. `[12]` halves the time. |
| `balance_healthy` | True | False keeps every healthy recording. |
| `build_only` | False | True stops after the dataset build. |
| `lag_batch` | 64 | Batch size of the lag analysis. |
| `eval_batch` | 128 | Batch size of the main eval. |
| `oracle_cap` | 16384 | Segments cached for the sufficiency probe, about 0.25 MB of host RAM each. |
| `run_dump` | True | Also run the population dump (real UA plus UA-swap null). |

Every step is skipped when its output already exists, so running the script again resumes.

The steps:

1. `build_population.py` re-cuts the minimal export.
   - Windows are 22 min long with `overlap` overlap. Where the stored segments are contiguous, the windows are anchored at the end of each recording and stepped back from there. No window crosses a gap.
   - Gates: mean weight ≥ 0.9 and at most 10 % straight runs. These are the gates of the stock builder.
   - Healthy recordings are subsampled to the acidosis + HIE count, keeping the mix of the four healthy subgroups.
   - The stock builder `minimal_to_split_hdf5` then runs with quality v5, and all windows go into `test/`.
2. For each horizon H: `subset_shards.py` keeps the windows that start in the last H h. Then the lag analysis runs with `--max-hours H`, then the main eval (overrides from `make_overrides.py`), then `verify`.
3. `population_dump.py` runs over the 12-h data.
4. Everything is packed into `tmp/paper_eval_vm/send_to_claude.tar`, without figures: both kinds of `_send` folder, the population dump, the overrides, `selection.csv` and the logs. Send me that file.

## Checked on the laptop with 58 recordings, 2026-12-12

- Re-cut windows that fall on a stored segment are bit-identical to it in every raw field.
- Built windows that also exist in `split_last4h_gap10` are bit-identical in `fhr_st`/`up_st`/`fhr_ph`/`up_ph`, `up_quality` and `weight`.
- Windows are spaced 660 s apart.
- Balancing cut healthy from 40 to 18 recordings, matching the 18 adverse ones. The subgroup mix went from 2/7/4/27 to 1/3/2/12.
- `subset_shards.py`, `make_overrides.py` and `population_dump.py` all ran. The eval and the lag analysis were not run here.
- 2026-12-12: `fold_to_minimal.py` on 4 shards of `split_last4h_gap10` (1,849 windows) matched the real minimal export in every field the build reads. The rebuild from those shards passed `check_rebuild.py` with zero difference on 400 windows.
