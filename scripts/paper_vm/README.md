# VM kit: paper evals of checkpoint 199

This folder is tracked in the repo at `scripts/paper_vm/`; the VM needs a checkout that contains it.

## What the VM needs

- `tmp/checkpoint199/lag-attn-trf-cfs-epoch=199 - Copy.ckpt`, with its `resolved_config.yaml` in the same folder.
- `tmp/server_stats_2026-11-18/server_stats_2026-11-18.hdf5`: the training stats.
- The minimal export `acidosis.hdf5`, `healthy.hdf5` and `hie.hdf5` in `tmp/dataset/` (about 570 MB). Expected SHA-256 values:
  - acidosis `12b04fda…db7dab0`
  - healthy `53ed4aed…01f53dd9`
  - hie `49a1167a…742a72f400`
- A Python environment with torch (CUDA), h5py, pandas, pyyaml and the repo's requirements.

## Run

Open `scripts/paper_vm/run_vm.py`, set `RUN_ARGS` at the bottom, and press Run. It moves to the repo root itself. From a terminal, `python scripts/paper_vm/run_vm.py` does the same.

If `vm_inputs.tar` sits at the repo root and the inputs are missing, the script checks the tar's SHA-256 and unpacks it. The main settings in `RUN_ARGS`:

| Key | Default | Meaning |
|---|---|---|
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
