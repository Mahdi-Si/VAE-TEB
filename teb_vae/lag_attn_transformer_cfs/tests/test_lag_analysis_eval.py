"""The lag-analysis pipeline (``eval/lag_analysis``) end to end on a tiny model and the committed fixture.

One run of four steps on the CPU, then a second call that must skip them. It checks what a reader
of a results folder relies on: the five outputs exist, every statistic carries its definition, unit,
step and arm under the key ``<id>@<block>``, the JSON is strict, and a finished step is not redone.
Then the same run stopped after its first batch and resumed: every estimate, interval and curve must
equal the uninterrupted run's.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from teb_vae.lag_attn.config import load_config
from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import report
from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis.__main__ import main
from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis.steps import first_opening

from .conftest import CAUSAL_SHARD, absolutize_dataset_paths, make_task, tiny_warmup_kwargs

STEPS = ("gain", "shift", "clamp", "raw")
STATS = str(Path(CAUSAL_SHARD).parent / "tiny_stats_causal.hdf5")


def _checkpoint(tmp_path):
    """A tiny-width model at the fixture's real length (300 steps), saved as the trainer saves it, with
    the resolved config beside it so the loader settings are found without --config."""
    module = make_task(model_kwargs=tiny_warmup_kwargs(sequence_length=300))
    blob = {"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}
    module.on_save_checkpoint(blob)
    checkpoint = tmp_path / "run" / "model_checkpoints" / "tiny.ckpt"
    checkpoint.parent.mkdir(parents=True)
    torch.save(blob, checkpoint)
    tiny = Path(__file__).resolve().parents[1] / "configs" / "tiny.yaml"
    config = absolutize_dataset_paths(load_config(str(tiny)))
    (checkpoint.parent / "resolved_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return checkpoint


def _argv(checkpoint, shard, out, steps):
    return ["--checkpoint", str(checkpoint), "--shards", str(shard), "--stats", STATS, "--out", str(out),
            "--steps", ",".join(steps), "--k-samples", "2", "--num-workers", "0", "--device", "cpu", "--batch-size", "2"]


def test_the_pipeline_writes_a_self_describing_folder_and_resumes(tmp_path, capsys):
    checkpoint = _checkpoint(tmp_path)
    out = tmp_path / "out"
    argv = _argv(checkpoint, CAUSAL_SHARD, out, STEPS)

    assert main(argv) == 0

    for name in ("run_info.json", "lag_analysis.json", "LAG_ANALYSIS.md", "guid_table.csv", "figures"):
        assert (out / name).exists(), name
    def refuse(token):
        raise AssertionError(f"lag_analysis.json is not strict JSON: {token}")
    result = json.loads((out / "lag_analysis.json").read_text(), parse_constant=refuse)
    stats = result["statistics"]
    assert {"gain.sg_rw@all", "shift.W50@all", "clamp.pos@all"} <= set(stats)
    for key, row in stats.items():
        assert key == f"{row['id']}@{row['block']}" and row["step"] in STEPS
        assert row["definition"] and row["unit"] and row["arm"] and "n_guids" in row and "ci95" in row
    assert sorted(result["steps_run"]) == sorted(STEPS) and "heads" in result["steps_skipped"]
    info = json.loads((out / "run_info.json").read_text())
    assert info["n_guids"] == 4 and info["n_segments"] == 4 and len(info["checkpoint"]["sha256"]) == 64
    assert set(STEPS) <= set(info["seconds_per_step"])
    text = (out / "LAG_ANALYSIS.md").read_text(encoding="utf-8")
    assert text.index("## How to read this folder") < text.index("## Headline numbers") and "Seconds are on the stored clock" in text
    table = (out / "guid_table.csv").read_text().splitlines()
    assert len(table) == 5 and table[0].startswith("guid,subgroup") and "gain.g_all" in table[0]
    with np.load(out / "steps" / "gain.npz") as step:
        assert step["g_all"].dtype == np.float32 and step["g_all"].shape == (4,) and np.isfinite(step["g_all"]).all()

    # A second call finds every step file and runs no batch.
    stamps = {p.name: p.stat().st_mtime_ns for p in (out / "steps").iterdir()}
    capsys.readouterr()
    assert main(argv) == 0
    printed = capsys.readouterr().out
    assert all(f"[{step}] done before, skipped" in printed for step in STEPS) and "batch " not in printed
    assert stamps == {p.name: p.stat().st_mtime_ns for p in (out / "steps").iterdir()}

    # Stopped after the first of two batches, as a kill would stop it, then resumed from the progress file.
    resumed = argv[:7] + [str(tmp_path / "resumed")] + argv[8:] + ["--save-every", "1"]
    with pytest.raises(SystemExit, match="stopped after batch 1"):
        main(resumed + ["--stop-after-batches", "1"])
    progress = tmp_path / "resumed" / "steps" / "progress.state"
    assert progress.exists() and not (tmp_path / "resumed" / "steps" / "gain.npz").exists()
    capsys.readouterr()
    assert main(resumed) == 0
    assert "resuming after batch 1/2" in capsys.readouterr().out and not progress.exists()
    again = json.loads((tmp_path / "resumed" / "lag_analysis.json").read_text())
    assert again["statistics"] == stats and again["curves"] == result["curves"]


def test_without_shards_and_stats_the_run_uses_its_own_test_shards_and_stats(tmp_path):
    """No --shards and no --stats: both come from the resolved config beside the checkpoint."""
    checkpoint = _checkpoint(tmp_path)
    resolved = checkpoint.parent / "resolved_config.yaml"
    config = yaml.safe_load(resolved.read_text(encoding="utf-8"))
    config["dataset_config"].update(vae_test_datasets=[str(CAUSAL_SHARD)], stat_path=STATS)
    resolved.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    out = tmp_path / "out"
    argv = _argv(checkpoint, CAUSAL_SHARD, out, ("gain",))
    del argv[2:6]                                   # drop --shards <shard> --stats <stats>

    assert main(argv) == 0
    info = json.loads((out / "run_info.json").read_text())
    assert info["stats"] == STATS and info["n_guids"] == 4


def test_run_args_become_the_command_line_the_parser_reads():
    """The Run-button dict: lists expand, flags appear only when True, out defaults beside the run."""
    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import __main__ as cli

    run_args = dict(cli.RUN_ARGS, checkpoint="/runs/r1/model_checkpoints/m-epoch=3.ckpt",
                    shards=["/a/*.hdf5", "/b.hdf5"], max_guids=5, force=True)
    args = cli.parse(cli.run_args_argv(run_args))

    assert Path(args.out) == Path("/runs/r1/lag_analysis/m-epoch=3")
    assert args.shards == ["/a/*.hdf5", "/b.hdf5"] and args.max_guids == 5 and args.force
    assert args.batch_size == 16 and args.config is None


def test_progress_saves_kl_edges_and_no_split_roundtrip(tmp_path) -> None:
    """``save_progress`` / ``load_progress`` preserves ``kl_edges`` and ``no_split`` across resume."""
    import numpy as np

    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import __main__ as cli
    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis.steps import SPLIT_BY, Acc

    acc = Acc(6, SPLIT_BY["lag_traj"])
    acc.no_split.update({"prof_h_top", "prof_kl_decile"})
    acc._add("prof_kl_decile", np.array([0, 1]), np.ones((2, 10, 4)), np.ones((2, 10, 4)))
    edges = np.linspace(0.1, 2.5, 11)
    meta = {"run": "unit"}
    path = tmp_path / "progress.state"
    cli.save_progress(path, meta, {"lag_traj": acc}, {"lag_traj": 1.0}, 1, 2, 1.0, kl_edges=edges)

    acc2 = Acc(6, SPLIT_BY["lag_traj"])
    state = cli.load_progress(path, meta, {"lag_traj": acc2})
    assert state is not None
    assert acc2.no_split == {"prof_h_top", "prof_kl_decile"}
    assert np.allclose(state["kl_edges"], edges)
    assert np.allclose(acc2.s["prof_kl_decile"][:2], 1.0)


def test_lag_traj_multi_class_delivery_modes_and_analytic_accuracy(tmp_path) -> None:
    """Eight subgroups, 11 GUIDs (guarding ``kl_edges``), exact shifts/slopes, strict JSON and all new PNGs."""
    import json
    import numpy as np

    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis import report
    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis.core import N_TIME_BINS, N_TTD30, STEP_S, make_ttd_bins

    assert N_TIME_BINS == 12 and N_TTD30 == 12
    bins4 = make_ttd_bins(4.0)
    bins8 = make_ttd_bins(8.0)
    assert len(bins4) == 9 and np.allclose(np.diff(bins4), 30.0)
    assert len(bins8) == 17 and np.allclose(np.diff(bins8), 30.0)

    out = tmp_path / "synthetic"
    (out / "steps").mkdir(parents=True)
    # 11 GUIDs intentionally matching len(kl_edges) so View/guid_table must not slice kl_edges as per-GUID.
    subs = np.array([
        "healthy_no_bg_no_cs", "healthy_no_bg_cs",
        "healthy_bg_no_cs", "healthy_bg_cs",
        "acidosis_no_cs", "acidosis_cs",
        "hie_no_cs", "hie_no_cs", "hie_cs", "hie_cs", "hie_cs",
    ], dtype=str)
    guids = np.array([f"G{i:02d}" for i in range(len(subs))], dtype=str)
    G, L, M = len(guids), 10, 2

    def _one_hot(idx):
        p = np.zeros(L, dtype=np.float32)
        p[idx] = 1.0
        return p

    prof_kl_top = np.zeros((G, L), dtype=np.float32)
    prof_kl_rest = np.zeros((G, L), dtype=np.float32)
    prof_kl_seg_top = np.zeros((G, L), dtype=np.float32)
    prof_kl_all = np.zeros((G, L), dtype=np.float32)
    prof_attn_top = np.zeros((G, L), dtype=np.float32)
    prof_attn_rest = np.zeros((G, L), dtype=np.float32)
    prof_attn_seg_top = np.zeros((G, L), dtype=np.float32)
    prof_attn_all = np.zeros((G, L), dtype=np.float32)
    prof_kl_top_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)
    prof_kl_all_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)
    prof_attn_top_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)
    prof_kl_rest_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)
    prof_kl_seg_top_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)
    prof_attn_seg_top_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)

    centres_h = (np.arange(N_TTD30) * 0.5 + 0.25)
    for g, s in enumerate(subs):
        is_adv = s.startswith("hie") or s.startswith("acidosis")
        top_idx = 6 if is_adv else 4   # 24 s vs 16 s -> +8 s shift
        prof_kl_top[g] = _one_hot(top_idx)
        prof_kl_seg_top[g] = _one_hot(top_idx)
        prof_kl_rest[g] = _one_hot(1)   # 4 s -> top - rest = 20 s (adverse) / 12 s (healthy)
        prof_kl_all[g] = _one_hot(2)
        prof_attn_top[g] = _one_hot(top_idx)
        prof_attn_seg_top[g] = _one_hot(top_idx)
        prof_attn_rest[g] = _one_hot(1)
        prof_attn_all[g] = _one_hot(2)
        for b in range(N_TTD30):
            if is_adv:
                # Exact +2.0 s/h forward drift across all 12 uniform 0.5-h bins (5.75 h .. 0.25 h).
                prof_kl_top_b30[g, b] = 0.0
                target_s = 26.0 + 2.0 * (-(centres_h[b]) + 3.0)
                hi_i = min(L - 1, max(1, int(np.ceil(target_s / STEP_S))))
                lo_i = hi_i - 1
                w_hi = np.clip((target_s - lo_i * STEP_S) / STEP_S, 0.0, 1.0)
                prof_kl_top_b30[g, b, lo_i] = 1.0 - w_hi
                prof_kl_top_b30[g, b, hi_i] = w_hi
            else:
                prof_kl_top_b30[g, b] = _one_hot(4)
            prof_attn_top_b30[g, b] = prof_kl_top_b30[g, b]
            prof_kl_rest_b30[g, b] = _one_hot(1)
            prof_kl_seg_top_b30[g, b] = prof_kl_top_b30[g, b]
            prof_attn_seg_top_b30[g, b] = prof_kl_top_b30[g, b]

    prof_dec = np.zeros((G, 10, L), dtype=np.float32)
    prof_dec[:, :9, 1] = 1.0
    prof_dec[:, 9, 6] = 1.0
    prof_h_top = np.zeros((G, M, L), dtype=np.float32)
    prof_h_top[:, 0, 5] = 1.0
    prof_h_top[:, 1, 2] = 1.0
    prof_h_kl_top = np.zeros((G, M, L), dtype=np.float32)
    prof_h_kl_all = np.zeros((G, M, L), dtype=np.float32)
    argmax_hist_top = np.zeros((G, L), dtype=np.float32)
    argmax_hist_rest = np.zeros((G, L), dtype=np.float32)
    argmax_hist_seg_top = np.zeros((G, L), dtype=np.float32)
    argmax_hist_top_b30 = np.full((G, N_TTD30, L), np.nan, dtype=np.float32)
    argmax_kl_top = np.zeros(G, dtype=np.float32)
    argmax_kl_rest = np.full(G, 1.0, dtype=np.float32)

    for g, s in enumerate(subs):
        is_adv = s.startswith("hie") or s.startswith("acidosis")
        top_idx = 6 if is_adv else 4   # 24 s vs 16 s -> +8 s shift
        scale_top = 2.0 if is_adv else 1.0
        scale_all = 0.6 if is_adv else 0.3
        # Preserve exact normalized distributions while scaling profiles by KLD magnitude (nats / anchor).
        prof_kl_top[g] = _one_hot(top_idx) * scale_top
        prof_kl_seg_top[g] = _one_hot(top_idx) * scale_top
        prof_kl_rest[g] = _one_hot(1) * 0.2   # 4 s, 0.2 nats -> top - rest = 20 s (adverse) / 12 s (healthy)
        prof_kl_all[g] = _one_hot(2) * scale_all
        prof_kl_top_b30[g] *= scale_top
        prof_kl_all_b30[g] = np.broadcast_to(_one_hot(2) * scale_all, (N_TTD30, L))
        prof_kl_seg_top_b30[g] *= scale_top
        prof_kl_rest_b30[g] *= 0.2
        prof_h_kl_top[g, 0, 5] = 1.5 if is_adv else 0.75
        prof_h_kl_top[g, 1, 2] = 0.5 if is_adv else 0.25
        prof_h_kl_all[g, 0, 2] = 0.4
        prof_h_kl_all[g, 1, 1] = 0.1
        argmax_kl_top[g] = float(top_idx)
        argmax_hist_top[g] = _one_hot(top_idx)
        argmax_hist_seg_top[g] = _one_hot(top_idx)
        argmax_hist_rest[g] = _one_hot(1)
        for b in range(N_TTD30):
            argmax_hist_top_b30[g, b] = _one_hot(top_idx)

    kl_edges = np.linspace(0.05, 1.5, 11, dtype=np.float64)

    np.savez_compressed(
        out / "steps" / "lag_traj.npz",
        guid=guids, subgroup=subs, key="unitkey", kl_edges=kl_edges,
        kl_all=np.array([0.6 if (s.startswith("hie") or s.startswith("acidosis")) else 0.3 for s in subs], np.float32),
        kl_top=np.array([2.0 if (s.startswith("hie") or s.startswith("acidosis")) else 1.0 for s in subs], np.float32),
        kl_rest=np.full(G, 0.2, np.float32), kl_seg_top=np.full(G, 1.2, np.float32),
        top_frac=np.full(G, 0.1, np.float32),
        **{"top_frac@bin30": np.full((G, N_TTD30), 0.1, np.float32)},
        argmax_kl_top=argmax_kl_top, argmax_kl_rest=argmax_kl_rest,
        argmax_hist_top=argmax_hist_top, argmax_hist_rest=argmax_hist_rest, argmax_hist_seg_top=argmax_hist_seg_top,
        **{"argmax_hist_top@bin30": argmax_hist_top_b30},
        prof_kl_top=prof_kl_top, prof_kl_rest=prof_kl_rest, prof_kl_seg_top=prof_kl_seg_top, prof_kl_all=prof_kl_all,
        prof_attn_top=prof_attn_top, prof_attn_rest=prof_attn_rest, prof_attn_seg_top=prof_attn_seg_top, prof_attn_all=prof_attn_all,
        **{
            "prof_kl_top@bin30": prof_kl_top_b30, "prof_kl_all@bin30": prof_kl_all_b30,
            "prof_attn_top@bin30": prof_attn_top_b30,
            "prof_kl_rest@bin30": prof_kl_rest_b30, "prof_kl_seg_top@bin30": prof_kl_seg_top_b30,
            "prof_attn_seg_top@bin30": prof_attn_seg_top_b30,
        },
        prof_kl_decile=prof_dec, prof_attn_decile=prof_dec,
        prof_h_top=prof_h_top, prof_h_all=prof_h_top,
        prof_h_kl_top=prof_h_kl_top, prof_h_kl_all=prof_h_kl_all,
    )
    np.savez_compressed(
        out / "steps" / "groups.npz",
        guid=guids, subgroup=subs, key="unitkey",
        gm=np.full(G, 0.05, np.float32), gs=np.full(G, 0.02, np.float32), open=np.full(G, 0.5, np.float32),
        kl=np.full(G, 0.4, np.float32), elag=np.stack([np.full(G, 4.0, np.float32), np.full(G, 2.0, np.float32)], 1),
        **{
            "gm@bin": np.full((G, N_TIME_BINS), 0.05, np.float32),
            "gs@bin": np.full((G, N_TIME_BINS), 0.02, np.float32),
            "open@bin": np.full((G, N_TIME_BINS), 0.5, np.float32),
            "kl@bin": np.full((G, N_TIME_BINS), 0.4, np.float32),
            "elag@bin": np.stack([np.full((G, N_TIME_BINS), 4.0, np.float32), np.full((G, N_TIME_BINS), 2.0, np.float32)], 2),
        },
    )
    np.savez_compressed(
        out / "steps" / "heads.npz",
        guid=guids, subgroup=subs, key="unitkey",
        kl=np.stack([np.full(G, 1.0, np.float32), np.full(G, 0.2, np.float32)], 1),
        kl0=np.zeros((G, 2), np.float32),
        elag=np.stack([np.full(G, 4.0, np.float32), np.full(G, 2.0, np.float32)], 1),
        m_short=np.full((G, 2), 0.8, np.float32),
        drift=np.zeros((G, 2), np.float32),
        ho_m=np.zeros((G, 4), np.float32),
        ho_s=np.zeros((G, 4), np.float32),
    )
    from teb_vae.lag_attn_transformer_cfs.eval.lag_analysis.steps import AGES

    n_ages = len(AGES)
    r_s = np.zeros((G, 2, n_ages), dtype=np.float32)
    r_n = np.ones((G, 2, n_ages), dtype=np.float32)
    dip_age_hie = np.exp(-0.5 * ((AGES - 28.0) / 8.0) ** 2)
    dip_age_hl = np.exp(-0.5 * ((AGES - 20.0) / 8.0) ** 2)
    for g, s in enumerate(subs):
        dip = dip_age_hie if s.startswith("hie") else dip_age_hl
        r_s[g, 0] = -4.0 * dip
        r_s[g, 1] = np.exp(-0.5 * (AGES / 6.0) ** 2)
    np.savez_compressed(
        out / "steps" / "raw.npz",
        guid=guids, subgroup=subs, key="unitkey",
        r_s=r_s, r_n=r_n, r_ev=np.full(G, 10.0, np.float32),
        **{
            "r_s@bin": np.repeat(r_s[:, None, :, :], N_TIME_BINS, axis=1),
            "r_n@bin": np.repeat(r_n[:, None, :, :], N_TIME_BINS, axis=1),
            "r_ev@bin": np.full((G, N_TIME_BINS), 10.0, np.float32),
        },
    )

    report.build(out, {"checkpoint": {"path": "unit.ckpt"}, "variant": "synthetic", "n_guids": G, "n_segments": G})

    def _refuse(tok):
        raise ValueError(f"Non-strict JSON constant: {tok}")

    payload = json.loads((out / "lag_analysis.json").read_text(), parse_constant=_refuse)
    stats = payload["statistics"]
    assert np.isclose(stats["lag_traj.top_centroid_kl.hie@hie"]["estimate"], 24.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_centroid_kl.healthy_bg@healthy_bg"]["estimate"], 16.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_centroid_kl.hie-healthy_bg@contrast"]["estimate"], 8.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_vs_rest_centroid_delta.hie@hie"]["estimate"], 20.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_drift_centroid_kl.hie@hie"]["estimate"], 2.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_drift_centroid_kl.healthy_bg@healthy_bg"]["estimate"], 0.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_total_nats.hie@hie"]["estimate"], 2.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_total_nats.healthy_bg@healthy_bg"]["estimate"], 1.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.rest_total_nats.hie@hie"]["estimate"], 0.2, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_peak_kl.hie@hie"]["estimate"], 24.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_peak_kl.healthy_bg@healthy_bg"]["estimate"], 16.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_band_short_share.hie@hie"]["estimate"], 1.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_band_immediate_share.healthy_bg@healthy_bg"]["estimate"], 1.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_band_short_nats.hie@hie"]["estimate"], 2.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_anchor_nonzero_frac.hie@hie"]["estimate"], 1.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_kld_scaled_lag.hie@hie"]["estimate"], 48.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_kld_scaled_lag.healthy_bg@healthy_bg"]["estimate"], 16.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_kld_scaled_lag.hie-healthy_bg@contrast"]["estimate"], 32.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.all_kld_scaled_lag.hie@hie"]["estimate"], 4.8, atol=1e-4)
    assert np.isclose(stats["lag_traj.all_kld_scaled_lag.healthy_bg@healthy_bg"]["estimate"], 2.4, atol=1e-4)
    assert np.isclose(stats["lag_traj.all_kld_scaled_lag.hie-healthy_bg@contrast"]["estimate"], 2.4, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_drift_kld_scaled_lag.hie@hie"]["estimate"], 4.0, atol=1e-4)
    assert np.isclose(stats["lag_traj.top_drift_kld_scaled_lag.healthy_bg@healthy_bg"]["estimate"], 0.0, atol=1e-4)

    curves = payload["curves"]
    dist_hie = curves["lag_traj.dist_between.kl.hie-healthy_bg"]
    assert np.allclose(dist_hie["wasserstein_s"], [4.5 + k for k in range(N_TTD30)], atol=1e-4)
    assert all(np.isclose(j, 1.0, atol=1e-4) for j in dist_hie["jensen_shannon"])

    pcon_top = curves["lag_traj.prof_contrast.top_kl.hie-healthy_bg"]["y"][0]
    assert np.isclose(pcon_top[6], 1.0, atol=1e-4) and np.isclose(pcon_top[4], -1.0, atol=1e-4)
    ks_con_top = curves["lag_traj.kld_scaled_prof_contrast.top.hie-healthy_bg"]["y"][0]
    assert np.isclose(ks_con_top[6], 2.0, atol=1e-4) and np.isclose(ks_con_top[4], -1.0, atol=1e-4)
    ks_con_all = curves["lag_traj.kld_scaled_prof_contrast.all.hie-healthy_bg"]["y"][0]
    assert np.isclose(ks_con_all[2], 0.3, atol=1e-4)
    assert np.allclose(curves["lag_traj.ttd_contrast.top_centroid_kl.hie-healthy_bg"]["y"][0], [4.5 + k for k in range(N_TTD30)], atol=1e-4)
    assert np.allclose(curves["lag_traj.ttd_contrast.top_kld_scaled_lag.hie-healthy_bg"]["y"][0], [25.0 + 2.0 * k for k in range(N_TTD30)], atol=1e-4)
    ks_bt = curves["lag_traj.kld_scaled_between.top.hie-healthy_bg"]
    assert np.allclose(ks_bt["signed_total_nats"], [1.0] * N_TTD30, atol=1e-4)
    assert np.allclose(ks_bt["l1_nats"], [3.0] * N_TTD30, atol=1e-4)
    assert np.asarray(curves["lag_traj.dist_ttd_diff.kl.hie-healthy_bg"]["density_diff"]).shape == (N_TTD30, L)
    assert np.asarray(curves["lag_traj.kld_scaled_ttd_diff.top.hie-healthy_bg"]["density_nats_diff"]).shape == (N_TTD30, L)
    assert np.asarray(curves["lag_traj.kld_scaled_ttd_diff.all.hie-healthy_bg"]["density_nats_diff"]).shape == (N_TTD30, L)

    for png in (
        "groups_class.png", "groups_ttd_by_class.png", "raw_peak_locked.png", "raw_class_ttd.png",
        "lag_traj_decile_profile.png", "lag_traj_ttd_by_mode.png",
        "lag_traj_distribution_ttd.png", "lag_traj_class_contrasts.png", "lag_traj_heads.png",
        "lag_traj_kld_scaled.png", "lag_traj_features_by_class.png",
        "lag_traj_features_ttd.png", "lag_traj_argmax_and_heads_kld.png",
        "lag_traj_class_comparison_top_vs_kld_scaled.png",
        "lag_traj_kld_scaled_ttd_by_mode.png",
        "lag_traj_class_diff_ttd.png",
    ):
        assert (out / "figures" / png).stat().st_size > 0
    md_text = (out / "LAG_ANALYSIS.md").read_text()
    for png in (
        "lag_traj_ttd_by_mode.png",
        "lag_traj_kld_scaled.png",
        "lag_traj_features_by_class.png",
        "lag_traj_features_ttd.png",
        "lag_traj_argmax_and_heads_kld.png",
        "lag_traj_class_comparison_top_vs_kld_scaled.png",
        "lag_traj_kld_scaled_ttd_by_mode.png",
        "lag_traj_class_diff_ttd.png",
    ):
        assert png in md_text, png

    # Sparse single-unknown-subgroup safety check (empty TTD bins must yield None and render cleanly).
    sparse_out = tmp_path / "sparse"
    (sparse_out / "steps").mkdir(parents=True)
    nan_b30 = np.full((1, N_TTD30, L), np.nan, dtype=np.float32)
    nan_b30[:, 0] = _one_hot(3)
    np.savez_compressed(
        sparse_out / "steps" / "lag_traj.npz",
        guid=np.array(["S0"], dtype=str), subgroup=np.array(["custom_shard"], dtype=str),
        key="k0", kl_edges=kl_edges,
        kl_all=np.array([0.3], np.float32), kl_top=np.array([1.2], np.float32),
        kl_rest=np.array([0.1], np.float32), kl_seg_top=np.array([1.0], np.float32),
        top_frac=np.array([0.1], np.float32),
        **{"top_frac@bin30": np.full((1, N_TTD30), np.nan, np.float32)},
        prof_kl_top=prof_kl_top[:1], prof_kl_rest=prof_kl_rest[:1],
        prof_kl_seg_top=prof_kl_seg_top[:1], prof_kl_all=prof_kl_all[:1],
        prof_attn_top=prof_attn_top[:1], prof_attn_rest=prof_attn_rest[:1],
        prof_attn_seg_top=prof_attn_seg_top[:1], prof_attn_all=prof_attn_all[:1],
        **{
            "prof_kl_top@bin30": nan_b30, "prof_attn_top@bin30": nan_b30,
            "prof_kl_rest@bin30": nan_b30, "prof_kl_seg_top@bin30": nan_b30,
            "prof_attn_seg_top@bin30": nan_b30,
        },
        prof_kl_decile=prof_dec[:1], prof_attn_decile=prof_dec[:1],
        prof_h_top=prof_h_top[:1], prof_h_all=prof_h_top[:1],
    )
    report.build(sparse_out, {"checkpoint": {"path": "unit.ckpt"}, "variant": "sparse", "n_guids": 1, "n_segments": 1})
    sparse_json = json.loads((sparse_out / "lag_analysis.json").read_text(), parse_constant=_refuse)
    assert sparse_json["statistics"]["lag_traj.top_drift_centroid_kl@all"]["estimate"] is None


ALL_STEPS = ("gain", "shift", "heads", "clamp", "clock", "events", "groups", "lag_traj", "raw")


def test_a_healthy_only_run_heads_on_all_reads_past_the_reward_window_and_fabricates_nothing(tmp_path):
    """Named subgroup shards with healthy recordings only (the training run's validation set): every
    non-IRF step runs, the empty `adverse` block never becomes the headline, an empty class gives no
    estimate, the all-anchor and 0-180 s rows exist, the folder refuses a step file of another run, and
    the copy for sending is written."""
    checkpoint = _checkpoint(tmp_path)
    shard = tmp_path / "shards" / "healthy_bg_cs" / "shard_000.hdf5"
    shard.parent.mkdir(parents=True)
    shutil.copy(CAUSAL_SHARD, shard)
    out = tmp_path / "out"
    argv = _argv(checkpoint, shard, out, ALL_STEPS)

    assert main(argv) == 0

    for png in list((out / "figures").glob("*.png")):
        png.unlink()
    (out / "lag_analysis.json").unlink()
    (out / "LAG_ANALYSIS.md").unlink()
    assert main(["--report-only", "--out", str(out)]) == 0
    assert (out / "lag_analysis.json").exists()
    assert (out / "LAG_ANALYSIS.md").exists()
    assert (out / "figures" / "lag_traj_decile_profile.png").exists()

    result = json.loads((out / "lag_analysis.json").read_text())
    stats = result["statistics"]
    assert result["headline_block"] == "all"
    assert {row["block"] for row in stats.values()} >= {"all", "healthy"}
    assert not any(row["block"] == "adverse" for row in stats.values())
    for key in ("gain.sg_all", "gain.sg_outside_rw", "gain.sg_post_60_180", "gain.sg_quiet", "gain.gain_matched_all",
                "gain.gain_surA_all", "gain.gain_surB_all", "gain.gain_null_all", "events.peak_0_180",
                "events.peak_specific_0_180", "events.peak_height_over_null_0_180", "shift.W50_all", "clamp.pos_all"):
        assert f"{key}@all" in stats, key
    assert stats["gain.sg_outside_rw@all"]["n_guids"] > 0 and stats["gain.sg_outside_rw@all"]["estimate"] is not None
    for c in ("acidosis", "hie", "healthy_no_bg"):          # classes without a recording
        for sid in (f"shift.W50.{c}", f"shift.delta0.{c}"):
            row = stats[f"{sid}@{c}"]
            assert row["n_guids"] == 0 and row["estimate"] is None and row["ci95"] is None, sid
    for key, row in stats.items():                          # no estimate is made up from no recording
        if row["n_guids"] == 0:
            assert row["estimate"] is None, key
    text = (out / "LAG_ANALYSIS.md").read_text(encoding="utf-8")
    assert "Headline block of this run: `all`" in text and "`gain.sg_outside_rw`" in text
    send = out.with_name(out.name + "_send")
    assert (send / "lag_analysis.json").exists() and not list(send.rglob("*.png"))

    # A step file of another run in the folder: a run of another step must not merge it into the report.
    with np.load(out / "steps" / "clamp.npz") as z:
        arrays = dict(z)
    np.savez_compressed(out / "steps" / "clamp.npz", **{**arrays, "key": "another-run"})
    with pytest.raises(SystemExit, match="one report cannot mix them"):
        main(_argv(checkpoint, shard, out, ("gain",)))


def test_the_weighted_median_is_the_midpoint_and_empty_draws_give_nan():
    v = np.array([4.0, 1.0, 3.0, 2.0, np.nan])
    W = np.array([[1, 1, 1, 1, 1], [0, 1, 0, 1, 1], [0, 0, 0, 0, 1], [1, 1, 1, 0, 0]], float)

    got = report.wmedian(v, W)

    assert got[0] == 2.5 and got[1] == 1.5 and np.isnan(got[2]) and got[3] == 3.0


def test_peak_and_w50_give_nan_for_a_draw_without_data_and_no_nan_offset():
    x = np.arange(5.0)
    Y = np.array([
        [np.nan] * 5,
        [0.0, 1.0, 3.0, 1.0, 0.0],
        [np.nan, 1.0, 3.0, np.nan, 0.0],
        [0.0, 1.0, 2.0, 3.0, 4.0],
        [5.0, 3.0, 2.0, 1.0, 0.0],
    ])

    loc, height = report.parabolic_peak(Y, x)

    assert np.isnan(loc[0]) and np.isnan(height[0])
    assert loc[1] == 2.0 and height[1] == 3.0
    assert loc[2] == 2.0 and height[2] == 3.0                # a NaN neighbour: the bin itself, not NaN
    assert loc[3] == 4.0 and height[3] == 4.0                # true right-edge maximum preserved
    assert loc[4] == 0.0 and height[4] == 5.0                # true left-edge maximum preserved
    w = report.w50(
        np.array([[np.nan, np.nan, np.nan], [0.8, 0.2, 0.1], [0.9, 0.8, 0.7], [0.8, np.nan, 0.2], [0.8, 0.5, 0.1]]),
        np.array([4.0, 8.0, 12.0]),
    )
    assert np.isnan(w[0]) and w[1] == 6.0 and w[2] == 12.0 and w[3] == 8.0 and w[4] == 8.0


def test_wquantile_and_positive_denominator_ratio_behave_honestly():
    v = np.array([1.0, 2.0, 3.0, 4.0, np.nan])
    W = np.array([[1, 1, 1, 1, 1], [0, 0, 0, 0, 1]], float)
    q25 = report.wquantile(v, W, 0.25)
    q50 = report.wquantile(v, W, 0.50)
    q75 = report.wquantile(v, W, 0.75)
    assert q25[0] == pytest.approx(1.5) and q50[0] == pytest.approx(2.5) and q75[0] == pytest.approx(3.5)
    assert np.isnan(q25[1]) and np.isnan(q50[1]) and np.isnan(q75[1])

    # Positive-denominator masking suppresses meaningless ratios when the baseline gain is <= 0.
    view = report.View(
        {"guid": np.array(["g0", "g1", "g2", "g3"]), "subgroup": np.array(["healthy_bg_cs"] * 4)},
        seed=0,
    )
    num = np.array([0.2, 0.2, -0.1, -0.1])
    den = np.array([-0.5, -0.5, -0.5, -0.5])
    draws = view.ratio(num, den, positive_den=True)
    assert np.isnan(draws).all()


def test_stats_events_normalises_first_open_per_recording():
    """A recording with 100 contractions must not outvote two recordings with 1 contraction each."""
    fo_bins = 8
    hist = np.zeros((3, 2, fo_bins), dtype=np.float64)
    hist[0, 0, 0] = 100.0   # g0 opens immediately (bin 0), 100 contractions
    hist[1, 0, 6] = 1.0     # g1 opens at bin 6, 1 contraction
    hist[2, 0, 6] = 1.0     # g2 opens at bin 6, 1 contraction
    hist[:, 1, 2] = 5.0
    fo_n = np.array(
        [[[100, 100, 0], [5, 5, 0]], [[1, 1, 0], [5, 5, 0]], [[1, 1, 0], [5, 5, 0]]],
        dtype=np.float64,
    )
    n_ages = len(report.AGES)
    d = {
        "guid": np.array(["g0", "g1", "g2"]),
        "subgroup": np.array(["healthy_bg_cs", "healthy_bg_cs", "healthy_bg_cs"]),
        "e_ev": np.full((3, 2), 10.0),
        "e_s": np.zeros((3, 2, 6, n_ages)),
        "e_n": np.ones((3, 2, 2, n_ages)),
        "fo_hist": hist,
        "fo_n": fo_n,
    }
    rows, curves = report.Rows(), {}
    report.stats_events(d, rows, curves)
    by_id = {(r["id"], r["block"]): r for r in rows}
    # Equal per-recording weighting (1/3 at bin 0, 2/3 at bin 6) places the median inside bin 6 (> 24 s),
    # whereas raw contraction-count weighting would place it at ~2 s in bin 0.
    fo_est = by_id[("events.first_open", "all")]["estimate"]
    assert fo_est is not None and fo_est >= 24.0
    assert "events.first_open_cdf.all" in curves


def test_figures_emit_new_diagnostic_panels_cleanly(tmp_path):
    """Verify the newly added kappa, first-opening, groups contrasts, and IRF planted figures."""
    def row(sid, est, ci, *, block="all", ref=None, n=12):
        return {
            "id": sid, "step": sid.split(".")[0], "block": block, "estimate": est,
            "ci95": ci, "reference": ref, "n_guids": n,
        }

    def mk_curve(x, y_2d, xlab, ylab, series):
        draws = np.stack([y_2d + d * 0.01 for d in np.linspace(-1.0, 1.0, 10)], axis=0)
        return report.curve(x, draws, xlab, ylab, series)

    rows = [
        row("clamp.pos", 0.3, [0.1, 0.5], ref=0.0),
        row("shift.kappa_h0", 0.85, [0.72, 0.95], ref=0.0),
        row("shift.kappa_h1", 0.42, [0.25, 0.60], ref=0.0),
        row("groups.sg.5.5-6h", 0.05, [0.01, 0.09], block="all"),
        row("groups.sg.2.5-3h", 0.08, [0.03, 0.13], block="all"),
        row("groups.sg.0.5-1h", 0.11, [0.05, 0.17], block="all"),
        row("groups.sg.0-0.5h", 0.14, [0.07, 0.21], block="all"),
        row("groups.sg.hie-healthy_bg", -0.05, [-0.12, 0.02], block="contrast"),
        row("groups.sg.acidosis-healthy_bg", 0.01, [-0.04, 0.06], block="contrast"),
        row("events.first_open", 12.0, [8.0, 18.0], ref=0.0),
        row("events.never_open", 0.15, [0.08, 0.24], ref=0.0),
        *[row(f"irf.plant_err_{int(report.STEP_S * s)}s", 1.5, [-1.0, 4.0]) for s in report.PLANT_STEPS],
        *[row(f"irf.plant_open_{int(report.STEP_S * s)}s", 0.75, [0.60, 0.88]) for s in report.PLANT_STEPS],
    ]
    fo_x = np.arange(1, 9, dtype=float) * 4.0
    curves = {
        "events.first_open_cdf.all": mk_curve(
            fo_x, np.column_stack([np.linspace(0.1, 0.85, 8), np.linspace(0.05, 0.30, 8)]),
            "s after onset", "cumulative share opened", ["own onsets", "donor onsets (sham)"],
        ),
    }
    made = report.figures(curves, rows, tmp_path, "all")
    for name in ("shift_kappa.png", "events_first_open.png", "groups_ttd_contrasts.png", "irf_planted.png"):
        assert name in made and (tmp_path / "figures" / name).exists(), name


def test_figures_draw_an_interval_that_misses_its_estimate_and_skip_a_missing_one(tmp_path):
    def row(sid, est, ci):
        return {"id": sid, "step": sid.split(".")[0], "block": "all", "estimate": est, "ci95": ci, "reference": None}

    rows = [row("clamp.pos", 1.0, [1.5, 2.0]), row("clamp.static", float("nan"), None), row("clamp.rev", 0.2, [-0.5, 0.1])]

    made = report.figures({}, rows, tmp_path, "all")

    assert "clamp.png" in made and (tmp_path / "figures" / "clamp.png").exists()


def test_a_first_opening_needs_a_full_follow_up_opened_or_not():
    shut, keys = np.zeros(40), np.ones(40, bool)
    opened = shut.copy()
    opened[14] = 1.0

    assert first_opening([10], shut[:20], keys[:20])[1].tolist() == [0, 0, 0]     # 9 anchors of follow-up: censored
    assert first_opening([10], opened[:20], keys[:20])[1].tolist() == [0, 0, 0]   # opened inside it: still censored
    assert first_opening([10], shut, keys)[1].tolist() == [1, 0, 1]
    hist, cnt = first_opening([10], opened, keys)
    assert cnt.tolist() == [1, 1, 0] and hist[3] == 1


def test_stats_gain_keeps_surb_rw_distinct_from_surb_all():
    r"""``gain.sg_surB_rw`` reports ``bm_rw - bs_rw`` even when ``am_out`` / ``bm_all`` are present."""
    n = 4
    z = np.zeros(n, dtype=np.float32)
    d = {
        "guid": np.array([f"g{i}" for i in range(n)]),
        "subgroup": np.array(["healthy_bg_cs"] * n),
        "am_rw": np.full(n, 0.40, dtype=np.float32),
        "as_rw": np.full(n, 0.10, dtype=np.float32),
        "am_all": np.full(n, 0.25, dtype=np.float32),
        "as_all": np.full(n, 0.05, dtype=np.float32),
        "am_out": np.full(n, 0.12, dtype=np.float32),
        "as_out": np.full(n, 0.02, dtype=np.float32),
        "am_post": np.full(n, 0.14, dtype=np.float32),
        "as_post": np.full(n, 0.04, dtype=np.float32),
        "am_quiet": np.full(n, 0.11, dtype=np.float32),
        "as_quiet": np.full(n, 0.03, dtype=np.float32),
        "bm_rw": np.full(n, 0.60, dtype=np.float32),
        "bs_rw": np.full(n, 0.10, dtype=np.float32),
        "bm_all": np.full(n, 0.17, dtype=np.float32),
        "bs_all": np.full(n, 0.10, dtype=np.float32),
        "g0_rw": z,
        "g0_all": z,
        "am_blk": np.zeros((n, 2), dtype=np.float32),
        "as_blk": np.zeros((n, 2), dtype=np.float32),
        "am_tau": np.zeros((n, 4), dtype=np.float32),
        "as_tau": np.zeros((n, 4), dtype=np.float32),
    }
    rows, curves = report.Rows(), {}
    report.stats_gain(d, rows, curves)
    by_id = {(r["id"], r["block"]): r for r in rows}

    assert by_id[("gain.sg_surB_rw", "all")]["estimate"] == pytest.approx(0.50)
    assert by_id[("gain.sg_surB_all", "all")]["estimate"] == pytest.approx(0.07)
    assert by_id[("gain.sg_surB_rw", "healthy")]["estimate"] == pytest.approx(0.50)
    assert by_id[("gain.sg_surB_all", "healthy")]["estimate"] == pytest.approx(0.07)
