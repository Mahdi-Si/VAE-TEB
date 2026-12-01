r"""The quality-arm comparison reads its ``event`` window from the evaluations it compares.

A hard-coded window would split the anchors at a reach neither evaluation used, so the default is
the ``eval_config.event_lag_window_s`` both arms resolved, and a disagreement is refused.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from teb_vae.lag_attn_transformer_cfs.eval.compare_quality_arms import (
    join_arms,
    resolve_event_window_s,
    summarise,
    write_markdown,
)


def _arm(window):
    return {"table": None, "switches": {}, "event_lag_window_s": window}


def test_the_window_is_the_one_both_evaluations_resolved() -> None:
    assert resolve_event_window_s(None, _arm(120.0), _arm(120.0)) == 120.0
    # One arm without a dumped config still names the window of the other.
    assert resolve_event_window_s(None, _arm(160.0), _arm(None)) == 160.0


def test_an_explicit_window_wins() -> None:
    assert resolve_event_window_s(90.0, _arm(120.0), _arm(160.0)) == 90.0


@pytest.mark.parametrize("windows", [(120.0, 160.0), (None, None)])
def test_two_windows_or_none_are_refused(windows) -> None:
    with pytest.raises(ValueError, match="event-window-s"):
        resolve_event_window_s(None, _arm(windows[0]), _arm(windows[1]))


def test_summarise_ignores_nan_for_positive_share_and_reports_other_stratum(tmp_path) -> None:
    """Negative ages are ``quiet``, clean-UA/bad-target rows land in ``other``, and NaN diffs never deflate ``positive_share``."""
    base = pd.DataFrame({
        "guid": ["g0", "g1", "g2", "g3"],
        "epoch": [0.0, 0.0, 0.0, 0.0],
        "anchor": [10, 10, 10, 10],
        "ua_key_open": [1.0, 1.0, 0.0, 1.0],
        "target_bad_steps": [0.0, 1.0, 0.0, 0.0],
        "seconds_since_contraction": [-10.0, 10.0, 200.0, np.nan],
        "mc_pred_gap": [1.0, 2.0, 3.0, np.nan],
        "mean_pred_gap": [0.5, 1.5, 2.5, 0.5],
        "mc_nll_full_block": [10.0, 10.0, 10.0, 10.0],
        "mc_nll_base_block": [12.0, 12.0, 12.0, 12.0],
        "kld_per_t": [0.2, 0.4, 0.0, 0.0],
    })
    ctrl = base.drop(columns=["ua_key_open", "target_bad_steps", "seconds_since_contraction"]).copy()
    ctrl["mc_pred_gap"] = [0.0, 1.0, 2.0, 0.0]
    ctrl["mean_pred_gap"] = [0.0, 1.0, 2.0, 0.5]
    ctrl["mc_nll_full_block"] = [11.0, 11.0, 11.0, 11.0]
    ctrl["kld_per_t"] = [0.2, 0.3, 0.1, 0.0]

    joined = join_arms(base, ctrl, event_window_s=120.0)
    assert list(joined["timing"]) == ["quiet", "event", "quiet", "quiet"]
    assert list(joined["quality"]) == ["clean", "other", "bad_ua", "clean"]

    rows = summarise(joined, resamples=64, seed=0)
    by_stratum = {(r["quality"], r["timing"]): r for r in rows}
    assert ("other", "any") in by_stratum
    # 3 finite positive differences out of 3 finite rows (1 NaN excluded -> 1.0, not 0.75).
    assert by_stratum[("all", "any")]["mc_pred_gap_diff"]["positive_share"] == pytest.approx(1.0)

    md = tmp_path / "comparison.md"
    write_markdown(
        md,
        {
            "n_joined_anchors": int(len(joined)),
            "n_joined_recordings": int(joined["guid"].nunique()),
            "event_window_s": 120.0,
            "switches": {"masked": {}, "control": {}},
            "strata": rows,
            "by_class": [],
        },
    )
    text = md.read_text(encoding="utf-8")
    assert "Mean-decoded gap, block NLLs, and masked KL check" in text
    assert "| other |" in text
