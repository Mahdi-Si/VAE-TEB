"""Statistics, tables and figures of the lag analysis, from `<out>/steps/*.npz` alone.

Unit: the recording (GUID). An estimate is the equal-weight mean of the subgroup means of the GUID
values (`pooled`), as registered in the study. Interval: percentile interval of a GUID-cluster bootstrap,
2,000 draws, stratified by subgroup, fixed seed.
Differs from the study: the study used BCa intervals (widened by a t factor for strata under 50 GUIDs)
and, for donor rows, a two-way bootstrap over recipient and donor GUIDs. The intervals here are a
little narrower than those for donor rows.
"""
from __future__ import annotations

import json
from itertools import combinations
from math import factorial
from pathlib import Path

import numpy as np

from .core import CLASSES, N_TIME_BINS, N_TTD30, STEP_S, TIME_BINS, TTD_BIN_MIN, TTD_HALF_HOUR_BINS, class_of, make_ttd_bins
from .steps import AGES, GATE_OPEN, KAPPA_SHIFTS, L0, PLANT_STEPS, SHIFTS

N_BOOT = 2000
MIN_EVENTS = 5


def _ttd_bin_meta(n_bins: int, bin_min: float = TTD_BIN_MIN) -> tuple[list[str], np.ndarray]:
    """Uniform ``bin_min``-minute TTD bin hour labels (closest-first) and bin centres in hours."""
    n = max(1, int(n_bins))
    edges_min = [round(i * float(bin_min), 6) for i in range(n + 1)]
    names = [f"{a / 60.0:g}-{b / 60.0:g}h" for a, b in zip(edges_min[:-1], edges_min[1:])]
    centres_h = np.array([(a + b) / 120.0 for a, b in zip(edges_min[:-1], edges_min[1:])], dtype=float)
    return names, centres_h


BIN_NAMES, _ = _ttd_bin_meta(N_TIME_BINS)
TTD30_BIN_NAMES, TTD30_CENTRES_H = _ttd_bin_meta(N_TTD30)
META_KEYS = ("guid", "subgroup", "key", "kl_edges")
CLOCK = "Seconds are on the stored clock of the shards."

# Reference: checkpoint 369, lag study. Value, 95 % interval, n GUIDs, row of REF_SOURCE. The study's block
# was the classes acidosis + HIE (here `adverse`) unless the row says otherwise. Provenance only.
REF_SOURCE = "tmp/lag_analysis_369/REPORT.md"
REF = {
    "gain.sg_rw": (0.01316, [0.01066, 0.01627], 580, "F1 / R04"),
    "gain.sg_surB_rw": (0.0130, [0.0108, 0.0161], None, "F1 / R04 control"),
    "shift.F8": (0.885, [0.866, 0.911], 570, "F5 / R33"),
    "shift.F32": (0.132, [0.055, 0.201], 570, "F5 / R33"),
    "shift.W50": (19.5, [17.8, 21.5], 570, "F5 / R33"),
    "shift.delta0": (-3.2, [-4.3, -1.8], None, "section 4.2 (other onset detector, all classes)"),
    "shift.kappa_h0": (0.084, [0.081, 0.088], 591, "F3 / R01"),
    "shift.kappa_h1": (0.063, [0.061, 0.066], 591, "F3 / R01"),
    "shift.kappa_h2": (0.161, [0.156, 0.168], 591, "F3 / R01"),
    "shift.kappa_h3": (0.326, [0.319, 0.333], 591, "F3 / R01"),
    "heads.kl_share_main": (0.963, [0.961, 0.966], 482, "F2 / R03"),
    "heads.shapley_main": (0.994, [0.993, 0.995], 470, "F2 / R11 (K = 8 samples)"),
    "heads.elag_h0": (3.8, None, None, "F10"), "heads.elag_h1": (4.5, None, None, "F10"),
    "heads.elag_h2": (20.7, None, None, "F10"), "heads.elag_h3": (4.4, None, None, "F10"),
    "heads.short_mass_main": (0.90, None, None, "F10"),
    "heads.short_loss": (0.0125, [0.0102, 0.0156], None, "F10 / R08"),
    "heads.short_loss_share": (0.95, None, None, "F10 / R08"),
    "heads.drift_main": (-0.019, [-0.207, 0.229], 592, "F10 / R07"),
    "clamp.pos": (0.998, [0.968, 1.048], 138, "F4 / R44"),
    "clamp.static": (0.953, [0.911, 1.012], 138, "F4 / R44"),
    "clamp.rev": (0.13, None, 138, "F4 / R44, upper bound"),
    "clock.omega_gate": (0.873, [0.840, 0.907], 588, "F8 / R34"),
    "clock.omega_kl": (0.803, [0.769, 0.839], 588, "F8 / R34"),
    "clock.omega_lag": (0.609, [0.566, 0.651], 588, "F8 / R34"),
    "clock.dip": (-0.0062, [-0.0087, -0.0042], 445, "F8 / R38"),
    "clock.dip_vs_own": (-0.0060, [-0.0084, -0.0035], 445, "F8 / R38 control"),
    "events.peak": (27.8, [24.9, 44.3], 445, "F12 / R37"),
    "events.first_open": (16.0, None, None, "section 4.1 (other onset detector, onsets about 5 s later; gate threshold 0.37)"),
    "events.never_open": (0.14, [0.10, 0.18], None, "section 4.1, range over strata (gate threshold 0.37)"),
    "groups.slow": (0.072, [0.014, 0.138], 137, "F6 / R50"),
    "groups.gate_open.hie-acidosis": (-0.0001, [-0.022, 0.022], None, "F15 / R32 (gate threshold 0.37, covariate-adjusted)"),
    "raw.nadir": (28.0, [27.0, 29.0], None, "section 1 and R28, all classes (other detector, 1-s grid)"),
    "raw.depth": (-4.4, None, None, "R28 binding text, at the nadir"),
}
ARMS = (  # first matching prefix names the arm(s) a statistic is computed from
    ("gain.sg_surB", "own UA minus surB"), ("gain.sg", "own UA minus surA"), ("gain.gain_matched", "own UA"),
    ("gain.gain_surA", "surA"), ("gain.gain_surB", "surB"), ("gain.gain_null", "zeroed UA"),
    ("gain.kl_specific", "own UA minus surA"), ("gain.kl_matched", "own UA"), ("gain.kl_surA", "surA"),
    ("gain.kl_surB", "surB"), ("gain.kl_null", "zeroed UA"),
    ("shift.kappa", "own UA and shifted own UA (attention)"), ("shift.", "shifted own UA / own UA"),
    ("heads.shapley", "own UA minus surA, heads switched off"), ("heads.loo", "own UA minus surA, heads switched off"),
    ("heads.only", "own UA minus surA, heads switched off"), ("heads.short_loss", "own UA minus surA, short lags removed"),
    ("heads.long_loss", "own UA, long lags removed"), ("heads.kl_null", "zeroed UA / own UA"), ("heads.", "own UA"),
    ("clamp.", "own UA with clamped attention / own UA"),
    ("clock.dip_vs_own", "surA minus own UA, donor's clock"), ("clock.dip", "surA, donor's clock"),
    ("clock.gate_rise", "surA, donor's clock"), ("clock.", "surA, own UA and the donor's own run"),
    ("events.peak_specific", "own UA minus surA"), ("events.", "own UA"),
    ("groups.slow", "own UA with slow channels from surA"), ("groups.sg", "own UA minus surA"), ("groups.", "own UA"),
    ("irf.plant", "IRF head, response planted after surA's UA"), ("irf.r_", "IRF head and lag attention, own UA"),
    ("irf.", "IRF head, own UA"), ("lag_traj.", "own UA, lag trajectories"), ("raw.", "raw signals, no model"),
)
HEADLINE = ["gain.sg_rw", "gain.sg_all", "gain.sg_outside_rw", "gain.sg_surB_rw", "shift.F8", "shift.F32", "shift.W50", "shift.kappa_h0", "shift.kappa_h1",
            "shift.kappa_h2", "shift.kappa_h3", "heads.kl_share_main", "heads.shapley_main", "heads.short_loss_share",
            "clamp.pos", "clamp.static", "clamp.rev", "clock.omega_gate", "clock.omega_kl", "clock.omega_lag",
            "clock.dip", "events.peak", "events.peak_0_180", "groups.slow", "raw.nadir", "raw.depth",
            "lag_traj.top_centroid_kl", "lag_traj.top_median_kl", "lag_traj.top_peak_kl",
            "lag_traj.seg_top_centroid_kl", "lag_traj.top_vs_rest_centroid_delta", "lag_traj.top_total_nats"]
READ = {
    "gain": "The specific gain is what the right UA adds over a wrong one. A value near zero with an interval "
            "that covers zero means the model does not use the recording's own UA for its forecast.",
    "shift": "F is the share of the gain kept when the own UA is moved in time. W50 is the shift that loses "
             "half of it; delta0 is the centre of the tuning curve. A tracking index of 0 is a fixed filter over "
             "lags, 1 an attention that moves with the UA sample.",
    "heads": "The main head is the one with the largest KL. A Shapley share near 1 means it alone carries the "
             "specific gain. A lag index is which stored UA sample is read, not a delay in seconds.",
    "clamp": "A share near 1 for the position-only or the static profile means the forecast does not need the "
             "part of the attention that reads the UA content. The reversed profile is the control: it must lose gain.",
    "clock": "Omega_U near 1 means the anchor-to-anchor course of a quantity follows the UA that is fed, also when "
             "it is another recording's. The dip is the fall of the gain after the donor's contractions.",
    "events": "The gain peak is the age after contraction onset at which own UA helps most. A peak inside 0-60 s "
              "is what the reward window of the model's objective produces; it is not by itself a physiological delay.",
    "groups": "Class rows compare GUID means between classes inside each delivery mode. The healthy placebo "
              "(with against without a blood-gas sample) shows how much a difference of selection alone gives.",
    "irf": "The gate of the IRF head should open with the own UA and stay shut with a wrong one. The gaps are "
           "the forecast gain of the head's mean shift. The planted rows check that a known delay is read back.",
    "lag_traj": "Lag analysis on pooled last-decile KLD anchors (`top`: top 90-100% KLD, >= Q90 across positive scored anchors) "
                "vs. non-top complement (`rest`: bottom 0-90% KLD, < Q90) and per-segment top 10% (`seg_top`). Reports both "
                "scale-free lag shape features (modal peak, quartiles Q25/Q50/Q75/Q90, spread SD, FWHM peak width, effective support, "
                "skewness, lag-band mass shares, anchor-level argmax peak histograms) and unnormalized KLD-scaled lag profiles "
                "(sum_h KL_h * alpha_{h,l}, in nats per anchor, on both `top` and `all` anchors), direct within-mode between-class "
                "comparisons and 2D/1D contrast trajectories across 10 KL deciles and uniform 0.5-h bins up to delivery "
                "within each delivery mode (`no_cs` vs `cs`).",
    "raw": "A model-free yardstick: where the FHR is lowest after the UA peak of a contraction, in the raw "
           "signals. The model's timings can be read against it.",
}
SCOPE = ("Not in scope of this pipeline: the injected-contraction sweep (R13-R16), the per-dimension latent "
         "ablation, the clinician packet and the outcome-AUROC models (R24). Also not ported: the onset-aligned "
         "surrogate (R04b), the gate-forcing rows (R12, R39), the synthetic-UA and lag-window sweeps (R45-R47, R52), "
         "the covariate-adjusted class estimator E with permutation tests, the pre-registered verdict rules and the "
         "multiplicity correction.")
DESCRIPTIVE = (
    "All numbers describe the evaluated set as a whole. No number was selected on one part of the data and confirmed on "
    "another, and nothing was fitted on one part and applied to another. Choices that could otherwise leak: "
    "(1) the position-only attention profile comes from the model's parameters with the keys zeroed, no data; "
    "(2) the static profile needs a mean query: it is averaged over a seeded half of the recordings and applied to the other "
    "half, in both directions, so no recording shapes the profile it is tested with; "
    "(3) the gate counts as open at 0.5, the midpoint of its sigmoid, not at a data quantile; "
    "(4) short lags are lags 0-14, the UA of the last 60 s (the length of the objective's reward window), a constant; "
    "(5) slow UA channels are those with a filter delay of 100 s or more, read from the shard attributes; "
    "(6) surrogate donors are paired inside the evaluated set by time to delivery and UA valid fraction; "
    "(7) the main head is the head with the largest KL on the evaluated set. Its rows carry the suffix `_main`; every "
    "per-head row (`_h0` ...) is given too, so that choice can be redone.")


# ----------------------------------------------------------------------------- pooled statistics
def pooled(v, W, H):
    """Equal-weight mean over subgroups of the W-weighted mean of GUID values v (n,) or (n, P); NaN left out."""
    v = np.asarray(v, float)
    one = v.ndim == 1
    v = v.reshape(len(v), int(np.prod(v.shape[1:])))          # not -1: an empty class has no recording
    ok = np.isfinite(v)
    v0 = np.where(ok, v, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        parts = [((W * H[:, k]) @ v0) / ((W * H[:, k]) @ ok) for k in range(H.shape[1])]
        out = np.nanmean(np.stack(parts), 0) if parts else np.full((len(W), v.shape[1]), np.nan)
    return out[:, 0] if one else out


def wquantile(v, W, q):
    r"""Weighted quantile $q \in (0, 1)$ of finite values ``v`` under each weight row ``W``.

    With cumulative weights $c_j$ of the sorted values and total $c_n$, returns the midpoint
    $\frac{1}{2}(v_{(j_-)} + v_{(j_+)})$ of the first order statistic with $c_j \ge q\,c_n$ and
    the first with $c_j > q\,c_n$. For $q = 0.5$ and equal weights on an even count this yields
    $\frac{1}{2}(v_{(n/2)} + v_{(n/2+1)})$.

    Args:
        v: 1-D array of per-recording values of length $n$.
        W: 2-D bootstrap weight matrix of shape ``(draws, n)``.
        q: Target quantile probability in $(0, 1)$.

    Returns:
        1-D array of shape ``(draws,)``; ``NaN`` for draws without positive weight or when no
        value in ``v`` is finite.
    """
    ok = np.isfinite(v)
    v, W = v[ok], W[:, ok]
    if not v.size:
        return np.full(len(W), np.nan)
    o = np.argsort(v)
    vs, c = v[o], np.cumsum(W[:, o], 1)
    thresh = q * c[:, -1:]
    hi_mask = c > thresh
    j_lo = (c >= thresh).argmax(1)
    j_hi = np.where(hi_mask.any(1), hi_mask.argmax(1), len(vs) - 1)
    mid = 0.5 * (vs[j_lo] + vs[j_hi])
    return np.where(c[:, -1] > 0, mid, np.nan)


def wmedian(v, W):
    r"""Weighted median of the finite values ``v`` ``(n,)`` under each row of weights ``W`` ``(draws, n)``.

    Args:
        v: 1-D array of per-recording values of length $n$.
        W: 2-D bootstrap weight matrix of shape ``(draws, n)``.

    Returns:
        1-D array of shape ``(draws,)`` medians; ``NaN`` where no finite value has positive weight.
    """
    return wquantile(v, W, 0.5)


def parabolic_peak(Y, x):
    r"""Locate the 3-point parabolic peak around the finite maximum of each row of ``Y``.

    When the maximum lies at an interior bin ($1 \le i \le N - 2$), both neighbours are finite,
    and the 3-point parabola opens downwards ($y_0 - 2 y_1 + y_2 < 0$), the sub-bin vertex offset
    and vertex height are returned. When the maximum lies at an edge bin ($i = 0$ or $i = N - 1$)
    or the interior parabola is not concave, the maximum bin itself $(x_i, y_i)$ is returned
    without clipping inward. Rows with no finite entry return ``(NaN, NaN)``.

    Args:
        Y: Array of curves with shape ``(draws, bins)`` (or 1-D ``(bins,)``).
        x: 1-D bin coordinates of length ``bins``.

    Returns:
        Tuple ``(location, height)``, each of shape ``(draws,)``.
    """
    Y = np.atleast_2d(np.asarray(Y, float))
    x = np.asarray(x, float)
    n_bins = Y.shape[1]
    has_any = np.isfinite(Y).any(1)
    i_raw = np.argmax(np.where(np.isfinite(Y), Y, -np.inf), 1)
    r = np.arange(len(Y))
    y_raw = Y[r, i_raw]
    if n_bins < 3:
        return np.where(has_any, x[i_raw], np.nan), np.where(has_any, y_raw, np.nan)
    interior = (i_raw >= 1) & (i_raw <= n_bins - 2)
    i_in = np.clip(i_raw, 1, n_bins - 2)
    y0, y1, y2 = Y[r, i_in - 1], Y[r, i_in], Y[r, i_in + 1]
    den = y0 - 2.0 * y1 + y2
    fit = interior & (den < 0) & np.isfinite(y0) & np.isfinite(y1) & np.isfinite(y2)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(fit, np.clip(0.5 * (y0 - y2) / np.where(fit, den, -1.0), -1.0, 1.0), 0.0)
        p_loc = x[i_in] + d * (x[1] - x[0])
        p_height = y1 - 0.25 * (y0 - y2) * d
    loc = np.where(fit, p_loc, x[i_raw])
    height = np.where(fit, p_height, y_raw)
    return np.where(has_any, loc, np.nan), np.where(has_any, height, np.nan)


def w50(Y, xs):
    r"""First crossing of $0.5$ along the piecewise-linear curve through $(0, 1)$ and ``(xs, Y)``.

    Skips ``NaN`` interior points by interpolating from the previous finite point, treats exact
    $y = 0.5$ as crossed, caps non-crossing curves at ``xs[-1]``, and returns ``NaN`` for draws
    with no finite share.

    Args:
        Y: Array of retained-gain shares with shape ``(draws, n_shifts)``.
        xs: 1-D positive shift magnitudes of length ``n_shifts``.

    Returns:
        1-D array of shape ``(draws,)`` crossing locations in the units of ``xs``.
    """
    Y_in = np.asarray(Y, float)
    empty = ~np.isfinite(Y_in).any(1)
    Y = np.column_stack([np.ones(len(Y_in)), Y_in])
    xs = np.r_[0.0, np.asarray(xs, float)]
    out = np.full(len(Y), xs[-1], dtype=float)
    done = np.zeros(len(Y), bool)
    prev_x = np.zeros(len(Y), dtype=float)
    prev_y = np.ones(len(Y), dtype=float)
    for k in range(1, Y.shape[1]):
        yk = Y[:, k]
        fin = np.isfinite(yk)
        with np.errstate(invalid="ignore", divide="ignore"):
            span = prev_y - yk
            t = np.where(
                np.abs(span) > 1e-12,
                prev_x + (prev_y - 0.5) / np.where(np.abs(span) > 1e-12, span, 1.0) * (xs[k] - prev_x),
                xs[k],
            )
        hit = ~done & fin & (yk <= 0.5)
        out = np.where(hit, t, out)
        done = done | hit
        prev_x = np.where(fin, xs[k], prev_x)
        prev_y = np.where(fin, yk, prev_y)
    out[empty] = np.nan
    return out


def shapley(v):
    """Exact Shapley values over M heads; v (..., 2**M) indexed by the bitmask of heads switched off."""
    M = int(np.log2(v.shape[-1]))
    full, phi = 2 ** M - 1, np.zeros(v.shape[:-1] + (M,))
    for h in range(M):
        others = [m for m in range(M) if m != h]
        for k in range(M):
            for S in combinations(others, k):
                on = sum(1 << m for m in S)
                phi[..., h] += factorial(k) * factorial(M - k - 1) / factorial(M) * (v[..., full ^ (on | 1 << h)] - v[..., full ^ on])
    return phi


def _norm_dist(prof):
    """Normalise non-negative weights along the trailing lag axis; zero or non-finite rows become NaN."""
    a = np.asarray(prof, dtype=float)
    a = np.where(np.isfinite(a) & (a > 0.0), a, 0.0)
    tot = a.sum(axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(tot > 0.0, a / np.where(tot > 0.0, tot, 1.0), np.nan)


def _dist_centroid_s(p, lags_s):
    """Expected lag in seconds along the trailing axis of normalised distributions ``p``."""
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(p).all(axis=-1)
    c = (np.where(np.isfinite(p), p, 0.0) * np.asarray(lags_s, dtype=float)).sum(axis=-1)
    return np.where(valid, c, np.nan)


def _dist_quantile_s(p, lags_s, q):
    """Interpolated quantile in seconds on discrete lag grid ``lags_s`` along the trailing axis."""
    p = np.asarray(p, dtype=float)
    lags_s = np.asarray(lags_s, dtype=float)
    step = float(lags_s[1] - lags_s[0]) if len(lags_s) > 1 else STEP_S
    flat = p.reshape(-1, p.shape[-1])
    out = np.full(flat.shape[0], np.nan, dtype=float)
    valid = np.isfinite(flat).all(axis=1)
    if not valid.any():
        return out.reshape(p.shape[:-1])
    pv = flat[valid]
    cum = np.cumsum(pv, axis=1)
    cum = cum / np.maximum(cum[:, -1:], 1e-12)
    idx = (cum >= q).argmax(axis=1)
    rows = np.arange(len(pv))
    prev = np.where(idx > 0, cum[rows, np.maximum(idx - 1, 0)], 0.0)
    span = np.maximum(cum[rows, idx] - prev, 1e-12)
    frac = np.clip((q - prev) / span, 0.0, 1.0)
    val = (lags_s[idx] - 0.5 * step) + frac * step
    out[valid] = np.clip(val, lags_s[0], lags_s[-1])
    return out.reshape(p.shape[:-1])


def _dist_entropy(p):
    """Shannon entropy (nats) along the trailing axis of normalised distributions ``p``."""
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(p).all(axis=-1)
    pos = valid[..., None] & (p > 0.0)
    ent = -(np.where(pos, p, 0.0) * np.log(np.where(pos, p, 1.0))).sum(axis=-1)
    return np.where(valid, ent, np.nan)


LAG_BANDS_S = (
    ("immediate", 0.0, 20.0),
    ("short", 20.0, 60.0),
    ("mid", 60.0, 120.0),
    ("long", 120.0, float("inf")),
)


def _band_mask(lags_s, lo, hi):
    """Boolean mask on discrete lag axis ``lags_s`` for band ``[0, hi]`` (``lo<=0``) or ``(lo, hi]``."""
    ax = np.asarray(lags_s, dtype=float)
    return (ax >= 0.0) & (ax <= float(hi)) if float(lo) <= 0.0 else (ax > float(lo)) & (ax <= float(hi))


def _band_sum(arr, lags_s, lo, hi):
    """Sum trailing lag axis inside ``[lo, hi]``/``(lo, hi]``, returning ``NaN`` where row is non-finite."""
    a = np.asarray(arr, dtype=float)
    m = _band_mask(lags_s, lo, hi)
    if not m.any():
        return np.full(a.shape[:-1], np.nan, dtype=float)
    sub = a[..., m]
    valid = np.isfinite(sub).all(axis=-1)
    return np.where(valid, np.where(valid[..., None], sub, 0.0).sum(axis=-1), np.nan)


def _dist_spread_s(p, lags_s):
    """Standard deviation in seconds along the trailing axis of normalised distributions ``p``."""
    p = np.asarray(p, dtype=float)
    ax = np.asarray(lags_s, dtype=float)
    valid = np.isfinite(p).all(axis=-1)
    pf = np.where(valid[..., None], p, 0.0)
    mu = (pf * ax).sum(axis=-1, keepdims=True)
    var = np.maximum(0.0, (pf * (ax - mu) ** 2).sum(axis=-1))
    return np.where(valid, np.sqrt(var), np.nan)


def _dist_skewness(p, lags_s):
    """Standardized skewness along the trailing axis of normalised distributions ``p``."""
    p = np.asarray(p, dtype=float)
    ax = np.asarray(lags_s, dtype=float)
    valid = np.isfinite(p).all(axis=-1)
    pf = np.where(valid[..., None], p, 0.0)
    mu = (pf * ax).sum(axis=-1, keepdims=True)
    sd = np.sqrt(np.maximum(0.0, (pf * (ax - mu) ** 2).sum(axis=-1)))
    m3 = (pf * (ax - mu) ** 3).sum(axis=-1)
    ok = valid & (sd > 1e-9)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(ok, m3 / np.where(ok, sd ** 3, 1.0), np.nan)


def _dist_peak_s(p, lags_s):
    """Modal lag position in seconds along the trailing axis of ``p``."""
    p = np.asarray(p, dtype=float)
    ax = np.asarray(lags_s, dtype=float)
    valid = np.isfinite(p).all(axis=-1)
    idx = np.argmax(np.where(valid[..., None], p, -1.0), axis=-1)
    return np.where(valid, ax[idx], np.nan)


def _dist_peak_mass(p):
    """Peak probability mass ``max_l p_l`` along the trailing axis."""
    p = np.asarray(p, dtype=float)
    valid = np.isfinite(p).all(axis=-1)
    return np.where(valid, np.max(np.where(valid[..., None], p, 0.0), axis=-1), np.nan)


def _dist_peak_fwhm_s(p, lags_s):
    """Contiguous FWHM peak width in seconds around the modal lag along the trailing axis."""
    p = np.asarray(p, dtype=float)
    ax = np.asarray(lags_s, dtype=float)
    step = float(ax[1] - ax[0]) if ax.size > 1 else STEP_S
    flat = p.reshape(-1, p.shape[-1])
    out = np.full(flat.shape[0], np.nan, dtype=float)
    valid = np.isfinite(flat).all(axis=1)
    L_ = flat.shape[1]
    for i in np.flatnonzero(valid):
        row = flat[i]
        pk = int(np.argmax(row))
        half = 0.5 * float(row[pk])
        lo = hi = pk
        while lo > 0 and row[lo - 1] >= half:
            lo -= 1
        while hi + 1 < L_ and row[hi + 1] >= half:
            hi += 1
        out[i] = float((hi - lo + 1) * step)
    return out.reshape(p.shape[:-1])


def _dist_eff_support_s(p, lags_s):
    """Effective lag support ``exp(H(p)) * step`` in seconds."""
    ax = np.asarray(lags_s, dtype=float)
    step = float(ax[1] - ax[0]) if ax.size > 1 else STEP_S
    ent = _dist_entropy(p)
    return np.where(np.isfinite(ent), np.exp(ent) * step, np.nan)


def _raw_clean(prof):
    """Keep non-negative unnormalized KLD-scaled lag values (nats/anchor); invalid/zero rows -> NaN."""
    a = np.asarray(prof, dtype=float)
    finite = np.isfinite(a)
    nonneg = np.where(finite & (a >= 0.0), a, 0.0)
    tot = nonneg.sum(axis=-1, keepdims=True)
    valid = finite.all(axis=-1) & (tot[..., 0] > 0.0)
    return np.where(valid[..., None], nonneg, np.nan)


def _raw_total_nats(raw):
    """Total KLD across lags (nats/anchor) on cleaned unnormalized profiles."""
    r = np.asarray(raw, dtype=float)
    valid = np.isfinite(r).all(axis=-1)
    return np.where(valid, np.where(valid[..., None], r, 0.0).sum(axis=-1), np.nan)


def _raw_peak_nats(raw):
    """Peak per-lag KLD (nats/anchor) on cleaned unnormalized profiles."""
    r = np.asarray(raw, dtype=float)
    valid = np.isfinite(r).all(axis=-1)
    return np.where(valid, np.max(np.where(valid[..., None], r, 0.0), axis=-1), np.nan)


def _raw_kld_scaled_lag(raw, lags_s):
    """KLD-weighted lag moment ``sum_l tau_l * KL_l`` (nats * s per anchor)."""
    r = np.asarray(raw, dtype=float)
    ax = np.asarray(lags_s, dtype=float)
    valid = np.isfinite(r).all(axis=-1)
    return np.where(valid, (np.where(valid[..., None], r, 0.0) * ax).sum(axis=-1), np.nan)


def _wasserstein_s(p, q, lags_s):
    """1-Wasserstein distance in seconds between two discrete distributions on ``lags_s``."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        return float("nan")
    step = float(lags_s[1] - lags_s[0]) if len(lags_s) > 1 else STEP_S
    return float(step * np.abs(np.cumsum(p) - np.cumsum(q)).sum())


def _js_dist(p, q):
    """Jensen-Shannon distance (base 2, in [0, 1]) between two distributions."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        return float("nan")
    m = 0.5 * (p + q)

    def _kl2(a):
        use = a > 0.0
        return float((a[use] * np.log2(a[use] / m[use])).sum())

    return float(np.sqrt(max(0.0, 0.5 * (_kl2(p) + _kl2(q)))))


def _forward_slopes(vals_g_b, centres_h, min_bins=3):
    """Per-recording OLS slope wrt forward labour time (``-centres_h``; positive rises toward delivery)."""
    y = np.asarray(vals_g_b, dtype=float)
    x = -np.asarray(centres_h, dtype=float)
    slopes = np.full(y.shape[0], np.nan, dtype=float)
    for g in range(y.shape[0]):
        ok = np.isfinite(y[g])
        if int(ok.sum()) < min_bins:
            continue
        xg, yg = x[ok], y[g, ok]
        xc = xg - xg.mean()
        denom = float((xc * xc).sum())
        if denom > 0.0:
            slopes[g] = float((xc * (yg - yg.mean())).sum() / denom)
    return slopes


class View:
    """The GUIDs of one step inside one block, with their bootstrap weights (row 0 = the sample itself)."""

    def __init__(self, d, mask=None, seed=0):
        mask = np.ones(len(d["guid"]), bool) if mask is None else mask
        self.d = {
            k: v[mask]
            for k, v in d.items()
            if k not in ("key", "kl_edges") and isinstance(v, np.ndarray) and v.shape[:1] == mask.shape
        }
        self.sub = self.d["subgroup"]
        self.n = int(mask.sum())
        names, code = np.unique(self.sub, return_inverse=True)
        self.H = np.eye(len(names))[code] if self.n else np.zeros((0, 1))
        rng = np.random.default_rng(seed)
        W = np.ones((N_BOOT + 1, self.n), np.float32)
        for k in range(len(names)):
            idx = np.flatnonzero(code == k)
            W[1:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1.0 / len(idx)), N_BOOT)
        self.W = W

    def __getitem__(self, k):
        return self.d[k].astype(float)

    def keep(self, m):
        d = dict(self.d)
        return View(d, np.asarray(m, bool))

    def pool(self, v):
        return pooled(v, self.W, self.H)

    def ratio(self, a, b, positive_den=False):
        r"""Ratio of pooled means $\bar{a} / \bar{b}$ per bootstrap draw.

        Args:
            a: Numerator per-GUID array.
            b: Denominator per-GUID array.
            positive_den: If ``True``, mask draws where $\bar{b} \le 0$ to ``NaN`` so a
                non-positive baseline gain cannot invert the sign of a retained share.

        Returns:
            1-D or 2-D array of ratios per bootstrap draw.
        """
        num, den = self.pool(a), self.pool(b)
        if positive_den:
            den = np.where(den > 0.0, den, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            return num / den

    def median(self, v):
        parts = [wmedian(np.where(self.H[:, k] > 0, v, np.nan), self.W) for k in range(self.H.shape[1])]
        return np.nanmean(np.stack(parts), 0)


def nfin(*vs):
    ok = np.ones(len(vs[0]), bool)
    for v in vs:
        v = np.asarray(v, float)
        ok &= np.isfinite(v.reshape(len(v), int(np.prod(v.shape[1:])))).all(1)
    return int(ok.sum())


class Rows(list):
    """The statistics of a run. Each row: id, step, block, estimate, 95 % interval, n, unit, definition."""

    def put(self, sid, block, vals, n, unit, definition, note=None):
        vals = np.asarray(vals, float)
        fin = vals[1:][np.isfinite(vals[1:])]
        ci = [float(np.percentile(fin, 2.5)), float(np.percentile(fin, 97.5))] if fin.size > 10 else None
        ref = REF.get(sid)
        arm = next(a for pre, a in ARMS if sid.startswith(pre))
        if sid.startswith("irf.") and ("_w" in sid.split(".")[1]):
            arm = "IRF head, surA's UA"
        row = {"id": sid, "step": sid.split(".")[0], "arm": arm, "block": block, "estimate": float(vals[0]), "ci95": ci,
               "n_guids": int(n), "unit": unit, "definition": definition, "note": note,
               "reference": None if ref is None else {"label": "reference: checkpoint 369, lag study", "value": ref[0], "ci95": ref[1],
                                                      "n_guids": ref[2], "source": f"{REF_SOURCE}, {ref[3]}"}}
        self.append(row)
        return row


def blocks_of(d):
    """Block name -> GUID mask: `adverse` = classes acidosis + HIE, `healthy` = the two healthy classes, `all`.
    `adverse` and `healthy` are left out when they hold no recording; `all` is always there."""
    cls = np.array([class_of(s)[0] for s in d["subgroup"]], object)
    if any(c is None for c in cls):
        return {"all": np.ones(len(cls), bool)}, None, None
    cs = np.array([class_of(s)[1] for s in d["subgroup"]], bool)
    bl = {"adverse": np.isin(cls, ("acidosis", "hie")), "healthy": np.isin(cls, ("healthy_bg", "healthy_no_bg"))}
    return {**{b: m for b, m in bl.items() if m.any()}, "all": np.ones(len(cls), bool)}, cls, cs


def main_head(steps):
    for s in ("heads", "clock"):
        if s in steps:
            v = View(steps[s])
            return int(np.nanargmax(v.pool(v["kl" if s == "heads" else "klh"])[0]))
    return None


# ----------------------------------------------------------------------------- statistics per step
def stats_gain(d, R, C):
    bl, _, _ = blocks_of(d)
    for b, m in bl.items():
        v = View(d, m)
        sg, sga, sgb = v["am_rw"] - v["as_rw"], v["am_all"] - v["as_all"], v["bm_rw"] - v["bs_rw"]
        R.put("gain.sg_rw", b, v.pool(sg), nfin(sg), "nats per cell",
              "Specific gain: gain with own UA minus gain with another recording's UA (surA), both under the joint "
              "key mask, on reward-window anchors (0-60 s after a contraction onset) with at least one key and at "
              "least half of the scored cells valid; K shared latent samples.")
        R.put("gain.sg_all", b, v.pool(sga), nfin(sga), "nats per cell", "The same on all anchors with at least one key.")
        if "am_out" in d:
            for w, k, txt in (("outside_rw", "out", "anchors outside the reward window (more than 60 s after the latest "
                                                    "contraction onset, or with no onset before)"),
                              ("post_60_180", "post", "anchors 60-180 s after the latest contraction onset"),
                              ("quiet", "quiet", "anchors more than 180 s after the latest contraction onset, or with no onset before")):
                x = v[f"am_{k}"] - v[f"as_{k}"]
                R.put(f"gain.sg_{w}", b, v.pool(x), nfin(x), "nats per cell", f"The same specific gain (surA) on {txt}.")
            sgb_all = v["bm_all"] - v["bs_all"]
            R.put("gain.sg_surB_all", b, v.pool(sgb_all), nfin(sgb_all), "nats per cell", "Specific gain against surB on all anchors with at least one key.")
        R.put("gain.sg_surB_rw", b, v.pool(sgb), nfin(sgb), "nats per cell",
              "Specific gain against the same recording's UA at least 40 min away (surB), reward-window anchors; "
              "recordings with such a segment only.")
        for k, name, txt in (("am_rw", "matched", "own UA, joint mask"), ("as_rw", "surA", "another recording's UA"),
                             ("bs_rw", "surB", "the same recording's UA at least 40 min away"), ("g0_rw", "null", "zeroed UA")):
            R.put(f"gain.gain_{name}_rw", b, v.pool(v[k]), nfin(v[k]), "nats per cell",
                  f"Forecast gain (base NLL minus full NLL per valid scored cell) with {txt}, reward-window anchors.")
            ka = k.replace("_rw", "_all")
            if ka in d:
                R.put(f"gain.gain_{name}_all", b, v.pool(v[ka]), nfin(v[ka]), "nats per cell",
                      f"The same forecast gain with {txt}, all anchors with at least one key.")
        for j, name in enumerate(("scattering", "phase")):
            x = v["am_blk"][:, j] - v["as_blk"][:, j]
            R.put(f"gain.sg_rw_{name}", b, v.pool(x), nfin(x), "nats per cell", f"Specific gain on the {name} target channels only.")
        if "kl" in d:
            for k, name, txt in (("kl", "matched", "own UA"), ("a_kls", "surA", "another recording's UA (joint mask)"),
                                 ("b_kls", "surB", "the same recording's UA 40 min away (joint mask)"), ("kl0", "null", "zeroed UA")):
                R.put(f"gain.kl_{name}", b, v.pool(v[k]), nfin(v[k]), "nats per anchor",
                      f"KL(posterior || prior) per anchor with {txt}, anchors with at least one key.")
            R.put("gain.kl_specific_ratio", b, v.ratio(v["a_klm"] - v["a_kls"], v["a_klm"]), nfin(v["a_klm"], v["a_kls"]), "share",
                  "R02: (KL matched - KL surA) / KL matched, pooled; 0 means a wrong UA costs the full KL.")
        tau = v.pool(v["am_tau"] - v["as_tau"])
        C[f"gain.sg_by_horizon.{b}"] = curve(STEP_S * (1 + np.arange(tau.shape[1])), tau, "s ahead of the anchor", "nats per cell")


def stats_shift(d, R, C):
    bl, cls, _ = blocks_of(d)
    sec = STEP_S * np.array(SHIFTS, float)
    pos, neg = [SHIFTS.index(s) for s in sorted(x for x in SHIFTS if x > 0)], [SHIFTS.index(-s) for s in sorted(x for x in SHIFTS if x > 0)]
    xs = sec[pos]

    def tuning(v, tag=""):
        den = v.pool(v["f_den" + tag])
        den = np.where(den > 0.0, den, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            F = v.pool(v["f_num" + tag]) / den[:, None]
        pair = 0.5 * (F[:, pos] + F[:, neg])
        return F, pair, w50(pair, xs), 0.5 * (w50(F[:, pos], xs) - w50(F[:, neg], xs))

    for b, m in bl.items():
        v = View(d, m).keep(np.isfinite(d["f_den"][m]) & np.isfinite(d["f_num"][m]).all(1))
        F, pair, W, d0 = tuning(v)
        for j, x in enumerate(xs):
            R.put(f"shift.F{int(x)}", b, pair[:, j], v.n, "share",
                  f"Share of the gain kept when the own UA is moved by {int(x)} s: mean of the two directions of pooled gain "
                  "under the shift / pooled gain unshifted. Gain at the latent means, reward-window anchors that are "
                  "clean (all keys valid and warm) in every shifted window.")
        R.put("shift.W50", b, W, v.n, "s", "Shift at which half of the gain is lost: first crossing of 0.5 by the line through the measured shares.")
        R.put("shift.delta0", b, d0, v.n, "s", "Centre of the tuning curve: (W50 of delays - W50 of advances) / 2. Positive: the gain tolerates a delayed UA better.")
        if "f_den_all" in d:
            va = View(d, m).keep(np.isfinite(d["f_den_all"][m]) & np.isfinite(d["f_num_all"][m]).all(1))
            _, pair_a, W_a, d0_a = tuning(va, "_all")
            for j, x in enumerate(xs):
                R.put(f"shift.F{int(x)}_all", b, pair_a[:, j], va.n, "share",
                      f"The share of the gain kept under a shift of {int(x)} s on every clean anchor, not only the reward window.")
            R.put("shift.W50_all", b, W_a, va.n, "s", "W50 on every clean anchor.")
            R.put("shift.delta0_all", b, d0_a, va.n, "s", "Tuning centre on every clean anchor.")
        C[f"shift.tuning.{b}"] = curve(np.r_[sec[:len(sec) // 2], 0.0, sec[len(sec) // 2:]], np.column_stack([F[:, :len(sec) // 2], np.ones(len(F)), F[:, len(sec) // 2:]]),
                                       "shift of the own UA, s (positive = UA delayed)", "share of the gain kept")
        if "k_num" in d:
            for h in range(d["k_num"].shape[1]):
                with np.errstate(invalid="ignore", divide="ignore"):
                    k = View(d, m)["k_num"][:, h] / View(d, m)["k_den"][:, h]
                R.put(f"shift.kappa_h{h}", b, View(d, m).pool(k), nfin(k), "index",
                      f"Tracking index of head {h} (R01): projection of the attention change under a shifted UA on the change "
                      "a pure tracker would show; sums over clean anchors and the shifts of 8, 16 and 32 s in both directions.")
    if cls is not None:
        for c in CLASSES:
            cm = cls == c
            v = View(d, cm).keep(np.isfinite(d["f_den"][cm]) & np.isfinite(d["f_num"][cm]).all(1))
            _, _, W, d0 = tuning(v)
            R.put(f"shift.W50.{c}", c, W, v.n, "s", f"W50 in {c} recordings.")
            R.put(f"shift.delta0.{c}", c, d0, v.n, "s", f"Tuning centre in {c} recordings.")


def stats_heads(d, R, C):
    bl, _, _ = blocks_of(d)
    hs = int(np.nanargmax(View(d).pool(d["kl"])[0]))
    M = d["kl"].shape[1]
    for b, m in bl.items():
        v = View(d, m)
        with np.errstate(invalid="ignore", divide="ignore"):
            share = v["kl"] / v["kl"].sum(1, keepdims=True)
        sg = v["ho_m"] - v["ho_s"]
        phi, full = shapley(sg), sg[:, 0]
        for h in range(M):
            tag = [f"h{h}"] + (["main"] if h == hs else [])
            for t in tag:
                R.put(f"heads.kl_share_{t}", b, v.median(share[:, h]), nfin(share[:, h]), "share",
                      f"KL of head {h} / total KL per recording (anchors with at least one key); median over recordings.")
                R.put(f"heads.shapley_{t}", b, v.ratio(phi[:, h], full, positive_den=True), nfin(phi[:, h], full), "share",
                      f"Share of the specific gain carried by head {h}: exact Shapley value over the {2 ** M} head subsets "
                      "(a head is off when its posterior dimensions are set to the prior's; gate kept). "
                      "Differs from the study: gain at the latent means, not K samples.")
            R.put(f"heads.elag_h{h}", b, v.pool(v["elag"][:, h]), nfin(v["elag"][:, h]), "steps of 4 s",
                  f"Expected lag of head {h} on clean anchors (all keys valid and warm).")
            R.put(f"heads.short_mass_h{h}", b, v.pool(v["m_short"][:, h]), nfin(v["m_short"][:, h]), "share",
                  f"Attention mass of head {h} on lags 0-{L0}, clean anchors.")
        R.put("heads.main_head", b, np.array([hs], float), v.n, "head index", "Head with the largest pooled KL across all recordings.")
        R.put("heads.short_mass_main", b, v.pool(v["m_short"][:, hs]), nfin(v["m_short"][:, hs]), "share", f"Attention mass of the main head on lags 0-{L0}.")
        R.put("heads.loo_main", b, 1 - v.ratio(sg[:, 1 << hs], full, positive_den=True), nfin(full), "share", "Share of the specific gain lost when only the main head is switched off.")
        R.put("heads.only_main", b, v.ratio(sg[:, (2 ** M - 1) ^ (1 << hs)], full, positive_den=True), nfin(full), "share", "Share of the specific gain kept when only the main head is left on.")
        R.put("heads.kl_null_ratio_main", b, v.ratio(v["kl0"][:, hs], v["kl"][:, hs], positive_den=True), nfin(v["kl0"][:, hs], v["kl"][:, hs]), "share", "KL of the main head with zeroed UA / with own UA.")
        R.put("heads.drift_main", b, v.pool(v["drift"][:, hs]), nfin(v["drift"][:, hs]), "steps over the span",
              "R07: within-segment slope of the main head's expected lag on the anchor index times the clean span.")
        if "short_loss" in d:
            R.put("heads.short_loss", b, v.pool(v["short_loss"]), nfin(v["short_loss"]), "nats per cell",
                  f"R08: specific gain lost when lags 0-{L0} are removed for every head (removal mask, gate recomputed), reward-window anchors, K samples.")
            R.put("heads.short_loss_share", b, v.ratio(v["short_loss"], v["sg"], positive_den=True), nfin(v["short_loss"]), "share", "The same as a share of the specific gain.")
            R.put("heads.long_loss_share", b, v.ratio(v["long_loss"], v["g_rw"], positive_den=True), nfin(v["long_loss"]), "share",
                  f"Share of the matched gain lost when lags above {L0} are removed (own mask).")
    return hs


def stats_clamp(d, R, C):
    for b, m in blocks_of(d)[0].items():
        v = View(d, m)
        for tag, where in (("", "reward-window anchors"), ("_all", "all anchors with at least one key")):
            if "c_m" + tag not in d:
                continue
            for mode, txt in (("pos", "its position-only profile (keys zeroed: query x lag embedding + lag bias)"),
                              ("static", "its static profile (position term at the mean query)"),
                              ("rev", "the static profile with lags 0-14 in reversed order (control)")):
                R.put(f"clamp.{mode}{tag}", b, v.ratio(v[f"c_{mode}{tag}"], v["c_m" + tag], positive_den=True), nfin(v[f"c_{mode}{tag}"]), "share",
                      f"Share of the matched gain kept when every head's attention is replaced by {txt}; gate recomputed; "
                      f"{where}, K samples.")


def _window(s, n, lo, hi):
    m = (AGES >= lo) & (AGES <= hi)
    with np.errstate(invalid="ignore", divide="ignore"):
        return s[..., m].sum(-1) / np.where(n[..., m].sum(-1) > 0, n[..., m].sum(-1), np.nan)


def stats_clock(d, R, C, hs):
    hs = int(np.nanargmax(View(d).pool(d["klh"])[0])) if hs is None else hs
    for b, m in blocks_of(d)[0].items():
        v = View(d, m)
        for q, name, txt in (("gate", "gate", "gate logit"), ("kl", "kl", "log KL of the main head"), ("elag", "lag", "expected lag of the main head")):
            pick = (lambda x: x) if q == "gate" else (lambda x: x[:, hs])
            ou, of = pick(v[f"rU_{q}"]) - pick(v[f"r0_{q}"]), pick(v[f"rF_{q}"]) - pick(v[f"r0_{q}"])
            R.put(f"clock.omega_{name}", b, v.pool(ou), nfin(ou), "correlation",
                  f"Ownership by the fed UA of the {txt} (R34): correlation over the clean anchors of a segment between the "
                  "run with the donor's UA and the donor's own run, minus the correlation between the two own runs; mean over the recording's pairs.")
            R.put(f"clock.omegaF_{name}", b, v.pool(of), nfin(of), "correlation",
                  "The same for the recipient's FHR: correlation between the donor-UA run and the recipient's own run, minus the floor.")
        ok = (v["d_ev"] >= MIN_EVENTS).all(1)
        w = v.keep(ok)
        T = [_window(w["d_s"][:, k], w["d_n"][:, k // 2], 16, 48) - _window(w["d_s"][:, k], w["d_n"][:, k // 2], -60, -8) for k in range(4)]
        R.put("clock.dip", b, w.pool(T[1]), nfin(T[1]), "nats per cell",
              "R38: gain with the donor's UA, mean over 16-48 s after the donor's contraction onsets minus the mean over "
              f"60-8 s before them; recordings with at least {MIN_EVENTS} events on both clocks.")
        R.put("clock.dip_vs_own", b, w.pool(T[1] - T[0]), nfin(T[1], T[0]), "nats per cell", "Control: the same dip minus that of the own-UA gain on the donor's clock.")
        R.put("clock.gate_rise", b, w.pool(T[3]), nfin(T[3]), "gate units", "Rise of the gate with the donor's UA after the donor's onsets (same windows).")
        with np.errstate(invalid="ignore", divide="ignore"):
            C[f"clock.donor_clock.{b}"] = curve(AGES, np.stack([w.pool(w["d_s"][:, k] / w["d_n"][:, k // 2]) for k in (1, 0)], -1),
                                                "s after the donor's contraction onset", "gain, nats per cell", ["donor UA", "own UA"])


def stats_events(d, R, C):
    for b, m in blocks_of(d)[0].items():
        v = View(d, m).keep((d["e_ev"][m] >= MIN_EVENTS).all(1))
        s, n = v["e_s"], v["e_n"]
        with np.errstate(invalid="ignore", divide="ignore"):
            cur = lambda c, k: v.pool(s[:, c, k] / n[:, c, min(k // 2, 1)])       # noqa: E731
            own, null, sur = cur(0, 0), cur(1, 0), cur(0, 1)
            gate = [cur(0, 2), cur(1, 2)]
            kl = [cur(0, 4), cur(1, 4)]
        for hi, tag in ((60, ""), (180, "_0_180")):   # 0-60 s as in the lag study; 0-180 s so a later peak is not cut at 60 s
            win = (AGES >= 0) & (AGES <= hi)
            loc, height = parabolic_peak(own[:, win], AGES[win])
            R.put("events.peak" + tag, b, loc, v.n, "s after onset",
                  f"R37: location of the parabolic peak over 0-{hi} s of the pooled onset-locked matched gain (joint mask, 4-s age "
                  f"bins); onsets = the contraction detector's onsets; recordings with at least {MIN_EVENTS} events on the own and "
                  "on the donor's clock.")
            R.put("events.peak_height_over_null" + tag, b, height - np.nanmax(null, 1), v.n, "nats per cell",
                  f"Peak height (0-{hi} s) minus the maximum of the null curve (the same anchors locked on the donor's onsets).")
            loc_s, _ = parabolic_peak((own - sur)[:, win], AGES[win])
            R.put("events.peak_specific" + tag, b, loc_s, v.n, "s after onset",
                  f"The same location over 0-{hi} s for the specific gain (matched minus surA).")
        C[f"events.gain.{b}"] = curve(AGES, np.stack([own, sur, null], -1), "s after contraction onset", "gain, nats per cell",
                                      ["own UA", "donor UA", "own UA on the donor's clock (null)"])
        C[f"events.gate.{b}"] = curve(AGES, np.stack(gate, -1), "s after contraction onset", "gate", ["own clock", "donor's clock (null)"])
        if np.nanmax(np.abs(kl[0])) > 0:
            C[f"events.kl.{b}"] = curve(AGES, np.stack(kl, -1), "s after contraction onset", "KL, nats per anchor", ["own clock", "donor's clock (null)"])
        v = View(d, m)
        fo_cdfs = []
        for c, tag, txt in ((0, "", "own contraction onsets"), (1, "_sham", "the donor's onsets (sham)")):
            h, cnt = v["fo_hist"][:, c], v["fo_n"][:, c]
            # Per-recording normalisation before pooling so every recording with >= 1 opened/incident
            # onset carries equal weight within its subgroup (GUID unit of analysis).
            h_tot = h.sum(1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                h_norm = np.where(h_tot > 0, h / np.where(h_tot > 0, h_tot, 1.0), np.nan)
                pooled_h = v.pool(h_norm)
                p_sum = np.nansum(pooled_h, 1, keepdims=True)
                cum = np.cumsum(np.where(p_sum > 0, pooled_h / np.where(p_sum > 0, p_sum, 1.0), np.nan), 1)
                valid_draw = np.isfinite(cum).all(1) & (p_sum[:, 0] > 0)
                k = (cum >= 0.5).argmax(1)
                prev = np.where(k > 0, cum[np.arange(len(cum)), np.maximum(k - 1, 0)], 0.0)
                med = STEP_S * (k + (0.5 - prev) / np.maximum(cum[np.arange(len(cum)), k] - prev, 1e-12))
                med = np.where(valid_draw, med, np.nan)
                never_rate = np.where(cnt[:, 0] > 0, cnt[:, 2] / np.where(cnt[:, 0] > 0, cnt[:, 0], 1.0), np.nan)
                # Cumulative probability of having opened by bin k, over all incident onsets per GUID.
                opened_cdf = np.where(cnt[:, 0:1] > 0, np.cumsum(h, 1) / np.where(cnt[:, 0:1] > 0, cnt[:, 0:1], 1.0), np.nan)
                fo_cdfs.append(v.pool(opened_cdf))
            R.put(f"events.first_open{tag}", b, med, int((cnt[:, 1] > 0).sum()), "s after onset",
                  f"Median time from {txt} to the first anchor with gate >= {GATE_OPEN} (own UA), among onsets before which "
                  "the gate was shut for 20 s, with a follow-up of at least 60 s, and after which it opens within 180 s; "
                  "per-recording normalised histogram pooled over GUIDs, grouped-data interpolation on (4k, 4(k+1)] s.")
            R.put(f"events.never_open{tag}", b, v.pool(never_rate), int((cnt[:, 0] > 0).sum()), "share",
                  f"Share of such onsets ({txt}) after which the gate does not open (follow-up of at least 60 s); per-recording rate pooled over GUIDs.")
        if any(np.isfinite(fc[0]).any() for fc in fo_cdfs):
            C[f"events.first_open_cdf.{b}"] = curve(
                STEP_S * (1 + np.arange(fo_cdfs[0].shape[1])),
                np.stack(fo_cdfs, -1),
                "s after onset",
                "cumulative share opened",
                ["own onsets", "donor onsets (sham)"],
            )


def _contrast(v, x, cls, cs, a, b):
    """Mean over the delivery modes of (mean of class a - mean of class b), per bootstrap draw, and the
    number of recordings with a finite value in the modes where both classes have one (0 if none)."""
    parts, n = [], 0
    for mode in (True, False):
        ma, mb = (cls == a) & (cs == mode), (cls == b) & (cs == mode)
        if nfin(x[ma]) and nfin(x[mb]):
            n += nfin(x[ma | mb])
            with np.errstate(invalid="ignore", divide="ignore"):
                fa = (v.W[:, ma] @ np.nan_to_num(x[ma])) / (v.W[:, ma] @ np.isfinite(x[ma]))
                fb = (v.W[:, mb] @ np.nan_to_num(x[mb])) / (v.W[:, mb] @ np.isfinite(x[mb]))
            parts.append(fa - fb)
    return (np.nanmean(np.stack(parts), 0) if parts else np.full(len(v.W), np.nan)), n


def _contrast_curve(v, X, cls, cs, a, b):
    """Vectorized delivery-mode-balanced between-class difference curve ``(draws, K)`` and finite GUID count."""
    X = np.asarray(X, dtype=float)
    ok = np.isfinite(X)
    ok_f = ok.astype(float)
    X0 = np.where(ok, X, 0.0)
    parts, n = [], 0
    for mode in (True, False):
        ma, mb = (cls == a) & (cs == mode), (cls == b) & (cs == mode)
        both_col = ok[ma].any(axis=0) & ok[mb].any(axis=0)
        if not both_col.any():
            continue
        n += int(ok[ma][:, both_col].any(axis=1).sum() + ok[mb][:, both_col].any(axis=1).sum())
        with np.errstate(invalid="ignore", divide="ignore"):
            fa = (v.W[:, ma] @ X0[ma]) / (v.W[:, ma] @ ok_f[ma])
            fb = (v.W[:, mb] @ X0[mb]) / (v.W[:, mb] @ ok_f[mb])
        parts.append(fa - fb)
    if not parts:
        return np.full((len(v.W), X.shape[1]), np.nan, dtype=float), 0
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.stack(parts, axis=0), axis=0), n


def stats_groups(d, R, C, hs):
    bl, cls, cs = blocks_of(d)
    v = View(d)
    qs = {"sg": (v["gm"] - v["gs"], "nats per cell", "specific gain on reward-window anchors"),
          "gate_open": (v["open"], "share", f"share of anchors with gate >= {GATE_OPEN}")}
    binq = {"sg": d["gm@bin"] - d["gs@bin"], "gate_open": d["open@bin"]}
    if "kl" in d:
        qs["kl"] = (v["kl"], "nats per anchor", "KL per anchor")
        binq["kl"] = d["kl@bin"]
        if hs is not None:     # no heads or clock step: the main head is unknown, so its lag rows are left out
            qs["elag"] = (v["elag"][:, hs], "steps of 4 s", "expected lag of the main head on clean anchors")
            binq["elag"] = d["elag@bin"][:, :, hs]
    n_bins = int(d["gm@bin"].shape[1])
    bin_names, _ = _ttd_bin_meta(n_bins)
    for q, (x, unit, txt) in qs.items():
        for j, name in enumerate(bin_names):
            xb = binq[q][:, j].astype(float)
            R.put(f"groups.{q}.{name.replace(' ', '')}", "all", v.pool(xb), nfin(xb), unit, f"{txt}, segments {name} before delivery; pooled over subgroups.")
        if cls is None:
            continue
        for c in CLASSES:
            w = View(d, cls == c)
            R.put(f"groups.{q}.{c}", c, w.pool(x[cls == c]), nfin(x[cls == c]), unit, f"{txt}, {c} recordings (equal weight of the two delivery modes).")
        for mode, name in ((True, "cs"), (False, "no_cs")):
            w = View(d, cs == mode)
            R.put(f"groups.{q}.{name}", name, w.pool(x[cs == mode]), nfin(x[cs == mode]), unit, f"{txt}, delivery mode {name} (equal weight of the classes).")
        for a, b in (("hie", "healthy_bg"), ("acidosis", "healthy_bg"), ("hie", "acidosis"), ("healthy_bg", "healthy_no_bg")):
            R.put(f"groups.{q}.{a}-{b}", "contrast", *_contrast(v, x, cls, cs, a, b), unit,
                  f"Difference of {txt}: {a} minus {b}, mean of the differences inside each delivery mode. "
                  + ("Placebo for how recordings were selected. " if b == "healthy_no_bg" else "") + "Differs from the study: no covariate adjustment.")
    if cls is not None:
        rev = list(range(n_bins - 1, -1, -1))
        bin_labels = [bin_names[i] for i in rev]
        ttd_meta = {
            "sg": (1.0, "Specific gain (nats / cell)"),
            "gate_open": (1.0, f"Share with gate >= {GATE_OPEN:g}"),
            "kl": (1.0, "KL (nats / anchor)"),
            "elag": (STEP_S, "Expected lag (s)"),
        }
        for q, arr in binq.items():
            scale, ylabel = ttd_meta[q]
            for mode, mbool in (("no_cs", False), ("cs", True)):
                for c in CLASSES:
                    m = (cls == c) & (cs == mbool)
                    if not m.any():
                        continue
                    w = View(d, m)
                    yb = arr[m][:, rev].astype(float) * scale
                    C[f"groups.ttd_by_mode.{mode}.{q}.{c}"] = {
                        **curve(np.arange(len(rev)), w.pool(yb), "Time before delivery", ylabel, [c]),
                        "bin_labels": bin_labels,
                        "n_guids": int(m.sum()),
                    }
    if "g_slow" in d:
        for b, m in bl.items():
            w = View(d, m)
            R.put("groups.slow", b, w.ratio(w["gm"] - w["g_slow"], w["gm"] - w["gs"], positive_den=True), nfin(w["g_slow"]), "share",
                  "R50: share of the specific gain lost when the slow UA scattering channels (filter delay of 100 s or more) "
                  "are taken from the donor, values and flags; joint mask, reward-window anchors.")


def stats_irf(d, R, C):
    for b, m in blocks_of(d)[0].items():
        v = View(d, m)
        for tag, txt in (("", "own UA"), ("_w", "another recording's UA")):
            go = np.nanmean(v["open" + tag], 1)
            R.put(f"irf.gate_open{tag}", b, v.pool(go), nfin(go), "share",
                  f"Share of (anchor, head channel) cells with an open IRF gate, {txt}; anchors with UA cover and enough valid cells.")
            for nm, name in (("delta", "pred_gap_irf"), ("delta_expl", "pred_gap_expl")):
                R.put(f"irf.{name}{tag}", b, v.pool(v[f"gap_{nm}{tag}"]), nfin(v[f"gap_{nm}{tag}"]), "nats per cell",
                      f"Gain of the head's {'forecast' if nm == 'delta' else 'explain'}-mode mean shift on the base forecast, {txt}; "
                      "base NLL minus shifted NLL per valid scored cell, K shared samples.")
                R.put(f"irf.{name}{tag}_per_anchor", b, v.pool(v[f"gapsum_{nm}{tag}"]), nfin(v[f"gapsum_{nm}{tag}"]), "nats per anchor", "The same summed over the anchor's valid cells.")
        C[f"irf.open_by_channel.{b}"] = curve(np.arange(d["open"].shape[1]), np.stack([v.pool(v["open"]), v.pool(v["open_w"])], -1),
                                              "head channel (index into the head's channels)", "share of anchors with an open gate", ["own UA", "wrong UA"])
        dl = v["delay"]
        R.put("irf.open_level", b, v.pool(v["open0"]), nfin(v["open0"]), "share", "Share of anchors with an open gate on the level channel, own UA.")
        for qn, q in (("median", 0.50), ("q25", 0.25), ("q75", 0.75)):
            vals = wquantile(dl, v.W, q) if np.isfinite(dl).any() else np.full(2, np.nan)
            R.put(f"irf.delay_{qn}", b, vals, nfin(dl), "s",
                  f"{qn} over recordings of the level-channel IRF delay (most negative point of the IRF, anchors with an open gate; "
                  f"segment median, then mean over the recording's segments). Includes the channel's filter latency. Interval from {N_BOOT} draws. "
                  "Recordings weighted equally: a quantile over recordings, not the subgroup-equal mean.")
        a, c = d["delay@half"][m][:, 0].astype(float), d["delay@half"][m][:, 1].astype(float)
        ok = np.isfinite(a) & np.isfinite(c)

        def rel(w):
            w = w[ok]
            ws = w.sum()
            if ws <= 0:
                return np.nan
            ma, mc = (w * a[ok]).sum() / ws, (w * c[ok]).sum() / ws
            den = np.sqrt((w * (a[ok] - ma) ** 2).sum() * (w * (c[ok] - mc) ** 2).sum())
            if not (den > 0):
                return np.nan
            r = (w * (a[ok] - ma) * (c[ok] - mc)).sum() / den
            if r <= -1.0 + 1e-9:
                return np.nan
            return float(2.0 * r / (1.0 + r))
        if ok.sum() > 10:
            R.put("irf.delay_reliability", b, np.array([rel(w) for w in v.W]), int(ok.sum()), "reliability",
                  "Split-half reliability of the per-recording delay: correlation between odd and even segments, Spearman-Brown corrected. "
                  "Recordings weighted equally, not subgroup-equal.")
        for j, st in enumerate(PLANT_STEPS):
            R.put(f"irf.plant_err_{int(STEP_S * st)}s", b, v.median(v["plant_err"][:, j]), nfin(v["plant_err"][:, j]), "s",
                  f"Planted response {int(STEP_S * st)} s after the donor's UA on the level channel (one normalised unit deep): "
                  "read delay minus planted delay, median over anchors with an open gate, then over recordings.")
            R.put(f"irf.plant_open_{int(STEP_S * st)}s", b, v.pool(v["plant_open"][:, j]), nfin(v["plant_open"][:, j]), "share", "Share of anchors where the gate opens on the planted response.")
        if "e0" in d:
            for e, etxt in (("e0", "level-channel evidence z / k, cut to [0, 3]"), ("e1", "share of head channels with an open gate")):
                for q, qtxt in (("gate", "the lag-attention gate"), ("sg", "the specific gain")):
                    x, y = v[e], v[q]
                    okk = np.isfinite(x) & np.isfinite(y)

                    def corr(w, x=x, y=y, okk=okk):
                        w = w[okk]
                        ws = w.sum()
                        if ws <= 0:
                            return np.nan
                        mx, my = (w * x[okk]).sum() / ws, (w * y[okk]).sum() / ws
                        den = np.sqrt((w * (x[okk] - mx) ** 2).sum() * (w * (y[okk] - my) ** 2).sum())
                        return float((w * (x[okk] - mx) * (y[okk] - my)).sum() / den) if den > 0 else np.nan
                    vals_r = np.array([corr(w) for w in v.W]) if okk.sum() > 2 else np.full(2, np.nan)
                    R.put(f"irf.r_{e}_{q}_recordings", b, vals_r, int(okk.sum()), "correlation",
                          f"Across recordings: Pearson correlation of the GUID means of the head's evidence ({etxt}) and {qtxt}. "
                          "Recordings weighted equally, not subgroup-equal.")
                    R.put(f"irf.r_{e}_{q}_anchors", b, v.pool(v[f"r_{e}_{q}"]), nfin(v[f"r_{e}_{q}"]), "correlation",
                          f"Across anchors: the same correlation over the anchors of a segment (at least 40), mean over segments and recordings.")


def stats_raw(d, R, C):
    bl, cls, _ = blocks_of(d)
    win = (AGES >= 0) & (AGES <= 45)

    def nadir(v, s, n):
        with np.errstate(invalid="ignore", divide="ignore"):
            cur = v.pool(s / n)
        loc, depth = parabolic_peak(-cur[:, win], AGES[win])
        return cur, loc, -depth

    n_bins_raw = int(d["r_s@bin"].shape[1])
    raw_bin_names, _ = _ttd_bin_meta(n_bins_raw)
    groups = [("all", bl["all"], d["r_s"], d["r_n"], d["r_ev"])]
    if cls is not None:
        groups += [(c, cls == c, d["r_s"], d["r_n"], d["r_ev"]) for c in CLASSES]
    groups += [(name.replace(" ", ""), bl["all"], d["r_s@bin"][:, j], d["r_n@bin"][:, j], d["r_ev@bin"][:, j]) for j, name in enumerate(raw_bin_names)]
    for name, m, s, n, ev in groups:
        v = View({"guid": d["guid"], "subgroup": d["subgroup"], "s": s, "n": n}, m & (ev >= MIN_EVENTS))
        if v.n < 5:
            continue
        cur, loc, depth = nadir(v, v["s"][:, 0], v["n"][:, 0])
        sid = "" if name == "all" else "." + name
        R.put("raw.nadir" + sid, name, loc, v.n, "s after the UA peak",
              "R28 on the step grid: location of the minimum (3-point parabola) over 0-45 s of the pooled FHR level around the "
              f"UA peak of every contraction of the model's contraction detector; FHR level = mean of the valid raw samples of a 4-s step, minus the segment's median; "
              f"recordings with at least {MIN_EVENTS} contractions. Differs from the study: its own detector, a 1-s grid and a running baseline.")
        R.put("raw.depth" + sid, name, depth, v.n, "bpm", "FHR level at that minimum, relative to the segment's median.")
        R.put("raw.fall" + sid, name, depth - np.nanmax(cur[:, AGES <= 0], 1), v.n, "bpm",
              "The same minimum minus the highest point of the curve in the 60 s before the UA peak (no baseline needed).")
        if name == "all":
            with np.errstate(invalid="ignore", divide="ignore"):
                C["raw.fhr.all"] = curve(AGES, cur, "s after the UA peak", "FHR level minus segment median, bpm")
                C["raw.ua.all"] = curve(AGES, v.pool(v["s"][:, 1] / v["n"][:, 1]), "s after the UA peak", "UA level, toco units")


def stats_lag_traj(d, R, C, hs):
    """Statistics and curve payloads for top 90-100% KLD lag features, KLD-scaled lags, and 0.5-h trajectories."""
    bl, cls, cs = blocks_of(d)
    v = View(d)
    G = len(d["guid"])
    L = d["prof_kl_top"].shape[-1]
    lags_s = STEP_S * np.arange(L, dtype=float)
    n_bins = next((int(val.shape[1]) for k, val in d.items() if k.endswith("@bin30") and np.ndim(val) >= 2), N_TTD30)
    bin_names, centres_h = _ttd_bin_meta(n_bins)
    prof_keys = ("kl_top", "kl_rest", "kl_seg_top", "kl_all", "attn_top", "attn_rest", "attn_seg_top", "attn_all")
    kl_keys = ("kl_top", "kl_rest", "kl_seg_top", "kl_all")
    norm_whole = {k: _norm_dist(d[f"prof_{k}"]) for k in prof_keys if f"prof_{k}" in d}
    norm_bin30 = {k: _norm_dist(d[f"prof_{k}@bin30"]) for k in prof_keys if f"prof_{k}@bin30" in d}
    raw_whole = {k: _raw_clean(d[f"prof_{k}"]) for k in kl_keys if f"prof_{k}" in d}
    raw_bin30 = {k: _raw_clean(d[f"prof_{k}@bin30"]) for k in kl_keys if f"prof_{k}@bin30" in d}

    nan_g = np.full(G, np.nan, dtype=float)
    nan_gb = np.full((G, n_bins), np.nan, dtype=float)

    def _w_fn(fn, k, *args):
        return fn(norm_whole[k], *args) if k in norm_whole else nan_g.copy()

    def _b_fn(fn, k, *args):
        return fn(norm_bin30[k], *args) if k in norm_bin30 else nan_gb.copy()

    def _r_w(fn, k, *args):
        return fn(raw_whole[k], *args) if k in raw_whole else nan_g.copy()

    def _r_b(fn, k, *args):
        return fn(raw_bin30[k], *args) if k in raw_bin30 else nan_gb.copy()

    top_cent_kl, top_cent_kl_b = _w_fn(_dist_centroid_s, "kl_top", lags_s), _b_fn(_dist_centroid_s, "kl_top", lags_s)
    rest_cent_kl, rest_cent_kl_b = _w_fn(_dist_centroid_s, "kl_rest", lags_s), _b_fn(_dist_centroid_s, "kl_rest", lags_s)
    seg_cent_kl, seg_cent_kl_b = _w_fn(_dist_centroid_s, "kl_seg_top", lags_s), _b_fn(_dist_centroid_s, "kl_seg_top", lags_s)
    top_cent_at, top_cent_at_b = _w_fn(_dist_centroid_s, "attn_top", lags_s), _b_fn(_dist_centroid_s, "attn_top", lags_s)
    seg_cent_at, seg_cent_at_b = _w_fn(_dist_centroid_s, "attn_seg_top", lags_s), _b_fn(_dist_centroid_s, "attn_seg_top", lags_s)

    top_q25_kl, top_q25_kl_b = _w_fn(_dist_quantile_s, "kl_top", lags_s, 0.25), _b_fn(_dist_quantile_s, "kl_top", lags_s, 0.25)
    top_med_kl, top_med_kl_b = _w_fn(_dist_quantile_s, "kl_top", lags_s, 0.5), _b_fn(_dist_quantile_s, "kl_top", lags_s, 0.5)
    top_q75_kl, top_q75_kl_b = _w_fn(_dist_quantile_s, "kl_top", lags_s, 0.75), _b_fn(_dist_quantile_s, "kl_top", lags_s, 0.75)
    top_q90_kl, top_q90_kl_b = _w_fn(_dist_quantile_s, "kl_top", lags_s, 0.9), _b_fn(_dist_quantile_s, "kl_top", lags_s, 0.9)
    rest_med_kl, rest_med_kl_b = _w_fn(_dist_quantile_s, "kl_rest", lags_s, 0.5), _b_fn(_dist_quantile_s, "kl_rest", lags_s, 0.5)
    rest_q90_kl, rest_q90_kl_b = _w_fn(_dist_quantile_s, "kl_rest", lags_s, 0.9), _b_fn(_dist_quantile_s, "kl_rest", lags_s, 0.9)

    top_iqr_kl = top_q75_kl - top_q25_kl
    top_iqr_kl_b = top_q75_kl_b - top_q25_kl_b
    top_ent_kl, top_ent_kl_b = _w_fn(_dist_entropy, "kl_top"), _b_fn(_dist_entropy, "kl_top")
    top_peak_kl, top_peak_kl_b = _w_fn(_dist_peak_s, "kl_top", lags_s), _b_fn(_dist_peak_s, "kl_top", lags_s)
    rest_peak_kl, rest_peak_kl_b = _w_fn(_dist_peak_s, "kl_rest", lags_s), _b_fn(_dist_peak_s, "kl_rest", lags_s)
    top_spread_kl, top_spread_kl_b = _w_fn(_dist_spread_s, "kl_top", lags_s), _b_fn(_dist_spread_s, "kl_top", lags_s)
    rest_spread_kl, rest_spread_kl_b = _w_fn(_dist_spread_s, "kl_rest", lags_s), _b_fn(_dist_spread_s, "kl_rest", lags_s)
    top_fwhm_kl, top_fwhm_kl_b = _w_fn(_dist_peak_fwhm_s, "kl_top", lags_s), _b_fn(_dist_peak_fwhm_s, "kl_top", lags_s)
    top_pmass_kl, top_pmass_kl_b = _w_fn(_dist_peak_mass, "kl_top"), _b_fn(_dist_peak_mass, "kl_top")
    top_esup_kl, top_esup_kl_b = _w_fn(_dist_eff_support_s, "kl_top", lags_s), _b_fn(_dist_eff_support_s, "kl_top", lags_s)
    rest_esup_kl, rest_esup_kl_b = _w_fn(_dist_eff_support_s, "kl_rest", lags_s), _b_fn(_dist_eff_support_s, "kl_rest", lags_s)
    top_skew_kl, top_skew_kl_b = _w_fn(_dist_skewness, "kl_top", lags_s), _b_fn(_dist_skewness, "kl_top", lags_s)

    top_rest_delta, top_rest_delta_b = top_cent_kl - rest_cent_kl, top_cent_kl_b - rest_cent_kl_b
    top_frac = d["top_frac"].astype(float)
    top_frac_b = d["top_frac@bin30"].astype(float) if "top_frac@bin30" in d else nan_gb.copy()

    # Band shares (normalized) + KLD-scaled band nats (unnormalized).
    band_sh_top = {bn: (_w_fn(_band_sum, "kl_top", lags_s, lo, hi), _b_fn(_band_sum, "kl_top", lags_s, lo, hi)) for bn, lo, hi in LAG_BANDS_S}
    band_sh_rest = {bn: (_w_fn(_band_sum, "kl_rest", lags_s, lo, hi), _b_fn(_band_sum, "kl_rest", lags_s, lo, hi)) for bn, lo, hi in LAG_BANDS_S}
    top_phys_sh, top_phys_sh_b = _w_fn(_band_sum, "kl_top", lags_s, 20.0, 120.0), _b_fn(_band_sum, "kl_top", lags_s, 20.0, 120.0)
    band_nats_top = {bn: (_r_w(_band_sum, "kl_top", lags_s, lo, hi), _r_b(_band_sum, "kl_top", lags_s, lo, hi)) for bn, lo, hi in LAG_BANDS_S}

    # Unnormalized KLD-scaled lag intensity and totals (on top 90-100%, rest, seg_top, and all anchors).
    top_tot_nats, top_tot_nats_b = _r_w(_raw_total_nats, "kl_top"), _r_b(_raw_total_nats, "kl_top")
    rest_tot_nats, rest_tot_nats_b = _r_w(_raw_total_nats, "kl_rest"), _r_b(_raw_total_nats, "kl_rest")
    seg_top_tot_nats, seg_top_tot_nats_b = _r_w(_raw_total_nats, "kl_seg_top"), _r_b(_raw_total_nats, "kl_seg_top")
    all_tot_nats, all_tot_nats_b = _r_w(_raw_total_nats, "kl_all"), _r_b(_raw_total_nats, "kl_all")
    top_pk_nats, top_pk_nats_b = _r_w(_raw_peak_nats, "kl_top"), _r_b(_raw_peak_nats, "kl_top")
    rest_pk_nats, rest_pk_nats_b = _r_w(_raw_peak_nats, "kl_rest"), _r_b(_raw_peak_nats, "kl_rest")
    all_pk_nats, all_pk_nats_b = _r_w(_raw_peak_nats, "kl_all"), _r_b(_raw_peak_nats, "kl_all")
    top_kld_mom, top_kld_mom_b = _r_w(_raw_kld_scaled_lag, "kl_top", lags_s), _r_b(_raw_kld_scaled_lag, "kl_top", lags_s)
    all_kld_mom, all_kld_mom_b = _r_w(_raw_kld_scaled_lag, "kl_all", lags_s), _r_b(_raw_kld_scaled_lag, "kl_all", lags_s)
    band_nats_all = {bn: (_r_w(_band_sum, "kl_all", lags_s, lo, hi), _r_b(_band_sum, "kl_all", lags_s, lo, hi)) for bn, lo, hi in LAG_BANDS_S}
    with np.errstate(invalid="ignore", divide="ignore"):
        top_kld_share = np.where(
            np.isfinite(top_frac) & np.isfinite(top_tot_nats) & np.isfinite(all_tot_nats) & (all_tot_nats > 0.0),
            (top_frac * top_tot_nats) / np.where(all_tot_nats > 0.0, all_tot_nats, 1.0),
            np.nan,
        )
        top_kld_share_b = np.where(
            np.isfinite(top_frac_b) & np.isfinite(top_tot_nats_b) & np.isfinite(all_tot_nats_b) & (all_tot_nats_b > 0.0),
            (top_frac_b * top_tot_nats_b) / np.where(all_tot_nats_b > 0.0, all_tot_nats_b, 1.0),
            np.nan,
        )

    drift_cent_kl = _forward_slopes(top_cent_kl_b, centres_h, min_bins=3)
    drift_med_kl = _forward_slopes(top_med_kl_b, centres_h, min_bins=3)
    drift_seg_kl = _forward_slopes(seg_cent_kl_b, centres_h, min_bins=3)
    drift_pk_kl = _forward_slopes(top_peak_kl_b, centres_h, min_bins=3)
    drift_tot_nats = _forward_slopes(top_tot_nats_b, centres_h, min_bins=3)
    drift_top_kld_mom = _forward_slopes(top_kld_mom_b, centres_h, min_bins=3)
    drift_all_tot_nats = _forward_slopes(all_tot_nats_b, centres_h, min_bins=3)
    drift_all_kld_mom = _forward_slopes(all_kld_mom_b, centres_h, min_bins=3)

    metrics = [
        ("top_centroid_kl", top_cent_kl, top_cent_kl_b, "s",
         "Centroid lag of the normalised KL-by-lag distribution on pooled last-decile KLD anchors (top 90-100%; segment means pooled over GUIDs)."),
        ("rest_centroid_kl", rest_cent_kl, rest_cent_kl_b, "s",
         "Centroid lag of the normalised KL-by-lag distribution on non-top-decile anchors (bottom 0-90% KLD, < Q90)."),
        ("seg_top_centroid_kl", seg_cent_kl, seg_cent_kl_b, "s",
         "Centroid lag of the normalised KL-by-lag distribution on each segment's own top-10 % positive KLD anchors."),
        ("top_centroid_attn", top_cent_at, top_cent_at_b, "s",
         "Centroid lag of the head-mean attention distribution on pooled last-decile KLD anchors."),
        ("seg_top_centroid_attn", seg_cent_at, seg_cent_at_b, "s",
         "Centroid lag of the head-mean attention distribution on each segment's own top-10 % KLD anchors."),
        ("top_q25_kl", top_q25_kl, top_q25_kl_b, "s",
         "25th-percentile lag (Q25) of the KL-by-lag distribution on pooled top 90-100% KLD anchors."),
        ("top_median_kl", top_med_kl, top_med_kl_b, "s",
         "Median lag (CDF 0.5) of the KL-by-lag distribution on pooled last-decile KLD anchors."),
        ("top_q75_kl", top_q75_kl, top_q75_kl_b, "s",
         "75th-percentile lag (Q75) of the KL-by-lag distribution on pooled top 90-100% KLD anchors."),
        ("top_q90_kl", top_q90_kl, top_q90_kl_b, "s",
         "90th-percentile tail-reach lag (Q90) of the KL-by-lag distribution on pooled top 90-100% KLD anchors."),
        ("rest_median_kl", rest_med_kl, rest_med_kl_b, "s",
         "Median lag (CDF 0.5) of the KL-by-lag distribution on non-top-decile anchors (0-90% KLD)."),
        ("rest_q90_kl", rest_q90_kl, rest_q90_kl_b, "s",
         "90th-percentile tail-reach lag (Q90) of the KL-by-lag distribution on non-top-decile anchors (0-90% KLD)."),
        ("top_peak_kl", top_peak_kl, top_peak_kl_b, "s",
         "Modal peak lag (argmax_l) of the KL-by-lag distribution on pooled top 90-100% KLD anchors."),
        ("rest_peak_kl", rest_peak_kl, rest_peak_kl_b, "s",
         "Modal peak lag (argmax_l) of the KL-by-lag distribution on bottom 0-90% KLD anchors."),
        ("top_spread_kl", top_spread_kl, top_spread_kl_b, "s",
         "Standard deviation (dispersion) of the KL-by-lag distribution on pooled top 90-100% KLD anchors."),
        ("rest_spread_kl", rest_spread_kl, rest_spread_kl_b, "s",
         "Standard deviation of the KL-by-lag distribution on bottom 0-90% KLD anchors."),
        ("top_iqr_kl", top_iqr_kl, top_iqr_kl_b, "s",
         "Inter-quartile range (Q75 - Q25) of the KL-by-lag distribution on pooled last-decile KLD anchors."),
        ("top_peak_fwhm_kl", top_fwhm_kl, top_fwhm_kl_b, "s",
         "Contiguous FWHM peak width around modal KL lag on pooled top 90-100% KLD anchors."),
        ("top_peak_mass_kl", top_pmass_kl, top_pmass_kl_b, "share",
         "Peak lag mass fraction max_l p_l on pooled top 90-100% KLD anchors."),
        ("top_eff_support_kl", top_esup_kl, top_esup_kl_b, "s",
         "Effective lag support width exp(H)*4s of KL-by-lag on pooled top 90-100% KLD anchors."),
        ("rest_eff_support_kl", rest_esup_kl, rest_esup_kl_b, "s",
         "Effective lag support width exp(H)*4s of KL-by-lag on bottom 0-90% KLD anchors."),
        ("top_skewness_kl", top_skew_kl, top_skew_kl_b, "dimensionless",
         "Skewness of KL-by-lag distribution on pooled top 90-100% KLD anchors (positive = right tail)."),
        ("top_entropy_kl", top_ent_kl, top_ent_kl_b, "nats",
         "Shannon entropy of the normalised KL-by-lag distribution on pooled last-decile KLD anchors."),
        ("top_vs_rest_centroid_delta", top_rest_delta, top_rest_delta_b, "s",
         "Within-recording shift in KL-by-lag centroid: pooled top-decile KLD anchors minus complement (rest)."),
        ("top_band_immediate_share", band_sh_top["immediate"][0], band_sh_top["immediate"][1], "share",
         "Share of top 90-100% KLD mass in immediate 0-20 s lags."),
        ("top_band_short_share", band_sh_top["short"][0], band_sh_top["short"][1], "share",
         "Share of top 90-100% KLD mass in short 20-60 s lags."),
        ("top_band_mid_share", band_sh_top["mid"][0], band_sh_top["mid"][1], "share",
         "Share of top 90-100% KLD mass in mid 60-120 s lags."),
        ("top_band_long_share", band_sh_top["long"][0], band_sh_top["long"][1], "share",
         "Share of top 90-100% KLD mass in long >120 s lags."),
        ("top_band_physio_share", top_phys_sh, top_phys_sh_b, "share",
         "Share of top 90-100% KLD mass in physiological contraction-response 20-120 s lags."),
        ("rest_band_immediate_share", band_sh_rest["immediate"][0], band_sh_rest["immediate"][1], "share",
         "Share of bottom 0-90% KLD mass in immediate 0-20 s lags."),
        ("rest_band_short_share", band_sh_rest["short"][0], band_sh_rest["short"][1], "share",
         "Share of bottom 0-90% KLD mass in short 20-60 s lags."),
        ("rest_band_mid_share", band_sh_rest["mid"][0], band_sh_rest["mid"][1], "share",
         "Share of bottom 0-90% KLD mass in mid 60-120 s lags."),
        ("rest_band_long_share", band_sh_rest["long"][0], band_sh_rest["long"][1], "share",
         "Share of bottom 0-90% KLD mass in long >120 s lags."),
        ("top_total_nats", top_tot_nats, top_tot_nats_b, "nats per anchor",
         "Total KLD-scaled lag mass sum_l KL_l per anchor on pooled top 90-100% KLD anchors."),
        ("rest_total_nats", rest_tot_nats, rest_tot_nats_b, "nats per anchor",
         "Total KLD-scaled lag mass sum_l KL_l per anchor on bottom 0-90% KLD anchors."),
        ("seg_top_total_nats", seg_top_tot_nats, seg_top_tot_nats_b, "nats per anchor",
         "Total KLD-scaled lag mass per anchor on per-segment top 10% KLD anchors."),
        ("all_total_nats", all_tot_nats, all_tot_nats_b, "nats per anchor",
         "Total KLD-scaled lag mass per anchor across all clean anchors."),
        ("top_peak_nats", top_pk_nats, top_pk_nats_b, "nats per anchor",
         "Peak lag step KLD max_l KL_l on pooled top 90-100% KLD anchors."),
        ("rest_peak_nats", rest_pk_nats, rest_pk_nats_b, "nats per anchor",
         "Peak lag step KLD max_l KL_l on bottom 0-90% KLD anchors."),
        ("all_peak_nats", all_pk_nats, all_pk_nats_b, "nats per anchor",
         "Peak lag step KLD max_l KL_l across all clean anchors."),
        ("top_kld_share_of_total", top_kld_share, top_kld_share_b, "share",
         "Fraction of total recording KLD carried by top 90-100% KLD anchors."),
        ("top_kld_scaled_lag", top_kld_mom, top_kld_mom_b, "nats * s",
         "KLD-scaled lag moment sum_l tau_l * KL_l on pooled top 90-100% KLD anchors."),
        ("all_kld_scaled_lag", all_kld_mom, all_kld_mom_b, "nats * s",
         "KLD-scaled lag moment sum_l tau_l * KL_l across all clean anchors."),
        ("top_band_immediate_nats", band_nats_top["immediate"][0], band_nats_top["immediate"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in 0-20 s lags on top 90-100% KLD anchors."),
        ("top_band_short_nats", band_nats_top["short"][0], band_nats_top["short"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in 20-60 s lags on top 90-100% KLD anchors."),
        ("top_band_mid_nats", band_nats_top["mid"][0], band_nats_top["mid"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in 60-120 s lags on top 90-100% KLD anchors."),
        ("top_band_long_nats", band_nats_top["long"][0], band_nats_top["long"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in >120 s lags on top 90-100% KLD anchors."),
        ("all_band_immediate_nats", band_nats_all["immediate"][0], band_nats_all["immediate"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in 0-20 s lags across all clean anchors."),
        ("all_band_short_nats", band_nats_all["short"][0], band_nats_all["short"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in 20-60 s lags across all clean anchors."),
        ("all_band_mid_nats", band_nats_all["mid"][0], band_nats_all["mid"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in 60-120 s lags across all clean anchors."),
        ("all_band_long_nats", band_nats_all["long"][0], band_nats_all["long"][1], "nats per anchor",
         "Unnormalized KLD-scaled lag mass (nats/anchor) in >120 s lags across all clean anchors."),
        ("top_frac", top_frac, top_frac_b, "share",
         "Share of valid anchors whose KLD reaches the pooled last decile (Q90 across all positive scored anchors)."),
        ("top_drift_centroid_kl", drift_cent_kl, None, "s / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of the top-decile KL centroid lag; positive = longer lag near delivery."),
        ("top_drift_median_kl", drift_med_kl, None, "s / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of the top-decile KL median lag."),
        ("top_drift_peak_kl", drift_pk_kl, None, "s / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of the top-decile modal peak lag."),
        ("top_drift_total_nats", drift_tot_nats, None, "nats / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of top-decile total KLD intensity."),
        ("top_drift_kld_scaled_lag", drift_top_kld_mom, None, "nats * s / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of the top 90-100% KLD-scaled lag moment."),
        ("all_drift_total_nats", drift_all_tot_nats, None, "nats / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of all-anchor total KLD intensity."),
        ("all_drift_kld_scaled_lag", drift_all_kld_mom, None, "nats * s / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of the all-anchor KLD-scaled lag moment."),
        ("seg_top_drift_centroid_kl", drift_seg_kl, None, "s / h",
         "Forward-time slope across 0.5-h delivery bins (>= 3 finite bins) of the per-segment top-10 % KL centroid lag."),
    ]
    if "argmax_kl_top" in d:
        arg_top_s = d["argmax_kl_top"].astype(float) * STEP_S
        arg_top_sb = d["argmax_kl_top@bin30"].astype(float) * STEP_S if "argmax_kl_top@bin30" in d else nan_gb.copy()
        metrics.append(("top_anchor_argmax_s", arg_top_s, arg_top_sb, "s",
                        "Mean per-anchor KL argmax lag (s) on top 90-100% KLD anchors."))
    if "argmax_kl_rest" in d:
        arg_rest_s = d["argmax_kl_rest"].astype(float) * STEP_S
        arg_rest_sb = d["argmax_kl_rest@bin30"].astype(float) * STEP_S if "argmax_kl_rest@bin30" in d else nan_gb.copy()
        metrics.append(("rest_anchor_argmax_s", arg_rest_s, arg_rest_sb, "s",
                        "Mean per-anchor KL argmax lag (s) on bottom 0-90% KLD anchors."))

    argmax_norm = {}
    argmax_norm_b = {}
    for ak_k in ("top", "rest", "seg_top"):
        fn = f"argmax_hist_{ak_k}"
        if fn in d:
            argmax_norm[ak_k] = _norm_dist(d[fn])
        if f"{fn}@bin30" in d:
            argmax_norm_b[ak_k] = _norm_dist(d[f"{fn}@bin30"])
    if "top" in argmax_norm:
        nz_top = _band_sum(argmax_norm["top"], lags_s, 1e-6, float("inf"))
        nz_top_b = _band_sum(argmax_norm_b["top"], lags_s, 1e-6, float("inf")) if "top" in argmax_norm_b else nan_gb.copy()
        ph_top = _band_sum(argmax_norm["top"], lags_s, 20.0, 120.0)
        ph_top_b = _band_sum(argmax_norm_b["top"], lags_s, 20.0, 120.0) if "top" in argmax_norm_b else nan_gb.copy()
        metrics.extend([
            ("top_anchor_nonzero_frac", nz_top, nz_top_b, "share",
             "Share of top 90-100% KLD anchors whose KL peak occurs at non-zero lag (>0 s)."),
            ("top_anchor_physio_frac", ph_top, ph_top_b, "share",
             "Share of top 90-100% KLD anchors whose KL peak falls in physiological 20-120 s lags."),
        ])
    if "rest" in argmax_norm:
        nz_rest = _band_sum(argmax_norm["rest"], lags_s, 1e-6, float("inf"))
        nz_rest_b = _band_sum(argmax_norm_b["rest"], lags_s, 1e-6, float("inf")) if "rest" in argmax_norm_b else nan_gb.copy()
        metrics.append(("rest_anchor_nonzero_frac", nz_rest, nz_rest_b, "share",
                        "Share of bottom 0-90% KLD anchors whose KL peak occurs at non-zero lag (>0 s)."))

    by_id = {mid: (x, xb, unit, defn) for mid, x, xb, unit, defn in metrics}

    if "kl_edges" in d and len(d["kl_edges"]) >= 10 and np.isfinite(d["kl_edges"][9]):
        q90 = float(d["kl_edges"][9])
        R.put("lag_traj.kl_q90_threshold", "all", np.array([q90, q90]), G, "nats per anchor",
              "Pooled 90th-percentile anchor KLD cutoff across all positive evaluated anchors.")

    for b, m in bl.items():
        w = View(d, m)
        for mid, x, _xb, unit, defn in metrics:
            R.put(f"lag_traj.{mid}", b, w.pool(x[m]), nfin(x[m]), unit, defn)

    for mid in ("top_centroid_kl", "seg_top_centroid_kl", "top_median_kl", "top_peak_kl",
                "top_centroid_attn", "top_total_nats", "top_kld_scaled_lag",
                "all_total_nats", "all_kld_scaled_lag", "top_frac"):
        if mid not in by_id or by_id[mid][1] is None:
            continue
        _, xb, unit, defn = by_id[mid]
        for j, bname in enumerate(bin_names):
            R.put(f"lag_traj.{mid}.{bname}", "all", v.pool(xb[:, j]), nfin(xb[:, j]), unit, f"{defn} Bin {bname} before delivery.")

    contrast_pairs = (("hie", "healthy_bg"), ("acidosis", "healthy_bg"), ("hie", "acidosis"), ("healthy_bg", "healthy_no_bg"))
    if cls is not None:
        for mid, x, _xb, unit, defn in metrics:
            for c in CLASSES:
                mc = cls == c
                w = View(d, mc)
                R.put(f"lag_traj.{mid}.{c}", c, w.pool(x[mc]), nfin(x[mc]), unit, f"{defn} {c} recordings.")
            for mbool, mname in ((True, "cs"), (False, "no_cs")):
                mm = cs == mbool
                w = View(d, mm)
                R.put(f"lag_traj.{mid}.{mname}", mname, w.pool(x[mm]), nfin(x[mm]), unit, f"{defn} Delivery mode {mname}.")
        for mid in ("top_centroid_kl", "seg_top_centroid_kl", "top_median_kl", "top_peak_kl", "top_q90_kl",
                    "top_iqr_kl", "top_spread_kl", "top_eff_support_kl", "top_entropy_kl", "top_centroid_attn",
                    "top_vs_rest_centroid_delta", "top_band_physio_share", "top_total_nats", "top_kld_scaled_lag",
                    "top_peak_nats", "all_total_nats", "all_kld_scaled_lag", "all_peak_nats",
                    "top_band_short_nats", "top_band_mid_nats", "top_frac", "top_drift_centroid_kl",
                    "top_drift_total_nats", "top_drift_kld_scaled_lag", "all_drift_kld_scaled_lag"):
            if mid not in by_id:
                continue
            x, _, unit, defn = by_id[mid]
            for a, b in contrast_pairs:
                R.put(f"lag_traj.{mid}.{a}-{b}", "contrast", *_contrast(v, x, cls, cs, a, b), unit,
                      f"Difference of {defn.rstrip('.')}: {a} minus {b}, mean inside each delivery mode.")
        for mid in ("top_centroid_kl", "seg_top_centroid_kl", "top_median_kl", "top_peak_kl", "top_centroid_attn",
                    "top_total_nats", "top_kld_scaled_lag", "all_total_nats", "all_kld_scaled_lag", "top_frac"):
            if mid not in by_id or by_id[mid][1] is None:
                continue
            _, xb, unit, defn = by_id[mid]
            with np.errstate(invalid="ignore"):
                x_last = np.nanmean(xb[:, :2], axis=1)
            for a, b in contrast_pairs:
                R.put(f"lag_traj.{mid}.0_1h.{a}-{b}", "contrast", *_contrast(v, x_last, cls, cs, a, b), unit,
                      f"Final hour (0-1 h before delivery) difference of {defn.rstrip('.')}: {a} minus {b}, mean inside each delivery mode.")

    # Curve and matrix payloads ordered furthest-from-delivery on the left to delivery (0 h) on the right.
    rev30 = list(range(n_bins - 1, -1, -1))
    x_h = (-centres_h[rev30]).tolist()
    bin_labels_rev = [bin_names[i] for i in rev30]
    grp_masks = [(c, cls == c) for c in CLASSES if (cls == c).any()] if cls is not None else [("all", bl["all"])]

    ttd_ids = [
        "top_centroid_kl", "seg_top_centroid_kl", "rest_centroid_kl",
        "top_median_kl", "rest_median_kl", "top_centroid_attn", "seg_top_centroid_attn", "top_frac",
        "top_total_nats", "all_total_nats", "top_kld_scaled_lag", "all_kld_scaled_lag",
        "top_peak_nats", "all_peak_nats", "top_peak_kl", "top_q90_kl",
        "top_spread_kl", "top_eff_support_kl",
        "top_band_immediate_share", "top_band_physio_share", "top_band_long_share",
        "top_band_short_nats", "top_band_mid_nats",
    ]
    if "top" in argmax_norm_b:
        ttd_ids.extend(["top_anchor_nonzero_frac", "top_anchor_physio_frac"])
    for mid in ttd_ids:
        if mid not in by_id or by_id[mid][1] is None:
            continue
        _, xb, unit, _ = by_id[mid]
        for grp, gm in grp_masks:
            wg = View(d, gm)
            C[f"lag_traj.ttd_mode.all.{mid}.{grp}"] = {
                **curve(x_h, wg.pool(xb[gm][:, rev30]), "Hours relative to delivery", unit, [grp]),
                "bin_labels": bin_labels_rev, "n_guids": int(gm.sum()),
            }
        if cls is not None:
            for mname, mbool in (("no_cs", False), ("cs", True)):
                for c in CLASSES:
                    m = (cls == c) & (cs == mbool)
                    if not m.any():
                        continue
                    wm = View(d, m)
                    C[f"lag_traj.ttd_mode.{mname}.{mid}.{c}"] = {
                        **curve(x_h, wm.pool(xb[m][:, rev30]), "Hours relative to delivery", unit, [c]),
                        "bin_labels": bin_labels_rev, "n_guids": int(m.sum()),
                    }

    # Time-resolved within-mode between-class contrast trajectories over uniform 0.5-h TTD bins.
    if cls is not None:
        ttd_con_ids = (
            "top_centroid_kl", "top_median_kl", "top_peak_kl", "top_band_physio_share",
            "top_total_nats", "top_kld_scaled_lag", "top_band_short_nats", "top_band_mid_nats",
            "all_total_nats", "all_kld_scaled_lag",
        )
        for mid in ttd_con_ids:
            if mid not in by_id or by_id[mid][1] is None:
                continue
            xb, unit = by_id[mid][1], by_id[mid][2]
            for a, b in contrast_pairs:
                dr, nc = _contrast_curve(v, xb[:, rev30], cls, cs, a, b)
                if nc > 0:
                    C[f"lag_traj.ttd_contrast.{mid}.{a}-{b}"] = {
                        **curve(x_h, dr, "Hours relative to delivery", f"Delta {unit}", [f"{a}-{b}"]),
                        "bin_labels": bin_labels_rev, "n_guids": int(nc),
                    }

    # Scalar class x delivery-mode summary table in C for the multi-feature dashboard.
    feat_dash_ids = (
        "top_peak_kl", "rest_peak_kl", "top_q25_kl", "top_median_kl", "top_q75_kl", "top_q90_kl",
        "top_spread_kl", "top_peak_fwhm_kl", "top_eff_support_kl", "rest_eff_support_kl", "top_skewness_kl",
        "top_band_immediate_share", "top_band_short_share", "top_band_mid_share", "top_band_long_share",
        "rest_band_immediate_share", "rest_band_short_share", "rest_band_mid_share", "rest_band_long_share",
        "top_total_nats", "rest_total_nats", "all_total_nats",
        "top_kld_scaled_lag", "all_kld_scaled_lag", "top_kld_share_of_total",
        "top_anchor_argmax_s", "rest_anchor_argmax_s",
    )

    def _put_feat(mode_lbl, mid, grp, mask_arr, x_vec):
        wf = View(d, mask_arr)
        dr = wf.pool(x_vec[mask_arr])
        est = float(dr[0]) if np.isfinite(dr[0]) else None
        ci_v = np.nanpercentile(dr[1:], [2.5, 97.5]) if np.isfinite(dr[1:]).any() else [np.nan, np.nan]
        ci_out = [float(ci_v[0]), float(ci_v[1])] if est is not None and np.isfinite(ci_v).all() else None
        C[f"lag_traj.features_by_mode.{mode_lbl}.{mid}.{grp}"] = {
            "estimate": est, "ci95": ci_out, "n_guids": nfin(x_vec[mask_arr]),
        }

    for mid in feat_dash_ids:
        if mid not in by_id:
            continue
        x_vec = by_id[mid][0]
        for grp, gm in grp_masks:
            _put_feat("all", mid, grp, gm, x_vec)
        if cls is not None:
            for mname, mbool in (("no_cs", False), ("cs", True)):
                for c in CLASSES:
                    mm = (cls == c) & (cs == mbool)
                    if mm.any():
                        _put_feat(mname, mid, c, mm, x_vec)

    band_src_map = (("top_kl", "kl_top"), ("seg_top_kl", "kl_seg_top"), ("rest_kl", "kl_rest"),
                    ("top_attn", "attn_top"), ("seg_top_attn", "attn_seg_top"), ("rest_attn", "attn_rest"))
    prof_boots = {}
    for bs_name, nk in band_src_map:
        if nk not in norm_whole:
            continue
        for grp, gm in grp_masks:
            wg = View(d, gm)
            pb = wg.pool(norm_whole[nk][gm])
            prof_boots[(bs_name, grp)] = pb
            C[f"lag_traj.prof_class.{bs_name}.{grp}"] = {
                **curve(lags_s, pb, "Lag (s)", "Normalised density", [grp]),
                "n_guids": int(gm.sum()),
            }
    if cls is not None:
        ref_c = "healthy_bg" if (cls == "healthy_bg").any() else ("healthy_no_bg" if (cls == "healthy_no_bg").any() else None)
        if ref_c is not None:
            for bs_name, _ in band_src_map:
                if (bs_name, ref_c) not in prof_boots:
                    continue
                for grp, gm in grp_masks:
                    if grp == ref_c or (bs_name, grp) not in prof_boots:
                        continue
                    C[f"lag_traj.prof_diff.{bs_name}.{grp}"] = {
                        **curve(lags_s, prof_boots[(bs_name, grp)] - prof_boots[(bs_name, ref_c)],
                                "Lag (s)", f"Density delta vs {ref_c}", [grp]),
                        "ref": ref_c, "n_guids": int(gm.sum()),
                    }

    # Within-mode between-class lag-profile contrast curves vs. lag (top 90-100% normalized & KLD-scaled).
    if cls is not None:
        if "kl_top" in norm_whole:
            for a, b in contrast_pairs:
                dr, nc = _contrast_curve(v, norm_whole["kl_top"], cls, cs, a, b)
                if nc > 0:
                    C[f"lag_traj.prof_contrast.top_kl.{a}-{b}"] = {
                        **curve(lags_s, dr, "Lag (s)", "Normalised density delta", [f"{a}-{b}"]),
                        "n_guids": int(nc),
                    }
        for ks_name, nk in (("top", "kl_top"), ("all", "kl_all")):
            if nk not in raw_whole:
                continue
            for a, b in contrast_pairs:
                dr, nc = _contrast_curve(v, raw_whole[nk], cls, cs, a, b)
                if nc > 0:
                    C[f"lag_traj.kld_scaled_prof_contrast.{ks_name}.{a}-{b}"] = {
                        **curve(lags_s, dr, "Lag (s)", "KLD-scaled lag delta (nats / anchor)", [f"{a}-{b}"]),
                        "n_guids": int(nc),
                    }

    # Unnormalized KLD-scaled lag curves & 2D TTD heatmaps (+ within-mode between-class differences).
    for ks_name, nk in (("top", "kl_top"), ("rest", "kl_rest"), ("seg_top", "kl_seg_top"), ("all", "kl_all")):
        if nk not in raw_whole:
            continue
        for grp, gm in grp_masks:
            wg = View(d, gm)
            C[f"lag_traj.kld_scaled_prof.{ks_name}.{grp}"] = {
                **curve(lags_s, wg.pool(raw_whole[nk][gm]), "Lag (s)", "KLD-scaled lag (nats / anchor)", [grp]),
                "n_guids": int(gm.sum()),
            }
    for ks_name, nk in (("top", "kl_top"), ("all", "kl_all")):
        if nk not in raw_bin30:
            continue
        arr = raw_bin30[nk][:, rev30, :]
        for grp, gm in grp_masks:
            wg = View(d, gm)
            mat = wg.pool(arr[gm])[0].reshape(n_bins, L)
            med = _dist_quantile_s(_norm_dist(mat), lags_s, 0.5)
            C[f"lag_traj.kld_scaled_ttd.{ks_name}.{grp}"] = {
                "x_h": x_h, "bin_labels": bin_labels_rev, "lags_s": lags_s.tolist(),
                "density_nats": mat.tolist(), "median_s": med.tolist(), "n_guids": int(gm.sum()),
            }
        if cls is not None:
            arr_flat = arr.reshape(G, n_bins * L)
            for a, b in contrast_pairs:
                dr, nc = _contrast_curve(v, arr_flat, cls, cs, a, b)
                if nc <= 0:
                    continue
                diff_mat = dr[0].reshape(n_bins, L)
                C[f"lag_traj.kld_scaled_ttd_diff.{ks_name}.{a}-{b}"] = {
                    "x_h": x_h, "bin_labels": bin_labels_rev, "lags_s": lags_s.tolist(),
                    "density_nats_diff": diff_mat.tolist(), "n_guids": int(nc),
                }
                l1 = [float(np.sum(np.abs(diff_mat[k]))) if np.isfinite(diff_mat[k]).all() else float("nan") for k in range(n_bins)]
                sgn = [float(np.sum(diff_mat[k])) if np.isfinite(diff_mat[k]).all() else float("nan") for k in range(n_bins)]
                C[f"lag_traj.kld_scaled_between.{ks_name}.{a}-{b}"] = {
                    "x_h": x_h, "bin_labels": bin_labels_rev,
                    "l1_nats": l1, "signed_total_nats": sgn, "n_guids": int(nc),
                }

    # Anchor-level argmax peak histograms & 2D TTD heatmap.
    for ak_k, p_norm in argmax_norm.items():
        for grp, gm in grp_masks:
            wg = View(d, gm)
            C[f"lag_traj.argmax_hist.{ak_k}.{grp}"] = {
                **curve(lags_s, wg.pool(p_norm[gm]), "Lag (s)", "Share of anchors with peak at lag", [grp]),
                "n_guids": int(gm.sum()),
            }
    if "top" in argmax_norm_b:
        arr_a = argmax_norm_b["top"][:, rev30, :]
        for grp, gm in grp_masks:
            wg = View(d, gm)
            mat = _norm_dist(wg.pool(arr_a[gm])[0].reshape(n_bins, L))
            med = _dist_quantile_s(mat, lags_s, 0.5)
            C[f"lag_traj.argmax_ttd.{grp}"] = {
                "x_h": x_h, "bin_labels": bin_labels_rev, "lags_s": lags_s.tolist(),
                "density": mat.tolist(), "median_s": med.tolist(), "n_guids": int(gm.sum()),
            }

    if "prof_kl_decile" in d:
        dec_kl = _norm_dist(d["prof_kl_decile"])
        dec_at = _norm_dist(d["prof_attn_decile"]) if "prof_attn_decile" in d else None
        for grp, gm in grp_masks:
            wg = View(d, gm)
            kl_mat = _norm_dist(wg.pool(dec_kl[gm])[0].reshape(10, L))
            at_mat = _norm_dist(wg.pool(dec_at[gm])[0].reshape(10, L)) if dec_at is not None else None
            C[f"lag_traj.decile_heatmap.{grp}"] = {
                "lags_s": lags_s.tolist(),
                "deciles": list(range(1, 11)),
                "kl_edges": d["kl_edges"].tolist() if "kl_edges" in d else None,
                "kl_density": kl_mat.tolist(),
                "attn_density": at_mat.tolist() if at_mat is not None else None,
                "n_guids": int(gm.sum()),
            }

    for src, nk in (("kl", "kl_top"), ("attn", "attn_top")):
        if nk not in norm_bin30:
            continue
        arr = norm_bin30[nk][:, rev30, :]
        for grp, gm in grp_masks:
            wg = View(d, gm)
            mat = _norm_dist(wg.pool(arr[gm])[0].reshape(n_bins, L))
            med = _dist_quantile_s(mat, lags_s, 0.5)
            C[f"lag_traj.dist_ttd.{src}.{grp}"] = {
                "x_h": x_h, "bin_labels": bin_labels_rev, "lags_s": lags_s.tolist(),
                "density": mat.tolist(), "median_s": med.tolist(), "n_guids": int(gm.sum()),
            }
        if cls is not None:
            for a, b in contrast_pairs:
                ka, kb = f"lag_traj.dist_ttd.{src}.{a}", f"lag_traj.dist_ttd.{src}.{b}"
                if ka in C and kb in C:
                    ma = np.asarray(C[ka]["density"], dtype=float)
                    mb = np.asarray(C[kb]["density"], dtype=float)
                    C[f"lag_traj.dist_between.{src}.{a}-{b}"] = {
                        "x_h": x_h, "bin_labels": bin_labels_rev,
                        "wasserstein_s": [_wasserstein_s(ma[k], mb[k], lags_s) for k in range(n_bins)],
                        "jensen_shannon": [_js_dist(ma[k], mb[k]) for k in range(n_bins)],
                    }
            if src == "kl":
                arr_flat = arr.reshape(G, n_bins * L)
                for a, b in contrast_pairs:
                    dr, nc = _contrast_curve(v, arr_flat, cls, cs, a, b)
                    if nc > 0:
                        C[f"lag_traj.dist_ttd_diff.kl.{a}-{b}"] = {
                            "x_h": x_h, "bin_labels": bin_labels_rev, "lags_s": lags_s.tolist(),
                            "density_diff": dr[0].reshape(n_bins, L).tolist(), "n_guids": int(nc),
                        }

    if "prof_h_top" in d and "prof_h_all" in d:
        for which, key in (("top", "prof_h_top"), ("all", "prof_h_all")):
            hn = _norm_dist(d[key])
            M = hn.shape[1]
            for m in range(M):
                for grp, gm in grp_masks:
                    wg = View(d, gm)
                    C[f"lag_traj.heads.{which}.h{m}.{grp}"] = {
                        **curve(lags_s, wg.pool(hn[gm, m]), "Lag (s)", "Attention density", [grp]),
                        "n_guids": int(gm.sum()),
                    }
    if "prof_h_kl_top" in d and "prof_h_kl_all" in d:
        for which, key in (("top", "prof_h_kl_top"), ("all", "prof_h_kl_all")):
            hr = np.where(np.isfinite(d[key]) & (d[key] >= 0.0), d[key], np.nan)
            M = hr.shape[1]
            for m in range(M):
                for grp, gm in grp_masks:
                    wg = View(d, gm)
                    C[f"lag_traj.heads_kld.{which}.h{m}.{grp}"] = {
                        **curve(lags_s, wg.pool(hr[gm, m]), "Lag (s)", "KLD-scaled lag (nats / anchor)", [grp]),
                        "n_guids": int(gm.sum()),
                    }


def _clean(x):
    """NaN and infinity -> None, so the JSON is strict."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def curve(x, Y, xlabel, ylabel, names=None):
    """A pooled curve with its bootstrap band, for the JSON and the figures. Y (draws, bins[, series])."""
    Y = np.asarray(Y, float)
    Y = Y[..., None] if Y.ndim == 2 else Y
    lo, hi = np.nanpercentile(Y[1:], [2.5, 97.5], 0)
    r = lambda a: np.round(a.T, 6).tolist()        # noqa: E731  NaN stays a gap; `_clean` writes it as null
    return {"x": np.asarray(x, float).tolist(), "y": r(Y[0]), "lo": r(lo), "hi": r(hi), "xlabel": xlabel, "ylabel": ylabel,
            "series": names or [""]}


# ----------------------------------------------------------------------------- outputs
def guid_table(steps, path):
    """One row per recording with every per-recording scalar (arrays up to 16 values wide are spread;
    curves and the per-bin / per-half copies stay in `steps/`)."""
    import pandas as pd

    frames = []
    for s, d in steps.items():
        cols = {"guid": d["guid"], "subgroup": d["subgroup"]}
        for k, v in d.items():
            if not isinstance(v, np.ndarray) or v.shape[:1] != d["guid"].shape or k in META_KEYS or "@" in k or v.dtype.kind not in "fiu":
                continue
            flat = v.reshape(len(v), -1)
            if flat.shape[1] <= 16:
                for j in range(flat.shape[1]):
                    cols[f"{s}.{k}" + (f"[{j}]" if flat.shape[1] > 1 else "")] = flat[:, j]
        frames.append(pd.DataFrame(cols).set_index(["guid", "subgroup"]))
    pd.concat(frames, axis=1).reset_index().to_csv(path, index=False, float_format="%.5g")


def _fmt(x, unit=""):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:.1f}" if (unit + " ").startswith("s ") else f"{x:.3g}" if abs(x) >= 1 else f"{x:.4f}" if abs(x) >= 0.01 else f"{x:.5f}"


def _ci(c, unit=""):
    return "" if c is None else f"[{_fmt(c[0], unit)}, {_fmt(c[1], unit)}]"


def verdict(row):
    """Agreement with the reference: the interval covers the reference value, or the two intervals overlap."""
    ref, ci = row["reference"], row["ci95"]
    if ref is None or ci is None:
        return ""
    if ci[0] <= ref["value"] <= ci[1]:
        return "covers"
    if ref["ci95"] and ci[0] <= ref["ci95"][1] and ref["ci95"][0] <= ci[1]:
        return "intervals overlap"
    return "differs"


# ----------------------------------------------------------------------------- publication figure style
_COLOR_INK = "#272727"
_COLOR_MUTED = "#5A5A5A"
_COLOR_GRID = "#EFEFEF"
_COLOR_ZERO = "#9CA3AF"
_COLOR_PRIMARY = "#0F4D92"    # own UA / fed UA / main result
_COLOR_CONTRAST = "#B64342"   # donor UA (surA) / FHR contrast / reversed control
_COLOR_TEAL = "#2E8B8B"       # secondary arm (surB) / Shapley gain share
_COLOR_REF = "#D97706"        # reference checkpoint 369
_COLOR_NULL = "#6B7280"       # null clock / sham / zeroed UA
_COLOR_SHADE = "#DCE8F6"      # subtle post-onset window shading
_COLOR_DIP_SHADE = "#FADBD8"  # subtle donor-clock dip window shading

# Severity-ordered clinical classes matching `figures_seam.CLINICAL_CLASS_COLORS`.
_CLASS_ORDER = ("healthy_no_bg", "healthy_bg", "acidosis", "hie")
_CLASS_LABELS = {
    "healthy_no_bg": "Healthy\n(no BG)",
    "healthy_bg": "Healthy\n(BG)",
    "acidosis": "Acidosis",
    "hie": "HIE",
}
_CLASS_COLORS = {
    "healthy_no_bg": "#1F9D6B",
    "healthy_bg": "#52B788",
    "acidosis": "#E8A33D",
    "hie": "#C0392B",
}

# Semantic curve styling keyed by series label substring so arm colors never flip between figures.
_SERIES_STYLE = {
    "own UA on the donor's clock (null)": (_COLOR_NULL, "--", 1.5),
    "donor's clock (null)": (_COLOR_NULL, "--", 1.5),
    "donor onsets (sham)": (_COLOR_NULL, "--", 1.5),
    "donor UA": (_COLOR_CONTRAST, "-", 1.8),
    "wrong UA": (_COLOR_CONTRAST, "-", 1.8),
    "own UA": (_COLOR_PRIMARY, "-", 1.9),
    "own clock": (_COLOR_PRIMARY, "-", 1.9),
    "own onsets": (_COLOR_PRIMARY, "-", 1.9),
}

_FIGURE_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "normal",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "text.color": _COLOR_INK,
    "axes.titlecolor": _COLOR_INK,
    "axes.labelcolor": _COLOR_INK,
    "xtick.labelcolor": _COLOR_INK,
    "ytick.labelcolor": _COLOR_INK,
    "axes.linewidth": 1.0,
    "axes.edgecolor": _COLOR_INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": _COLOR_INK,
    "ytick.color": _COLOR_INK,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "grid.color": _COLOR_GRID,
    "grid.linewidth": 0.65,
    "legend.frameon": True,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "none",
    "legend.facecolor": "white",
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "savefig.dpi": 300,
}


def _yerr(row):
    r"""Return non-negative ``[[lo], [hi]]`` error-bar deltas for a row with a finite estimate.

    A percentile bootstrap interval need not contain the point estimate; negative deltas are
    clamped to zero. Rows without a ``ci95`` return zero deltas.

    Args:
        row: Statistic row dict carrying ``estimate`` and ``ci95``.

    Returns:
        ``[[lo_delta], [hi_delta]]`` compatible with ``matplotlib.axes.Axes.errorbar``.
    """
    est, ci = row["estimate"], row["ci95"] or [row["estimate"]] * 2
    return [[max(0.0, est - ci[0])], [max(0.0, ci[1] - est)]]


def _ref_err(ref):
    """Return non-negative ``[[lo], [hi]]`` error-bar deltas for a reference entry, or ``None``."""
    if not ref or not ref.get("ci95"):
        return None
    val, ci = ref["value"], ref["ci95"]
    return [[max(0.0, val - ci[0])], [max(0.0, ci[1] - val)]]


def _panel_title(ax, title, letter=None, subtitle=None):
    """Set a crisp left-aligned title with an optional bold panel letter and muted subtitle."""
    prefix = f"$\\mathbf{{{letter}}}$  " if letter else ""
    full = f"{prefix}{title}" + (f"  ({subtitle})" if subtitle else "")
    ax.set_title(full, loc="left", fontsize=9.2, pad=7)


def _add_footer(fig, text=CLOCK):
    """Place a single-line muted provenance/clock footnote at the bottom-left of ``fig``."""
    fig.text(0.015, 0.012, text, fontsize=6.5, color=_COLOR_MUTED, ha="left", va="bottom")


def _fmt_short(x, unit=""):
    """Compact label formatter for direct numeric annotations on plots."""
    if x is None or not np.isfinite(x):
        return ""
    if (unit + " ").startswith("s "):
        return f"{x:.1f} s"
    if abs(x) >= 1.0:
        return f"{x:.2f}"
    if abs(x) >= 0.01:
        return f"{x:.3f}"
    return f"{x:.4f}"


def _farr(seq):
    """Convert a JSON-clean float/None sequence to a float64 numpy array with NaNs."""
    return np.asarray([np.nan if v is None else v for v in seq], dtype=float)


def _is_fin_row(row):
    """True when ``row`` carries a non-null finite estimate."""
    return row is not None and row.get("estimate") is not None and np.isfinite(row["estimate"])


def figures(curves, rows, out, hb, info=None):
    r"""Render publication-style diagnostic figures for the lag analysis into ``<out>/figures/``.

    Applies a scoped ``matplotlib.pyplot.rc_context`` matching the evaluation suite's paper style
    (open spines, sans-serif typography, 300 DPI, severity-coded clinical palette, semantic arm
    colours locked across figures, reference 95% intervals, and stored-clock footnotes).

    Args:
        curves: Dict of pooled curve payloads built by ``stats_*``.
        rows: List of statistic row dicts built by ``stats_*``.
        out: Run output directory (``figures/`` is created beneath it).
        hb: Headline block name (typically ``"adverse"`` or ``"all"``).
        info: Optional ``run_info`` dict used to label the 0–60 s post-onset window accurately.

    Returns:
        List of rendered PNG filenames inside ``<out>/figures/``.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig_dir = Path(out) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    by = {(r["id"], r["block"]): r for r in rows}
    rw_info = (info or {}).get("reward_window") or {}
    rw_label = (
        "Reward window of objective (0–60 s)"
        if rw_info.get("objective_active", True)
        else "Post-onset window (0–60 s)"
    )

    def save(fig, name, footer=CLOCK, bottom=0.055):
        if footer:
            _add_footer(fig, footer)
            if fig.get_constrained_layout():
                fig.get_layout_engine().set(rect=(0.0, bottom, 1.0, 1.0))
            else:
                fig.tight_layout(rect=(0.0, bottom, 1.0, 1.0))
        elif not fig.get_constrained_layout():
            fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=300)
        plt.close(fig)
        made.append(name)

    def series_style(name, idx):
        if name in _SERIES_STYLE:
            return _SERIES_STYLE[name]
        fallback = (_COLOR_PRIMARY, _COLOR_CONTRAST, _COLOR_TEAL, _COLOR_NULL)
        return fallback[idx % len(fallback)], "-", 1.8

    def draw_curve(ax, c, shade=None, shade_label=None, vline0=False, markers=False):
        x = np.asarray(c["x"], float)
        for j, name in enumerate(c["series"]):
            color, ls, lw = series_style(name, j)
            y = np.asarray(c["y"][j], float)
            lo = np.asarray(c["lo"][j], float)
            hi = np.asarray(c["hi"][j], float)
            kw = {"marker": "o", "ms": 3.4, "markeredgecolor": "white", "markeredgewidth": 0.4} if markers else {}
            ax.plot(x, y, label=name or None, color=color, ls=ls, lw=lw, zorder=3, **kw)
            ax.fill_between(x, lo, hi, color=color, alpha=0.16, lw=0.0, zorder=2)
        if shade is not None:
            ax.axvspan(*shade, color=_COLOR_SHADE, alpha=0.65, zorder=0, label=shade_label)
        if vline0:
            ax.axvline(0.0, color=_COLOR_ZERO, ls=":", lw=0.9, zorder=1)
        ax.axhline(0.0, color=_COLOR_ZERO, ls="-", lw=0.7, zorder=1)
        ax.grid(axis="y", zorder=0)
        ax.set_xlabel(c["xlabel"])
        ax.set_ylabel(c["ylabel"])
        handles, labels_ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best", handlelength=2.0, borderpad=0.35)

    def draw_hforest(ax, entries, xlabel, vlines=(0.0,), show_ref=True, annotate_vals=True):
        """Horizontal dot-and-whisker forest plot with optional reference diamonds + CIs."""
        keep = [
            (r, lbl, clr, ref_override)
            for (r, lbl, clr, ref_override) in entries
            if r is not None and np.isfinite(r["estimate"])
        ]
        if not keep:
            return 0, False
        ys = np.arange(len(keep))[::-1]
        has_ref = False
        for y, (r, _lbl, clr, ref_ov) in zip(ys, keep):
            ax.errorbar(
                r["estimate"], y, xerr=_yerr(r), fmt="o", color=clr, ms=5.2,
                elinewidth=1.4, capsize=2.8, capthick=1.1, zorder=4,
            )
            ref = ref_ov if ref_ov is not None else r.get("reference")
            if show_ref and ref and ref.get("value") is not None:
                has_ref = True
                rerr = _ref_err(ref)
                if rerr is not None:
                    ax.errorbar(
                        ref["value"], y - 0.24, xerr=rerr, fmt="D", color=_COLOR_REF,
                        ms=3.8, elinewidth=1.0, capsize=2.0, alpha=0.9, zorder=3,
                    )
                else:
                    ax.plot(ref["value"], y - 0.24, "D", color=_COLOR_REF, ms=3.8, alpha=0.9, zorder=3)
        for vl in vlines:
            ax.axvline(vl, color=_COLOR_ZERO, ls="--" if vl != 0.0 else "-", lw=0.8, zorder=1)
        ax.set_yticks(ys, [lbl for _, lbl, _, _ in keep])
        ax.set_ylim(-0.65, len(keep) - 0.35)
        ax.grid(axis="x", zorder=0)
        ax.set_xlabel(xlabel)
        if annotate_vals:
            xlo, xhi = ax.get_xlim()
            span = max(xhi - xlo, 1e-6)
            ax.set_xlim(xlo, xhi + 0.24 * span)
            for y, (r, _lbl, _clr, _rov) in zip(ys, keep):
                hi_pt = max(r["estimate"], (r["ci95"][1] if r["ci95"] else r["estimate"]))
                ax.text(
                    hi_pt + 0.03 * span, y, _fmt_short(r["estimate"], r.get("unit", "")),
                    va="center", ha="left", fontsize=7.2, color=_COLOR_MUTED,
                )
        return len(keep), has_ref

    with plt.rc_context(_FIGURE_STYLE):
        # ------------------------------------------------------------------ 1. Gain by horizon
        c_hor = curves.get(f"gain.sg_by_horizon.{hb}")
        if c_hor:
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            draw_curve(ax, c_hor, markers=True)
            ax.set_xlabel("Forecast horizon (s ahead of anchor)")
            ax.set_ylabel("Specific gain (nats / cell)")
            _panel_title(ax, "Specific UA gain by forecast horizon", subtitle=f"{hb} block")
            sg_row = by.get(("gain.sg_rw", hb))
            if sg_row and np.isfinite(sg_row["estimate"]):
                ax.text(
                    0.98, 0.94, f"RW mean: {_fmt_short(sg_row['estimate'])} nats/cell",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=_COLOR_MUTED,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": _COLOR_GRID},
                )
            save(fig, "gain_sg_by_horizon.png")

        # ------------------------------------------------------------------ 2. Gain arms (2-panel forest)
        raw_arm_specs = [
            ("gain.gain_matched_rw", "Own UA (matched)", _COLOR_PRIMARY),
            ("gain.gain_surA_rw", "Donor UA (surA)", _COLOR_CONTRAST),
            ("gain.gain_surB_rw", "Same-rec. ≥40 min (surB)", _COLOR_TEAL),
            ("gain.gain_null_rw", "Zeroed UA (null)", _COLOR_NULL),
        ]
        spec_arm_specs = [
            ("gain.sg_rw", "0–60 s post-onset (vs. surA)", _COLOR_PRIMARY),
            ("gain.sg_surB_rw", "0–60 s post-onset (vs. surB)", _COLOR_TEAL),
            ("gain.sg_all", "All anchors (vs. surA)", _COLOR_PRIMARY),
            ("gain.sg_post_60_180", "60–180 s post-onset", _COLOR_MUTED),
            ("gain.sg_outside_rw", "Outside 0–60 s window", _COLOR_MUTED),
            ("gain.sg_quiet", "Quiet (>180 s / no onset)", _COLOR_NULL),
        ]
        raw_entries = [(by.get((i, hb)), lbl, clr, None) for i, lbl, clr in raw_arm_specs]
        spec_entries = [(by.get((i, hb)), lbl, clr, None) for i, lbl, clr in spec_arm_specs]
        has_raw = any(e[0] is not None and np.isfinite(e[0]["estimate"]) for e in raw_entries)
        has_spec = any(e[0] is not None and np.isfinite(e[0]["estimate"]) for e in spec_entries)
        if has_raw or has_spec:
            ncols = int(has_raw) + int(has_spec)
            if ncols == 2:
                fig, axs = plt.subplots(1, 2, figsize=(10.4, 3.6), gridspec_kw={"width_ratios": [1.0, 1.15]})
                ax_raw, ax_spec = axs[0], axs[1]
            else:
                fig, ax_single = plt.subplots(1, 1, figsize=(6.2, 3.5))
                ax_raw = ax_single if has_raw else None
                ax_spec = ax_single if has_spec else None
            n0 = n1 = 0
            ref0 = ref1 = False
            if has_raw:
                n0, ref0 = draw_hforest(ax_raw, raw_entries, "Forecast gain (nats / cell)")
                _panel_title(ax_raw, "Raw gain by UA arm (0–60 s)", letter="a" if ncols == 2 else None, subtitle=f"{hb} block")
            if has_spec:
                n1, ref1 = draw_hforest(ax_spec, spec_entries, "Specific UA gain (nats / cell)")
                _panel_title(ax_spec, "Specific gain across windows", letter="b" if ncols == 2 else None, subtitle=f"{hb} block")
            if ref0 or ref1:
                leg_ax = ax_spec if ref1 else ax_raw
                leg_ax.legend(
                    handles=[
                        Line2D([0], [0], marker="o", color=_COLOR_PRIMARY, lw=1.2, ms=5, label="This run (95% CI)"),
                        Line2D([0], [0], marker="D", color=_COLOR_REF, lw=1.0, ms=4, label="Ref: ckpt 369"),
                    ],
                    loc="lower right",
                )
            if n0 or n1:
                save(fig, "gain_arms.png")
            else:
                plt.close(fig)

        # ------------------------------------------------------------------ 3. Shift tuning curve
        c_shift = curves.get(f"shift.tuning.{hb}")
        if c_shift:
            fig, ax = plt.subplots(figsize=(6.4, 3.5))
            draw_curve(ax, c_shift, vline0=True, markers=True)
            ax.axhline(0.5, color=_COLOR_CONTRAST, ls="--", lw=0.9, zorder=1, label="50% retention ($W_{50}$)")
            ax.set_xlabel("Shift of own UA (s; positive = UA delayed)")
            ax.set_ylabel("Share of unshifted gain kept")
            _panel_title(ax, "Temporal tuning under UA shift", subtitle=f"{hb} block")
            w50_r, d0_r = by.get(("shift.W50", hb)), by.get(("shift.delta0", hb))
            parts = []
            if w50_r and np.isfinite(w50_r["estimate"]):
                parts.append(f"$W_{{50}} = {w50_r['estimate']:.1f}$ s")
            if d0_r and np.isfinite(d0_r["estimate"]):
                parts.append(f"$\\delta_0 = {d0_r['estimate']:+.1f}$ s")
            if parts:
                lo_y, hi_y = ax.get_ylim()
                ax.set_ylim(lo_y, hi_y + 0.16 * max(hi_y - lo_y, 0.1))
                ax.text(
                    0.98, 0.96, "   |   ".join(parts), transform=ax.transAxes,
                    ha="right", va="top", fontsize=7.6, color=_COLOR_INK,
                    bbox={"boxstyle": "round,pad=0.32", "fc": "white", "ec": _COLOR_GRID},
                )
            ax.legend(loc="lower center", ncol=2)
            save(fig, "shift_tuning.png")

        # ------------------------------------------------------------------ 4. Shift tracking index kappa (NEW)
        kappa_rows = sorted(
            [r for r in rows if r["block"] == hb and r["id"].startswith("shift.kappa_h") and np.isfinite(r["estimate"])],
            key=lambda r: int(r["id"].split("_h")[1]),
        )
        if kappa_rows:
            mh_row = by.get(("heads.main_head", hb))
            mh = int(mh_row["estimate"]) if mh_row and np.isfinite(mh_row["estimate"]) else None
            fig, ax = plt.subplots(figsize=(6.0, max(2.8, 0.52 * len(kappa_rows) + 1.3)))
            entries = [
                (
                    r,
                    f"Head {int(r['id'].split('_h')[1])}" + (" (main)" if mh == int(r["id"].split("_h")[1]) else ""),
                    _COLOR_PRIMARY if mh == int(r["id"].split("_h")[1]) else _COLOR_TEAL,
                    None,
                )
                for r in kappa_rows
            ]
            _, has_ref = draw_hforest(ax, entries, r"Tracking index $\kappa$ (0 = fixed filter, 1 = pure tracker)", vlines=(0.0, 1.0))
            ax.set_xlim(min(-0.08, ax.get_xlim()[0]), max(1.12, ax.get_xlim()[1]))
            _panel_title(ax, r"Attention tracking index $\kappa$ per head", subtitle=f"{hb} block")
            if has_ref:
                ax.legend(
                    handles=[
                        Line2D([0], [0], marker="o", color=_COLOR_PRIMARY, lw=1.2, ms=5, label="This run (95% CI)"),
                        Line2D([0], [0], marker="D", color=_COLOR_REF, lw=1.0, ms=4, label="Ref: ckpt 369"),
                    ],
                    loc="lower right",
                )
            save(fig, "shift_kappa.png")

        # ------------------------------------------------------------------ 5. Heads (2-panel: shares + lag profile)
        kl_h_rows = sorted(
            [r for r in rows if r["block"] == hb and r["id"].startswith("heads.kl_share_h") and np.isfinite(r["estimate"])],
            key=lambda r: int(r["id"].split("_h")[1]),
        )
        if kl_h_rows:
            head_ids = [int(r["id"].split("_h")[1]) for r in kl_h_rows]
            mh_row = by.get(("heads.main_head", hb))
            mh = int(mh_row["estimate"]) if mh_row and np.isfinite(mh_row["estimate"]) else None
            elag_rows = [by.get((f"heads.elag_h{h}", hb)) for h in head_ids]
            has_elag = any(r is not None and np.isfinite(r["estimate"]) for r in elag_rows)
            fig, axs = plt.subplots(1, 2 if has_elag else 1, figsize=(9.8 if has_elag else 5.8, 3.6))
            ax0 = axs[0] if has_elag else axs
            xs = np.arange(len(head_ids), dtype=float)
            w_bar = 0.34
            has_ref = False
            for idx, h in enumerate(head_ids):
                r_kl = by.get((f"heads.kl_share_h{h}", hb))
                r_sh = by.get((f"heads.shapley_h{h}", hb))
                if r_kl and np.isfinite(r_kl["estimate"]):
                    ax0.bar(xs[idx] - w_bar / 2, r_kl["estimate"], width=w_bar, color=_COLOR_PRIMARY,
                            alpha=0.88, edgecolor=_COLOR_INK, lw=0.35, label="KL share" if idx == 0 else None, zorder=3)
                    ax0.errorbar(xs[idx] - w_bar / 2, r_kl["estimate"], yerr=_yerr(r_kl), fmt="none",
                                 ecolor=_COLOR_INK, elinewidth=1.0, capsize=2.5, zorder=4)
                    ref_kl = by.get(("heads.kl_share_main", hb), {}).get("reference") if h == mh else None
                    if ref_kl and ref_kl.get("value") is not None:
                        has_ref = True
                        ax0.plot(xs[idx] - w_bar / 2, ref_kl["value"], "D", color=_COLOR_REF, ms=4.5, zorder=5)
                if r_sh and np.isfinite(r_sh["estimate"]):
                    ax0.bar(xs[idx] + w_bar / 2, r_sh["estimate"], width=w_bar, color=_COLOR_TEAL,
                            alpha=0.88, edgecolor=_COLOR_INK, lw=0.35, label="Shapley gain share" if idx == 0 else None, zorder=3)
                    ax0.errorbar(xs[idx] + w_bar / 2, r_sh["estimate"], yerr=_yerr(r_sh), fmt="none",
                                 ecolor=_COLOR_INK, elinewidth=1.0, capsize=2.5, zorder=4)
                    ref_sh = by.get(("heads.shapley_main", hb), {}).get("reference") if h == mh else None
                    if ref_sh and ref_sh.get("value") is not None:
                        has_ref = True
                        ax0.plot(xs[idx] + w_bar / 2, ref_sh["value"], "D", color=_COLOR_REF, ms=4.5, zorder=5)
            hlabels = [f"h{h}" + ("\n(main)" if h == mh else "") for h in head_ids]
            ax0.set_xticks(xs, hlabels)
            ax0.axhline(0.0, color=_COLOR_ZERO, lw=0.7)
            ax0.set_ylabel("Share of total")
            ax0.grid(axis="y", zorder=0)
            _panel_title(ax0, "Head KL & Shapley gain share", letter="a" if has_elag else None, subtitle=f"{hb} block")
            handles, labels_ = ax0.get_legend_handles_labels()
            if has_ref:
                handles.append(Line2D([0], [0], marker="D", color=_COLOR_REF, ls="none", ms=4.5, label="Ref: ckpt 369 (main)"))
            if handles:
                ax0.legend(handles=handles, loc="upper right")
            if has_elag:
                ax1 = axs[1]
                for idx, (h, r_el) in enumerate(zip(head_ids, elag_rows)):
                    if r_el and np.isfinite(r_el["estimate"]):
                        clr = _COLOR_PRIMARY if h == mh else _COLOR_TEAL
                        ax1.errorbar(
                            xs[idx], r_el["estimate"] * STEP_S,
                            yerr=[[v[0] * STEP_S] for v in _yerr(r_el)],
                            fmt="o", color=clr, ms=5.5, elinewidth=1.4, capsize=3.0, zorder=4,
                        )
                        ref_el = r_el.get("reference")
                        if ref_el and ref_el.get("value") is not None:
                            ax1.plot(xs[idx] + 0.16, ref_el["value"] * STEP_S, "D", color=_COLOR_REF, ms=4.0, zorder=3)
                        r_sm = by.get((f"heads.short_mass_h{h}", hb))
                        if r_sm and np.isfinite(r_sm["estimate"]):
                            ax1.text(
                                xs[idx], r_el["estimate"] * STEP_S,
                                f"  {100 * r_sm['estimate']:.0f}% ≤60s",
                                fontsize=6.8, color=_COLOR_MUTED, va="bottom", ha="left",
                            )
                ax1.set_xticks(xs, hlabels)
                ax1.set_ylabel("Expected lag (s, stored clock)")
                ax1.grid(axis="y", zorder=0)
                _panel_title(ax1, "Expected lag & short-lag mass", letter="b", subtitle=f"{hb} block")
                r_sl = by.get(("heads.short_loss_share", hb))
                if r_sl and np.isfinite(r_sl["estimate"]):
                    ax1.text(
                        0.98, 0.94, f"Short-lag ablation loss: {100 * r_sl['estimate']:.0f}%",
                        transform=ax1.transAxes, ha="right", va="top", fontsize=7.3, color=_COLOR_MUTED,
                        bbox={"boxstyle": "round,pad=0.28", "fc": "white", "ec": _COLOR_GRID},
                    )
            save(fig, "heads.png")

        # ------------------------------------------------------------------ 6. Clamp (horizontal forest)
        clamp_entries = [
            (by.get(("clamp.pos", hb)), "Position only\n(keys zeroed)", _COLOR_PRIMARY, None),
            (by.get(("clamp.static", hb)), "Static profile\n(cross-fit mean query)", _COLOR_TEAL, None),
            (by.get(("clamp.rev", hb)), "Reversed lags 0–14\n(negative control)", _COLOR_CONTRAST, None),
        ]
        if any(e[0] is not None and np.isfinite(e[0]["estimate"]) for e in clamp_entries):
            fig, ax = plt.subplots(figsize=(6.4, 3.2))
            n_cl, has_ref = draw_hforest(ax, clamp_entries, "Share of matched gain kept", vlines=(0.0, 1.0))
            _panel_title(ax, "Content-free attention clamps", subtitle=f"{hb} block")
            if has_ref:
                ax.legend(
                    handles=[
                        Line2D([0], [0], marker="o", color=_COLOR_PRIMARY, lw=1.2, ms=5, label="This run (95% CI)"),
                        Line2D([0], [0], marker="D", color=_COLOR_REF, lw=1.0, ms=4, label="Ref: ckpt 369"),
                    ],
                    loc="lower right",
                )
            if n_cl:
                save(fig, "clamp.png")
            else:
                plt.close(fig)

        # ------------------------------------------------------------------ 7. Clock ownership (paired)
        own_quantities = [("gate", "Gate logit"), ("kl", "Log KL (main head)"), ("lag", "Expected lag (main)")]
        has_own = any(
            by.get((f"clock.omega{f}_{q}", hb)) is not None and np.isfinite(by[(f"clock.omega{f}_{q}", hb)]["estimate"])
            for q, _ in own_quantities for f in ("", "F")
        )
        if has_own:
            fig, ax = plt.subplots(figsize=(6.6, 3.4))
            ys = np.arange(len(own_quantities))[::-1].astype(float)
            off = 0.16
            has_ref = False
            for y, (q, lbl) in zip(ys, own_quantities):
                ru = by.get((f"clock.omega_{q}", hb))
                rf = by.get((f"clock.omegaF_{q}", hb))
                if ru and np.isfinite(ru["estimate"]):
                    ax.errorbar(
                        ru["estimate"], y + off, xerr=_yerr(ru), fmt="o", color=_COLOR_PRIMARY,
                        ms=5.4, elinewidth=1.4, capsize=2.8, label="Fed UA ($\\Omega_U$)" if y == ys[0] else None, zorder=4,
                    )
                    if ru.get("reference") and ru["reference"].get("value") is not None:
                        has_ref = True
                        rerr = _ref_err(ru["reference"])
                        if rerr is not None:
                            ax.errorbar(ru["reference"]["value"], y + off + 0.16, xerr=rerr, fmt="D",
                                        color=_COLOR_REF, ms=3.8, elinewidth=1.0, capsize=2.0, zorder=3)
                        else:
                            ax.plot(ru["reference"]["value"], y + off + 0.16, "D", color=_COLOR_REF, ms=3.8, zorder=3)
                if rf and np.isfinite(rf["estimate"]):
                    ax.errorbar(
                        rf["estimate"], y - off, xerr=_yerr(rf), fmt="s", color=_COLOR_CONTRAST,
                        ms=4.8, elinewidth=1.4, capsize=2.8, label="Recipient FHR ($\\Omega_F$)" if y == ys[0] else None, zorder=4,
                    )
            ax.axvline(0.0, color=_COLOR_ZERO, lw=0.8, zorder=1)
            ax.axvline(1.0, color=_COLOR_ZERO, ls="--", lw=0.7, zorder=1)
            ax.set_yticks(ys, [lbl for _, lbl in own_quantities])
            ax.set_ylim(-0.6, len(own_quantities) - 0.35)
            ax.set_xlabel("Clock ownership (excess Pearson $r$)")
            ax.grid(axis="x", zorder=0)
            _panel_title(ax, "Clock ownership: fed UA vs. recipient FHR", subtitle=f"{hb} block")
            handles, _ = ax.get_legend_handles_labels()
            if has_ref:
                handles.append(Line2D([0], [0], marker="D", color=_COLOR_REF, lw=1.0, ms=4, label="Ref: ckpt 369 ($\\Omega_U$)"))
            ax.legend(handles=handles, loc="lower right")
            save(fig, "clock_ownership.png")

        # ------------------------------------------------------------------ 8. Donor-clock curve
        c_dc = curves.get(f"clock.donor_clock.{hb}")
        if c_dc:
            fig, ax = plt.subplots(figsize=(6.4, 3.5))
            draw_curve(ax, c_dc, vline0=True)
            ax.axvspan(16.0, 48.0, color=_COLOR_DIP_SHADE, alpha=0.45, zorder=0, label="Dip window (16–48 s)")
            ax.set_xlabel("Time after donor contraction onset (s)")
            ax.set_ylabel("Forecast gain (nats / cell)")
            _panel_title(ax, "Forecast gain on donor's contraction clock", subtitle=f"{hb} block")
            dip_r = by.get(("clock.dip", hb))
            if dip_r and np.isfinite(dip_r["estimate"]):
                ax.text(
                    0.98, 0.08, f"Donor dip (16–48 s): {_fmt_short(dip_r['estimate'])} nats/cell",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color=_COLOR_CONTRAST,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": _COLOR_GRID},
                )
            lo_y, hi_y = ax.get_ylim()
            ax.set_ylim(lo_y, hi_y + 0.22 * max(hi_y - lo_y, 1e-6))
            ax.legend(loc="upper right")
            save(fig, "clock_donor_clock.png")

        # ------------------------------------------------------------------ 9. Event-locked curves
        for name, title, ylabel in (
            ("events.gain", "Forecast gain locked on contraction onset", "Forecast gain (nats / cell)"),
            ("events.gate", "Posterior event gate locked on contraction onset", "Event gate $g_t$"),
            ("events.kl", "Source-conditioned KL locked on contraction onset", "KL (nats / anchor)"),
        ):
            c_ev = curves.get(f"{name}.{hb}")
            if c_ev:
                fig, ax = plt.subplots(figsize=(6.4, 3.5))
                draw_curve(ax, c_ev, shade=(0.0, 60.0), shade_label=rw_label, vline0=True)
                ax.set_xlabel("Time after contraction onset (s)")
                ax.set_ylabel(ylabel)
                _panel_title(ax, title, subtitle=f"{hb} block")
                if name == "events.gain":
                    pk_r = by.get(("events.peak", hb))
                    if pk_r and np.isfinite(pk_r["estimate"]):
                        ax.axvline(pk_r["estimate"], color=_COLOR_PRIMARY, ls=":", lw=1.0, zorder=2)
                        ax.text(
                            0.98, 0.94, f"Peak (0–60 s): {pk_r['estimate']:.1f} s",
                            transform=ax.transAxes, ha="right", va="top", fontsize=7.5, color=_COLOR_PRIMARY,
                            bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": _COLOR_GRID},
                        )
                save(fig, name.replace(".", "_") + ".png")

        # ------------------------------------------------------------------ 10. First-opening latency CDF (NEW)
        c_fo = curves.get(f"events.first_open_cdf.{hb}")
        if c_fo:
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            draw_curve(ax, c_fo, shade=(0.0, 60.0), shade_label=rw_label)
            ax.axhline(0.5, color=_COLOR_ZERO, ls="--", lw=0.8, zorder=1)
            ax.set_ylim(-0.03, 1.05)
            ax.set_xlabel("Time after contraction onset (s)")
            ax.set_ylabel("Cumulative share opened")
            _panel_title(ax, "Gate first-opening cumulative incidence", subtitle=f"{hb} block")
            fo_r, no_r = by.get(("events.first_open", hb)), by.get(("events.never_open", hb))
            notes = []
            if fo_r and np.isfinite(fo_r["estimate"]):
                notes.append(f"Median: {fo_r['estimate']:.1f} s")
            if no_r and np.isfinite(no_r["estimate"]):
                notes.append(f"Never open: {100 * no_r['estimate']:.1f}%")
            if notes:
                ax.text(
                    0.98, 0.10, "  |  ".join(notes), transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=7.5, color=_COLOR_INK,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": _COLOR_GRID},
                )
            save(fig, "events_first_open.png")

        # ------------------------------------------------------------------ 11. Groups by clinical class
        cl_rows = [
            r for r in rows
            if r["step"] == "groups" and r["block"] in CLASSES and r["id"].split(".")[1] in ("sg", "gate_open", "kl", "elag")
        ]
        if cl_rows:
            panels = [
                ("sg", 1.0, "Specific gain (nats / cell)", "Specific UA gain by clinical class", "a"),
                ("gate_open", 1.0, f"Share with gate $\\geq {GATE_OPEN:g}$", "Gate-open share by clinical class", "b"),
            ]
            for q, sc, yl, title, letter in (
                ("kl", 1.0, "KL (nats / anchor)", "KL per anchor by clinical class", "c"),
                ("elag", STEP_S, "Expected lag (s)", "Main-head expected lag by clinical class", "d"),
            ):
                if any(_is_fin_row(by.get((f"groups.{q}.{c}", c))) for c in _CLASS_ORDER):
                    panels.append((q, sc, yl, title, letter))
            nrows, ncols = (2, 2) if len(panels) > 2 else (1, 2)
            fig, axs = plt.subplots(nrows, ncols, figsize=(8.8 if nrows == 1 else 9.2, 3.6 if nrows == 1 else 6.4))
            ax_flat = np.ravel(axs)
            for idx_p, (q, sc, yl, title, letter) in enumerate(panels):
                ax = ax_flat[idx_p]
                ordered = [by.get((f"groups.{q}.{c}", c)) for c in _CLASS_ORDER]
                keep = [(c, r) for c, r in zip(_CLASS_ORDER, ordered) if _is_fin_row(r)]
                xs = np.arange(len(keep))
                for k, (c, r) in enumerate(keep):
                    yerr = [[d * sc for d in col] for col in _yerr(r)]
                    ax.errorbar(
                        k, r["estimate"] * sc, yerr=yerr, fmt="o", color=_CLASS_COLORS[c], ms=6.0,
                        elinewidth=1.6, capsize=3.5, capthick=1.2, zorder=4,
                    )
                ax.axhline(0.0, color=_COLOR_ZERO, lw=0.7, zorder=1)
                ax.set_xticks(xs, [f"{_CLASS_LABELS[c]}\n($n={r.get('n_guids', '?')}$)" for c, r in keep])
                ax.set_ylabel(yl)
                ax.grid(axis="y", zorder=0)
                _panel_title(ax, title, letter=letter)
            for j in range(len(panels), len(ax_flat)):
                ax_flat[j].axis("off")
            save(fig, "groups_class.png")

        def _discover_ttd_bins(prefixes):
            found = {}
            for r in rows:
                rid = str(r.get("id", ""))
                for pref in prefixes:
                    if rid.startswith(pref):
                        tail = rid[len(pref):]
                        if tail.endswith("h") and "-" in tail[:-1]:
                            lo_s, hi_s = tail[:-1].split("-", 1)
                            try:
                                lo, hi = float(lo_s), float(hi_s)
                            except ValueError:
                                continue
                            if lo >= 0.0 and hi > lo:
                                found[tail] = lo
            if found:
                return [k for k, _ in sorted(found.items(), key=lambda kv: -kv[1])]
            return list(reversed(BIN_NAMES))

        # ------------------------------------------------------------------ 11b. Groups TTD trajectories by mode and class
        ttd_mode_keys = [k for k in curves if k.startswith("groups.ttd_by_mode.")]
        if ttd_mode_keys:
            modes = [m for m in ("no_cs", "cs") if any(k.startswith(f"groups.ttd_by_mode.{m}.") for k in ttd_mode_keys)]
            q_list = [q for q in ("sg", "gate_open", "kl", "elag")
                      if any(k.startswith(f"groups.ttd_by_mode.{m}.{q}.") for m in modes for k in ttd_mode_keys)]
            if modes and q_list:
                mode_titles = {"no_cs": "Vaginal delivery (no CS)", "cs": "Caesarean delivery (CS)"}
                fig, axs = plt.subplots(len(q_list), len(modes),
                                        figsize=(5.4 * len(modes) + 0.8, 2.55 * len(q_list) + 0.9),
                                        sharex=True, sharey="row", squeeze=False)
                sample_labels = None
                for ri, q in enumerate(q_list):
                    for ci, m in enumerate(modes):
                        ax = axs[ri, ci]
                        yl = ""
                        for c in _CLASS_ORDER:
                            p_c = curves.get(f"groups.ttd_by_mode.{m}.{q}.{c}")
                            if not p_c:
                                continue
                            sample_labels = p_c.get("bin_labels") or sample_labels
                            yl = p_c["ylabel"]
                            xv = _farr(p_c["x"])
                            yv, lov, hiv = _farr(p_c["y"][0]), _farr(p_c["lo"][0]), _farr(p_c["hi"][0])
                            lbl = f"{_CLASS_LABELS[c].replace(chr(10), ' ')} ($n={p_c.get('n_guids', '?')}$)"
                            ax.plot(xv, yv, "-o", ms=3.8, lw=1.7, color=_CLASS_COLORS[c], label=lbl, zorder=3)
                            fin_ci = np.isfinite(lov) & np.isfinite(hiv)
                            if fin_ci.any():
                                ax.fill_between(xv, lov, hiv, color=_CLASS_COLORS[c], alpha=0.14, lw=0.0, zorder=2)
                        if q == "sg":
                            ax.axhline(0.0, color=_COLOR_ZERO, lw=0.7, zorder=1)
                        ax.grid(axis="y", zorder=0)
                        if ci == 0:
                            ax.set_ylabel(yl)
                        if ri == 0:
                            _panel_title(ax, mode_titles.get(m, m), letter=chr(ord("a") + ci))
                        if ri == 0 and ci == 0 and ax.get_legend_handles_labels()[0]:
                            ax.legend(loc="best", fontsize=7.0, borderpad=0.3)
                        if ri == len(q_list) - 1 and sample_labels:
                            ax.set_xticks(np.arange(len(sample_labels)), sample_labels, rotation=35, ha="right", fontsize=7.0)
                            ax.set_xlabel("Time before delivery (0.5-h bins, furthest -> closest)")
                save(fig, "groups_ttd_by_class.png")

        # ------------------------------------------------------------------ 12. Time-to-delivery & contrasts (NEW)
        # Order bins furthest-from-delivery on the left to closest-to-delivery on the right
        # so time flows left -> right toward delivery (matching the rest of the eval pipeline).
        ttd_bins = _discover_ttd_bins(("groups.sg.",))
        ttd_rows = [by.get((f"groups.sg.{bn.replace(' ', '')}", "all")) for bn in ttd_bins]
        contrast_specs = [
            ("groups.sg.hie-healthy_bg", "HIE − Healthy (BG)", _CLASS_COLORS["hie"]),
            ("groups.sg.acidosis-healthy_bg", "Acidosis − Healthy (BG)", _CLASS_COLORS["acidosis"]),
            ("groups.sg.hie-acidosis", "HIE − Acidosis", _COLOR_PRIMARY),
            ("groups.sg.healthy_bg-healthy_no_bg", "Placebo: Healthy BG − no BG", _COLOR_NULL),
        ]
        contrast_entries = [(by.get((i, "contrast")), lbl, clr, None) for i, lbl, clr in contrast_specs]
        has_ttd = any(r is not None and np.isfinite(r["estimate"]) for r in ttd_rows)
        has_con = any(e[0] is not None and np.isfinite(e[0]["estimate"]) for e in contrast_entries)
        if has_ttd or has_con:
            ncols = int(has_ttd) + int(has_con)
            fig, axs = plt.subplots(1, ncols, figsize=(5.8 * ncols + 0.6, 3.8))
            ax_list = [axs] if ncols == 1 else list(axs)
            idx_ax = 0
            if has_ttd:
                ax = ax_list[idx_ax]
                idx_ax += 1
                keep_t = [(bn, r) for bn, r in zip(ttd_bins, ttd_rows) if r is not None and np.isfinite(r["estimate"])]
                xs = np.arange(len(keep_t))
                ys_t = [r["estimate"] for _, r in keep_t]
                ax.plot(xs, ys_t, color=_COLOR_PRIMARY, lw=1.8, zorder=3)
                for k, (_bn, r) in enumerate(keep_t):
                    ax.errorbar(k, r["estimate"], yerr=_yerr(r), fmt="o", color=_COLOR_PRIMARY,
                                ms=5.2, elinewidth=1.4, capsize=3.0, zorder=4)
                ax.axhline(0.0, color=_COLOR_ZERO, lw=0.7, zorder=1)
                ax.set_xticks(xs, [f"{bn}\n($n={r.get('n_guids', '?')}$)" for bn, r in keep_t], rotation=38, ha="right", fontsize=6.6)
                ax.set_ylabel("Specific gain (nats / cell)")
                ax.set_xlabel("Time before delivery (0.5-h bins)")
                ax.grid(axis="y", zorder=0)
                _panel_title(ax, "Specific gain vs. time to delivery", letter="a" if ncols == 2 else None)
            if has_con:
                ax = ax_list[idx_ax]
                draw_hforest(ax, contrast_entries, "Specific gain difference (nats / cell)", vlines=(0.0,), show_ref=False)
                _panel_title(ax, "Within-mode class contrasts", letter="b" if ncols == 2 else None)
            save(fig, "groups_ttd_contrasts.png")

        # ------------------------------------------------------------------ 13. IRF figures
        c_irf = curves.get(f"irf.open_by_channel.{hb}")
        if c_irf:
            fig, ax = plt.subplots(figsize=(6.4, 3.4))
            draw_curve(ax, c_irf, markers=True)
            ax.set_xlabel("IRF head channel index")
            ax.set_ylabel("Share of anchors with open gate")
            _panel_title(ax, "IRF gate-open share by channel", subtitle=f"{hb} block")
            save(fig, "irf_open_by_channel.png")

        plant_err = [by.get((f"irf.plant_err_{int(STEP_S * s)}s", hb)) for s in PLANT_STEPS]
        plant_op = [by.get((f"irf.plant_open_{int(STEP_S * s)}s", hb)) for s in PLANT_STEPS]
        if any(r is not None and np.isfinite(r["estimate"]) for r in plant_err):
            fig, axs = plt.subplots(1, 2, figsize=(9.0, 3.4))
            delays_s = [int(STEP_S * s) for s in PLANT_STEPS]
            for d_s, r_e, r_o in zip(delays_s, plant_err, plant_op):
                if r_e and np.isfinite(r_e["estimate"]):
                    axs[0].errorbar(d_s, r_e["estimate"], yerr=_yerr(r_e), fmt="o", color=_COLOR_PRIMARY,
                                    ms=5.2, elinewidth=1.4, capsize=3.0, zorder=4)
                if r_o and np.isfinite(r_o["estimate"]):
                    axs[1].errorbar(d_s, r_o["estimate"], yerr=_yerr(r_o), fmt="o", color=_COLOR_TEAL,
                                    ms=5.2, elinewidth=1.4, capsize=3.0, zorder=4)
            axs[0].axhline(0.0, color=_COLOR_ZERO, ls="--", lw=0.8)
            axs[0].set_xticks(delays_s)
            axs[0].set_xlim(min(delays_s) - 4, max(delays_s) + 4)
            axs[0].set_xlabel("Planted delay (s)")
            axs[0].set_ylabel("Delay error: read − planted (s)")
            axs[0].grid(axis="y", zorder=0)
            _panel_title(axs[0], "Planted-delay recovery error", letter="a", subtitle=f"{hb} block")
            axs[1].set_xticks(delays_s)
            axs[1].set_xlim(min(delays_s) - 4, max(delays_s) + 4)
            axs[1].set_ylim(-0.05, 1.05)
            axs[1].set_xlabel("Planted delay (s)")
            axs[1].set_ylabel("Gate-open share")
            axs[1].grid(axis="y", zorder=0)
            _panel_title(axs[1], "Gate sensitivity to planted response", letter="b", subtitle=f"{hb} block")
            save(fig, "irf_planted.png")

        # ------------------------------------------------------------------ 14. Raw peak-locked (fixed clipping!)
        if "raw.fhr.all" in curves:
            fig, axs = plt.subplots(2, 1, figsize=(6.6, 5.0), sharex=True)
            draw_curve(axs[0], curves["raw.fhr.all"], vline0=True)
            draw_curve(axs[1], curves["raw.ua.all"], vline0=True)
            axs[0].set_xlabel("")
            axs[0].set_ylabel("$\\Delta$FHR vs. median\n(bpm)")
            axs[1].set_xlabel("Time after contraction UA peak (s)")
            axs[1].set_ylabel("UA level\n(toco units)")
            _panel_title(axs[0], "Raw FHR around contraction UA peak", letter="a", subtitle="all recordings")
            _panel_title(axs[1], "Raw UA waveform", letter="b", subtitle="all recordings")
            nad_r, dep_r = by.get(("raw.nadir", "all")), by.get(("raw.depth", "all"))
            if nad_r and dep_r and np.isfinite(nad_r["estimate"]) and np.isfinite(dep_r["estimate"]):
                axs[0].plot(nad_r["estimate"], dep_r["estimate"], "o", color=_COLOR_CONTRAST, ms=5.5, zorder=5)
                axs[0].axvline(nad_r["estimate"], color=_COLOR_CONTRAST, ls=":", lw=0.9, zorder=2)
                axs[0].text(
                    0.98, 0.10, f"Nadir: {nad_r['estimate']:.1f} s ({dep_r['estimate']:.1f} bpm)",
                    transform=axs[0].transAxes, ha="right", va="bottom", fontsize=7.5, color=_COLOR_CONTRAST,
                    bbox={"boxstyle": "round,pad=0.3", "fc": "white", "ec": _COLOR_GRID},
                )
            save(fig, "raw_peak_locked.png", footer="Model-free raw traces (4-s step means) aligned to detected contraction peaks.", bottom=0.045)

        # ------------------------------------------------------------------ 14b. Raw nadir & depth by class and TTD
        raw_cls = [(c, by.get((f"raw.nadir.{c}", c)), by.get((f"raw.depth.{c}", c)))
                   for c in _CLASS_ORDER if _is_fin_row(by.get((f"raw.nadir.{c}", c))) or _is_fin_row(by.get((f"raw.depth.{c}", c)))]
        raw_ttd_bins = _discover_ttd_bins(("raw.nadir.", "raw.depth."))
        raw_ttd = [(bn, by.get((f"raw.nadir.{bn.replace(' ', '')}", bn.replace(" ", ""))),
                    by.get((f"raw.depth.{bn.replace(' ', '')}", bn.replace(" ", ""))))
                   for bn in raw_ttd_bins]
        raw_ttd = [item for item in raw_ttd if _is_fin_row(item[1]) or _is_fin_row(item[2])]
        if raw_cls or raw_ttd:
            ncols = int(bool(raw_cls)) + int(bool(raw_ttd))
            fig, axs = plt.subplots(2, ncols, figsize=(5.6 * ncols + 0.6, 5.8), squeeze=False)
            c_idx = 0
            if raw_cls:
                for ri, (metric_idx, yl, title, letter) in enumerate((
                    (0, "Nadir timing (s after UA peak)", "FHR nadir timing by clinical class", "a"),
                    (1, "Nadir depth (bpm vs. median)", "FHR nadir depth by clinical class", "c" if ncols == 2 else "b"),
                )):
                    ax = axs[ri, c_idx]
                    keep = [(c, item[metric_idx]) for c, *item in raw_cls if _is_fin_row(item[metric_idx])]
                    for k, (c, r) in enumerate(keep):
                        ax.errorbar(k, r["estimate"], yerr=_yerr(r), fmt="o", color=_CLASS_COLORS[c],
                                    ms=5.8, elinewidth=1.5, capsize=3.2, zorder=4)
                    ax.set_xticks(np.arange(len(keep)), [f"{_CLASS_LABELS[c]}\n($n={r.get('n_guids', '?')}$)" for c, r in keep])
                    ax.set_ylabel(yl)
                    ax.grid(axis="y", zorder=0)
                    _panel_title(ax, title, letter=letter)
                c_idx += 1
            if raw_ttd:
                for ri, (metric_idx, yl, title, letter) in enumerate((
                    (0, "Nadir timing (s after UA peak)", "FHR nadir timing vs. TTD", "b" if ncols == 2 else "a"),
                    (1, "Nadir depth (bpm vs. median)", "FHR nadir depth vs. TTD", "d" if ncols == 2 else "b"),
                )):
                    ax = axs[ri, c_idx]
                    keep = [(bn, x[1 + metric_idx]) for x in raw_ttd for bn in (x[0],) if _is_fin_row(x[1 + metric_idx])]
                    xs = np.arange(len(keep))
                    ax.plot(xs, [r["estimate"] for _, r in keep], color=_COLOR_PRIMARY, lw=1.7, zorder=3)
                    for k, (_bn, r) in enumerate(keep):
                        ax.errorbar(k, r["estimate"], yerr=_yerr(r), fmt="o", color=_COLOR_PRIMARY,
                                    ms=5.2, elinewidth=1.4, capsize=3.0, zorder=4)
                    ax.set_xticks(xs, [f"{bn}\n($n={r.get('n_guids', '?')}$)" for bn, r in keep], rotation=38, ha="right", fontsize=6.6)
                    ax.set_ylabel(yl)
                    ax.grid(axis="y", zorder=0)
                    _panel_title(ax, title, letter=letter)
            save(fig, "raw_class_ttd.png", footer="Model-free raw contraction-aligned FHR nadir timing and depth.", bottom=0.045)

        # ------------------------------------------------------------------ 15. Lag trajectory: decile heatmaps & class profiles
        dec_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.decile_heatmap.{g}" in curves]
        prof_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.prof_class.top_kl.{g}" in curves]
        if dec_grps or prof_grps:
            grps = dec_grps or prof_grps
            diff_grps = [g for g in _CLASS_ORDER if f"lag_traj.prof_diff.top_kl.{g}" in curves]
            n_bot = 3 if diff_grps else 2
            n_top = max(1, len(dec_grps))
            fig = plt.figure(figsize=(max(9.6, 3.0 * n_top), 6.6 if dec_grps else 3.8), layout="constrained")
            if dec_grps and prof_grps:
                gs = fig.add_gridspec(2, 1, height_ratios=[1.1, 1.0], hspace=0.40)
                top_gs = gs[0].subgridspec(1, n_top, wspace=0.22)
                bot_gs = gs[1].subgridspec(1, n_bot, wspace=0.28)
            elif dec_grps:
                top_gs = fig.add_gridspec(1, n_top, wspace=0.22)
                bot_gs = None
            else:
                top_gs = None
                bot_gs = fig.add_gridspec(1, n_bot, wspace=0.28)

            if top_gs is not None:
                im_last = None
                for ci, g in enumerate(dec_grps):
                    ax = fig.add_subplot(top_gs[0, ci])
                    p = curves[f"lag_traj.decile_heatmap.{g}"]
                    mat = _farr([v for row in p["kl_density"] for v in row]).reshape(len(p["deciles"]), len(p["lags_s"]))
                    masked = np.ma.masked_invalid(mat)
                    cmap = plt.get_cmap("viridis").with_extremes(bad="#F3F4F6")
                    lags = np.asarray(p["lags_s"], float)
                    im_last = ax.imshow(
                        masked, origin="lower", aspect="auto", cmap=cmap,
                        extent=[lags[0] - 0.5 * STEP_S, lags[-1] + 0.5 * STEP_S, 0.5, len(p["deciles"]) + 0.5],
                    )
                    ax.axhline(9.5, color="white", ls="--", lw=1.1, zorder=4)
                    ax.set_yticks([1, 3, 5, 7, 9, 10])
                    ax.set_xlabel("Lag (s)")
                    if ci == 0:
                        ax.set_ylabel("KL decile (10 = top)")
                    g_lbl = "All recordings" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    _panel_title(ax, f"{g_lbl} ($n={p.get('n_guids', '?')}$)", letter=chr(ord("a") + ci))
                if im_last is not None:
                    fig.colorbar(im_last, ax=fig.axes[-n_top:], fraction=0.018, pad=0.02, label="Normalised KL share")

            if bot_gs is not None:
                base_ord = n_top if top_gs is not None else 0
                ax0 = fig.add_subplot(bot_gs[0, 0])
                ax1 = fig.add_subplot(bot_gs[0, 1])
                for g in prof_grps:
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    for bs_nm, ls, lw, tag in (("top_kl", "-", 1.8, "top"), ("seg_top_kl", "--", 1.3, "seg_top"), ("rest_kl", ":", 1.1, "rest")):
                        c = curves.get(f"lag_traj.prof_class.{bs_nm}.{g}")
                        if not c:
                            continue
                        xv, yv = _farr(c["x"]), _farr(c["y"][0])
                        ax0.plot(xv, yv, ls=ls, lw=lw, color=clr, label=g_lbl if bs_nm == "top_kl" else None, zorder=3 if ls == "-" else 2)
                    for bs_nm, ls, lw in (("top_attn", "-", 1.8), ("seg_top_attn", "--", 1.3)):
                        c = curves.get(f"lag_traj.prof_class.{bs_nm}.{g}")
                        if not c:
                            continue
                        ax1.plot(_farr(c["x"]), _farr(c["y"][0]), ls=ls, lw=lw, color=clr, zorder=3 if ls == "-" else 2)
                for ax_p, yl, ttl, sh in (
                    (ax0, "Normalised KL density", "KL-by-lag profile (solid: top, dashed: seg_top, dotted: rest)", 0),
                    (ax1, "Attention density", "Attention lag profile (solid: top, dashed: seg_top)", 1),
                ):
                    ax_p.set_xlabel("Lag (s)")
                    ax_p.set_ylabel(yl)
                    ax_p.grid(axis="y", zorder=0)
                    _panel_title(ax_p, ttl, letter=chr(ord("a") + base_ord + sh))
                if ax0.get_legend_handles_labels()[0]:
                    ax0.legend(loc="best", fontsize=7.0, borderpad=0.3)
                if diff_grps:
                    ax2 = fig.add_subplot(bot_gs[0, 2])
                    ref_nm = curves[f"lag_traj.prof_diff.top_kl.{diff_grps[0]}"].get("ref", "ref")
                    for g in diff_grps:
                        c = curves[f"lag_traj.prof_diff.top_kl.{g}"]
                        xv, yv, lov, hiv = _farr(c["x"]), _farr(c["y"][0]), _farr(c["lo"][0]), _farr(c["hi"][0])
                        ax2.plot(xv, yv, lw=1.7, color=_CLASS_COLORS[g], label=_CLASS_LABELS[g].replace("\n", " "), zorder=3)
                        if np.isfinite(lov).any():
                            ax2.fill_between(xv, lov, hiv, color=_CLASS_COLORS[g], alpha=0.14, lw=0.0, zorder=2)
                    ax2.axhline(0.0, color=_COLOR_ZERO, lw=0.8, zorder=1)
                    ax2.set_xlabel("Lag (s)")
                    ax2.set_ylabel(f"Density delta vs {ref_nm}")
                    ax2.grid(axis="y", zorder=0)
                    _panel_title(ax2, f"Top-decile KL profile minus {ref_nm}", letter=chr(ord("a") + base_ord + 2))
                    if ax2.get_legend_handles_labels()[0]:
                        ax2.legend(loc="best", fontsize=7.0, borderpad=0.3)
            save(fig, "lag_traj_decile_profile.png")

        # ------------------------------------------------------------------ 16. Lag trajectory: 0.5-h TTD by mode and class
        traj_keys = [k for k in curves if k.startswith("lag_traj.ttd_mode.")]
        if traj_keys:
            modes = [m for m in ("no_cs", "cs") if any(k.startswith(f"lag_traj.ttd_mode.{m}.") for k in traj_keys)]
            if not modes:
                modes = ["all"]
            mode_titles = {"no_cs": "Vaginal delivery (no CS)", "cs": "Caesarean delivery (CS)", "all": "All recordings"}
            row_specs = [
                ("top_centroid_kl", "seg_top_centroid_kl", "KL centroid lag (s)", "KL centroid lag (solid: top, dashed: seg_top)"),
                ("top_median_kl", "rest_median_kl", "KL median lag (s)", "KL median lag (solid: top, dashed: rest)"),
                ("top_centroid_attn", "seg_top_centroid_attn", "Attention centroid lag (s)", "Attention centroid lag (solid: top, dashed: seg_top)"),
                ("top_frac", None, "Top-decile share", "Share of anchors in pooled top KL decile"),
            ]
            fig, axs = plt.subplots(len(row_specs), len(modes),
                                    figsize=(5.4 * len(modes) + 0.8, 2.35 * len(row_specs) + 1.0),
                                    sharex=True, sharey="row", squeeze=False)
            grps = [g for g in (*_CLASS_ORDER, "all") if any(f"lag_traj.ttd_mode.{m}.top_centroid_kl.{g}" in curves for m in modes)]
            sample_labels, sample_x = None, None
            for ri, (m_solid, m_dash, yl, ttl) in enumerate(row_specs):
                for ci, m in enumerate(modes):
                    ax = axs[ri, ci]
                    for g in grps:
                        clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                        g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                        c_s = curves.get(f"lag_traj.ttd_mode.{m}.{m_solid}.{g}")
                        if c_s:
                            xv, yv, lov, hiv = _farr(c_s["x"]), _farr(c_s["y"][0]), _farr(c_s["lo"][0]), _farr(c_s["hi"][0])
                            sample_x = xv
                            sample_labels = c_s.get("bin_labels") or sample_labels
                            ax.plot(xv, yv, "-o", ms=3.4, lw=1.7, color=clr,
                                    label=f"{g_lbl} ($n={c_s.get('n_guids', '?')}$)" if ri == 0 else None, zorder=3)
                            if (np.isfinite(lov) & np.isfinite(hiv)).any():
                                ax.fill_between(xv, lov, hiv, color=clr, alpha=0.14, lw=0.0, zorder=2)
                        if m_dash:
                            c_d = curves.get(f"lag_traj.ttd_mode.{m}.{m_dash}.{g}")
                            if c_d:
                                ax.plot(_farr(c_d["x"]), _farr(c_d["y"][0]), "--", lw=1.25, color=clr, alpha=0.85, zorder=2)
                    ax.grid(axis="y", zorder=0)
                    if ci == 0:
                        ax.set_ylabel(yl)
                    if ri == 0:
                        _panel_title(ax, mode_titles.get(m, m), letter=chr(ord("a") + ci))
                    elif ci == 0:
                        _panel_title(ax, ttl)
                    if ri == 0 and ci == 0 and ax.get_legend_handles_labels()[0]:
                        ax.legend(loc="best", fontsize=7.0, borderpad=0.3)
                    if ri == len(row_specs) - 1 and sample_x is not None and sample_labels:
                        ax.set_xticks(sample_x, sample_labels, rotation=35, ha="right", fontsize=6.8)
                        ax.set_xlabel("Time before delivery (0.5-h bins, furthest -> closest)")
            save(fig, "lag_traj_ttd_by_mode.png")

        # ------------------------------------------------------------------ 17. Lag trajectory: 2D Lag x TTD heatmaps
        dttd_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.dist_ttd.kl.{g}" in curves or f"lag_traj.dist_ttd.attn.{g}" in curves]
        if dttd_grps:
            srcs = [s for s in ("kl", "attn") if any(f"lag_traj.dist_ttd.{s}.{g}" in curves for g in dttd_grps)]
            fig, axs = plt.subplots(len(srcs), len(dttd_grps),
                                    figsize=(max(5.0, 3.6 * len(dttd_grps) + 1.0), 3.1 * len(srcs) + 0.9),
                                    sharex=True, sharey=True, squeeze=False, layout="constrained")
            src_titles = {"kl": "KL-by-lag density", "attn": "Attention lag density"}
            for ri, src in enumerate(srcs):
                im_row = None
                for ci, g in enumerate(dttd_grps):
                    ax = axs[ri, ci]
                    p = curves.get(f"lag_traj.dist_ttd.{src}.{g}")
                    if not p:
                        ax.axis("off")
                        continue
                    mat = _farr([v for row in p["density"] for v in row]).reshape(len(p["x_h"]), len(p["lags_s"])).T
                    masked = np.ma.masked_invalid(mat)
                    cmap = plt.get_cmap("magma").with_extremes(bad="#F3F4F6")
                    xv, lags, med = _farr(p["x_h"]), np.asarray(p["lags_s"], float), _farr(p["median_s"])
                    dx = 0.5 * (xv[1] - xv[0]) if len(xv) > 1 else 0.25
                    im_row = ax.imshow(
                        masked, origin="lower", aspect="auto", cmap=cmap,
                        extent=[xv[0] - dx, xv[-1] + dx, lags[0] - 0.5 * STEP_S, lags[-1] + 0.5 * STEP_S],
                    )
                    fin_m = np.isfinite(med)
                    if fin_m.any():
                        ax.plot(xv[fin_m], med[fin_m], "-o", color="white", lw=1.6, ms=3.5,
                                markeredgecolor=_COLOR_INK, markeredgewidth=0.6, label="Median lag", zorder=4)
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    _panel_title(ax, f"{g_lbl} ({src_titles[src]}, $n={p.get('n_guids', '?')}$)",
                                 letter=chr(ord("a") + ri * len(dttd_grps) + ci))
                    if ci == 0:
                        ax.set_ylabel("Lag (s)")
                    if ri == len(srcs) - 1:
                        ax.set_xticks(xv, p["bin_labels"], rotation=38, ha="right", fontsize=6.5)
                        ax.set_xlabel("Time before delivery (0.5-h bins)")
                    if ri == 0 and ci == 0 and fin_m.any():
                        ax.legend(loc="upper left", fontsize=7.0)
                if im_row is not None:
                    fig.colorbar(im_row, ax=axs[ri, :], fraction=0.02, pad=0.02, label="Normalised density")
            save(fig, "lag_traj_distribution_ttd.png")

        # ------------------------------------------------------------------ 18. Lag trajectory: class contrasts, distances & drift
        con_specs = [
            ("lag_traj.top_centroid_kl.hie-healthy_bg", "KL centroid: HIE − Healthy (BG)", _CLASS_COLORS["hie"]),
            ("lag_traj.top_centroid_kl.acidosis-healthy_bg", "KL centroid: Acidosis − Healthy (BG)", _CLASS_COLORS["acidosis"]),
            ("lag_traj.top_centroid_kl.hie-acidosis", "KL centroid: HIE − Acidosis", _COLOR_PRIMARY),
            ("lag_traj.top_centroid_kl.healthy_bg-healthy_no_bg", "KL centroid placebo: BG − no BG", _COLOR_NULL),
            ("lag_traj.seg_top_centroid_kl.hie-healthy_bg", "Seg-top KL centroid: HIE − Healthy (BG)", _CLASS_COLORS["hie"]),
            ("lag_traj.top_centroid_kl.0_1h.hie-healthy_bg", "0–1h KL centroid: HIE − Healthy (BG)", _COLOR_CONTRAST),
            ("lag_traj.top_centroid_kl.0_1h.acidosis-healthy_bg", "0–1h KL centroid: Acidosis − Healthy (BG)", _CLASS_COLORS["acidosis"]),
            ("lag_traj.top_median_kl.0_1h.hie-healthy_bg", "0–1h KL median: HIE − Healthy (BG)", _COLOR_TEAL),
        ]
        con_entries = [(by.get((sid, "contrast")), lbl, clr, None) for sid, lbl, clr in con_specs]
        has_con = any(_is_fin_row(e[0]) for e in con_entries)
        drift_rows = [(c, by.get((f"lag_traj.top_drift_centroid_kl.{c}", c)))
                      for c in _CLASS_ORDER if _is_fin_row(by.get((f"lag_traj.top_drift_centroid_kl.{c}", c)))]
        dist_pairs = [
            ("hie-healthy_bg", "HIE vs. Healthy (BG)", _CLASS_COLORS["hie"]),
            ("acidosis-healthy_bg", "Acidosis vs. Healthy (BG)", _CLASS_COLORS["acidosis"]),
            ("hie-acidosis", "HIE vs. Acidosis", _COLOR_PRIMARY),
            ("healthy_bg-healthy_no_bg", "Placebo: BG vs. no BG", _COLOR_NULL),
        ]
        present_dist = [(p_key, lbl, clr, curves[f"lag_traj.dist_between.kl.{p_key}"])
                        for p_key, lbl, clr in dist_pairs if f"lag_traj.dist_between.kl.{p_key}" in curves]
        if has_con or drift_rows or present_dist:
            fig, axs = plt.subplots(2, 2, figsize=(11.2, 6.8))
            ax_con, ax_drift, ax_w, ax_js = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
            if has_con:
                draw_hforest(ax_con, con_entries, "Lag difference (s)", vlines=(0.0,), show_ref=False)
                _panel_title(ax_con, "Within-mode class contrasts (top decile)", letter="a")
            else:
                ax_con.axis("off")
            if drift_rows:
                for k, (c, r) in enumerate(drift_rows):
                    ax_drift.errorbar(k, r["estimate"], yerr=_yerr(r), fmt="o", color=_CLASS_COLORS[c],
                                      ms=5.8, elinewidth=1.5, capsize=3.2, zorder=4)
                ax_drift.axhline(0.0, color=_COLOR_ZERO, lw=0.8, ls="--")
                ax_drift.set_xticks(np.arange(len(drift_rows)),
                                    [f"{_CLASS_LABELS[c]}\n($n={r.get('n_guids', '?')}$)" for c, r in drift_rows])
                ax_drift.set_ylabel("Forward slope (s / h)")
                ax_drift.grid(axis="y", zorder=0)
                _panel_title(ax_drift, "Within-recording lag drift toward delivery", letter="b")
            else:
                ax_drift.axis("off")
            if present_dist:
                for _pk, lbl, clr, payload in present_dist:
                    xv = _farr(payload["x_h"])
                    ax_w.plot(xv, _farr(payload["wasserstein_s"]), "-o", ms=3.4, lw=1.7, color=clr, label=lbl, zorder=3)
                    ax_js.plot(xv, _farr(payload["jensen_shannon"]), "-o", ms=3.4, lw=1.7, color=clr, label=lbl, zorder=3)
                bin_lbls = present_dist[0][3]["bin_labels"]
                xv0 = _farr(present_dist[0][3]["x_h"])
                ax_w.set_xticks(xv0, bin_lbls, rotation=38, ha="right", fontsize=6.5)
                ax_js.set_xticks(xv0, bin_lbls, rotation=38, ha="right", fontsize=6.5)
                ax_w.set_ylabel("1-Wasserstein distance (s)")
                ax_js.set_ylabel("Jensen-Shannon distance")
                ax_w.set_xlabel("Time before delivery (0.5-h bins)")
                ax_js.set_xlabel("Time before delivery (0.5-h bins)")
                ax_w.grid(axis="y", zorder=0)
                ax_js.grid(axis="y", zorder=0)
                _panel_title(ax_w, "Between-class lag shift (1-Wasserstein)", letter="c")
                _panel_title(ax_js, "Between-class distribution separation (JS)", letter="d")
                ax_w.legend(loc="best", fontsize=7.0, borderpad=0.3)
            else:
                ax_w.axis("off")
                ax_js.axis("off")
            save(fig, "lag_traj_class_contrasts.png")

        # ------------------------------------------------------------------ 19. Lag trajectory: per-head lag profiles
        head_keys = [k for k in curves if k.startswith("lag_traj.heads.top.")]
        if head_keys:
            head_ids = sorted({k.split(".")[3] for k in head_keys}, key=lambda s: int(s[1:]))
            grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.heads.top.{head_ids[0]}.{g}" in curves]
            ref_g = "healthy_bg" if "healthy_bg" in grps else ("healthy_no_bg" if "healthy_no_bg" in grps else None)
            fig, axs = plt.subplots(2, len(head_ids), figsize=(3.2 * len(head_ids) + 0.8, 5.2), sharex=True, squeeze=False)
            for ci, hid in enumerate(head_ids):
                ax_top, ax_bot = axs[0, ci], axs[1, ci]
                for g in grps:
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    ct = curves.get(f"lag_traj.heads.top.{hid}.{g}")
                    ca = curves.get(f"lag_traj.heads.all.{hid}.{g}")
                    if ct:
                        ax_top.plot(_farr(ct["x"]), _farr(ct["y"][0]), "-", lw=1.7, color=clr, label=g_lbl if ci == 0 else None, zorder=3)
                    if ca:
                        ax_top.plot(_farr(ca["x"]), _farr(ca["y"][0]), "--", lw=1.2, color=clr, alpha=0.8, zorder=2)
                    if ref_g and g != ref_g and ct and f"lag_traj.heads.top.{hid}.{ref_g}" in curves:
                        cref = curves[f"lag_traj.heads.top.{hid}.{ref_g}"]
                        ax_bot.plot(_farr(ct["x"]), _farr(ct["y"][0]) - _farr(cref["y"][0]), "-", lw=1.6, color=clr, label=g_lbl if ci == 0 else None, zorder=3)
                    elif len(grps) == 1 and ct and ca:
                        ax_bot.plot(_farr(ct["x"]), _farr(ct["y"][0]) - _farr(ca["y"][0]), "-", lw=1.6, color=_COLOR_CONTRAST, label="top − all" if ci == 0 else None, zorder=3)
                ax_bot.axhline(0.0, color=_COLOR_ZERO, lw=0.8)
                ax_top.grid(axis="y", zorder=0)
                ax_bot.grid(axis="y", zorder=0)
                _panel_title(ax_top, f"Head {hid[1:]} (solid: top, dashed: all)", letter=chr(ord("a") + ci))
                _panel_title(ax_bot, f"Head {hid[1:]}: " + (f"delta vs {ref_g}" if ref_g and len(grps) > 1 else "top minus all"))
                ax_bot.set_xlabel("Lag (s)")
                if ci == 0:
                    ax_top.set_ylabel("Attention density")
                    ax_bot.set_ylabel("Density difference")
                    if ax_top.get_legend_handles_labels()[0]:
                        ax_top.legend(loc="best", fontsize=7.0)
                    if ax_bot.get_legend_handles_labels()[0]:
                        ax_bot.legend(loc="best", fontsize=7.0)
            save(fig, "lag_traj_heads.png")

        # ------------------------------------------------------------------ 20. Lag trajectory: KLD-scaled lag profiles & TTD heatmaps
        ks_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.kld_scaled_prof.top.{g}" in curves]
        ks_ttd_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.kld_scaled_ttd.top.{g}" in curves]
        if ks_grps or ks_ttd_grps:
            n_top = 3
            n_bot = max(1, len(ks_ttd_grps))
            has_bot = bool(ks_ttd_grps)
            fig = plt.figure(figsize=(max(10.2, 3.1 * max(n_top, n_bot)), 6.6 if has_bot else 3.6), layout="constrained")
            if ks_grps and has_bot:
                gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.40)
                top_gs = gs[0].subgridspec(1, n_top, wspace=0.28)
                bot_gs = gs[1].subgridspec(1, n_bot, wspace=0.22)
            elif ks_grps:
                top_gs = fig.add_gridspec(1, n_top, wspace=0.28)
                bot_gs = None
            else:
                top_gs = None
                bot_gs = fig.add_gridspec(1, n_bot, wspace=0.22)

            if top_gs is not None:
                ax_a = fig.add_subplot(top_gs[0, 0])
                ax_b = fig.add_subplot(top_gs[0, 1])
                ax_c = fig.add_subplot(top_gs[0, 2])
                for g in ks_grps:
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    p = curves[f"lag_traj.kld_scaled_prof.top.{g}"]
                    xv, yv, lov, hiv = _farr(p["x"]), _farr(p["y"][0]), _farr(p["lo"][0]), _farr(p["hi"][0])
                    ax_a.plot(xv, yv, lw=1.7, color=clr, label=f"{g_lbl} ($n={p.get('n_guids', '?')}$)", zorder=3)
                    if (np.isfinite(lov) & np.isfinite(hiv)).any():
                        ax_a.fill_between(xv, lov, hiv, color=clr, alpha=0.14, lw=0.0, zorder=2)
                ax_a.axhline(0.0, color=_COLOR_ZERO, lw=0.7)
                ax_a.set_xlabel("Lag (s)")
                ax_a.set_ylabel("KLD-scaled lag (nats / anchor)")
                ax_a.grid(axis="y", zorder=0)
                _panel_title(ax_a, "Top 90–100% KLD by lag", letter="a")
                if ax_a.get_legend_handles_labels()[0]:
                    ax_a.legend(loc="best", fontsize=6.6, borderpad=0.3)

                ref_b = "hie" if f"lag_traj.kld_scaled_prof.top.hie" in curves else ks_grps[0]
                ref_b_lbl = "All" if ref_b == "all" else _CLASS_LABELS[ref_b].replace("\n", " ")
                for reg, lbl, clr, ls in (
                    ("top", "Top 90–100% (>= Q90)", _COLOR_CONTRAST, "-"),
                    ("seg_top", "Seg top 10%", _COLOR_PRIMARY, "-."),
                    ("all", "All clean anchors", _COLOR_TEAL, ":"),
                    ("rest", "Rest 0–90% (< Q90)", _COLOR_NULL, "--"),
                ):
                    pk = f"lag_traj.kld_scaled_prof.{reg}.{ref_b}"
                    if pk not in curves:
                        continue
                    p = curves[pk]
                    xv, yv = _farr(p["x"]), _farr(p["y"][0])
                    ax_b.plot(xv, yv, ls=ls, lw=1.7, color=clr, label=lbl, zorder=3)
                ax_b.axhline(0.0, color=_COLOR_ZERO, lw=0.7)
                ax_b.set_xlabel("Lag (s)")
                ax_b.set_ylabel("KLD-scaled lag (nats / anchor)")
                ax_b.grid(axis="y", zorder=0)
                _panel_title(ax_b, f"Top vs. rest 0–90% ({ref_b_lbl})", letter="b")
                if ax_b.get_legend_handles_labels()[0]:
                    ax_b.legend(loc="best", fontsize=6.6, borderpad=0.3)

                band_specs = (
                    ("immediate", "0–20 s", _COLOR_NULL),
                    ("short", "20–60 s", _COLOR_PRIMARY),
                    ("mid", "60–120 s", _COLOR_TEAL),
                    ("long", "> 120 s", _COLOR_REF),
                )
                xs_c = np.arange(len(ks_grps))
                bottom_c = np.zeros(len(ks_grps), dtype=float)
                drawn_c = False
                for bn, blbl, bclr in band_specs:
                    vals = []
                    for g in ks_grps:
                        rb = by.get((f"lag_traj.top_band_{bn}_nats", g))
                        vals.append(float(rb["estimate"]) if _is_fin_row(rb) else 0.0)
                    arr_v = np.asarray(vals, dtype=float)
                    if np.any(arr_v > 0.0):
                        drawn_c = True
                    ax_c.bar(xs_c, arr_v, bottom=bottom_c, color=bclr, width=0.58, label=blbl, zorder=3)
                    bottom_c += arr_v
                if drawn_c:
                    ax_c.set_xticks(xs_c, ["All" if g == "all" else _CLASS_LABELS[g] for g in ks_grps])
                    ax_c.set_ylabel("Top 90–100% KLD (nats / anchor)")
                    ax_c.grid(axis="y", zorder=0)
                    _panel_title(ax_c, "KLD-scaled lag-band budget", letter="c")
                    ax_c.legend(loc="best", fontsize=6.5, ncol=2, borderpad=0.25)
                else:
                    ax_c.axis("off")

            if bot_gs is not None:
                all_mats = []
                for g in ks_ttd_grps:
                    p = curves[f"lag_traj.kld_scaled_ttd.top.{g}"]
                    m_g = _farr([v for row in p["density_nats"] for v in row]).reshape(len(p["x_h"]), len(p["lags_s"])).T
                    all_mats.append(m_g)
                flat_fin = np.concatenate([m[np.isfinite(m)] for m in all_mats]) if all_mats else np.array([], float)
                vmax_k = max(1e-6, float(np.nanpercentile(flat_fin, 98))) if flat_fin.size else 1.0
                im_last = None
                for ci, (g, mat) in enumerate(zip(ks_ttd_grps, all_mats)):
                    ax = fig.add_subplot(bot_gs[0, ci])
                    p = curves[f"lag_traj.kld_scaled_ttd.top.{g}"]
                    masked = np.ma.masked_invalid(mat)
                    cmap = plt.get_cmap("magma").with_extremes(bad="#F3F4F6")
                    xv, lags, med = _farr(p["x_h"]), np.asarray(p["lags_s"], float), _farr(p["median_s"])
                    dx = 0.5 * (xv[1] - xv[0]) if len(xv) > 1 else 0.25
                    im_last = ax.imshow(
                        masked, origin="lower", aspect="auto", cmap=cmap, vmin=0.0, vmax=vmax_k,
                        extent=[xv[0] - dx, xv[-1] + dx, lags[0] - 0.5 * STEP_S, lags[-1] + 0.5 * STEP_S],
                    )
                    fin_m = np.isfinite(med)
                    if fin_m.any():
                        ax.plot(xv[fin_m], med[fin_m], "-o", color="white", lw=1.5, ms=3.2,
                                markeredgecolor=_COLOR_INK, markeredgewidth=0.6, label="Median lag", zorder=4)
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    _panel_title(ax, f"{g_lbl} ($n={p.get('n_guids', '?')}$)",
                                 letter=chr(ord("d") + ci) if top_gs is not None else chr(ord("a") + ci))
                    if ci == 0:
                        ax.set_ylabel("Lag (s)")
                    ax.set_xticks(xv, p["bin_labels"], rotation=38, ha="right", fontsize=6.4)
                    ax.set_xlabel("Time before delivery (0.5-h bins)")
                    if ci == 0 and fin_m.any():
                        ax.legend(loc="upper left", fontsize=6.6)
                if im_last is not None:
                    fig.colorbar(im_last, ax=fig.axes[-n_bot:], fraction=0.018, pad=0.02, label="KLD-scaled lag (nats / anchor)")
            save(fig, "lag_traj_kld_scaled.png")

        # ------------------------------------------------------------------ 21. Lag trajectory: top 90-100% vs rest 0-90% feature dashboard
        feat_grps = [c for c in _CLASS_ORDER if f"lag_traj.features_by_mode.all.top_peak_kl.{c}" in curves]
        if not feat_grps and "lag_traj.features_by_mode.all.top_peak_kl.all" in curves:
            feat_grps = ["all"]
        if feat_grps:
            def _fpay(mode_n, mid, g):
                return curves.get(f"lag_traj.features_by_mode.{mode_n}.{mid}.{g}")

            def _plot_fpts(ax, mid, xs_base, *, offset=0.0, hollow=False, marker_ov=None, label_once=None, by_mode=True):
                modes_use = [("no_cs", "o", -0.10), ("cs", "^", 0.10)] if (by_mode and len(feat_grps) > 1 and any(_fpay("no_cs", mid, g) or _fpay("cs", mid, g) for g in feat_grps)) else [("all", "o", 0.0)]
                used = False
                for g_i, g in enumerate(feat_grps):
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    for mn, def_mk, m_off in modes_use:
                        p = _fpay(mn, mid, g)
                        if not p or p.get("estimate") is None or not np.isfinite(p["estimate"]):
                            continue
                        mk = marker_ov or def_mk
                        est = float(p["estimate"])
                        ci = p.get("ci95")
                        yerr = [[max(0.0, est - float(ci[0]))], [max(0.0, float(ci[1]) - est)]] if ci and np.isfinite(ci[0]) and np.isfinite(ci[1]) else None
                        lbl = label_once if (label_once and not used) else None
                        used = True
                        ax.errorbar(
                            xs_base[g_i] + offset + m_off, est, yerr=yerr, fmt=mk,
                            ms=5.2, elinewidth=1.2, capsize=2.4, zorder=4,
                            color=clr, mfc="white" if hollow else clr, mec=clr, mew=1.2, label=lbl,
                        )

            fig, axs = plt.subplots(2, 3, figsize=(12.2, 6.8))
            xs_f = np.arange(len(feat_grps), dtype=float)
            xlabels_f = ["All" if g == "all" else _CLASS_LABELS[g] for g in feat_grps]

            # (a) Modal peak vs anchor argmax (top vs rest)
            ax = axs[0, 0]
            _plot_fpts(ax, "top_peak_kl", xs_f, offset=-0.12, hollow=False, label_once="Top 90–100% modal peak")
            _plot_fpts(ax, "rest_peak_kl", xs_f, offset=0.12, hollow=True, label_once="Rest 0–90% modal peak")
            _plot_fpts(ax, "top_anchor_argmax_s", xs_f, offset=0.0, hollow=False, marker_ov="s", label_once="Top mean anchor argmax", by_mode=False)
            ax.set_xticks(xs_f, xlabels_f)
            ax.set_ylabel("Lag (s)")
            ax.grid(axis="y", zorder=0)
            _panel_title(ax, "Modal peak & anchor argmax lag (○ no_cs, △ cs)", letter="a")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", fontsize=6.4, borderpad=0.25)

            # (b) Quartile span & Q90 tail reach
            ax = axs[0, 1]
            for g_i, g in enumerate(feat_grps):
                clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                p25, p50, p75, p90 = (_fpay("all", mid, g) for mid in ("top_q25_kl", "top_median_kl", "top_q75_kl", "top_q90_kl"))
                if p25 and p75 and p25.get("estimate") is not None and p75.get("estimate") is not None:
                    ax.vlines(xs_f[g_i], float(p25["estimate"]), float(p75["estimate"]), color=clr, lw=5.0, alpha=0.45,
                              label="Top Q25–Q75 IQR" if g_i == 0 else None, zorder=2)
                if p50 and p50.get("estimate") is not None:
                    ax.plot(xs_f[g_i], float(p50["estimate"]), "_", color=clr, ms=12, mew=2.0,
                            label="Top Q50 median" if g_i == 0 else None, zorder=4)
                if p90 and p90.get("estimate") is not None:
                    ax.plot(xs_f[g_i], float(p90["estimate"]), "D", color=clr, ms=5.4,
                            label="Top Q90 tail reach" if g_i == 0 else None, zorder=5)
            ax.set_xticks(xs_f, xlabels_f)
            ax.set_ylabel("Lag (s)")
            ax.grid(axis="y", zorder=0)
            _panel_title(ax, "Top 90–100% quartile span & Q90 tail", letter="b")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", fontsize=6.5, borderpad=0.25)

            # (c) Spread SD & effective support
            ax = axs[0, 2]
            _plot_fpts(ax, "top_spread_kl", xs_f, offset=-0.12, hollow=False, label_once="Top SD spread", by_mode=False)
            _plot_fpts(ax, "top_eff_support_kl", xs_f, offset=0.06, hollow=False, marker_ov="s", label_once="Top exp(H)*4s", by_mode=False)
            _plot_fpts(ax, "rest_eff_support_kl", xs_f, offset=0.18, hollow=True, marker_ov="s", label_once="Rest exp(H)*4s", by_mode=False)
            ax.set_xticks(xs_f, xlabels_f)
            ax.set_ylabel("Width (s)")
            ax.grid(axis="y", zorder=0)
            _panel_title(ax, "Dispersion & effective lag support", letter="c")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", fontsize=6.5, borderpad=0.25)

            # (d) Peak FWHM & skewness
            ax = axs[1, 0]
            fw_vals = [float(_fpay("all", "top_peak_fwhm_kl", g)["estimate"]) if _fpay("all", "top_peak_fwhm_kl", g) and _fpay("all", "top_peak_fwhm_kl", g).get("estimate") is not None else np.nan for g in feat_grps]
            sk_vals = [float(_fpay("all", "top_skewness_kl", g)["estimate"]) if _fpay("all", "top_skewness_kl", g) and _fpay("all", "top_skewness_kl", g).get("estimate") is not None else np.nan for g in feat_grps]
            b_h = ax.bar(xs_f - 0.16, np.nan_to_num(fw_vals, nan=0.0), width=0.32,
                         color=[_COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g] for g in feat_grps], alpha=0.80, label="Peak FWHM (s)", zorder=3)
            ax.set_xticks(xs_f, xlabels_f)
            ax.set_ylabel("Peak FWHM (s)")
            ax.grid(axis="y", zorder=0)
            ax_sk = ax.twinx()
            ax_sk.spines["top"].set_visible(False)
            ax_sk.plot(xs_f + 0.16, sk_vals, "D--", color=_COLOR_INK, ms=5.0, lw=1.2, label="Skewness (right axis)", zorder=5)
            ax_sk.axhline(0.0, color=_COLOR_ZERO, ls=":", lw=0.8)
            ax_sk.set_ylabel("Skewness")
            _panel_title(ax, "Peak FWHM sharpness & right-tail skew", letter="d")
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax_sk.get_legend_handles_labels()
            if h1 or h2:
                ax.legend(h1 + h2, l1 + l2, loc="best", fontsize=6.4, borderpad=0.25)

            # (e) Lag-band shares: top 90-100% vs rest 0-90%
            ax = axs[1, 1]
            band_sh_specs = (
                ("immediate", "0–20 s", _COLOR_NULL),
                ("short", "20–60 s", _COLOR_PRIMARY),
                ("mid", "60–120 s", _COLOR_TEAL),
                ("long", "> 120 s", _COLOR_REF),
            )
            bot_top = np.zeros(len(feat_grps), dtype=float)
            bot_rest = np.zeros(len(feat_grps), dtype=float)
            for bn, blbl, bclr in band_sh_specs:
                vt = np.array([float(_fpay("all", f"top_band_{bn}_share", g)["estimate"]) if _fpay("all", f"top_band_{bn}_share", g) and _fpay("all", f"top_band_{bn}_share", g).get("estimate") is not None else 0.0 for g in feat_grps])
                vr = np.array([float(_fpay("all", f"rest_band_{bn}_share", g)["estimate"]) if _fpay("all", f"rest_band_{bn}_share", g) and _fpay("all", f"rest_band_{bn}_share", g).get("estimate") is not None else 0.0 for g in feat_grps])
                ax.bar(xs_f - 0.17, vt, bottom=bot_top, width=0.32, color=bclr, label=blbl, zorder=3)
                ax.bar(xs_f + 0.17, vr, bottom=bot_rest, width=0.32, color=bclr, alpha=0.45, hatch="//", edgecolor=_COLOR_INK, lw=0.4, zorder=3)
                bot_top += vt
                bot_rest += vr
            ax.set_xticks(xs_f, xlabels_f)
            ax.set_ylim(0.0, 1.08)
            ax.set_ylabel("Normalised KL mass share")
            ax.grid(axis="y", zorder=0)
            _panel_title(ax, "Band shares: Top 90–100% (L) vs Rest 0–90% (R)", letter="e")
            ax.legend(loc="upper right", fontsize=6.3, ncol=2, borderpad=0.25)

            # (f) KLD intensity top vs rest + top share of total KLD
            ax = axs[1, 2]
            _plot_fpts(ax, "top_total_nats", xs_f, offset=-0.12, hollow=False, label_once="Top 90–100% (nats/anchor)", by_mode=False)
            _plot_fpts(ax, "rest_total_nats", xs_f, offset=0.12, hollow=True, label_once="Rest 0–90% (nats/anchor)", by_mode=False)
            for g_i, g in enumerate(feat_grps):
                pt = _fpay("all", "top_total_nats", g)
                ps = _fpay("all", "top_kld_share_of_total", g)
                if pt and pt.get("estimate") is not None and ps and ps.get("estimate") is not None:
                    ax.text(xs_f[g_i], float(pt["estimate"]), f" {100.0 * float(ps['estimate']):.0f}%",
                            fontsize=6.5, color=_COLOR_INK, va="bottom", ha="center")
            ax.set_xticks(xs_f, xlabels_f)
            ax.set_ylabel("Mean KLD (nats / anchor)")
            ax.grid(axis="y", zorder=0)
            _panel_title(ax, "KLD intensity (Top % of total KLD noted)", letter="f")
            if ax.get_legend_handles_labels()[0]:
                ax.legend(loc="best", fontsize=6.4, borderpad=0.25)

            save(fig, "lag_traj_features_by_class.png")

        # ------------------------------------------------------------------ 22. Lag trajectory: multi-feature 30-min TTD trajectories
        fttd_modes = [m for m in ("no_cs", "cs") if any(k.startswith(f"lag_traj.ttd_mode.{m}.top_total_nats.") for k in curves)]
        if not fttd_modes and any(k.startswith("lag_traj.ttd_mode.all.top_total_nats.") for k in curves):
            fttd_modes = ["all"]
        if fttd_modes:
            mode_titles = {"no_cs": "Vaginal delivery (no CS)", "cs": "Caesarean delivery (CS)", "all": "All recordings"}
            fttd_rows = [
                ("top_total_nats", "all_total_nats", "KLD (nats / anchor)", "KLD-scaled lag total (solid: top, dashed: all)"),
                ("top_peak_kl", "top_q90_kl", "Lag (s)", "Modal peak lag (solid) & Q90 tail reach (dashed)"),
                ("top_spread_kl", "top_eff_support_kl", "Width (s)", "Spread SD (solid) & effective support (dashed)"),
                ("top_band_physio_share", "top_band_immediate_share", "Share", "20–120 s share (solid) & 0–20 s share (dashed)"),
                ("top_band_short_nats", "top_band_mid_nats", "Band KLD (nats)", "KLD-scaled band nats (solid: 20–60 s, dashed: 60–120 s)"),
            ]
            fig, axs = plt.subplots(len(fttd_rows), len(fttd_modes),
                                    figsize=(5.6 * len(fttd_modes) + 0.8, 2.2 * len(fttd_rows) + 1.0),
                                    sharex=True, sharey="row", squeeze=False)
            grps = [g for g in (*_CLASS_ORDER, "all") if any(f"lag_traj.ttd_mode.{m}.top_total_nats.{g}" in curves for m in fttd_modes)]
            s_lbls, s_x = None, None
            for ri, (m_sol, m_dash, yl, ttl) in enumerate(fttd_rows):
                for ci, m in enumerate(fttd_modes):
                    ax = axs[ri, ci]
                    for g in grps:
                        clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                        g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                        c_s = curves.get(f"lag_traj.ttd_mode.{m}.{m_sol}.{g}")
                        if c_s:
                            xv, yv, lov, hiv = _farr(c_s["x"]), _farr(c_s["y"][0]), _farr(c_s["lo"][0]), _farr(c_s["hi"][0])
                            s_x = xv
                            s_lbls = c_s.get("bin_labels") or s_lbls
                            ax.plot(xv, yv, "-o", ms=3.2, lw=1.6, color=clr,
                                    label=f"{g_lbl} ($n={c_s.get('n_guids', '?')}$)" if ri == 0 else None, zorder=3)
                            if (np.isfinite(lov) & np.isfinite(hiv)).any():
                                ax.fill_between(xv, lov, hiv, color=clr, alpha=0.13, lw=0.0, zorder=2)
                        if m_dash:
                            c_d = curves.get(f"lag_traj.ttd_mode.{m}.{m_dash}.{g}")
                            if c_d:
                                ax.plot(_farr(c_d["x"]), _farr(c_d["y"][0]), "--", lw=1.2, color=clr, alpha=0.85, zorder=2)
                    ax.grid(axis="y", zorder=0)
                    if ci == 0:
                        ax.set_ylabel(yl)
                    if ri == 0:
                        _panel_title(ax, mode_titles.get(m, m), letter=chr(ord("a") + ci))
                    elif ci == 0:
                        _panel_title(ax, ttl)
                    if ri == 0 and ci == 0 and ax.get_legend_handles_labels()[0]:
                        ax.legend(loc="best", fontsize=6.6, borderpad=0.25)
                    if ri == len(fttd_rows) - 1 and s_x is not None and s_lbls:
                        ax.set_xticks(s_x, s_lbls, rotation=36, ha="right", fontsize=6.6)
                        ax.set_xlabel("Time before delivery (0.5-h bins, furthest -> closest)")
            save(fig, "lag_traj_features_ttd.png")

        # ------------------------------------------------------------------ 23. Lag trajectory: anchor argmax histograms & per-head KLD-scaled lag
        arg_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.argmax_hist.top.{g}" in curves]
        hk_keys = [k for k in curves if k.startswith("lag_traj.heads_kld.top.")]
        if arg_grps or hk_keys:
            hk_ids = sorted({k.split(".")[3] for k in hk_keys}, key=lambda s: int(s[1:])) if hk_keys else []
            n_top = 3 if arg_grps else 0
            n_bot = len(hk_ids)
            fig = plt.figure(
                figsize=(max(10.0, 3.2 * max(n_top, n_bot)), 6.6 if (arg_grps and hk_ids) else 3.6),
                layout="constrained",
            )
            if arg_grps and hk_ids:
                gs = fig.add_gridspec(2, 1, height_ratios=[1.05, 1.0], hspace=0.40)
                top_gs = gs[0].subgridspec(1, 3, wspace=0.28)
                bot_gs = gs[1].subgridspec(1, n_bot, wspace=0.24)
            elif arg_grps:
                top_gs = fig.add_gridspec(1, 3, wspace=0.28)
                bot_gs = None
            else:
                top_gs = None
                bot_gs = fig.add_gridspec(1, n_bot, wspace=0.24)

            if top_gs is not None:
                ax_ah = fig.add_subplot(top_gs[0, 0])
                for g in arg_grps:
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    pt = curves[f"lag_traj.argmax_hist.top.{g}"]
                    ax_ah.plot(_farr(pt["x"]), _farr(pt["y"][0]), lw=1.7, color=clr, label=g_lbl, zorder=3)
                    pr = curves.get(f"lag_traj.argmax_hist.rest.{g}")
                    if pr:
                        ax_ah.plot(_farr(pr["x"]), _farr(pr["y"][0]), "--", lw=1.1, color=clr, alpha=0.65, zorder=2)
                ax_ah.set_xlabel("Lag (s)")
                ax_ah.set_ylabel("Anchor peak share")
                ax_ah.grid(axis="y", zorder=0)
                _panel_title(ax_ah, "Anchor argmax lag (solid: top, dashed: rest)", letter="a")
                if ax_ah.get_legend_handles_labels()[0]:
                    ax_ah.legend(loc="best", fontsize=6.5, borderpad=0.25)

                ax_at = fig.add_subplot(top_gs[0, 1])
                drawn_at = False
                m_use = "no_cs" if any(f"lag_traj.ttd_mode.no_cs.top_anchor_nonzero_frac.{g}" in curves for g in arg_grps) else "all"
                for g in arg_grps:
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    cnz = curves.get(f"lag_traj.ttd_mode.{m_use}.top_anchor_nonzero_frac.{g}") or curves.get(f"lag_traj.ttd_mode.all.top_anchor_nonzero_frac.{g}")
                    cph = curves.get(f"lag_traj.ttd_mode.{m_use}.top_anchor_physio_frac.{g}") or curves.get(f"lag_traj.ttd_mode.all.top_anchor_physio_frac.{g}")
                    if cnz:
                        drawn_at = True
                        xv = _farr(cnz["x"])
                        ax_at.plot(xv, _farr(cnz["y"][0]), "-o", ms=3.0, lw=1.6, color=clr, label=f"{g_lbl} (>0s)", zorder=3)
                        ax_at.set_xticks(xv, cnz["bin_labels"], rotation=38, ha="right", fontsize=6.2)
                    if cph:
                        ax_at.plot(_farr(cph["x"]), _farr(cph["y"][0]), "--", lw=1.2, color=clr, alpha=0.85, zorder=2)
                if drawn_at:
                    ax_at.set_ylim(-0.02, 1.05)
                    ax_at.set_ylabel("Share of top anchors")
                    ax_at.set_xlabel("Time before delivery (0.5-h bins)")
                    ax_at.grid(axis="y", zorder=0)
                    _panel_title(ax_at, "Non-zero (solid) & 20–120 s (dashed) peak share", letter="b")
                    ax_at.legend(loc="best", fontsize=6.4, borderpad=0.25)
                else:
                    ax_at.axis("off")

                ax_hm = fig.add_subplot(top_gs[0, 2])
                hm_g = next((g for g in ("hie", "acidosis", "healthy_bg", "all") if f"lag_traj.argmax_ttd.{g}" in curves), None)
                if hm_g:
                    p = curves[f"lag_traj.argmax_ttd.{hm_g}"]
                    mat = _farr([v for row in p["density"] for v in row]).reshape(len(p["x_h"]), len(p["lags_s"])).T
                    masked = np.ma.masked_invalid(mat)
                    cmap = plt.get_cmap("magma").with_extremes(bad="#F3F4F6")
                    xv, lags, med = _farr(p["x_h"]), np.asarray(p["lags_s"], float), _farr(p["median_s"])
                    dx = 0.5 * (xv[1] - xv[0]) if len(xv) > 1 else 0.25
                    im_a = ax_hm.imshow(
                        masked, origin="lower", aspect="auto", cmap=cmap,
                        extent=[xv[0] - dx, xv[-1] + dx, lags[0] - 0.5 * STEP_S, lags[-1] + 0.5 * STEP_S],
                    )
                    fin_m = np.isfinite(med)
                    if fin_m.any():
                        ax_hm.plot(xv[fin_m], med[fin_m], "-o", color="white", lw=1.4, ms=3.0,
                                   markeredgecolor=_COLOR_INK, markeredgewidth=0.5, zorder=4)
                    ax_hm.set_xticks(xv, p["bin_labels"], rotation=38, ha="right", fontsize=6.2)
                    ax_hm.set_xlabel("Time before delivery (0.5-h bins)")
                    ax_hm.set_ylabel("Lag (s)")
                    _panel_title(ax_hm, f"Anchor argmax TTD ({'All' if hm_g == 'all' else _CLASS_LABELS[hm_g].replace(chr(10), ' ')})", letter="c")
                    fig.colorbar(im_a, ax=ax_hm, fraction=0.045, pad=0.02, label="Share")
                else:
                    ax_hm.axis("off")

            if bot_gs is not None:
                hk_grps = [g for g in (*_CLASS_ORDER, "all") if f"lag_traj.heads_kld.top.{hk_ids[0]}.{g}" in curves]
                for ci, hid in enumerate(hk_ids):
                    ax_h = fig.add_subplot(bot_gs[0, ci])
                    for g in hk_grps:
                        clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                        g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                        ct = curves.get(f"lag_traj.heads_kld.top.{hid}.{g}")
                        ca = curves.get(f"lag_traj.heads_kld.all.{hid}.{g}")
                        if ct:
                            ax_h.plot(_farr(ct["x"]), _farr(ct["y"][0]), "-", lw=1.7, color=clr, label=g_lbl if ci == 0 else None, zorder=3)
                        if ca:
                            ax_h.plot(_farr(ca["x"]), _farr(ca["y"][0]), "--", lw=1.1, color=clr, alpha=0.75, zorder=2)
                    ax_h.axhline(0.0, color=_COLOR_ZERO, lw=0.7)
                    ax_h.grid(axis="y", zorder=0)
                    ax_h.set_xlabel("Lag (s)")
                    if ci == 0:
                        ax_h.set_ylabel("KLD-scaled lag (nats / anchor)")
                        if ax_h.get_legend_handles_labels()[0]:
                            ax_h.legend(loc="best", fontsize=6.5, borderpad=0.25)
                    _panel_title(ax_h, f"Head {hid[1:]} KLD-scaled (solid: top, dashed: all)",
                                 letter=chr(ord("d" if arg_grps else "a") + ci))
            save(fig, "lag_traj_argmax_and_heads_kld.png")

        # Shared between-class contrast palette and CI band helper for sections 24-26.
        con_pair_specs = (
            ("hie-healthy_bg", "HIE − Healthy (BG)", _CLASS_COLORS["hie"], "-"),
            ("acidosis-healthy_bg", "Acidosis − Healthy (BG)", _CLASS_COLORS["acidosis"], "-"),
            ("hie-acidosis", "HIE − Acidosis", _COLOR_PRIMARY, "--"),
            ("healthy_bg-healthy_no_bg", "Placebo: BG − no BG", _COLOR_NULL, ":"),
        )

        def _plot_band_curve(ax, payload, color, label, *, ls="-", lw=1.7, marker=None, ms=3.2):
            xv, yv = _farr(payload["x"]), _farr(payload["y"][0])
            lov, hiv = _farr(payload["lo"][0]), _farr(payload["hi"][0])
            kw = {"ls": ls, "lw": lw, "color": color, "label": label, "zorder": 3}
            if marker:
                kw.update({"marker": marker, "ms": ms})
            ax.plot(xv, yv, **kw)
            if (np.isfinite(lov) & np.isfinite(hiv)).any():
                ax.fill_between(xv, lov, hiv, color=color, alpha=0.14, lw=0.0, zorder=2)
            return xv

        # ------------------------------------------------------------------ 24. Between-class comparison: Top 90-100% KLD vs KLD-scaled
        cmp_col_specs = (
            ("prof_class.top_kl", "prof_contrast.top_kl", "Normalised KL density",
             "Top 90–100% KL-by-lag (normalised)", "$\\Delta$ Normalised density"),
            ("kld_scaled_prof.top", "kld_scaled_prof_contrast.top", "KLD-scaled lag (nats / anchor)",
             "Top 90–100% KLD-scaled lag", "$\\Delta$ KLD-scaled (nats / anchor)"),
            ("kld_scaled_prof.all", "kld_scaled_prof_contrast.all", "KLD-scaled lag (nats / anchor)",
             "All-anchor KLD-scaled lag", "$\\Delta$ KLD-scaled (nats / anchor)"),
        )
        cmp_grps = [
            g for g in (*_CLASS_ORDER, "all")
            if any(f"lag_traj.{cpref}.{g}" in curves for cpref, *_ in cmp_col_specs)
        ]
        if cmp_grps:
            has_con_row = any(
                f"lag_traj.{con_pref}.{pk}" in curves
                for _, con_pref, _, _, _ in cmp_col_specs
                for pk, _, _, _ in con_pair_specs
            )
            nrows_cmp = 2 if has_con_row else 1
            fig, axs = plt.subplots(
                nrows_cmp, len(cmp_col_specs),
                figsize=(13.2, 6.6 if has_con_row else 3.6), sharex=True, squeeze=False,
            )
            for ci, (c_pref, con_pref, yl_top, ttl_top, yl_bot) in enumerate(cmp_col_specs):
                ax_t = axs[0, ci]
                drawn_t = False
                for g in cmp_grps:
                    p = curves.get(f"lag_traj.{c_pref}.{g}")
                    if not p:
                        continue
                    drawn_t = True
                    clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                    g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                    _plot_band_curve(ax_t, p, clr, f"{g_lbl} ($n={p.get('n_guids', '?')}$)")
                if drawn_t:
                    ax_t.axhline(0.0, color=_COLOR_ZERO, lw=0.7, zorder=1)
                    ax_t.set_ylabel(yl_top)
                    ax_t.grid(axis="y", zorder=0)
                    _panel_title(ax_t, ttl_top, letter=chr(ord("a") + ci))
                    if not has_con_row:
                        ax_t.set_xlabel("Lag (s)")
                    if ci == 0 and ax_t.get_legend_handles_labels()[0]:
                        ax_t.legend(loc="best", fontsize=6.6, borderpad=0.3)
                else:
                    ax_t.axis("off")

                if has_con_row:
                    ax_b = axs[1, ci]
                    drawn_b = False
                    for pk, plbl, pclr, pls in con_pair_specs:
                        pc = curves.get(f"lag_traj.{con_pref}.{pk}")
                        if not pc:
                            continue
                        drawn_b = True
                        _plot_band_curve(ax_b, pc, pclr, plbl, ls=pls, lw=1.7)
                    if drawn_b:
                        ax_b.axhline(0.0, color=_COLOR_INK, ls="--", lw=0.85, zorder=1)
                        ax_b.set_xlabel("Lag (s)")
                        ax_b.set_ylabel(yl_bot)
                        ax_b.grid(axis="y", zorder=0)
                        _panel_title(ax_b, f"Between-class contrast: {ttl_top}", letter=chr(ord("d") + ci))
                        if ci == 0 and ax_b.get_legend_handles_labels()[0]:
                            ax_b.legend(loc="best", fontsize=6.4, borderpad=0.3)
                    else:
                        ax_b.axis("off")
            save(fig, "lag_traj_class_comparison_top_vs_kld_scaled.png")

        # ------------------------------------------------------------------ 25. Between-class KLD-scaled lag 30-min TTD trajectories
        ks_modes = [
            m for m in ("no_cs", "cs")
            if any(k.startswith(f"lag_traj.ttd_mode.{m}.top_kld_scaled_lag.") for k in curves)
        ]
        if not ks_modes and any(k.startswith("lag_traj.ttd_mode.all.top_kld_scaled_lag.") for k in curves):
            ks_modes = ["all"]
        ks_row_specs = [
            ("top_kld_scaled_lag", None, "KLD-scaled lag (nats$\\cdot$s)",
             "Top 90–100% KLD-scaled lag moment ($\\sum \\tau_\\ell \\tilde{K}_\\ell$)"),
            ("all_kld_scaled_lag", None, "KLD-scaled lag (nats$\\cdot$s)",
             "All-anchor KLD-scaled lag moment ($\\sum \\tau_\\ell \\tilde{K}_\\ell$)"),
            ("top_total_nats", "all_total_nats", "Total KLD (nats / anchor)",
             "Total KLD-scaled mass (solid: top 90–100%, dashed: all)"),
            ("top_peak_nats", "all_peak_nats", "Peak-lag KLD (nats)",
             "Peak-lag KLD intensity (solid: top 90–100%, dashed: all)"),
            ("top_band_short_nats", "top_band_mid_nats", "Band KLD (nats)",
             "Top 90–100% band KLD (solid: 20–60 s, dashed: 60–120 s)"),
        ]
        ks_rows_use = [
            spec for spec in ks_row_specs
            if any(k.startswith(f"lag_traj.ttd_mode.{m}.{spec[0]}.") for m in ks_modes for k in curves)
        ] if ks_modes else []
        if ks_modes and ks_rows_use:
            mode_titles = {"no_cs": "Vaginal delivery (no CS)", "cs": "Caesarean delivery (CS)", "all": "All recordings"}
            fig, axs = plt.subplots(
                len(ks_rows_use), len(ks_modes),
                figsize=(5.6 * len(ks_modes) + 0.8, 2.2 * len(ks_rows_use) + 1.0),
                sharex=True, sharey="row", squeeze=False,
            )
            ks_t_grps = [
                g for g in (*_CLASS_ORDER, "all")
                if any(f"lag_traj.ttd_mode.{m}.{ks_rows_use[0][0]}.{g}" in curves for m in ks_modes)
            ]
            s_lbls_ks, s_x_ks = None, None
            for ri, (m_sol, m_dash, yl, ttl) in enumerate(ks_rows_use):
                for ci, m in enumerate(ks_modes):
                    ax = axs[ri, ci]
                    for g in ks_t_grps:
                        clr = _COLOR_PRIMARY if g == "all" else _CLASS_COLORS[g]
                        g_lbl = "All" if g == "all" else _CLASS_LABELS[g].replace("\n", " ")
                        c_s = curves.get(f"lag_traj.ttd_mode.{m}.{m_sol}.{g}")
                        if c_s:
                            s_lbls_ks = c_s.get("bin_labels") or s_lbls_ks
                            s_x_ks = _plot_band_curve(
                                ax, c_s, clr, f"{g_lbl} ($n={c_s.get('n_guids', '?')}$)" if ri == 0 else None,
                                lw=1.6, marker="o", ms=3.2,
                            )
                        if m_dash:
                            c_d = curves.get(f"lag_traj.ttd_mode.{m}.{m_dash}.{g}")
                            if c_d:
                                ax.plot(_farr(c_d["x"]), _farr(c_d["y"][0]), "--", lw=1.2, color=clr, alpha=0.85, zorder=2)
                    ax.grid(axis="y", zorder=0)
                    if ci == 0:
                        ax.set_ylabel(yl)
                    if ri == 0:
                        m_hdr = f"{mode_titles.get(m, m)}: {ttl}" if ci == 0 else mode_titles.get(m, m)
                        _panel_title(ax, m_hdr, letter=chr(ord("a") + ci))
                    elif ci == 0:
                        _panel_title(ax, ttl)
                    if ri == 0 and ci == 0 and ax.get_legend_handles_labels()[0]:
                        ax.legend(loc="best", fontsize=6.6, borderpad=0.25)
                    if ri == len(ks_rows_use) - 1 and s_x_ks is not None and s_lbls_ks:
                        ax.set_xticks(s_x_ks, s_lbls_ks, rotation=36, ha="right", fontsize=6.6)
                        ax.set_xlabel("Time before delivery (0.5-h bins, furthest -> closest)")
            save(fig, "lag_traj_kld_scaled_ttd_by_mode.png")

        # ------------------------------------------------------------------ 26. Direct between-class 2D & 1D trajectory differences (last 6 h)
        diff_hm_specs = (
            ("dist_ttd_diff.kl", "density_diff", "Top 90–100% norm.", "$\\Delta$ norm. density"),
            ("kld_scaled_ttd_diff.top", "density_nats_diff", "Top 90–100% KLD-scaled", "$\\Delta$ nats / anchor"),
            ("kld_scaled_ttd_diff.all", "density_nats_diff", "All-anchor KLD-scaled", "$\\Delta$ nats / anchor"),
        )
        hm_rows = [
            spec for spec in diff_hm_specs
            if any(f"lag_traj.{spec[0]}.{pk}" in curves for pk, _, _, _ in con_pair_specs)
        ]
        diff_pairs = [
            spec for spec in con_pair_specs
            if any(f"lag_traj.{hm[0]}.{spec[0]}" in curves for hm in hm_rows)
        ]
        has_all_con_mom = any(f"lag_traj.ttd_contrast.all_kld_scaled_lag.{p[0]}" in curves for p in con_pair_specs)
        bot_con_candidates = [
            ("top_centroid_kl", "$\\Delta$ Centroid lag (s)", "$\\Delta$ Top 90–100% centroid lag"),
            ("top_peak_kl", "$\\Delta$ Modal peak lag (s)", "$\\Delta$ Top 90–100% modal peak lag"),
            ("top_kld_scaled_lag", "$\\Delta$ KLD-scaled (nats$\\cdot$s)", "$\\Delta$ Top 90–100% KLD-scaled moment"),
            (
                "all_kld_scaled_lag" if has_all_con_mom else "top_total_nats",
                "$\\Delta$ KLD-scaled (nats$\\cdot$s)" if has_all_con_mom else "$\\Delta$ Total KLD (nats / anchor)",
                "$\\Delta$ All-anchor KLD-scaled moment" if has_all_con_mom else "$\\Delta$ Top 90–100% total KLD",
            ),
        ]
        bot_con_panels = [
            spec for spec in bot_con_candidates
            if any(f"lag_traj.ttd_contrast.{spec[0]}.{p[0]}" in curves for p in con_pair_specs)
        ]
        if (hm_rows and diff_pairs) or bot_con_panels:
            has_top_hm = bool(hm_rows and diff_pairs)
            has_bot_tr = bool(bot_con_panels)
            n_cols_max = max(len(diff_pairs) if has_top_hm else 0, len(bot_con_panels) if has_bot_tr else 0, 1)
            fig_h = (2.55 * len(hm_rows) if has_top_hm else 0.0) + (3.2 if has_bot_tr else 0.9)
            fig = plt.figure(figsize=(max(11.6, 3.1 * n_cols_max), fig_h), layout="constrained")
            if has_top_hm and has_bot_tr:
                gs = fig.add_gridspec(2, 1, height_ratios=[len(hm_rows) * 0.92, 1.0], hspace=0.22)
                top_gs = gs[0].subgridspec(len(hm_rows), len(diff_pairs), wspace=0.16, hspace=0.22)
                bot_gs = gs[1].subgridspec(1, len(bot_con_panels), wspace=0.28)
            elif has_top_hm:
                top_gs = fig.add_gridspec(len(hm_rows), len(diff_pairs), wspace=0.16, hspace=0.22)
                bot_gs = None
            else:
                top_gs = None
                bot_gs = fig.add_gridspec(1, len(bot_con_panels), wspace=0.28)

            panel_ord = 0
            if top_gs is not None:
                cmap_div = plt.get_cmap("RdBu_r").with_extremes(bad="#F3F4F6")
                for ri, (pk_pref, fld_key, row_lbl, cb_lbl) in enumerate(hm_rows):
                    mats_r = {}
                    for pk, _, _, _ in diff_pairs:
                        p = curves.get(f"lag_traj.{pk_pref}.{pk}")
                        if p:
                            mats_r[pk] = _farr([v for row in p[fld_key] for v in row]).reshape(len(p["x_h"]), len(p["lags_s"])).T
                    fin_list = [m[np.isfinite(m)] for m in mats_r.values() if np.isfinite(m).any()]
                    vmax_r = max(1e-6, float(np.nanpercentile(np.abs(np.concatenate(fin_list)), 98))) if fin_list else 1.0
                    im_row = None
                    row_axes = []
                    for ci, (pk, plbl, _, _) in enumerate(diff_pairs):
                        ax = fig.add_subplot(top_gs[ri, ci])
                        row_axes.append(ax)
                        p = curves.get(f"lag_traj.{pk_pref}.{pk}")
                        if not p or pk not in mats_r:
                            ax.axis("off")
                            continue
                        masked = np.ma.masked_invalid(mats_r[pk])
                        xv, lags = _farr(p["x_h"]), np.asarray(p["lags_s"], float)
                        dx = 0.5 * (xv[1] - xv[0]) if len(xv) > 1 else 0.25
                        im_row = ax.imshow(
                            masked, origin="lower", aspect="auto", cmap=cmap_div, vmin=-vmax_r, vmax=vmax_r,
                            extent=[xv[0] - dx, xv[-1] + dx, lags[0] - 0.5 * STEP_S, lags[-1] + 0.5 * STEP_S],
                        )
                        if ci == 0:
                            ax.set_ylabel(f"{row_lbl}\nLag (s)")
                        else:
                            ax.tick_params(labelleft=False)
                        if ri == 0:
                            _panel_title(ax, f"{plbl} ($n={p.get('n_guids', '?')}$)",
                                         letter=chr(ord("a") + panel_ord))
                            panel_ord += 1
                        elif ci == 0:
                            _panel_title(ax, row_lbl, letter=chr(ord("a") + panel_ord))
                            panel_ord += 1
                        if ri == len(hm_rows) - 1:
                            ax.set_xticks(xv, p["bin_labels"], rotation=38, ha="right", fontsize=6.3)
                            if not has_bot_tr:
                                ax.set_xlabel("Time before delivery (0.5-h bins)")
                        else:
                            ax.tick_params(labelbottom=False)
                    if im_row is not None:
                        fig.colorbar(im_row, ax=row_axes, fraction=0.016, pad=0.02, label=cb_lbl)

            if bot_gs is not None:
                for ci, (mid, yl, ttl) in enumerate(bot_con_panels):
                    ax = fig.add_subplot(bot_gs[0, ci])
                    s_lbls_b, s_x_b = None, None
                    for pk, plbl, pclr, pls in con_pair_specs:
                        pc = curves.get(f"lag_traj.ttd_contrast.{mid}.{pk}")
                        if not pc:
                            continue
                        s_lbls_b = pc.get("bin_labels") or s_lbls_b
                        s_x_b = _plot_band_curve(ax, pc, pclr, plbl, ls=pls, lw=1.65, marker="o", ms=3.1)
                    ax.axhline(0.0, color=_COLOR_INK, ls="--", lw=0.85, zorder=1)
                    ax.set_ylabel(yl)
                    ax.set_xlabel("Time before delivery (0.5-h bins)")
                    ax.grid(axis="y", zorder=0)
                    _panel_title(ax, ttl, letter=chr(ord("a") + panel_ord + ci))
                    if s_x_b is not None and s_lbls_b:
                        ax.set_xticks(s_x_b, s_lbls_b, rotation=38, ha="right", fontsize=6.4)
                    if ci == 0 and ax.get_legend_handles_labels()[0]:
                        ax.legend(loc="best", fontsize=6.2, borderpad=0.25)
            save(fig, "lag_traj_class_diff_ttd.png")
    return made


def build(out, info):
    """Read every step file of `<out>/steps` and write the four report outputs. Returns the rows."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)      # empty groups give NaN, which the tables show as n/a
        return _build(Path(out), info)


def _build(out, info):
    steps = {p.stem: dict(np.load(p, allow_pickle=False)) for p in sorted((out / "steps").glob("*.npz"))}
    R, C = Rows(), {}
    hs = main_head(steps)
    for name, fn in (("gain", stats_gain), ("shift", stats_shift), ("heads", stats_heads), ("clamp", stats_clamp),
                     ("clock", lambda d, R, C: stats_clock(d, R, C, hs)), ("events", stats_events),
                     ("groups", lambda d, R, C: stats_groups(d, R, C, hs)), ("irf", stats_irf),
                     ("lag_traj", lambda d, R, C: stats_lag_traj(d, R, C, hs)), ("raw", stats_raw)):
        if name in steps:
            fn(steps[name], R, C)
    hb = "adverse" if any(r["block"] == "adverse" and r["n_guids"] > 0 for r in R) else "all"
    info = dict(info, notes=list(info.get("notes", [])))
    if hs is None and "kl" in steps.get("groups", {}):
        info["notes"].append("groups: the main head's expected-lag rows are left out: no heads or clock step names the main head.")
    (out / "lag_analysis.json").write_text(json.dumps(_clean({
        "about": "Key = '<statistic id>@<block>'. Blocks: adverse = classes acidosis + HIE, healthy = healthy_bg + healthy_no_bg, "
                 "all = every recording, a class or delivery-mode name, or contrast. Each entry: estimate, ci95 (percentile GUID-cluster "
                 "bootstrap), n_guids, unit, step, arm, definition, reference (checkpoint 369, lag study; provenance only).",
        "clock": CLOCK, "descriptive": DESCRIPTIVE, "headline_block": hb, "main_head": hs,
        "statistics": {f"{r['id']}@{r['block']}": r for r in R}, "curves": C,
        "steps_run": sorted(steps), "steps_skipped": info.get("skipped", {}), "notes": info.get("notes", [])}), indent=1))
    if steps:
        guid_table(steps, out / "guid_table.csv")
    made = figures(C, R, out, hb, info=info)
    by = {(r["id"], r["block"]): r for r in R}
    sk = info.get("skipped", {})
    rw_meta = info.get("reward_window") or {}
    rw_desc = (
        "Reward window = anchors 0-60 s after a contraction onset of the model's contraction detector "
        "(active in this checkpoint's training objective)."
        if rw_meta.get("objective_active", True)
        else "Post-onset evaluation window = anchors 0-60 s after a contraction onset of the model's contraction "
             "detector (fixed across checkpoints for comparability; this checkpoint trained without an objective reward window)."
    )
    L = [f"# Lag analysis: {Path(info.get('checkpoint', {}).get('path', '?')).name}", "",
         "## How to read this folder", "",
         "- `LAG_ANALYSIS.md` (this file): one section per step with a table, the definitions and how to read them.",
         "- `lag_analysis.json`: every statistic under the key `<id>@<block>` with estimate, 95 % interval, n recordings, unit, step, "
         "arm, one-sentence definition and the reference value; `curves` holds the plotted curves with their bands. Two folders "
         "from different checkpoints have the same keys.",
         "- `guid_table.csv`: one row per recording with every per-recording scalar (`<step>.<name>`), to redo any statistic.",
         "- `figures/*.png`: the curves and comparisons; `run_info.json`: checkpoint hash, model variant, shards, arguments, run times.",
         "- `steps/*.npz`: the per-recording arrays each step wrote (also curves per age bin). Not needed to read the results.",
         f"- Model variant: {info.get('variant', '?')}. Recordings: {info.get('n_guids', '?')}; segments: {info.get('n_segments', '?')}; "
         f"latent samples K = {info.get('args', {}).get('k_samples', '?')}.",
         f"- Steps in this folder: {', '.join(f'`{k}`' for k in steps) or 'none'}. Not run: "
         + ("; ".join(f"`{k}` ({v})" for k, v in sk.items()) or "none") + ".",
         "- Unit of analysis: the recording (GUID). A GUID value is the mean over the recording's segments of the segment mean over "
         "eligible anchors (enforcing the model's `coverage_floor`). An estimate is the equal-weight mean of the subgroup means "
         "(subgroup = shard name). Intervals: 95 % percentile GUID-cluster bootstrap, "
         f"{N_BOOT} draws, stratified by subgroup. The lag study used BCa intervals and a two-way bootstrap for donor rows, so its intervals are a little wider.",
         "- Units & estimator: gains are expected log-likelihood differences $\\mathbb{E}[\\log p_{\\mathrm{full}}] - \\mathbb{E}[\\log p_{\\mathrm{base}}]$ "
         "in nats per valid scored forecast cell (matching the ELBO reconstruction term; note that `eval/run.py` reports the "
         "$\\operatorname{logsumexp}$ marginal $\\log\\mathbb{E}[p]$ summed per anchor). KL is in nats per anchor; lags in steps of 4 s; times in seconds.",
         f"- {CLOCK}",
         "- Arms: own UA (matched); surA = UA of another recording of the same subgroup; surB = UA of the same recording at least "
         f"40 min away; zeroed UA. {rw_desc} Contractions are detected under strict `up_valid` (matching `eval/run.py`) so checkpoints "
         "evaluated on the same shards share one contraction population.",
         f"- Blocks: `adverse` = recordings of the classes acidosis and HIE; `healthy` = healthy_bg and healthy_no_bg; `all`. "
         f"Headline block of this run: `{hb}`.",
         f"- Reference column = \"reference: checkpoint 369, lag study\" (`{REF_SOURCE}`), given as provenance. \"covers\" means "
         "this run's interval contains the reference value.",
         f"- {DESCRIPTIVE}"] + [f"- Note: {n}" for n in info.get("notes", [])] + [
         "", "## Headline numbers", "", "| Statistic | This run | 95 % interval | n | Reference | Reference interval | Agreement |",
         "| --- | --- | --- | --- | --- | --- | --- |"]
    for sid in HEADLINE:
        r = by.get((sid, hb)) or by.get((sid, "all"))
        if r:
            ref = r["reference"] or {"value": None, "ci95": None}
            L.append(f"| `{sid}` ({r['unit']}) | {_fmt(r['estimate'], r['unit'])} | {_ci(r['ci95'], r['unit'])} | {r['n_guids']} | "
                     f"{_fmt(ref['value'], r['unit']) if ref['value'] is not None else ''} | {_ci(ref['ci95'], r['unit'])} | {verdict(r)} |")
    for name in ("gain", "shift", "heads", "clamp", "clock", "events", "groups", "irf", "lag_traj", "raw"):
        rs = [r for r in R if r["step"] == name]
        if not rs:
            continue
        L += ["", f"## {name}", "", READ[name], "", "| Statistic | Block | Estimate | 95 % interval | n | Unit | Reference |", "| --- | --- | --- | --- | --- | --- | --- |"]
        for r in rs:
            ref = r["reference"]
            L.append(f"| `{r['id']}` | {r['block']} | {_fmt(r['estimate'], r['unit'])} | {_ci(r['ci95'], r['unit'])} | {r['n_guids']} | {r['unit']} | "
                     + (f"{_fmt(ref['value'], r['unit'])} {_ci(ref['ci95'], r['unit'])} ({ref['source']})" if ref and r["block"] in (hb, "all") else "") + " |")
        L += ["", "Definitions:", ""]
        seen = set()
        for r in rs:
            key = r["id"] if r["block"] in (hb, "all", "contrast") or r["block"] in CLASSES else None
            if key and key not in seen and r["definition"] not in seen:
                seen |= {key, r["definition"]}
                L.append(f"- `{r['id']}`: {r['definition']}")
        figs = [f for f in made if f.startswith(name)]
        L += [""] + [f"![{f}](figures/{f})" for f in figs]
    L += ["", "## Steps not run", ""] + ([f"- `{k}`: {v}" for k, v in sk.items()] or ["- none"])
    L += ["", "## Not in scope", "", SCOPE, ""]
    (out / "LAG_ANALYSIS.md").write_text("\n".join(L), encoding="utf-8")
    return R
