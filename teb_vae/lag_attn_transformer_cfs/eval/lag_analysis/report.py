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

from .core import CLASSES, STEP_S, TIME_BINS, class_of
from .steps import AGES, GATE_OPEN, KAPPA_SHIFTS, L0, PLANT_STEPS, SHIFTS

N_BOOT = 2000
MIN_EVENTS = 5
BIN_NAMES = [f"{int(a)}-{int(b)} min" for a, b in zip(TIME_BINS[:-1], TIME_BINS[1:])]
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
    ("irf.", "IRF head, own UA"), ("raw.", "raw signals, no model"),
)
HEADLINE = ["gain.sg_rw", "gain.sg_all", "gain.sg_outside_rw", "gain.sg_surB_rw", "shift.F8", "shift.F32", "shift.W50", "shift.kappa_h0", "shift.kappa_h1",
            "shift.kappa_h2", "shift.kappa_h3", "heads.kl_share_main", "heads.shapley_main", "heads.short_loss_share",
            "clamp.pos", "clamp.static", "clamp.rev", "clock.omega_gate", "clock.omega_kl", "clock.omega_lag",
            "clock.dip", "events.peak", "events.peak_0_180", "groups.slow", "raw.nadir", "raw.depth"]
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


class View:
    """The GUIDs of one step inside one block, with their bootstrap weights (row 0 = the sample itself)."""

    def __init__(self, d, mask=None, seed=0):
        mask = np.ones(len(d["guid"]), bool) if mask is None else mask
        self.d = {k: v[mask] for k, v in d.items() if isinstance(v, np.ndarray) and v.shape[:1] == mask.shape}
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
    for q, (x, unit, txt) in qs.items():
        for j, name in enumerate(BIN_NAMES):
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

    groups = [("all", bl["all"], d["r_s"], d["r_n"], d["r_ev"])]
    if cls is not None:
        groups += [(c, cls == c, d["r_s"], d["r_n"], d["r_ev"]) for c in CLASSES]
    groups += [(name.replace(" ", ""), bl["all"], d["r_s@bin"][:, j], d["r_n@bin"][:, j], d["r_ev@bin"][:, j]) for j, name in enumerate(BIN_NAMES)]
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
            if not isinstance(v, np.ndarray) or v.shape[:1] != d["guid"].shape or k in ("guid", "subgroup") or "@" in k or v.dtype.kind not in "fiu":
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
            fig.tight_layout(rect=(0.0, bottom, 1.0, 1.0))
        else:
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
            if r["step"] == "groups" and r["block"] in CLASSES and r["id"].split(".")[1] in ("sg", "gate_open")
        ]
        if cl_rows:
            fig, axs = plt.subplots(1, 2, figsize=(8.8, 3.6))
            panels = [
                (axs[0], "sg", "Specific gain (nats / cell)", "Specific UA gain by clinical class", "a"),
                (axs[1], "gate_open", f"Share with gate $\\geq {GATE_OPEN:g}$", "Gate-open share by clinical class", "b"),
            ]
            for ax, q, yl, title, letter in panels:
                ordered = [by.get((f"groups.{q}.{c}", c)) for c in _CLASS_ORDER]
                keep = [(c, r) for c, r in zip(_CLASS_ORDER, ordered) if r is not None and np.isfinite(r["estimate"])]
                xs = np.arange(len(keep))
                for k, (c, r) in enumerate(keep):
                    clr = _CLASS_COLORS[c]
                    ax.errorbar(
                        k, r["estimate"], yerr=_yerr(r), fmt="o", color=clr, ms=6.0,
                        elinewidth=1.6, capsize=3.5, capthick=1.2, zorder=4,
                    )
                ax.axhline(0.0, color=_COLOR_ZERO, lw=0.7, zorder=1)
                ax.set_xticks(xs, [f"{_CLASS_LABELS[c]}\n($n={r.get('n_guids', '?')}$)" for c, r in keep])
                ax.set_ylabel(yl)
                ax.grid(axis="y", zorder=0)
                _panel_title(ax, title, letter=letter)
            save(fig, "groups_class.png")

        # ------------------------------------------------------------------ 12. Time-to-delivery & contrasts (NEW)
        # Order bins furthest-from-delivery on the left to closest-to-delivery on the right
        # so time flows left -> right toward delivery (matching the rest of the eval pipeline).
        ttd_bins = list(reversed(BIN_NAMES))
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
            fig, axs = plt.subplots(1, ncols, figsize=(5.0 * ncols + 0.6, 3.5))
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
                ax.set_xticks(xs, [f"{bn}\n($n={r.get('n_guids', '?')}$)" for bn, r in keep_t])
                ax.set_ylabel("Specific gain (nats / cell)")
                ax.set_xlabel("Time before delivery")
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
                     ("groups", lambda d, R, C: stats_groups(d, R, C, hs)), ("irf", stats_irf), ("raw", stats_raw)):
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
    for name in ("gain", "shift", "heads", "clamp", "clock", "events", "groups", "irf", "raw"):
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
