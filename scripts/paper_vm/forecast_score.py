"""Vectorised per-anchor forecast scores (nll_base, nll_full, pred_gap = nll_base - nll_full), one forward.

Same terms as teb_vae/lag_attn_cfs/eval/sample_dashboard._forecast_readouts (anchor_support mask,
contributing anchors, the model's own cell_mask / AR(1) / Student-nu density via raw_sample_score),
but every anchor of a batch in one call instead of a Python loop. check() compares both on one batch.
Scores come from the forward's single sampled latent draw (as the dashboard's "this forward"), not MC.
"""
import numpy as np
import torch
from teb_vae.lag_attn_cfs.eval import sample_dashboard as sd
from teb_vae.lag_attn_cfs.eval.metrics import anchor_support, forecast_likelihood_terms
from teb_vae.lag_attn_cfs.sample_page import _scored_clock_view
from teb_vae.lag_attn_rws.nets.losses import raw_sample_score
from teb_vae.lag_attn_rws.nets.raw_masks import contributing_anchors


def kept_truth(model, target_features):
    """(B, T, C_keep) scored-clock truth and the kept stored stream, as the dashboard builds them."""
    gate = model.target_gate
    keep = None if gate is None else sd._host_vector(gate.keep_index).astype(int)
    out_t, out_s = [], []
    for j in range(target_features.shape[0]):
        ts = sd._to_numpy(target_features[j:j + 1])
        ts = ts if keep is None else ts[:, keep]
        out_s.append(ts)
        out_t.append(np.asarray(_scored_clock_view(ts, model.target_forecast_shift), dtype=np.float64))
    return np.stack(out_t), np.stack(out_s)


@torch.no_grad()
def _gpu_scored_target(
    model, target_features: torch.Tensor, anchors: torch.Tensor, dtype: torch.dtype
):
    r"""Gather the $(B, A, H, C_{\mathrm{keep}})$ scored-clock target purely on GPU.

    Matches :func:`kept_truth` followed by ``stream[:, idx]`` without transferring
    ``target_features`` through NumPy on the host.

    Args:
        model: Forecasting model carrying ``target_gate``, ``target_forecast_shift``, and
            ``geometry.horizon``.
        target_features: Declared target feature stream $(B, T, c_y)$ on device.
        anchors: 1-D anchor step indices $(A,)$ on device.
        dtype: Target floating dtype (matching ``outs["mu_full"].dtype``).

    Returns:
        Tuple ``(target, ok_len)`` where ``target`` has shape $(B, A, H, C_{\mathrm{keep}})$ and
        ``ok_len`` is a $(A,)$ boolean mask indicating in-bounds horizon windows.
    """
    dev = anchors.device
    stream = target_features.to(device=dev, dtype=dtype)
    gate = getattr(model, "target_gate", None)
    if gate is not None:
        stream = stream.index_select(-1, gate.keep_index.to(device=dev, dtype=torch.long))
    H = int(model.geometry.horizon)
    T = int(stream.shape[1])
    idx = anchors[:, None] + 1 + torch.arange(H, device=dev)[None]          # (A, H)
    ok_len = idx[:, -1] < T
    shift = getattr(model, "target_forecast_shift", None)
    if shift is None or len(shift) == 0:
        return stream[:, idx.clamp_max(T - 1)], ok_len
    shift_t = torch.as_tensor(shift, device=dev, dtype=torch.long)          # (C,)
    shifted = idx[..., None] + shift_t[None, None, :]                       # (A, H, C)
    in_bounds = (shifted >= 0) & (shifted < T)
    clamped = shifted.clamp(0, T - 1)
    # Gather per-channel shifted indices along time axis $T$.
    B, _, C = stream.shape
    c_idx = torch.arange(C, device=dev)[None, None, :].expand_as(clamped)
    target = stream[:, clamped, c_idx]                                      # (B, A, H, C)
    if not bool(in_bounds.all()):
        target = torch.where(in_bounds[None], target, torch.full_like(target, float("nan")))
    return target, ok_len


@torch.no_grad()
def scores(model, outs, weight, target_features, likelihood):
    """Dict of (B, A) arrays: nll_base, nll_full, pred_gap (NaN where the dashboard gives NaN)."""
    anchors = outs["anchor_index"][0].long()
    valid = outs["anchor_valid"].bool()                               # (B, A)
    mask, _cov, _sup = anchor_support(model, weight, outs)            # (B, A, H)
    contributing = contributing_anchors(mask) > 0.0                   # (B, A)
    terms = forecast_likelihood_terms(model)
    dt = outs["mu_full"].dtype
    target, ok_len = _gpu_scored_target(model, target_features, anchors, dt)
    use = valid & contributing & ok_len[None] & mask.any(-1).bool()
    res = {}
    for branch in ("base", "full"):
        sc = raw_sample_score(outs[f"mu_{branch}"], target, likelihood=likelihood,
                              logvar=outs[f"logvar_{branch}"], cell_mask=terms.get("cell_mask"),
                              ar_coef=terms.get("ar_coef"), step_mask=mask, student_nu=terms.get("student_nu"))
        v = (sc * mask[..., None]).sum((-1, -2)).double()
        res[f"nll_{branch}"] = torch.where(use, v, torch.full_like(v, float("nan"))).cpu().numpy()
    res["pred_gap"] = res["nll_base"] - res["nll_full"]
    return res


def check(model, outs, weight, target_features, u, likelihood, n=2):
    """Max |vectorised - dashboard loop| over the first n samples of a batch."""
    fast = scores(model, outs, weight, target_features, likelihood)
    B = outs["mu_full"].shape[0]
    errs = []
    for j in range(n):
        oj = {k: (v[j:j + 1] if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == B else v) for k, v in outs.items()}
        truth, stored = kept_truth(model, target_features[j:j + 1])
        inp = sd.SegmentInputs(batch=None, outs=oj, target_features=target_features[j:j + 1], weight=weight[j:j + 1],
                               u_stream=u[j:j + 1], source_valid=None, kld_per_dim=None)
        ref = sd._forecast_readouts(model, inp, truth[0], stored[0], likelihood)
        for k in ("nll_base", "nll_full", "pred_gap"):
            a, b = fast[k][j], ref[k]
            assert (np.isnan(a) == np.isnan(b)).all(), (k, np.isnan(a).sum(), np.isnan(b).sum())
            errs.append(np.nanmax(np.abs(a - b) / (1 + np.abs(b))))
    return float(max(errs))
