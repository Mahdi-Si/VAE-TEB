r"""The four facts this pipeline cannot derive about the model it is evaluating.

Everything else in this package reads a model through an interface two architectures already
share: the objective, the geometry, the data contract, the prior head, the lag cross-attention and
the head-structured posterior are one implementation, and the analyses reach only into ``nets``
and the tables the collection pass wrote. What is *not* derivable is which class to rebuild, which
constructor keys mean enough to reconcile against a checkpoint, what the model's own encoder has
to disclose about its causal standing, and which committed override delta belongs to it.

Those four facts are what a :class:`ModelBinding` carries, and passing one is what lets a second
architecture reuse this pipeline rather than fork it. A fork is how two models that must stay
comparable stop being comparable: an analysis fixed on one side keeps its bug on the other, and
the two ``summary.json`` files stop being readable side by side long before anyone notices.

The :class:`ModelBinding` dataclass itself names no model class and is stdlib-only, exactly as the
sibling's is: it is read by anything that wants the *type* without a numeric stack. What this
module adds beside it is this cell's own concrete
:data:`CFS_BINDING`, which does name one -- so **this module is layer 1 here and layer 0 in the
sibling**, and the layering test says so with a named exemption rather than leaving the difference
to be discovered. The one rule that follows: nothing which must import without ``torch``, the
acceptance gate above all, may import this module. ``verify.py`` reads a finished ``summary.json``
and needs no binding at all, which is what makes that rule cost nothing.

The binding lives here rather than in ``run.py`` (where the sibling keeps its instance) because
the second cell's own binding is reconciled against ``preflight`` long before either package has
a runner: a declaration that can only be wrong in one interesting way -- a key that names nothing
-- is cheap to check as soon as the guards exist and expensive to check after everything else has
been validated against one cell alone.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Tuple

from teb_vae.lag_attn_cfs.eval.analyses import attribution as attribution_analysis
from teb_vae.lag_attn_cfs.eval.analyses import event_gate as event_gate_analysis
from teb_vae.lag_attn_cfs.eval.analyses import gate_open as gate_open_analysis
from teb_vae.lag_attn_cfs.eval.analyses import lag_detected as lag_detected_analysis
from teb_vae.lag_attn_cfs.eval.analyses import lag_extent as lag_extent_analysis
from teb_vae.lag_attn_cfs.eval.analyses import lag_clocks as lag_clocks_analysis
from teb_vae.lag_attn_cfs.eval.analyses import lag_high_kl as lag_high_kl_analysis
from teb_vae.lag_attn_cfs.eval.analyses import lag_kld_scaled as lag_kld_scaled_analysis
from teb_vae.lag_attn_cfs.eval.analyses import occlusion as occlusion_analysis
from teb_vae.lag_attn_cfs.eval.analyses import readout_ml as readout_ml_analysis
from teb_vae.lag_attn_cfs.eval.analyses import recording_traces as recording_traces_analysis
from teb_vae.lag_attn_cfs.eval.analyses import samples as samples_analysis
from teb_vae.lag_attn_cfs.eval.analyses import source_null as source_null_analysis
from teb_vae.lag_attn_cfs.eval.analyses import time_shift as time_shift_analysis
from teb_vae.lag_attn_cfs.eval.analyses import spectral_skill as spectral_skill_analysis
from teb_vae.lag_attn_cfs.eval.analyses import warmup as warmup_analysis
from teb_vae.lag_attn_cfs.eval.config_schema import DEFAULT_OVERRIDES_PATH
from teb_vae.lag_attn_cfs.eval.preflight import cfs_encoder_disclosure
from teb_vae.lag_attn_cfs.nets.model import SeqVaeLagAttnCfs
from teb_vae.lag_attn_cfs.task import SeqVaeLagAttnCfsTask


@dataclass(frozen=True)
class ModelBinding:
    """Which model a run of this pipeline is evaluating, and what only that model knows.

    Frozen because a binding is a declaration rather than a run-time setting: every field decides
    what the numbers in a run *mean*, and a value mutated after the run started would leave a
    ``summary.json`` describing a contract that was not in force when the tables were collected.

    Attributes:
        model_cls: The network class rebuilt from a checkpoint's own ``model_kwargs``, and the
            name every class-mismatch refusal is built from. Wrong, and the run either refuses
            with a message naming the wrong class or -- worse, if the two constructors happen to
            accept the same keys -- evaluates one architecture under another's name.
        task_cls: The objective wrapper the model is scored through. Wrong, and the readouts are
            some other loss reported under this one's column headings.
        tag: The output-directory fallback used when ``general_config.tag`` is absent, as
            ``<tag>-eval``. Wrong, and two models' runs land in one directory and are told apart
            only by timestamp.
        geometry_keys: The constructor keys reconciled against the checkpoint's ``model_kwargs``.
            A key missing here is a key the config may contradict silently; a key here that the
            model does not accept can never match and refuses every run.
        encoder_disclosure: Called with the rebuilt net, returning the encoder-specific half of
            the causality record. What is true of one encoder is not true of the other, and a
            shared key that means nothing in one of them is worse than two honest blocks.
        overrides_path: The committed evaluation override delta merged over a checkpoint's own
            resolved config. Wrong, and the run evaluates the right checkpoint against another
            package's holdout split.
        extra_analyses: Analyses only this model can have, merged into the shared registry in
            declaration order -- after every shared analysis but the ones the runner keeps
            trailing, which read what the steps above them wrote. Empty for a model that adds
            none, which is the common case and says so by omission. A name already in the shared
            registry is a collision rather than an override: silently replacing a shared
            implementation would make two models report different things under one name.
        headline_scalars: Additional ``(name, path into results)`` entries appended to the shared
            headline registry, for what :attr:`extra_analyses` produces. Appended rather than
            merged into the shared tuple, and empty for a model that adds none: the shared
            registry's every path must resolve on a shared run, so a model-specific entry there
            would read as a number every other model failed to produce. A number that stays out of
            the headline stays out of every arm table too, which is why an extra analysis with a
            scalar worth comparing declares it here.
        excluded_analyses: Shared analyses this model's binding removes from the merged registry,
            by name. Empty for every model that can run the whole registry, which is the common
            case and says so by omission.

            It exists because :attr:`extra_analyses` can only *add*, and an architecture without a
            lag attention has no attention distribution to report -- so the alternative to removing
            an analysis by name is feeding it a tensor the model does not compute. That is the one
            outcome worth ruling out here: a proposal norm or a per-lag divergence share reported
            under an attention column is a number a reader would take for an attention allocation,
            and nothing in the output would say otherwise.

            A name that is not in the merged registry raises rather than being ignored, because a
            misspelt exclusion is an analysis that still runs while the binding says it does not.
            The removal shows up in a run's recorded ``analyses_selected``, which is what a reader
            comparing two directories reads; a binding whose exclusions need a *reason* on record
            states it where it declares them.
        collect: The model's own collection pass, or ``None`` for the shared one in
            :mod:`~teb_vae.lag_attn_cfs.eval.collect`. Called exactly as
            :func:`~teb_vae.lag_attn_cfs.eval.collect.collect_tables` is and returning the same
            :class:`~teb_vae.lag_attn_cfs.eval.collect.Collection`, so everything after the pass
            -- the durable tables, the offline re-run, every registered analysis, the headline and
            the sanity block -- is one implementation whichever pass wrote the tables.

            It exists because the shared pass is written against the lag-attention forward: it
            reads the attention weights, the per-lag divergence map and the source-null arm, and
            reduces a latent produced at every stored step. An architecture that computes none of
            those, and whose latent is indexed by decoded anchor, cannot be scored by it -- and the
            one alternative, fabricating the tensors it asks for, is exactly what a lag readout
            under an attention name would be. So such a model supplies the pass that produces the
            shared tables from its own forward, under the shared column names where the quantity
            is the same one and under no name at all where it is not.

    The remaining fields default to this cell's behaviour; a model whose target or input domain
    differs (the raw-patch cell) sets them instead of forking a module:

        replaced_analyses: Shared analysis names whose implementation this model replaces **in
            place** (same name, same position). Unlike a colliding extra this is explicit, and a
            name not in the shared registry raises.
        target_fields: Loader fields that must be loaded and normalized for the target;
            ``None`` is ``preflight.TARGET_FIELDS``.
        shard_guard: ``(config, model) -> None`` raising ``EvalPreconditionUnmet`` when the shards do
            not fit the model; ``None`` is ``preflight.check_declared_widths``.
        required_batch_fields: Fields the loader probe requires on the first batch; ``None`` is
            ``probe.REQUIRED_BATCH_FIELDS``.
        causality_text: Replacements for the causality record's wording-only keys
            (``statement``, ``lag_axis``, ``group_delay_seconds``); any other key raises.
    """

    model_cls: type
    task_cls: type
    tag: str
    geometry_keys: Tuple[str, ...]
    encoder_disclosure: Callable[[Any], Dict[str, Any]]
    overrides_path: Path
    extra_analyses: Mapping[str, Any] = field(default_factory=dict)
    headline_scalars: Tuple[Tuple[str, Tuple[str, ...]], ...] = ()
    excluded_analyses: Tuple[str, ...] = ()
    collect: Optional[Callable[..., Any]] = None
    replaced_analyses: Mapping[str, Any] = field(default_factory=dict)
    target_fields: Optional[Tuple[str, ...]] = None
    shard_guard: Optional[Callable[[Any, Any], None]] = None
    required_batch_fields: Optional[Tuple[str, ...]] = None
    causality_text: Mapping[str, Any] = field(default_factory=dict)


# =================================================================================================
# This cell's binding
# =================================================================================================
#: Constructor keys reconciled against the checkpoint's own ``model_kwargs``.
#:
#: **The rule a key must satisfy is narrower than "it is a constructor parameter", and the reason
#: is that ``preflight.reconcile`` silently skips a key absent from either side**
#: (``if key not in vae_config or key not in model_kwargs: continue``). So a key must be a
#: constructor parameter *and* a ``model_config.VAE_model`` key to be checked at all, and listing
#: one that is not is a silent no-op rather than a refusal. ``tests/test_eval_binding.py`` asserts
#: both halves against the class and against the shipped ``configs/default.yaml``.
#:
#: The sibling's fourteen, plus this cell's two. ``anchor_stride`` decides how many anchors a
#: forward scores and therefore what population every number is computed over; ``lag_floor`` is one
#: of the three quantities the lag-support margin is made of, and a non-zero one silently
#: reintroduces the truncation the shipped geometry does not have.
#:
#: ``prior_availability_input`` is here because it changes **what the KL means**. With it off, the
#: source-conditioned KL contains an availability-clock term the posterior alone was told about;
#: with it on, that term cancels by construction. A checkpoint and a config disagreeing about it
#: would put two different quantities in one column named ``source_conditioned_kl_raw``, and the
#: source-null control -- the one readout that would show it -- is a tier-2 number nobody gates on.
#:
#: ``lag_kv_source`` is here for the same reason: it changes **what the lag axis is**. The keys and
#: values the attention scores are a deep history state under ``encoder`` and a bounded local one
#: under the local arms, so the same profile shape means two different things -- and the resolution
#: floor of every lag readout moves with it. A checkpoint and a config disagreeing about it would
#: put two incomparable profiles in one column.
#:
#: **``causal_warmup_budget_steps`` is deliberately absent, and so are the four resolved tuples.**
#: The budget is a config key but **not** a constructor parameter: the driver resolves it against
#: the shards into ``target_keep_index``, ``target_warmup_steps``, ``source_keep_index`` and
#: ``source_warmup_steps``, and those four are what land in ``model_kwargs``. They are in turn not
#: config keys, so reconciling them here would compare a checkpoint value against nothing and pass
#: every run. They are checked instead by their own guard in ``preflight``, which re-resolves the
#: budget from the configured shards and compares the result against the checkpoint's stamped
#: tuples -- the only comparison that can actually fail. ``decoder_out_channels`` is absent for the
#: mirror-image reason: a parameter of this constructor but of no config, and recoverable from the
#: stamped ``target_keep_index`` anyway.
#:
#: ``persistence_residual`` **is** here, because it changes what the forecast is: with it on the
#: decoder's mean carries a weighted copy of the anchor's own target vector, so every ``nll_*``,
#: every skill comparison against the persistence baseline and every per-channel error is measured
#: on a different predictor. The rebuild takes the checkpoint's value, so a config disagreeing about
#: it would not fail -- it would report the residual model's numbers under the residual-free model's
#: stated architecture.
#:
#: **``horizon_weight_halflife_steps`` is deliberately absent**, on the same ground as
#: ``SCHEDULE_KEYS`` and the objective weights: it re-weights the *training* criterion's horizon
#: axis and no evaluated readout applies it -- this pipeline scores every block unweighted, so its
#: ``nll_*`` and ``pred_gap`` are true log-densities in nats whatever the fit optimised. A half-life
#: edited after the fit therefore changes nothing this run measures, and refusing the run for it
#: would refuse a config that contradicts no reported number.
#:
#: ``forecast_ar_residual`` is part of the density rather than a weight on it, and every evaluated
#: readout applies it -- but it is reconciled only in the transformer cell's tuple, the one cell whose
#: configuration names it; this cell's config never sets it, so here it could only ever be skipped.
#: The model's own value still reaches every readout, because the evaluation rebuilds from the
#: checkpoint's ``model_kwargs``. ``target_scored_horizon`` -- the other density term -- is a
#: constructor vector resolved from two rule keys and the shards and names no config key, so
#: ``preflight.reconcile_with_checkpoint`` re-resolves it from the configured rule and compares the
#: vector instead.
GEOMETRY_KEYS: Tuple[str, ...] = (
    "sequence_length",
    "d_model",
    "d_z",
    "horizon",
    "raw_per_step",
    "warmup_period",
    "c_y",
    "c_u",
    "use_up_st",
    "max_lag",
    "num_heads",
    "d_head",
    "horizon_attention_blocks",
    "causal_norm",
    "anchor_stride",
    "lag_floor",
    "prior_availability_input",
    "lag_kv_source",
    "persistence_residual",
)

#: Analyses only this cell can have, merged onto the shared registry in declaration order. They are
#: registered **here rather than on the shared registry** so that the fork's run order stays
#: readable as "the shared table-driven analyses, then this cell's own" -- and so that the second
#: cfs cell picks every one of them up by binding this pipeline rather than by editing it. The
#: shared registry holds what reads the tables and nothing else; whatever draws this model's own
#: forward, or reads a tensor only a lag-attention forward emits, is registered here.
#:
#: Three are the questions only a causal cell can ask: where in the warm-up staircase the forecast
#: gap lives and whether the run decoded the population its configuration describes (``warmup``);
#: how much of the coupling readout survives zeroing the source, which is the availability-clock
#: hazard no permutation control can see (``source_null``); and the forecast resolved by the
#: frequency band of the target coefficient, which is the readout this target domain has instead of
#: the raw pipeline's phase-domain pair (``spectral_skill``).
#:
#: The fourth is registered here for the mechanism rather than for causality: ``lag_clocks``
#: resolves the lag structure against the two clinical clocks, which any lag-attention cell could
#: ask, and it is an addition **this** package makes that the pipeline it was forked from does not
#: have. The extras are exactly where such an addition goes -- the shared registry's order is the
#: sibling's with the absent analyses left out, and an entry there that the sibling never had would
#: make the two summaries stop being readable side by side.
EXTRA_ANALYSES: Dict[str, Any] = {
    # The three that re-read segments through the loader and draw this model's OWN forward: the
    # per-sample pages through the lag-attentive task's page seams, the per-recording traces
    # off the attention and the per-lag divergence map, and the Captum attributions of the
    # attention mass. Each reaches for the model rather than for a table, and each reads a
    # tensor only a lag-attention forward emits -- so they are registered here, on the binding
    # of the model whose forward they draw, rather than on the shared registry every binding
    # inherits. A model without that forward registers its own under the same three names, so
    # two run directories are read down one layout; the shared registry holds only what reads
    # the tables. Two of them lead the extras; ``attribution`` is registered LAST (below).
    "samples": samples_analysis.run_samples_analysis,
    "recording_traces": recording_traces_analysis.run_recording_traces_analysis,
    "warmup": warmup_analysis.run_warmup_analysis,
    "source_null": source_null_analysis.run_source_null_analysis,
    # The within-recording misalignment control: the same recording's source from another time.
    "time_shift": time_shift_analysis.run_time_shift_analysis,
    # The interventional half of the lag question, beside the observational one. It costs a
    # re-encode and a decode per band per batch, so it is registered after the two cheap causal
    # readouts and before the two that only read tables -- and it is the second analysis in this
    # package permitted to reach for the model on the context, because an intervention on the
    # model's INPUT cannot be served by any table a forward already wrote.
    "occlusion": occlusion_analysis.run_occlusion_analysis,
    # The extent of the lag structure rather than its location: each head's support start and end,
    # the earliest and latest lag the forecast needs (two key-truncation families through the
    # model's own removal mask, by horizon step), whether the attention follows a contraction as it
    # ages, and the data's own contraction-to-deceleration delay -- by class and through labour.
    # It re-attends through the model, so it sits beside the other intervention.
    "lag_extent": lag_extent_analysis.run_lag_extent_analysis,
    # Reads the collected tables and the vector sidecar only, so its position is a reading order
    # rather than a dependency: the lag structure against time before delivery and against the
    # second-stage onset, beside the two clocks that resolve the coupling magnitude.
    "lag_clocks": lag_clocks_analysis.run_lag_clocks_analysis,
    # Immediately after it, because it is the same question asked of a selection rather than of
    # the whole window and the two pages are read together: the scale the clocks' statistics
    # divide out, the lags a geometry-fixed partition says are worth asking about, and the heads
    # the pooled profile averages. Reads the tables and the vector sidecar only.
    "lag_kld_scaled": lag_kld_scaled_analysis.run_lag_kld_scaled_analysis,
    # The posterior event gate: which anchors it shuts, whether the data or the model shut them,
    # and what an open gate buys in KL and forecast gain. Reads the per-anchor table only, and
    # records a skip on a model that builds neither a gate nor a UA mask.
    "event_gate": event_gate_analysis.run_event_gate_analysis,
    # Directly after the gate's own states, because it answers the question they raise: what the
    # run looks like on the anchors where the gate is on, and on those where it is off. It reports
    # the KL, the forecast gain and the lag structure per gate population, against time before
    # delivery, contraction age and the gate value. Reads the per-anchor table and the vector
    # sidecar only.
    "gate_open": gate_open_analysis.run_gate_open_analysis,
    # Directly after the gate populations, because it narrows them: the active anchors (gate on
    # and a KL above the objective's activity threshold) whose KL attribution peaks at a lag
    # beyond lag 0. It lists those anchors and their episodes, places the peaks on the lag axis,
    # and tests their forecast gain against the immediate anchors of the same recordings. Reads
    # the per-anchor table and the vector sidecar only.
    "lag_detected": lag_detected_analysis.run_lag_detected_analysis,
    # Third of the lag-against-the-clocks trio: the same two clocks, read on the ANCHORS that carry
    # the coupling rather than on all of them. It selects anchors by a quantile band of the pooled
    # per-anchor KL and reads the lag structure of the selection off the per-anchor vector sidecar
    # the collection pass writes -- the one input none of the per-sample profiles can stand in
    # for. Reads the tables and both sidecars only; needs no checkpoint.
    "lag_high_kl": lag_high_kl_analysis.run_lag_high_kl_analysis,
    # Last of the extras: it is the only one whose input is a file another step wrote, the
    # kept-axis channel map, so it reads rather than produces.
    "spectral_skill": spectral_skill_analysis.run_spectral_skill_analysis,
    # Classical-ML clustering, classification, and delivery-horizon trajectory over model readouts
    # (recording-level CV; optionally joins ``lag_high_kl`` and ``spectral_skill`` tables).
    "readout_ml": readout_ml_analysis.run_readout_ml_analysis,
    # After every analysis whose table it joins: ``attribution_bands.pdf`` draws the occlusion
    # deltas from ``occlusion`` and the band skill from ``spectral_skill``, read off disk, so
    # registered before them it drew neither on a fresh run directory. Selection never reorders,
    # so ``--only occlusion,spectral_skill,attribution`` runs in this order too.
    "attribution": attribution_analysis.run_attribution_analysis,
}

#: What those analyses put in the headline block, which is the only block an arm table reads --
#: appended to the shared registry rather than added to it, because every path in *that* tuple must
#: resolve on a run of every model that uses this pipeline.
#:
#: ``coupling_minus_clock_nats`` is the load-bearing entry and it is registered unconditionally.
#: The verdict it belongs to has **no threshold** by schema default, which makes it INCONCLUSIVE;
#: the committed override delta sets one from the observed spread. Either way the *measurement*
#: reaches every arm table, which is what let the threshold be set from data rather than
#: guessed. A number that stays out of the headline stays out of every arm table too.
#:
#: The two geometry guards are here for the mirror-image reason: they are exact structural numbers
#: rather than statistics, and an arm table whose rows disagree about the anchor count is an arm
#: table comparing two populations.
#:
#: The five per-band gaps come through here rather than through the shared tuple because no other
#: cell in the grid has a channel axis that *is* a frequency axis. Every band the shared table
#: declares gets a column whether or not a given dataset had channels in it, so an arm comparison's
#: column set does not change with the shards.
#:
#: **Every path is keyed all the way down.** Each of the three analyses assembles a flat block of
#: finite scalars for exactly this purpose, as the shared ``coupling`` analysis already does, rather
#: than being indexed into by position: a path whose last step is a list index resolves to the wrong
#: row the day a metric is added above it, and nothing in the artifact would say so.
#: Result blocks the cfs COLLECTION pass writes itself (``metrics.evaluate``), which a headline path
#: may start from beside an extra analysis's name: ``mc_error`` is the gate column's Monte Carlo
#: error, measured from the draws the pass took, so it belongs to the pass rather than to any
#: analysis run after it. Declared rather than implied so a path starting anywhere else still fails.
COLLECTION_HEADLINE_BLOCKS: Tuple[str, ...] = ("mc_error",)

HEADLINE_SCALARS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    # The gate column's own Monte Carlo error: the K draws' error in pred_gap_mc_nats itself.
    ("pred_gap_mc_se_nats", ("mc_error", "pred_gap_mc_se_nats")),
    ("pred_gap_mc_half_k_nats", ("mc_error", "pred_gap_mc_half_k_nats")),
    ("kld_source_null_nats", ("source_null", "difference", "kld_source_null_nats")),
    ("coupling_minus_clock_nats", ("source_null", "difference", "coupling_minus_clock_nats")),
    ("coupling_minus_clock_ci_lo", ("source_null", "difference", "ci_lo")),
    ("coupling_minus_clock_ci_hi", ("source_null", "difference", "ci_hi")),
    # ... and the same quantity resolved by lag. Four scalars rather than one, because a peak
    # position is unreadable alone on this axis: the share says how concentrated the peak is, the
    # degeneracy flag says whether the position means anything at all -- entmax15 assigns lags
    # exactly zero, so a flat profile still has a confident argmax -- and the rectified fraction
    # says how much signed mass had to be discarded to take a share in the first place.
    #
    # Band-INDEPENDENT paths on purpose: the band shares are keyed by a name an operator chooses
    # in `occlusion_bands`, so a headline path into them would break on any run that renamed one.
    # The shares stay in the analysis block, where a reader has the partition beside them.
    (
        "clock_excess_argmax_lag_step",
        ("source_null", "lag", "clock_excess_argmax_lag_step"),
    ),
    ("clock_excess_peak_share", ("source_null", "lag", "clock_excess_peak_share")),
    ("clock_excess_degenerate", ("source_null", "lag", "clock_excess_degenerate")),
    (
        "clock_excess_rectified_frac",
        ("source_null", "lag", "clock_excess_rectified_frac"),
    ),
    ("pred_gap_warm_lo_nats", ("warmup", "headline", "pred_gap_warm_lo_nats")),
    ("pred_gap_warm_mid_nats", ("warmup", "headline", "pred_gap_warm_mid_nats")),
    ("pred_gap_warm_hi_nats", ("warmup", "headline", "pred_gap_warm_hi_nats")),
    ("source_lag_warmth_frac_st", ("warmup", "headline", "source_lag_warmth_frac_st")),
    ("source_lag_warmth_frac_ph", ("warmup", "headline", "source_lag_warmth_frac_ph")),
    ("anchors_per_sample", ("warmup", "geometry_guards", "anchors_per_sample")),
    ("target_warm_frac", ("warmup", "geometry_guards", "target_warm_frac")),
    (
        "spectral_gap_slow_baseline_nats",
        ("spectral_skill", "headline", "pred_gap_slow_baseline_nats"),
    ),
    (
        "spectral_gap_deceleration_nats",
        ("spectral_skill", "headline", "pred_gap_deceleration_nats"),
    ),
    (
        "spectral_gap_variability_nats",
        ("spectral_skill", "headline", "pred_gap_variability_nats"),
    ),
    (
        "spectral_gap_beat_to_beat_nats",
        ("spectral_skill", "headline", "pred_gap_beat_to_beat_nats"),
    ),
    ("spectral_gap_unknown_nats", ("spectral_skill", "headline", "pred_gap_unknown_nats")),
    # The interventional readout's own, and deliberately a **scalar rather than a verdict**: how
    # much a forecast loses without a band of source is a measurement whose healthy range nothing
    # has established, and a threshold guessed before the first production runs would decide a
    # pass or a fail on exactly the run that was going to measure it. Registered so the number
    # reaches every arm table from the first run, which is what lets a threshold be set from data.
    #
    # Four entries rather than one, because the winning band's delta is unreadable alone: the band
    # NAME says which lags it was, the peak horizon step says where over the forecast it landed,
    # and the live fraction says whether there was any source in the band to remove -- a band deep
    # in the warm-up scores near zero for a reason that is about the geometry.
    ("occlusion_peak_band", ("occlusion", "headline", "band")),
    ("occlusion_peak_band_delta_nats", ("occlusion", "headline", "delta_total_nats")),
    ("occlusion_peak_band_horizon_step", ("occlusion", "headline", "peak_horizon_step")),
    ("occlusion_peak_band_live_fraction", ("occlusion", "headline", "live_fraction")),
    # The high-KL selection's own. The threshold first, because every other number in the block is
    # conditional on it and two arms with different thresholds selected different anchors; then
    # the high band's centroid and total over recordings, and the hot-lag set's size and the share
    # of the attribution that lands on it. All five are means over RECORDINGS of whole-recording
    # values, the unit every arm-table comparison is made in.
    ("high_kl_threshold_nats", ("lag_high_kl", "headline", "high_kl_threshold_nats")),
    ("high_kl_centroid_kl_s", ("lag_high_kl", "headline", "high_kl_centroid_kl_s")),
    ("high_kl_total_nats", ("lag_high_kl", "headline", "high_kl_total_nats")),
    ("hot_lag_count", ("lag_high_kl", "headline", "hot_lag_count")),
    ("hot_lag_share_kl", ("lag_high_kl", "headline", "hot_lag_share_kl")),
    # ... and whether any of it is USEFUL, in forecast space: the high band's mean forecast gain
    # over recordings, its paired difference against the rest band's, and the share of high-KL
    # anchors that are also high-gain anchors (0.3 is what independence would give).
    ("high_kl_pred_gap_nats", ("lag_high_kl", "headline", "high_kl_pred_gap_nats")),
    (
        "high_minus_rest_pred_gap_nats",
        ("lag_high_kl", "headline", "high_minus_rest_pred_gap_nats"),
    ),
    ("high_gain_overlap_share", ("lag_high_kl", "headline", "high_gain_overlap_share")),
    # The posterior event gate's own. The learned gate over the anchors whose UA keys are open,
    # the applied gate over all anchors, and the share of anchors in each of the four states.
    # The forced share is a property of the data's UA mask; the model-shut share is the model's
    # decision. ``None`` on a model without a gate or a UA mask.
    ("event_gate_learned_mean", ("event_gate", "headline", "learned_gate_mean_open_keys")),
    ("event_gate_applied_mean", ("event_gate", "headline", "applied_gate_mean")),
    ("event_gate_forced_shut_frac", ("event_gate", "headline", "forced_shut_frac")),
    ("event_gate_model_shut_frac", ("event_gate", "headline", "model_shut_frac")),
    ("event_gate_open_frac", ("event_gate", "headline", "open_frac")),
    ("event_gate_kl_spearman", ("event_gate", "headline", "gate_kl_spearman")),
    # The run split by gate regime: the share of anchors with the gate on, and how much of the
    # run's mean KL and mean forecast gain the gate-on and the gate-off anchors each supply. These
    # four are sums over a population divided by ALL scored anchors, so each is finite whenever
    # the analysis runs, an empty population included; the per-population means, which are not,
    # stay in the analysis's own headline block. ``None`` on a model without a gate or a UA mask.
    ("gate_on_frac", ("gate_open", "headline", "gate_on_frac")),
    ("gate_on_kl_contribution_nats", ("gate_open", "headline", "gate_on_kl_contribution_nats")),
    (
        "gate_on_gain_mc_contribution_nats",
        ("gate_open", "headline", "gate_on_gain_mc_contribution_nats"),
    ),
    (
        "gate_off_gain_mc_contribution_nats",
        ("gate_open", "headline", "gate_off_gain_mc_contribution_nats"),
    ),
)


#: The model this pipeline evaluates by default.
#:
#: ``model_cls`` and ``task_cls`` are what a checkpoint is rebuilt through, so a wrong one either
#: refuses by name or -- if the two constructors happen to accept the same keys -- evaluates one
#: architecture under another's name. The tag decides where a run with no configured tag lands.
#:
#: ``encoder_disclosure`` is ``preflight.cfs_encoder_disclosure``, which reports ``causal_norm`` and
#: ``n_causalized_norms`` -- the recurrent encoder's own guard, and the only part of this cell's
#: causality record that is a property of the *encoder*. Everything else that record carries (the
#: one-sidedness, the group delays, the resolved warm-up budget, the anchor geometry and the measured
#: lag support) is a property of the target domain, is true of both cfs cells, and is therefore owned
#: by the shared half of ``preflight.causality_disclosure`` rather than by either binding.
CFS_BINDING = ModelBinding(
    model_cls=SeqVaeLagAttnCfs,
    task_cls=SeqVaeLagAttnCfsTask,
    tag="lag_attn_cfs",
    geometry_keys=GEOMETRY_KEYS,
    encoder_disclosure=cfs_encoder_disclosure,
    overrides_path=DEFAULT_OVERRIDES_PATH,
    extra_analyses=EXTRA_ANALYSES,
    headline_scalars=HEADLINE_SCALARS,
)
