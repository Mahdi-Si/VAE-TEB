r"""The input-side half of one-sidedness: the warm-up mask, the lag floor and the anchor tiling.

:class:`CausalWarmupInputs` is the counterpart of
:class:`~teb_vae.lag_attn_cfs.nets.causal_feature_target.CausalFeatureForecastTarget`. That mixin
owns what changes about the *target* when the coefficients contain no future; this one owns what
changes about the *inputs* and about which anchors are decoded at all. Together they are the whole
of this target domain, and neither names an encoder -- which is what lets both cells of the encoder
axis compose the same two objects and differ only in the architecture underneath them.

Three additions, each of which exists because the coefficients are one-sided:

**The input warm-up.** A one-sided filter's output before $W'_c$ is a function of assumed
pre-recording history, and the stored values there are *real floats* -- not zeroed, not NaN --
normalised with constants accumulated while deliberately excluding exactly that region. They are
masked away and announced inside the availability adapter, which already holds the tensor that does
both. The vectors travel under **new** constructor keywords, ``target_warmup_steps`` and
``source_warmup_steps``: ``target_delays`` reaches ``ChannelDelay``, which *shifts* rather than
masks, and no model composing this mixin accepts it.

**The channel alignment.** A one-sided filter is also *stale* by its own composed group delay, and
those delays span thirteen minutes across a stream -- so reading the whole channel vector at one
step index asserts an instant the entries do not share. When a reference is configured the gate
stops being a pure gather and shifts each survivor by $d_c$ onto it, which is the one place in this
family where ``ChannelDelay`` does anything. The mask must then move with it:
:meth:`CausalWarmupInputs._build_adapter` announces $W'_c + d_c$, because a gathered-and-delayed
channel is honest only once the step index has reached both.

**The anchor tiling.** The forecast cannot begin at the model's own short warm-up, because the
slowest kept target channel is not honest until its own warm-up $B$ has passed; and once the floor
is that high the dense anchor range costs a $(B, T_{\mathrm{valid}} - F, H, C)$ tensor five times over
for windows that overlap
$(H-1)/H$. The forward therefore decodes a *tiled* anchor set,

$$\mathcal A(\varphi) = \{\, F + \varphi + kS \;:\; k \ge 0,\; F + \varphi + kS < T_{\mathrm{valid}} \,\},$$

returning the indices and their validity companion so the objective, the diagnostics and the figures
all read the same set. Both $\varphi$ and $S$ are **arguments**, never derived from ``self.training``:
the diagnostic callback calls ``eval()`` during training and then the objective, so a mode-derived
geometry would make ``total_loss`` a function of the dropout switch.

**The lag validity floor.** Lag attention searches back $L - 1$ steps from an anchor, into a region
where much of the source is still inside its own warm-up. ``lag_floor`` generalises the mask from
$\mathbb 1[t - \ell \ge 0]$ to $\mathbb 1[t - \ell \ge F_u]$; it ships at $0$, where it is bitwise
the sibling's, and exists so the residual is measurable rather than argued about.

**And a fourth, which is about the KL rather than about the inputs.** The warm-up is announced to
the source pathway, so the *posterior* is told which source channels have arrived -- and the prior,
conditioning on the target alone, was not. That asymmetry puts a term in the KL that neither branch
could have learned from the data: a deterministic function of $t$, identical for every recording,
arriving in the readout as though the source had informed the forecast. Under
``prior_availability_input`` the prior is given it too, so it cancels rather than being measured and
subtracted afterwards.

**What the prior is given is not the announcement itself**, and the distinction is the whole of
:meth:`CausalWarmupInputs._prior_clock`. The staircase $\mathbb 1[t \ge W'_c + d_c]$ is constant on
every scored anchor once every *source* channel is warm by the floor -- the floor refusal
guarantees that for the target stream only, and the shipped configs secure it for the source by
naming the channels whose warm-up fits the floor (``causal_source_channels``) -- so a prior
conditioned on it gains an offset its biases already span. What survives past the floor is the
source **encoder's memory** of the arrivals, and
the prior is therefore conditioned on the encode of a **zeroed** source stream: the same tensor the
source-null control feeds the posterior, carrying no information about the source's values, detached
so no gradient couples the two pathways.

**Why the constructor is not here.** Every other member below is identical text for both cells, but
``__init__`` cannot be: the experiment driver builds a run's kwargs by sweeping
``inspect.signature(MODEL_CLS.__init__)``, so each cell has to write out *its own* architecture's
keyword list in full -- a ``**kwargs`` signature would forward four keys and silently build an
all-defaults model. What is shared instead is the work: :meth:`CausalWarmupInputs._set_causal_inputs`
before the base constructor and :meth:`CausalWarmupInputs._validate_causal_geometry` after it, so
each cell's constructor is a signature plus two calls and holds no validation of its own.
"""
from __future__ import annotations

import math
from typing import Dict, NamedTuple, Optional, Sequence, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from teb_vae.lag_attn.nets.delays import ChannelGate
from teb_vae.lag_attn.nets.encoders import AvailabilityInputAdapter
from teb_vae.lag_attn_cfs.nets.irf_source import IrfSourceHead
from teb_vae.lag_attn_rws.nets.model import SATURATION_FRAC

#: The constructor keywords this mixin owns, i.e. the ones a composing model must **not** forward to
#: its base under their own names. Named once here rather than repeated in each cell's ``locals()``
#: filter: a keyword added to the mixin and forgotten in one cell's filter would be passed to a base
#: that does not take it, which is loud -- but a keyword *removed* here and left in a filter would be
#: dropped on the floor, which is not.
#:
#: The last two are the exception that proves the rule: they *are* forwarded, but **renamed** to the
#: base's ``target_delays`` / ``source_delays``, which is why they must be excluded here or they
#: would arrive twice. Their own names are new rather than the base's because a run configures a
#: *reference* and gets shifts, while the base's names carry the two-sided reach guard's -- and
#: these cells still refuse those by name, since the reach quantile is measured on a bank that did
#: not produce these coefficients.
CAUSAL_ONLY_KEYWORDS: Tuple[str, ...] = (
    "target_warmup_steps",
    "source_warmup_steps",
    "anchor_stride",
    "lag_floor",
    "target_weight_st",
    "target_weight_ph",
    "target_align_delays",
    "source_align_delays",
    "target_novelty_frac",
    "target_forecast_shift",
    "target_scored_horizon",
    "forecast_ar_residual",
    "forecast_ar_max",
    "target_scored_start",
    "forecast_student_nu",
    "source_quality_mask",
    "source_mask_mode",
    "source_running_gap_keys",
    "decoder_logvar_clamp",
)

#: The two values of ``source_running_gap_keys``. ``'keep'`` is the model before the keyword
#: existed; ``'remove'`` takes, per anchor, every key whose value can rest on bridged UA after the
#: anchor out of the lag attention. See :meth:`CausalWarmupInputs.attend_lagged_source`.
SOURCE_RUNNING_GAP_MODES: Tuple[str, ...] = ("keep", "remove")

#: The three ways ``source_quality_mask`` can apply the UA step mask. ``'hard'`` removes the keys
#: of bad steps and shuts the posterior where none is left. ``'soft'`` keeps every key, gives the UA
#: adapter each channel's validity as an input, and adds two learned terms on bad keys: a per-head
#: score bias and a gate term on the attention mass they get. ``'input'`` keeps every key and gives
#: the adapter the validity input only: no score bias and no gate term, so whatever the model does
#: with a bad step it learns through the source representation alone. See
#: :meth:`CausalWarmupInputs.attend_lagged_source`.
SOURCE_MASK_MODES: Tuple[str, ...] = ("hard", "soft", "input")

#: The modes that keep every key and feed the validity to the UA adapter.
SOFT_MASK_MODES: Tuple[str, ...] = ("soft", "input")

#: The two UA paths. ``'lag_attn'`` is the lag attention, the event gate and the posterior shift.
#: ``'irf'`` builds none of them: an impulse response fitted on the segment's own past shifts the
#: detached base forecast (:mod:`~teb_vae.lag_attn_cfs.nets.irf_source`). See
#: :meth:`CausalWarmupInputs._build_irf_source_path`.
SOURCE_PATHS: Tuple[str, ...] = ("lag_attn", "irf")

#: What a composing constructor removes from its own ``locals()`` before forwarding the rest to the
#: base. ``__class__`` appears because a method referencing ``super()`` gets an implicit closure
#: cell of that name in its locals.
FORWARDED_EXCLUSIONS: Tuple[str, ...] = ("self", "__class__") + CAUSAL_ONLY_KEYWORDS


class LaggedSourceAttention(NamedTuple):
    r"""What :meth:`CausalWarmupInputs.attend_lagged_source` returns.

    Attributes:
        alpha: Attention weights ``(B, T, M, L)`` in lag order.
        heads: Per-head attended summaries ``(B, T, M, d_head)``.
        gate: The gate the posterior head applies ``(B, T, 1)``, or ``None`` when the model has
            neither an event gate nor a hard mask.
        event_gate: The gate returned and charged as ``event_gate``: the effective gate
            $g_t\,o_t$ in the hard mode and under running-gap removal, the learned gate in the
            soft mode without removal, ``None`` without a gate.
        event_gate_learned: The learned gate before the mask closes it: in the hard mode, and in
            the soft and input modes under running-gap removal. ``None`` otherwise, where nothing
            closes the gate and it equals ``event_gate``. In the input mode without a learned
            gate it is ``None`` too.
        source_open: $o_t$ ``(B, T)``: $\exists \ell: K_{t\ell} \wedge \lnot R_{t\ell}$ in the hard
            mode ($R \equiv 0$ without removal), and
            $\exists \ell: \mathrm{lag\_mask}_{t\ell} \wedge \lnot R_{t\ell}$ in the soft and
            input modes under running-gap removal. ``None`` in the soft and input modes without
            removal, and without a quality mask.
        invalid_mass: The soft or input mode's attention mass on invalid keys per head
            ``(B, T, M)``, else ``None``.
    """

    alpha: torch.Tensor
    heads: torch.Tensor
    gate: Optional[torch.Tensor]
    event_gate: Optional[torch.Tensor]
    event_gate_learned: Optional[torch.Tensor]
    source_open: Optional[torch.Tensor]
    invalid_mass: Optional[torch.Tensor]


def _refuse_phase_outside(phase: torch.Tensor, stride: int) -> None:
    r"""Refuse a tile phase outside $[0, S)$, naming the offending value.

    Args:
        phase: Integer phases, on any device.
        stride: The stride $S$.

    Raises:
        ValueError: If any phase is negative or at or above the stride.
    """
    outside = (phase < 0) | (phase >= stride)
    if bool(outside.any()):
        offending = int(phase[outside][0])
        raise ValueError(
            f"anchor_phase {offending} is outside [0, anchor_stride) = [0, {stride}). The "
            f"anchor set truncates rather than rotating, so a phase at or above the stride "
            f"drops leading anchors instead of shifting the grid -- and at stride 1 the only "
            f"admissible phase is 0."
        )


class CausalWarmupInputs:
    r"""The warm-up mask, the lag floor and the tiled anchor set, for any encoder architecture.

    A plain-object mixin, placed **first** in a composing model's bases so its ``_build_adapter``,
    ``build_lag_mask`` and ``forward`` win method resolution over the architecture's own. It is
    always composed alongside
    :class:`~teb_vae.lag_attn_cfs.nets.causal_feature_target.CausalFeatureForecastTarget`, whose
    ``_check_anchor_floor``, ``_resolve_target_warm_frac``, ``_resolve_warm_tertiles``,
    ``_resolve_novelty_tertiles``, ``_resolve_block_warm_steps`` and ``SOURCE_BLOCK_SPLIT`` the
    geometry resolution below calls --
    the two mixins are the two halves of one target domain and neither is meaningful without the
    other.

    Attributes:
        target_warmup_steps: The per-survivor warm-up the target stream is masked and announced at,
            in decimated steps of the trimmed window, or ``None`` for a stream with no budget.
            Public because the diagnostic figures draw the boundary and must draw the one the model
            was built with, not a re-resolved guess at it.
        source_warmup_steps: The same for the source stream.
        anchor_stride: $S$, the spacing between decoded anchors.
        lag_floor: $F_u$, the earliest source step lag attention may read.
        target_forecast_shift: $s_c$ per surviving target channel -- which stored step each scored
            element reads, relative to its own index -- or ``None`` for the stored clock. Public
            for the reason the warm-up vectors are: the target-side mixin's gather, the mask
            pooling and the diagnostic figures must all read the one the model was built with.
    """

    target_warmup_steps: Optional[Tuple[int, ...]]
    source_warmup_steps: Optional[Tuple[int, ...]]
    anchor_stride: int
    lag_floor: int
    target_forecast_shift: Optional[Tuple[int, ...]]

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def _set_causal_inputs(
        self,
        *,
        horizon: int,
        target_keep_index: Optional[Sequence[int]],
        target_warmup_steps: Optional[Sequence[int]],
        source_keep_index: Optional[Sequence[int]],
        source_warmup_steps: Optional[Sequence[int]],
        anchor_stride: int,
        lag_floor: int,
        target_forecast_shift: Optional[Sequence[int]] = None,
        source_quality_mask: bool = False,
        source_mask_mode: str = "hard",
        source_running_gap_keys: str = "keep",
    ) -> None:
        r"""Validate this mixin's keywords and set them, **before** the base constructor runs.

        Before, and not after, because the base's constructor builds the input adapters and
        :meth:`_build_adapter` reads two of these to do it. Everything checked here is checkable
        without the geometry the base resolves; what needs it is in
        :meth:`_validate_causal_geometry`.

        Args:
            horizon: $H$, which bounds the stride -- above it the decoded windows leave gaps, so
                target steps between two tiles would never be scored at any phase.
            target_keep_index: The target stream's surviving-channel indices, read only to refuse
                the one arrangement that would misroute a warm-up vector.
            target_warmup_steps: $W'_c$ per **surviving** target channel, positional against
                ``target_keep_index``. ``None`` builds no warm-up mask, which is the ungated model.
            source_keep_index: The same for the source stream.
            source_warmup_steps: The same for the source stream.
            anchor_stride: $S$, the spacing between decoded anchors, in $[1, H]$.
            lag_floor: $F_u$, the earliest source step lag attention may read.
            target_forecast_shift: $s_c$ per surviving target channel, positional against
                ``target_keep_index``: the forecast target's element at anchor $t$, horizon step
                $\tau$, reads stored step $t + 1 + \tau + s_c$. Signed and single-signed -- the
                resolver's ``physical`` clock is all-advance, its ``input`` clock all-delay -- and
                ``None`` (or all zeros) is each channel's own stored index, which every run before
                the keyword existed scored. A tuple rather than a buffer because it is set before
                the module machinery exists; the target-side mixin turns it into indices per call.
            source_quality_mask: Require a per-sample source-validity mask in every forward
                (``source_valid``) and apply it: bad source steps are removed from the lag keys,
                and an anchor with no valid key keeps its posterior on the prior. ``False``, the
                default, refuses the mask and builds a model bitwise identical to one built before
                the keyword existed. It adds no parameter and no buffer.
            source_mask_mode: How the mask is applied, one of :data:`SOURCE_MASK_MODES`.
                ``'hard'`` -- the default -- is the behaviour described above, bitwise.
                ``'soft'`` keeps the keys of bad steps and gives the model the mask as an input
                instead; it needs ``source_quality_mask`` and adds three zero-initialised
                parameters, built by :meth:`_build_soft_source_mask`. ``'input'`` keeps the keys
                too, but the mask enters only as the UA adapter's per-channel input: one
                zero-initialised parameter, no score bias and no gate term.
            source_running_gap_keys: One of :data:`SOURCE_RUNNING_GAP_MODES`. ``'keep'`` -- the
                default -- is the model before the keyword existed, bitwise. ``'remove'`` makes
                every forward require ``source_key_removed``, the per-anchor removal mask
                $R_{t\ell}$ of :func:`~teb_vae.lag_attn_cfs.ua_tolerance.removed_keys`, and takes
                those keys out of the lag attention in both mask modes. It needs
                ``source_quality_mask``, because the removal is applied to the quality key mask
                and travels beside ``source_valid``. It adds no parameter and no buffer.

        Raises:
            ValueError: If ``anchor_stride`` is outside $[1, H]$, if ``lag_floor`` is negative, if
                a warm-up vector arrives without its keep-index, if a forecast shift arrives
                without its keep-index or mixes signs, if ``source_mask_mode`` is unknown or
                ``'soft'`` without ``source_quality_mask``, or if ``source_running_gap_keys`` is
                unknown or ``'remove'`` without ``source_quality_mask``.
        """
        if not 1 <= int(anchor_stride) <= int(horizon):
            raise ValueError(
                f"anchor_stride must be in [1, horizon] = [1, {int(horizon)}], got "
                f"{anchor_stride}. Below 1 there is no anchor set; above the horizon the decoded "
                f"windows leave gaps, so target steps between two tiles would never be scored at "
                f"any phase."
            )
        if int(lag_floor) < 0:
            raise ValueError(f"lag_floor must be >= 0, got {lag_floor}")
        self.source_quality_mask = bool(source_quality_mask)
        if source_mask_mode not in SOURCE_MASK_MODES:
            raise ValueError(
                f"source_mask_mode must be one of {SOURCE_MASK_MODES}, got {source_mask_mode!r}"
            )
        if source_mask_mode in SOFT_MASK_MODES and not self.source_quality_mask:
            raise ValueError(
                f"source_mask_mode={source_mask_mode!r} needs source_quality_mask=True: the mode "
                f"gives the model the UA step mask as an input, so every forward must carry "
                f"source_valid."
            )
        self.source_mask_mode = str(source_mask_mode)
        if source_running_gap_keys not in SOURCE_RUNNING_GAP_MODES:
            raise ValueError(
                f"source_running_gap_keys must be one of {SOURCE_RUNNING_GAP_MODES}, got "
                f"{source_running_gap_keys!r}"
            )
        if source_running_gap_keys == "remove" and not self.source_quality_mask:
            raise ValueError(
                "source_running_gap_keys='remove' needs source_quality_mask=True: the removal "
                "mask is applied to the quality key mask, and it travels as the forward's seventh "
                "argument, after source_valid."
            )
        self.source_running_gap_keys = str(source_running_gap_keys)

        # The two vectors are positional against their keep-indices, and the adapters are told
        # apart by which gate they were built for -- so a warm-up arriving without its keep-index
        # would leave both gates ``None`` and route the target's vector into both streams.
        for stream, warmup, keep in (
            ("target", target_warmup_steps, target_keep_index),
            ("source", source_warmup_steps, source_keep_index),
        ):
            if warmup is not None and keep is None:
                raise ValueError(
                    f"{stream}_warmup_steps was given without {stream}_keep_index. The warm-up "
                    f"vector is positional against the surviving channels, so the two are "
                    f"resolved together and travel together; a keep-index covering every channel "
                    f"is still an explicit keep-index."
                )

        # The same misrouting refusal as the warm-up's: the shift is positional against the
        # surviving channels, so without the keep-index there is no axis it could be positional
        # into. Mixed signs are refused because no resolver clock produces them -- the physical
        # clock is all-advance and the input clock all-delay -- so a mixed vector is two clocks
        # spliced together, and every downstream formula (floor, ceiling, persistence clamp) would
        # quietly evaluate each half against the other's geometry.
        if target_forecast_shift is not None:
            if target_keep_index is None:
                raise ValueError(
                    "target_forecast_shift was given without target_keep_index. The shift is "
                    "positional against the surviving target channels, so the two are resolved "
                    "together and travel together."
                )
            shifts = tuple(int(step) for step in target_forecast_shift)
            if shifts and min(shifts) < 0 < max(shifts):
                raise ValueError(
                    f"target_forecast_shift mixes signs (min {min(shifts)}, max {max(shifts)}). "
                    f"Each forecast clock is single-signed -- 'physical' advances, 'input' delays "
                    f"-- so a mixed vector names no clock and its two halves would be checked "
                    f"against each other's geometry."
                )
            target_forecast_shift = shifts

        self.target_warmup_steps = None if target_warmup_steps is None else tuple(
            int(step) for step in target_warmup_steps
        )
        self.source_warmup_steps = None if source_warmup_steps is None else tuple(
            int(step) for step in source_warmup_steps
        )
        self.anchor_stride = int(anchor_stride)
        self.lag_floor = int(lag_floor)
        self.target_forecast_shift = target_forecast_shift

    @property
    def anchor_ceiling(self) -> int:
        r"""One past the last decodable anchor: $T_{\mathrm{valid}} - \max(0, \max_c s_c)$.

        The geometry's own ceiling is $T_{\mathrm{valid}} = T - H$, one past the last anchor whose
        window fits the stored grid. Under an **advancing** forecast clock the window's far element
        reads stored step $t + H - 1 + s_c$, so the last $\max_c s_c$ of those anchors read past
        the end of the record and do not exist; a delaying or absent shift moves nothing. A
        property rather than a stored int so it can never disagree with the shift it is derived
        from, and read by everything that used to read ``geometry.t_valid`` as the anchor bound --
        the anchor builder, the stride-feasibility refusal and the dense forecast-target range.
        ``geometry`` itself is untouched: its $T_{\mathrm{valid}}$ still bounds the mask shapes
        and the raw cells' dense decode, which know nothing of a forecast clock.
        """
        shift = getattr(self, "target_forecast_shift", None)
        if not shift:
            return int(self.geometry.t_valid)
        return int(self.geometry.t_valid) - max(0, max(shift))

    def _set_decoder_logvar_clamp(
        self, decoder_logvar_clamp: Optional[Sequence[float]] = None
    ) -> None:
        r"""Give the shared decoder its own log-variance bound, **after** the base constructor.

        The base builds the decoder with the shared ``logvar_clamp``, which also bounds the prior
        and the posterior heads. A decoder pinned on that floor cannot express a narrower forecast
        without the prior and posterior moving too, so this keyword bounds the decoder alone:

        $$\log\hat\sigma^2 = \mathrm{lo}_d + (\mathrm{hi}_d - \mathrm{lo}_d)\,\sigma(r).$$

        The bound is applied at every decoder call, so setting the attribute after construction
        is enough and the state dict is unchanged. Under ``head_init_calibration`` the base seeds
        the log-variance bias at the pre-image of $0$ under the SHARED bound; that bias is moved
        to the pre-image of $0$ under the decoder's bound, $\log(-\mathrm{lo}_d/\mathrm{hi}_d)$,
        so the decoder still starts at $\sigma = 1$. That is an initialisation only, and a loaded
        checkpoint overwrites it.

        Args:
            decoder_logvar_clamp: $(\mathrm{lo}_d, \mathrm{hi}_d)$, or ``None`` -- the default --
                for the shared ``logvar_clamp``, which is the model before the keyword existed.

        Raises:
            ValueError: If the bound is not two numbers with $\mathrm{lo}_d < \mathrm{hi}_d$.
        """
        if decoder_logvar_clamp is None:
            self.decoder_logvar_clamp = None
            return
        bound = tuple(float(value) for value in decoder_logvar_clamp)
        if len(bound) != 2 or not bound[0] < bound[1]:
            raise ValueError(
                f"decoder_logvar_clamp must be (lo, hi) with lo < hi, got {decoder_logvar_clamp!r}"
            )
        self.decoder_logvar_clamp = bound
        self.decoder.logvar_clamp = bound
        lo, hi = bound
        if bool(getattr(self, "head_init_calibration", False)) and lo < 0.0 < hi:
            with torch.no_grad():
                self.decoder.logvar_head.bias.fill_(math.log(-lo / hi))

    @property
    def decoder_logvar_bound(self) -> Tuple[float, float]:
        r"""The bound the decoder applies to its log-variance, $(\mathrm{lo}_d, \mathrm{hi}_d)$.

        ``decoder_logvar_clamp`` when the model was built with it, the shared ``logvar_clamp``
        otherwise. Read off the decoder itself, which is the module that applies it, so a reader
        of the forecast's log-variance (the floor and ceiling fractions, the calibration census)
        cannot use another bound than the one in force.
        """
        lo, hi = self.decoder.logvar_clamp
        return float(lo), float(hi)

    def _validate_causal_geometry(self) -> None:
        r"""Check what only the base's resolved geometry can decide, and resolve the readouts.

        Called immediately after ``super().__init__``. Two refusals and one resolution, in that
        order: a stride wider than the anchor span leaves some phase with no anchor at all; a floor
        below what the kept target channels require scores assumed pre-recording history as signal;
        and the four readout constants are functions of the resolved budget and the geometry, so
        they are resolved once here rather than per batch.

        The floor check is given the gate's **shifts** as well as the warm-up, read off the built
        gate rather than off a constructor argument for the reason :meth:`_build_adapter` gives.
        An unaligned gate hands it a vector of zeros, which is the argument's inert value and
        reproduces the refusal this cell has always made. The forecast clock's shift is passed
        too, because it moves the *scored-target* half of the same floor.

        Both anchor checks run against :attr:`anchor_ceiling` rather than ``geometry.t_valid``:
        under an advancing forecast clock the trailing anchors do not exist, and a stride admitted
        against the longer span could still leave a phase with no anchor.

        Raises:
            ValueError: If the stride leaves a phase with no anchor, or if ``warmup_period`` is
                below the floor the kept channels require.
        """
        if self.anchor_stride > self.anchor_ceiling - self.warmup_period:
            advance = (
                ""
                if self.anchor_ceiling == self.geometry.t_valid
                else (
                    f" (T_valid {self.geometry.t_valid} less the forecast clock's largest "
                    f"advance {self.geometry.t_valid - self.anchor_ceiling})"
                )
            )
            raise ValueError(
                f"anchor_stride={self.anchor_stride} leaves no anchor at phase "
                f"{self.anchor_stride - 1}: the first would be "
                f"{self.warmup_period + self.anchor_stride - 1}, against an anchor ceiling of "
                f"{self.anchor_ceiling}{advance} and warmup_period={self.warmup_period}. A "
                f"sample drawn at that phase would contribute no forecast at all, and nothing "
                f"downstream reports an empty anchor row."
            )
        floor_args = [
            self.warmup_period,
            self.target_warmup_steps or (),
            ()
            if self.target_gate is None
            else tuple(int(shift) for shift in self.target_gate.delay.delay_steps),
        ]
        # Appended only when a forecast clock exists, not as an empty default: the raw-target
        # cells override ``_check_anchor_floor`` with the three-argument signature -- a raw sample
        # has no clock to re-index -- and only the feature cells' constructors can produce a
        # shift, whose override takes it. Passing an inert fourth argument would force a keyword
        # onto an override whose whole point is that the concept does not apply there.
        if self.target_forecast_shift:
            floor_args.append(self.target_forecast_shift)
        self._check_anchor_floor(*floor_args)
        self._resolve_warmup_readout_constants()

    def _combined_source_steps(self) -> Optional[Tuple[int, ...]]:
        r"""When each surviving source channel is honest **as the encoder reads it**: $W'_c + d_c$.

        The one place this vector is computed, because both source-warmth partitions read it -- in
        this mixin and in the raw-target cells' override of the same method -- and they must be the
        same vector. It is also what :meth:`_build_adapter` announces with, so the region a channel
        is reported cold over and the region it is masked over cannot disagree.

        The shift is not optional arithmetic. ``ChannelDelay`` makes encoder step $t$ read stored
        step $t - d_c$, so a channel gathered with a shift is a function of the recording only once
        $t$ has reached **both** its own warm-up and its shift; a vector carrying $W'_c$ alone
        reports the source warm by as much as $85$ steps before it is, with no crash, no shape
        change and no metric moving.

        Returns:
            One entry per survivor, positional against the gate's keep-index, or ``None`` for a
            stream with no warm-up at all -- which is the ungated arm, where every step is warm and
            there is nothing to wait out.
        """
        waits = self.source_warmup_steps
        if waits is None or self.source_gate is None:
            return waits
        return tuple(
            wait + int(shift)
            for wait, shift in zip(waits, self.source_gate.delay.delay_steps)
        )

    def _prior_clock(self, u_stream: torch.Tensor) -> torch.Tensor:
        r"""The source pathway's response to a source that says nothing: the prior's clock.

        $$h^{u,\varnothing} = \mathrm{Enc}_u\bigl(\mathrm{Adapt}_u(\mathrm{Gate}_u(\mathbf 0))\bigr)
          \in \mathbb R^{1 \times T \times d_{\mathrm{model}}} .$$

        **Why this and not the announcement itself.** The obvious clock is the availability
        staircase $\mathbb 1[t \ge W'_c + d_c]$ the adapter masks and announces with. It is inert
        only once every source channel is warm by the floor: the floor refusal guarantees
        $F \ge \max_c (W'_c + d_c)$ for the **target** stream, and the source is not budget-gated,
        so a source channel slower than the floor keeps switching the staircase inside the scored
        range -- four ``up_st`` channels come warm at steps 162, 194, 233 and 278 on the integer
        shards, which is why the shipped configs name the channels that fit the floor
        (``causal_source_channels``). With that in place **every scored anchor sees an all-ones
        vector** -- a constant, which a ``LayerNorm`` and a linear map turn into an offset the
        prior head's biases already span.

        What actually reaches the KL past the floor is the source **pathway's memory** of the
        warm-up transient: $h^u_t$ at $t \ge F$ still carries the pattern of channels arriving one
        by one over the first $F$ steps, for as far back as the pathway reaches -- the whole prefix
        where it is the convolutional-recurrent encoder, its receptive field where
        ``lag_kv_source`` has made it a bounded stem. This tensor is that memory, isolated, and it
        is the encode of whichever pathway the model actually runs: the same one
        ``source_null_forward_outputs`` feeds the posterior when it removes the source's values, so
        the prior and the null posterior receive **the same input** and the divergence between them
        is learnable to zero rather than floored by an asymmetry.

        **It carries no information about the source's values**, which is the invariant: the stream
        it encodes is exactly zero, identical for every recording and under every intervention on
        the source. What it does depend on -- and this is the cost the announcement did not have --
        is the source pathway's own *parameters*. It is therefore **detached and computed under
        no-grad**: no gradient flows from the prior into the source adapter or encoder, so the two
        pathways' gradients stay uncoupled, exactly as §the prior's own projection stays unshared
        with the adapter's ``mask_proj``. Those modules still receive gradient from the matched
        forward in the same step, so nothing leaves DDP's expectation set.

        **Forced into eval mode for the duration**, rather than following ``self.training``. The
        clock is defined as a deterministic function of $t$ and the configuration; with dropout
        live it would be a fresh random draw every step, and the prior's input distribution would
        differ between the mode the objective runs in and the mode every readout is measured in.
        The restore is in a ``finally``, so an exception cannot leave the source pathway in eval.

        **Encoded at batch 1 and broadcast.** With $x \equiv 0$ the adapter's output is a function
        of the availability pattern alone and therefore identical in every batch element, so one
        row is the whole answer -- the same economy ``source_null_forward_outputs`` already makes.
        The returned $(1, T, d)$ tensor broadcasts against $h^y$'s $(B, T, d)$ in the head.

        Args:
            u_stream: The source stream the matched forward was given, at the **declared** width.
                Read for its shape, dtype and device only.

        Returns:
            The null source state, $(1, T, d_{\mathrm{model}})$, detached.
        """
        zeros = u_stream.new_zeros((1, *u_stream.shape[1:]))
        gated = zeros if self.source_gate is None else self.source_gate(zeros)
        # The configured key/value path, resolved on the model, rather than the deep encoder by
        # name: the clock must be the encode the source-null control feeds the posterior, and that
        # control follows the same path. Naming the encoder here would leave the prior conditioned
        # on a tensor nothing else in the model computes the moment the K/V arm is local.
        modules = self.source_kv_modules()
        was_training = [module.training for module in modules]
        for module in modules:
            module.eval()
        try:
            with torch.no_grad():
                encoded = self.encode_source_kv(gated)
        finally:
            for module, flag in zip(modules, was_training):
                module.train(flag)
        return encoded.detach()

    def _prior_clock_dim(self) -> int:
        r"""Width of the clock the prior head conditions on, for the head the base is building.

        The source pathway's own output width, because :meth:`_prior_clock` is an encode of that
        pathway: whatever it emits, the prior reads. It is $d_{\mathrm{model}}$ on every key/value
        arm -- the adapter, the local stem and the deep encoder all export the model width -- and it
        is resolved from ``d_model`` rather than from a module, none of which exists yet at the
        moment the head is built.

        Returns:
            $d_{\mathrm{model}}$.
        """
        return int(self.d_model)

    def _resolve_warmup_readout_constants(self) -> None:
        r"""Resolve the five constants the added readouts are computed against.

        Every one of them is a function of the resolved budget and the geometry alone, so resolving
        them here rather than per batch is not an optimisation: ``target_warm_frac`` is identically
        $1.0$ under the constructor's own pairing refusal, and a per-batch recomputation of it would
        be a tautology evaluated once a step against a four-dimensional density the objective
        deliberately does not carry. The other four are partitions, and a partition recomputed per
        batch is a partition that can differ between two batches of one run.

        The four tensors are registered as **non-persistent** buffers, like every other
        budget-shaped tensor in the family: their contents follow the resolved budget, so a
        persistent copy would make a checkpoint trained at one budget fail to load at another and
        report it as misaligned keys rather than as a budget mismatch. Registering them at all --
        rather than keeping plain tensors -- is what carries them when the module moves device.
        """
        self.target_warm_frac = self._resolve_target_warm_frac(
            self.warmup_period,
            self.horizon,
            # The EFFECTIVE ceiling: the anchors an advancing forecast clock removes are not part
            # of "the triples the objective can ever score", so counting them would dilute the
            # guard with elements no run produces.
            self.anchor_ceiling,
            self.target_warmup_steps or (),
            self.target_forecast_shift or (),
        )
        declared_target = (
            torch.arange(self.c_y)
            if self.target_gate is None
            else self.target_gate.keep_index.cpu()
        )
        kept_target = int(declared_target.numel())

        self.register_buffer(
            "warm_tertile_id",
            torch.tensor(
                self._resolve_warm_tertiles(
                    self.target_warmup_steps or tuple(0 for _ in range(kept_target))
                ),
                dtype=torch.long,
            ),
            persistent=False,
        )
        # Each kept channel's own warm-up, for the persistence gather's mask: a stored value read
        # at a step below it is assumed pre-recording history, and the floor refusal admits
        # F = B - 1, where the slowest channel is still cold at the anchor itself. Zeros on the
        # ungated arm, where every step is honest; a buffer rather than a per-call tensor so the
        # training step issues no host-to-device copy.
        self.register_buffer(
            "target_warm_steps",
            torch.tensor(
                self.target_warmup_steps or tuple(0 for _ in range(kept_target)),
                dtype=torch.long,
            ),
            persistent=False,
        )

        # The novelty split, gathered from a DECLARED-width vector through the same keep-index the
        # channel weights use, rather than taken per survivor. It is a readout and not part of the
        # guard, so the ungated comparison arm keeps it while dropping every resolved channel tuple
        # -- and a survivors-length vector would then be positional against a width that arm no
        # longer has.
        #
        # A model built without the vector at all -- the ungated arm, and every unit construction
        # -- falls back to a constant, which ranks the channels by declared index. That is the same
        # degenerate case the warm-up partition above is in on that arm, and it is a partition of
        # the channel axis rather than a measurement of novelty; the three columns stay present, so
        # the metric surface does not depend on the arm. A *gated* run cannot reach it: the mapping
        # from a resolved budget refuses a feature-target model whose shards carry no novelty
        # vector, rather than defaulting one.
        novelty = self.target_novelty_frac
        if novelty is not None and len(novelty) != int(self.c_y):
            raise ValueError(
                f"target_novelty_frac has {len(novelty)} entries against c_y={int(self.c_y)}. It "
                f"is positional into the DECLARED channel axis and gathered through the gate's "
                f"keep-index, so a survivors-length vector would be silently re-indexed and "
                f"partition the wrong channels."
            )
        self.register_buffer(
            "novelty_tertile_id",
            torch.tensor(
                self._resolve_novelty_tertiles(
                    tuple(0.0 for _ in range(kept_target))
                    if novelty is None
                    else tuple(novelty[index] for index in declared_target.tolist())
                ),
                dtype=torch.long,
            ),
            persistent=False,
        )

        # The source split is taken in DECLARED channel coordinates, through the gate's keep-index
        # rather than positionally: the gate (the keep-list or the alignment) drops source
        # channels, so the survivors' vector is shorter than the declared width (42 against 46 at
        # the shipped keep-list) and the two no longer agree. A split taken positionally at the
        # boundary would move channels of the second stored source block into the first and report
        # both warmth fractions against the wrong denominators, with nothing failing.
        declared = (
            torch.arange(self.c_u)
            if self.source_gate is None
            else self.source_gate.keep_index.cpu()
        )
        split = self.SOURCE_BLOCK_SPLIT if self.use_up_st else 0

        # A channel is honest from step $W'_c + d_c$, not from $W'_c$, and that vector is now
        # resolved in one place -- see :meth:`_combined_source_steps`, which the availability
        # announcement reads too. Because $d_c \ge 0$ always, omitting the shift could only ever
        # report the source as WARMER than it is: on an aligned configuration it can make
        # ``source_lag_warmth_frac_st`` identically $1.0$ for any attention distribution, i.e. a
        # column that cannot vary and therefore measures nothing.
        waits = self._combined_source_steps()

        # Refused rather than zipped: ``declared`` is the gate's keep-index when there is a gate
        # and the full declared range when there is not, so a stream carrying a warm-up without a
        # gate would pair fewer waits than indices and ``zip`` would silently drop the tail,
        # reporting both fractions against the wrong denominators with every shape still correct.
        if waits is not None and len(waits) != int(declared.numel()):
            raise ValueError(
                f"{len(waits)} source warm-up steps against {int(declared.numel())} declared "
                f"channel indices. These must agree: a stream with a warm-up must carry the gate "
                f"whose keep-index names the channels that warm-up belongs to."
            )

        for name, in_block in (
            ("st", declared < split),
            ("ph", declared >= split),
        ):
            block = (
                []
                if waits is None
                else [
                    int(step)
                    for step, keep in zip(waits, in_block.tolist())
                    if keep
                ]
            )
            self.register_buffer(
                f"source_block_warm_{name}",
                # An ungated stream has no warm-up to wait out, so every step is warm -- which is
                # the same all-True pattern an empty block gets, for a different reason.
                torch.ones(self.sequence_length, dtype=torch.bool)
                if waits is None
                else self._resolve_block_warm_steps(block, self.sequence_length),
                persistent=False,
            )

    def _build_irf_source_path(
        self,
        source_path: str = "lag_attn",
        irf_gate_k: float = 4.4,
        irf_context_steps: int = 0,
        irf_channels: Optional[Sequence[int]] = None,
        irf_readout: bool = False,
        irf_gate_evidence: bool = False,
    ) -> None:
        r"""Set ``source_path`` and build the IRF head where a keyword asks for it.

        Called by a composing constructor **after** everything else. ``'lag_attn'`` with
        ``irf_readout=False`` -- the defaults -- changes nothing.

        Under ``'lag_attn'`` with ``irf_readout`` the model is the lag-attention model with
        ``irf_head`` beside it. The forward is unchanged in every output it had and adds the
        head's (:meth:`_irf_outputs`); the head's shift is not added to any forecast.
        ``irf_gate_evidence`` also builds ``irf_evidence_gate``, a bias-free linear map from the
        head's two evidence numbers per step to the event gate's logit, zero-initialised, so the
        forward starts unchanged (:meth:`attend_lagged_source`).

        Under ``'irf'``:

        * ``query_proj``, ``lag_attn``, ``posterior_head`` and ``te_analysis`` are removed. The
          base constructor built them and nothing reads them, and a parameter without a gradient
          stops a DDP run under ``find_unused_parameters=False``. They are built and then removed,
          not skipped, so the base constructor is untouched and the initial weights of the FHR
          path under a given seed are the lag-attention model's.
        * The source gate and the source key/value modules stay, because the prior's clock
          (:meth:`_prior_clock`) and the input rows of the sample page read them. The clock runs
          under no-grad, so their parameters are frozen.
        * ``irf_head`` is built, an
          :class:`~teb_vae.lag_attn_cfs.nets.irf_source.IrfSourceHead` over the kept target
          channels, or over ``irf_channels`` of them. Its three parameters are the only ones this
          path adds. ``irf_channel_index`` is the non-persistent buffer of those channels.

        Args:
            source_path: One of :data:`SOURCE_PATHS`.
            irf_gate_k: $k$, the standard errors the gate subtracts from its calibration slope.
                A fixed number, not trained.
            irf_context_steps: Steps of past the IRF is fitted on; $0$ is all past steps of the
                segment.
            irf_channels: The kept target channels the head acts on, as indices into the kept
                channel axis, strictly ascending. ``None`` is all of them. The shift of every
                other channel is zero.
            irf_readout: Build the head beside the lag attention, as a readout. With
                ``source_path='lag_attn'`` only.
            irf_gate_evidence: Feed the head's evidence to the event gate. It needs
                ``irf_readout`` and ``source_mask_mode='soft'``, the one mode whose gate logit
                takes added terms.

        Raises:
            ValueError: On an unknown ``source_path``; under ``'irf'`` with ``irf_readout`` or a
                key of the path it replaces (``source_quality_mask``, ``posterior_event_gate``);
                with a head and a forecast clock shift; with ``irf_channels`` empty, not
                ascending or out of range; or with ``irf_gate_evidence`` without ``irf_readout``
                or outside the soft mask mode.
        """
        if source_path not in SOURCE_PATHS:
            raise ValueError(f"source_path must be one of {SOURCE_PATHS}, got {source_path!r}")
        self.source_path = str(source_path)
        self.irf_readout, self.irf_gate_evidence = bool(irf_readout), bool(irf_gate_evidence)
        if self.irf_gate_evidence and not (
            self.irf_readout and getattr(self, "source_mask_mode", "hard") == "soft"
        ):
            raise ValueError(
                "irf_gate_evidence needs irf_readout=True and source_mask_mode='soft': the "
                "evidence is added to the event gate's logit, which only the soft mode builds "
                "from added terms."
            )
        if self.source_path != "irf" and not self.irf_readout:
            return
        if self.target_forecast_shift and any(self.target_forecast_shift):
            raise ValueError(
                "the IRF head fits its impulse response on the stored target steps and needs "
                "the stored forecast clock; got a target_forecast_shift."
            )
        if self.source_path == "irf":
            if self.irf_readout or self.source_quality_mask or getattr(self, "posterior_event_gate", False):
                raise ValueError(
                    "source_path='irf' reads the raw UA level and builds no lag attention and no "
                    "posterior, so the keys of that path must be off: source_quality_mask=False "
                    "(with it source_mask_mode='hard' and source_running_gap_keys='keep'), "
                    "posterior_event_gate=False and irf_readout=False (the head is the path)."
                )
            del self.query_proj, self.lag_attn, self.posterior_head, self.te_analysis
            for module in self.source_kv_modules():
                module.requires_grad_(False)
        width = int(self.decoder_out_channels)
        channels = list(range(width)) if irf_channels is None else [int(c) for c in irf_channels]
        if not channels or channels != sorted(set(channels)) or not 0 <= channels[0] <= channels[-1] < width:
            raise ValueError(
                f"irf_channels must be strictly ascending indices into the {width} kept target "
                f"channels, got {irf_channels!r}"
            )
        self.register_buffer("irf_channel_index", torch.tensor(channels), persistent=False)
        self.irf_head = IrfSourceHead(
            self.horizon, len(channels), gate_k=irf_gate_k, context_steps=irf_context_steps
        )
        if self.irf_gate_evidence:
            self.irf_evidence_gate = nn.Linear(2, 1, bias=False)
            nn.init.zeros_(self.irf_evidence_gate.weight)

    def _irf_outputs(
        self,
        target_features: torch.Tensor,
        ua_level: Optional[torch.Tensor],
        ua_valid: Optional[torch.Tensor],
        target_step_valid: Optional[torch.Tensor],
        anchors: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        r"""Run the head on the batch's own UA and name its outputs for the forward dict.

        Returns:
            ``irf_h`` $(B, A, J, C)$, ``irf_gate`` and ``irf_z`` $(B, A, C)$, ``irf_ua_ok``
            $(B, A)$, ``irf_delta`` and ``irf_delta_expl`` $(B, A, H, C)$. Under
            ``irf_gate_evidence`` also ``irf_evidence`` $(B, T, 2)$, detached, and the head's four
            inputs (``irf_target``, ``irf_ua_level``, ``irf_ua_valid``, ``irf_step_valid``), so a
            control that swaps the UA can recompute the evidence (:meth:`irf_evidence_for`).

        Raises:
            ValueError: If one of the three head inputs is missing.
        """
        if ua_level is None or ua_valid is None or target_step_valid is None:
            raise ValueError(
                "a model with the IRF head needs ua_level, ua_valid and target_step_valid in "
                "every forward (task._build_forward_inputs builds them from the batch's up, "
                "up_valid and weight)."
            )
        head = self.irf_source(target_features, ua_level, ua_valid, target_step_valid, anchors)
        outputs = {
            "irf_h": head["h"],
            "irf_gate": head["a"],
            "irf_z": head["z"],
            "irf_ua_ok": head["ua_ok"],
            "irf_delta": head["delta"],
            "irf_delta_expl": head["delta_expl"],
        }
        if getattr(self, "irf_gate_evidence", False):
            outputs.update(
                irf_evidence=head["evidence"].detach(),
                irf_target=target_features,
                irf_ua_level=ua_level,
                irf_ua_valid=ua_valid,
                irf_step_valid=target_step_valid,
            )
        return outputs

    def irf_evidence_for(
        self, forward_outputs: Dict[str, torch.Tensor], perm_index: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""The event gate's evidence with the UA of other rows: the head re-run on ``ua[perm_index]``.

        The evidence depends on the target and on the UA together, so it cannot be permuted; a
        control that gives a row another row's UA calls this.

        Returns:
            The evidence $(B, T, 2)$, detached.
        """
        ua, valid = forward_outputs["irf_ua_level"], forward_outputs["irf_ua_valid"]
        if perm_index is not None:
            ua, valid = ua[perm_index], valid[perm_index]
        return self.irf_source(
            forward_outputs["irf_target"], ua, valid, forward_outputs["irf_step_valid"],
            forward_outputs["anchor_index"],
        )["evidence"].detach()

    def irf_source(
        self,
        target_features: torch.Tensor,
        ua_level: torch.Tensor,
        ua_valid: torch.Tensor,
        target_step_valid: torch.Tensor,
        anchors: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        r"""Run the IRF head for one UA signal against this batch's target features.

        The forward calls it with the batch's own UA. The task calls it again with another
        row's UA for the wrong-UA terms, so only the head is re-run and not the FHR path.

        Args:
            target_features: The target stream $(B, T, c_y)$ in declared channel order, the
                tensor the forecast target is gathered from.
            ua_level: UA level per step $(B, T)$.
            ua_valid: Its validity $(B, T)$, boolean.
            target_step_valid: FHR step validity $(B, T)$, boolean: the objective's weight at
                threshold. A kept channel is valid where the step is and the channel is past
                its own warm-up.
            anchors: The decoded anchors $(B, A)$.

        Returns:
            The head's dict: ``delta``, ``delta_expl``, ``h``, ``a``, ``z``, ``ua_ok``,
            ``evidence``. Under
            ``irf_channels`` the head runs on those channels only, and every tensor with a channel
            axis is returned at the full kept width with zeros on the other channels.
        """
        y = (
            target_features
            if self.target_gate is None
            else torch.index_select(target_features, -1, self.target_gate.keep_index)
        )
        step_ok = target_step_valid.to(torch.bool)
        steps = torch.arange(y.shape[1], device=y.device)[:, None]
        y_ok = step_ok[..., None] & (steps >= self.target_warm_steps)
        index, width = self.irf_channel_index, y.shape[-1]
        if index.numel() == width:
            return self.irf_head(y, y_ok, step_ok, ua_level, ua_valid.to(torch.bool), anchors)
        out = self.irf_head(
            y[..., index], y_ok[..., index], step_ok, ua_level, ua_valid.to(torch.bool), anchors
        )
        return {
            key: value if key in ("ua_ok", "evidence")
            else value.new_zeros(*value.shape[:-1], width).index_copy(-1, index, value)
            for key, value in out.items()
        }

    def _forward_irf(
        self,
        target_features: torch.Tensor,
        u_stream: torch.Tensor,
        h_y: torch.Tensor,
        persistence: Optional[torch.Tensor],
        anchor_index: torch.Tensor,
        anchor_valid: torch.Tensor,
        ua_level: Optional[torch.Tensor],
        ua_valid: Optional[torch.Tensor],
        target_step_valid: Optional[torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        r"""The rest of the forward under ``source_path='irf'``, from the target state on.

        The prior, the draw of $z^p$ and the base decode are the lag-attention forward's. The
        full forecast is the detached base forecast plus the head's mean shift, so the FHR path
        is trained by the base term only and the gain is a pure mean shift.

        Returns:
            The keys the objective reads, with the posterior equal to the prior (``mu_post``,
            ``logvar_post`` and ``z_post`` are the prior's tensors, ``kld_per_t`` is zero), and
            the keys of :meth:`_irf_outputs` but ``irf_delta``, which is in ``mu_full``. There is no attention,
            so ``source_state``, ``attended_source_heads``, ``attn_weights``,
            ``kld_per_t_per_head``, ``source_kl_lag_map`` and ``event_gate`` are absent.

        Raises:
            ValueError: If one of the three head inputs is missing.
        """
        irf = self._irf_outputs(target_features, ua_level, ua_valid, target_step_valid, anchor_index)
        mu_prior, logvar_prior, raw_logvar_prior = self.prior_head(
            h_y,
            clock=self._prior_clock(u_stream) if self.prior_availability_input else None,
        )
        # The posterior is the prior, so this is the lag-attention forward's draw of z^p.
        z_prior, _ = self._reparameterize_shared(mu_prior, logvar_prior, mu_prior, logvar_prior)
        with torch.no_grad():
            mu_prior_sat_frac = (mu_prior.abs() >= (SATURATION_FRAC * self.mu_scale)).float().mean()
        mu_base, logvar_base = self.decoder(
            z_prior.gather(1, anchor_index[:, :, None].expand(-1, -1, self.d_z)),
            persistence=persistence,
        )
        outputs = {
            "mu_prior": mu_prior,
            "logvar_prior": logvar_prior,
            "raw_logvar_prior": raw_logvar_prior,
            "mu_post": mu_prior,
            "logvar_post": logvar_prior,
            "z_prior": z_prior,
            "z_post": z_prior,
            "target_state": h_y,
            "mu_base": mu_base,
            "logvar_base": logvar_base,
            "mu_full": mu_base.detach() + irf.pop("irf_delta"),
            "logvar_full": logvar_base.detach(),
            "kld_per_t": mu_prior.new_zeros(mu_prior.shape[:2]),
            "mu_prior_sat_frac": mu_prior_sat_frac,
            "delta_mu_sat_frac": torch.zeros_like(mu_prior_sat_frac),
            "anchor_index": anchor_index,
            "anchor_valid": anchor_valid,
            **irf,
        }
        if persistence is not None:
            outputs["persistence"] = persistence
        return outputs

    # ------------------------------------------------------------------
    # The two overridden construction hooks
    # ------------------------------------------------------------------
    def _build_adapter(
        self, gate: Optional[ChannelGate], declared_width: int, dropout: float
    ) -> AvailabilityInputAdapter:
        r"""Build one stream's adapter at its **warm-up plus its shift**, not at either alone.

        $$\delta^{\mathrm{adapter}}_c \;=\; W'_c + d_c .$$

        Two corrections to the base, one per term. The base reads ``gate.delay.delay_steps`` alone,
        which is the right source for a reach-budget guard and is all zeros in every unaligned
        configuration here: the gate is then a pure gather, so ``max_delay`` would be $0$ and
        **neither** availability term would exist -- no mask, no announcement, and a stream whose
        leading region is real values on no defined scale entering the encoder as though it were
        signal. And the warm-up alone is right only while nothing is shifted: a channel gathered
        from step $t - d_c$ is a function of the recording only once $t - d_c \ge W'_c$, so an
        adapter told $W'_c$ against a shifted stream announces a channel warm by as much as $85$
        steps before it is -- with no crash, no shape change and no metric moving.

        Read off the **gate** rather than off a second copy of the shift, for the reason the base's
        own version gives: the gate fills in a missing delay vector with zeros and a missing
        keep-index with the identity, and either substitution would leave a separately-held vector
        out of step with what the stream actually received.

        The two calls are told apart by which gate they were handed. That is sound because a
        resolved budget always produces both keep-indices, so a stream with a warm-up always has a
        gate, and :meth:`_set_causal_inputs` refuses the one arrangement that would break it.

        Args:
            gate: The stream's channel gather, or ``None`` when it has none.
            declared_width: The stream's declared channel count, used when there is no gate.
            dropout: Dropout probability inside the projection stack.

        Returns:
            The adapter, carrying whichever availability terms the combined vector calls for --
            which under alignment is both, because the minimum of $W'_c + d_c$ is nonzero where the
            warm-up alone reaches $0$ -- $80$ steps at the causal-feature cells' shipped
            reference and $1$ at the raw-target cells' -- so the start-of-record embedding comes
            into existence.
        """
        warmup = (
            self.target_warmup_steps
            if gate is self.target_gate
            else self.source_warmup_steps
        )
        if warmup is None:
            return super()._build_adapter(gate, declared_width, dropout)

        width = declared_width if gate is None else gate.out_channels
        delays = list(warmup)
        if gate is not None:
            delays = [
                wait + int(shift) for wait, shift in zip(delays, gate.delay.delay_steps)
            ]
        return AvailabilityInputAdapter(
            in_dim=width,
            d_model=self.d_model,
            sequence_length=self.sequence_length,
            dropout=dropout,
            delays=delays,
        )

    def build_lag_mask(
        self, seq_len: int, device: Optional[torch.device] = None
    ) -> torch.Tensor:
        r"""The lag-validity mask, floored: $m_{t,\ell} = \mathbb 1[t - \ell \ge F_u]$.

        At ``lag_floor = 0`` the base's mask is returned unchanged -- the same object, not an
        equal one -- so an unfloored causal model attends bitwise as the sibling does.

        A row with no admissible lag is left all-``False``. The attention normalises such a row to
        zero rather than to NaN, and zero is the right reading: no lag was attended because none was
        available. The consequence is worth stating where the floor is applied -- the lag map sums
        over lags to $K_t$ only where some lag is admissible, so rows below the floor carry a zero
        attribution against a non-zero $K_t$.

        Args:
            seq_len: Sequence length $T$.
            device: Device to build the mask on.

        Returns:
            A boolean $(T, L)$ mask, ``True`` where the lagged source step is readable.
        """
        mask = super().build_lag_mask(seq_len, device=device)
        if self.lag_floor == 0:
            return mask
        steps = torch.arange(seq_len, device=device)[:, None]
        lags = torch.arange(self.lag_attn.L, device=device)[None, :]
        return mask & (steps - lags >= self.lag_floor)

    # ------------------------------------------------------------------
    # The anchor set, and the forward that decodes at it
    # ------------------------------------------------------------------
    def _build_anchor_index(
        self,
        batch: int,
        device: torch.device,
        anchor_phase: Optional[Union[int, torch.Tensor]] = None,
        anchor_stride: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""The tiled anchor set for one batch, with its validity companion.

        $$\mathcal A(\varphi) = \{\, F + \varphi + kS \;:\; k \ge 0,\; F + \varphi + kS < T_{\mathrm{valid}} \,\}$$

        The returned width is $A_{\max} = \lceil (T_{\mathrm{valid}} - F)/S \rceil$, a **geometry
        constant**: it does not vary with $\varphi$ or with the batch, so no rank can disagree about
        the shape and no shape is a function of the data. What does vary is how many entries are
        real, and short rows **repeat their last valid anchor** and mark it invalid.

        That padding convention is load-bearing rather than cosmetic. A padded slot holding a
        distinct *legal* anchor would produce a fully live row in the forecast mask, so its target
        block would be gathered and scored a second time -- while the KL support, which is a set,
        would count it once. The two per-anchor denominators would diverge and $\beta$ would quietly
        stop meaning what it means in every other cell of the grid.

        No random number is drawn here, and none may be: $\varphi$ arrives already derived, because
        a draw inside the forward would consume the global RNG stream, move the reparameterisation
        $\epsilon$ and break every bitwise comparison in the suite -- and would not survive a
        checkpoint resume.

        The range refusal is answered where the phase is. The task derives $\varphi$ on the host
        and hands it over pinned, so a host tensor is checked there and then copied without
        blocking, and a training step issues no synchronisation here; a phase that arrives already
        on the device is checked on the device, at the cost of one.

        Args:
            batch: Batch size $B$ the anchor set is built for.
            device: Device to build the indices on.
            anchor_phase: $\varphi$ per sample: a $(B,)$ integer tensor, a single ``int`` applied to
                every sample, or ``None``. ``None`` is admitted only at stride $1$, where the set is
                the dense range and a phase would truncate it rather than rotate it.
            anchor_stride: $S$, or ``None`` for the model's configured stride.

        Returns:
            ``(anchor_index, anchor_valid)``: $(B, A_{\max})$ ``long`` and $(B, A_{\max})$ ``bool``.

        Raises:
            ValueError: If the stride is outside $[1, H]$, if a phase is missing at a stride above
                $1$, or if a phase is outside $[0, S)$ -- each naming the offending value.
        """
        stride = self.anchor_stride if anchor_stride is None else int(anchor_stride)
        if not 1 <= stride <= self.horizon:
            raise ValueError(
                f"anchor_stride must be in [1, horizon] = [1, {self.horizon}], got {stride}"
            )

        # The EFFECTIVE ceiling, not geometry.t_valid: under an advancing forecast clock the
        # trailing anchors' windows read past the stored record, so they are never built rather
        # than built and masked -- a masked anchor would still gather out-of-range target indices.
        floor, t_valid = self.warmup_period, self.anchor_ceiling
        span = t_valid - floor

        if anchor_phase is None:
            # Refused rather than defaulted at a real stride: a forgotten phase would train every
            # sample of every epoch on one tile grid at a fixed offset from the segment start, and
            # A_max is a geometry constant either way, so nothing about the shapes would say so.
            if stride > 1:
                raise ValueError(
                    f"anchor_phase is required at anchor_stride={stride}: without it every sample "
                    f"would be decoded at the same tile grid forever, at a fixed offset from the "
                    f"segment start, and no shape or count would differ. Pass a (B,) phase, or "
                    f"decode densely with anchor_stride=1."
                )
            phase = torch.zeros(batch, dtype=torch.long, device=device)
        elif isinstance(anchor_phase, torch.Tensor):
            phase = anchor_phase.to(dtype=torch.long).reshape(-1)
            if phase.numel() != batch:
                raise ValueError(
                    f"anchor_phase has {phase.numel()} entries but the batch is {batch}; the "
                    f"phase is per sample, so a mismatch would tile one sample at another's grid"
                )
            # Refused where it is: on the host the answer costs nothing, and the copy that follows
            # is asynchronous from pinned memory. A device tensor is checked on the device.
            _refuse_phase_outside(phase, stride)
            phase = phase.to(device=device, non_blocking=True)
        else:
            _refuse_phase_outside(torch.tensor([int(anchor_phase)]), stride)
            phase = torch.full((batch,), int(anchor_phase), dtype=torch.long, device=device)

        a_max = -(-span // stride)  # ceil, on ints
        steps = torch.arange(a_max, device=device, dtype=torch.long)
        anchors = floor + phase[:, None] + steps[None, :] * stride
        valid = anchors < t_valid

        # Short rows repeat their last real anchor. `span - phase >= 1` holds because the
        # constructor refuses a stride wider than the span, so every row has at least one.
        count = (span - phase + stride - 1) // stride
        last = floor + phase + (count - 1) * stride
        return torch.where(valid, anchors, last[:, None]), valid

    def forward(
        self,
        y_st: torch.Tensor,
        y_ph: torch.Tensor,
        u_stream: torch.Tensor,
        anchor_phase: Optional[Union[int, torch.Tensor]] = None,
        anchor_stride: Optional[int] = None,
        source_valid: Optional[torch.Tensor] = None,
        source_key_removed: Optional[torch.Tensor] = None,
        ua_level: Optional[torch.Tensor] = None,
        ua_valid: Optional[torch.Tensor] = None,
        target_step_valid: Optional[torch.Tensor] = None,
        decode: bool = True,
    ) -> Dict[str, torch.Tensor]:
        r"""Run the full pipeline, decoding a tiled anchor set.

        The composed architecture's forward line for line, with two changes: the anchor set is built
        first, and the decoder is invoked on the latents **gathered at those anchors** rather than on
        the contiguous prefix $[0, T_{\mathrm{valid}})$. Everything on the anchor axis is sparse from
        here on -- the four forecast tensors, the target, the forecast mask and every per-anchor
        metric -- and the only place it is scattered back to dense is the KL support, which must be
        $(B, T)$ because the latent tensors it gates are produced at every step.

        The anchor set is built **inside** the forward, and returned, because the forecasts and the
        target must be gathered at the same anchors: a second computation elsewhere could disagree,
        and the disagreement would be a wrong number rather than an exception.

        The body names only submodules both architectures build under the same attribute names --
        the two encoders, the two gates, the two adapters, the prior and posterior heads, the lag
        attention and the shared decoder -- which is what makes one copy of it correct for both.
        Every architectural difference between the cells is inside those modules.

        Args:
            y_st: Target scattering features ``(B, T, 36)``.
            y_ph: Target phase-harmonic features ``(B, T, 66)``.
            u_stream: Source stream ``(B, T, c_u)``.
            anchor_phase: $\varphi$ per sample; see :meth:`_build_anchor_index`. Required once the
                resolved stride exceeds $1$.
            anchor_stride: $S$; ``None`` uses the model's configured stride.
            source_valid: Under ``source_quality_mask`` only, and required there: which source
                values are usable, ``(B, T)`` per step or ``(B, T, c_u)`` per declared channel,
                ``True`` = usable. See :meth:`source_key_mask` for how it becomes a key mask.
            source_key_removed: Under ``source_running_gap_keys='remove'`` only, and required
                there: the per-anchor removal mask $R_{t\ell}$, ``(B, T, L)`` boolean in lag
                order, ``True`` = removed. See :meth:`attend_lagged_source`.
            ua_level: Under ``source_path='irf'`` only, and required there: the UA level per
                step $(B, T)$.
            ua_valid: Its validity $(B, T)$, boolean.
            target_step_valid: Under ``source_path='irf'`` only, and required there: the FHR step
                validity $(B, T)$, boolean. See :meth:`irf_source`.

        Under ``source_path='irf'`` the return is :meth:`_forward_irf`'s instead of the one below.

        Returns:
            The base's twenty keys, with ``mu_base``, ``logvar_base``, ``mu_full`` and
            ``logvar_full`` at $(B, A_{\max}, H, C_{\mathrm{keep}})$ rather than
            $(B, T_{\mathrm{valid}}, H, R)$, plus two of this model's own:

            * ``anchor_index`` -- the decoded anchors $(B, A_{\max})$, ``torch.long``.
            * ``anchor_valid`` -- which of them are real $(B, A_{\max})$, ``torch.bool``. Padded
              slots repeat the row's last real anchor and are ``False`` here.
            * ``persistence`` -- the anchor's own target vector $(B, A_{\max}, C_{\mathrm{keep}})$,
              **only** under ``persistence_residual``. Present so a control re-decoding this
              forward's latents carries the same target-only tensor the forward decoded with.
            * ``event_gate`` -- the posterior event gate $(B, T, 1)$, **only** under
              ``posterior_event_gate``; the objective charges it and the readouts plot it. Under
              ``source_quality_mask`` it is the effective gate $g_t \cdot o_t$.
            * ``source_key_mask`` -- the key mask $K$ $(B, T, L)$ in lag order, and
              ``source_open`` -- $o_t = \exists \ell: K_{t\ell}$, $(B, T)$ -- **only** under
              ``source_quality_mask``. Returned so every control that re-attends this forward's
              source applies the same mask.
            * ``event_gate_learned`` -- the learned gate $g_t$ $(B, T, 1)$ before the mask closes
              it, **only** when ``posterior_event_gate`` and ``source_quality_mask`` are both on.
              It is the one way to tell an anchor the model shut ($o_t = 1$, small $g_t$) from an
              anchor the data shut ($o_t = 0$), because ``event_gate`` is $0$ in both.
            * Under ``source_mask_mode='soft'`` or ``'input'`` the three mask keys above change:
              without running-gap removal, ``source_open`` and ``event_gate_learned`` are absent,
              because nothing is closed and ``event_gate`` is the learned gate itself (with
              removal both are returned, ``source_open`` computed from
              $\mathrm{lag\_mask} \wedge \lnot R$); ``source_key_mask`` is still returned;
              and two keys are added: ``source_invalid_mass``, the attention mass each head put
              on invalid keys, $(B, T, M)$, and ``source_quality``, the adapter's per-channel
              flags, $(B, T, C_u)$. In the ``'input'`` mode ``source_invalid_mass`` is a readout
              only: nothing in the model reads it.
            * ``source_key_removed`` -- the removal mask the forward applied, **only** under
              ``source_running_gap_keys='remove'``. Returned so every control re-attends with the
              same removal. In the hard mode ``source_key_mask`` stays the quality key mask $K$,
              and ``source_open`` is computed from $K \wedge \lnot R$.

        Raises:
            ValueError: If ``source_valid`` is missing under ``source_quality_mask``, given without
                it, or of the wrong shape; or if ``source_key_removed`` is missing under
                ``source_running_gap_keys='remove'``, given without it, or of the wrong shape.
        """
        self._check_source_valid(source_valid, u_stream)
        self._check_source_key_removed(source_key_removed, u_stream)
        anchor_index, anchor_valid = self._build_anchor_index(
            batch=int(y_st.shape[0]),
            device=y_st.device,
            anchor_phase=anchor_phase,
            anchor_stride=anchor_stride,
        )

        # Concatenate at the declared widths, then gate: the surviving-channel indices are
        # positional into the full stream. The gate gathers the survivors and then delays each by
        # its own d_c, while the warm-up stays a leading mask rather than part of the gate -- and
        # the masking happens inside the adapter, which holds the same vector it announces with.
        target = torch.cat([y_st, y_ph], dim=-1)
        # The decoder's persistence input, taken BEFORE the gate rather than from its output: the
        # gather is the target-side mixin's own, which reads each channel at the latest stored step
        # on or behind the anchor that lies on the scored clock -- the anchor's own value on the
        # stored and physical clocks, the aligned value $t_a - d_c$ on the input clock. It is
        # target-only -- the same stream both branches already condition on -- so it opens no
        # source bypass, and the two decoder calls below receive the identical tensor so
        # ``pred_gap`` stays a pure source readout. Only the feature-target cells resolve the
        # gather; on the raw-target cells the flag cannot be set, which is what makes the
        # deliberate exclusion structural rather than a convention this line has to remember.
        persistence = (
            self._anchor_target_values(target, anchor_index)
            if self.persistence_residual
            else None
        )
        if self.target_gate is not None:
            target = self.target_gate(target)
        source = u_stream if self.source_gate is None else self.source_gate(u_stream)

        h_y = self.target_encoder(self.target_adapter(target))
        if getattr(self, "source_path", "lag_attn") == "irf":
            # No lag attention and no posterior: the IRF head shifts the detached base forecast.
            return self._forward_irf(
                torch.cat([y_st, y_ph], dim=-1), u_stream, h_y, persistence,
                anchor_index, anchor_valid, ua_level, ua_valid, target_step_valid,
            )
        # Keys AND values for the lag attention, from whichever source representation
        # ``lag_kv_source`` selects. Localising the keys alone would leave the lag-0 value
        # informationally dominant and the degeneracy standing under a better-looking map, so the
        # one tensor serves both by construction rather than by convention.
        # Under the soft UA mask the adapter also reads each channel's validity; ``None`` -- every
        # other configuration -- is the plain encode.
        quality: Optional[torch.Tensor] = None
        mode = getattr(self, "source_mask_mode", "hard")
        if source_valid is not None and mode in SOFT_MASK_MODES:
            quality = self.source_quality_input(source_valid, source.dtype)
        h_u = self.encode_source_kv(source, quality)

        # The prior is conditioned on the source pathway's response to a source that says nothing,
        # when the flag is on, and on nothing else new. That tensor is a deterministic function of
        # $t$ and of the configuration -- identical for every recording, and unchanged by any
        # intervention on the source's values -- so this is not the source entering the target-only
        # branch: it is the warm-up transient the posterior was already receiving, given to both
        # branches so that it cancels out of the KL instead of being attributed to the source by
        # every readout downstream. Computed after `h_u` so the matched encode is the one that
        # holds the graph; see ``_prior_clock`` for why it is detached and forced out of train mode.
        mu_prior, logvar_prior, raw_logvar_prior = self.prior_head(
            h_y,
            clock=self._prior_clock(u_stream) if self.prior_availability_input else None,
        )

        # The attended output (W_o's fused projection) is discarded: the head-structured posterior
        # consumes the per-head summaries, and W_o is frozen. The query is posed from the prior
        # belief -- mu^p, or [mu^p || logvar^p] under query_uses_logvar -- both target-only.
        query = (
            torch.cat([mu_prior, logvar_prior], dim=-1)
            if self.query_uses_logvar
            else mu_prior
        )
        # The UA quality key mask, under ``source_quality_mask`` only. The attention, the event
        # gate and -- in the hard mode -- the gate closing all happen in one method, which the
        # source controls call too, so a control cannot apply the mask differently from the forward.
        key_mask: Optional[torch.Tensor] = None
        if source_valid is not None:
            key_mask = self.source_key_mask(
                source_valid, self.build_lag_mask(h_u.shape[1], h_u.device), u_stream.dtype
            )
        # The IRF head as a readout beside the lag attention (``irf_readout``), and its evidence
        # for the event gate (``irf_gate_evidence``). Neither exists on any other model.
        irf: Dict[str, torch.Tensor] = {}
        if getattr(self, "irf_readout", False):
            irf = self._irf_outputs(
                torch.cat([y_st, y_ph], dim=-1), ua_level, ua_valid, target_step_valid, anchor_index
            )
        evidence = irf.get("irf_evidence")
        attended = (
            self.attend_lagged_source(self.query_proj(query), h_u, key_mask)
            if source_key_removed is None and evidence is None
            else self.attend_lagged_source(
                self.query_proj(query), h_u, key_mask, removed=source_key_removed, evidence=evidence
            )
        )
        alpha, attended_heads = attended.alpha, attended.heads
        gate, event_gate = attended.gate, attended.event_gate
        event_gate_learned, source_open = attended.event_gate_learned, attended.source_open
        mu_post, logvar_post = self.posterior_head(
            h_y, attended_heads, mu_prior, raw_logvar_prior, gate=gate
        )
        z_prior, z_post = self._reparameterize_shared(
            mu_prior, logvar_prior, mu_post, logvar_post
        )

        # Saturation diagnostics: a bound that is always active is a bound that is binding, and a
        # binding bound is a silently mis-set hyperparameter.
        with torch.no_grad():
            mu_prior_sat_frac = (mu_prior.abs() >= (SATURATION_FRAC * self.mu_scale)).float().mean()
            delta_mu_sat_frac = (
                (mu_post - mu_prior).abs() >= (SATURATION_FRAC * self.delta_mu_scale)
            ).float().mean()

        # Decode at the tiled anchors. A gather rather than a slice, because the anchors are no
        # longer a contiguous prefix; and the same index for both branches, so base and full are
        # two latents through one decoder at one anchor set. Callers that only need the encoder
        # states, attention weights, posterior parameters, or $K_t$ may pass ``decode=False`` to
        # skip both dense decoder invocations.
        mu_base = logvar_base = mu_full = logvar_full = None
        if decode:
            gather_index = anchor_index[:, :, None].expand(-1, -1, self.d_z)
            mu_base, logvar_base = self.decoder(
                z_prior.gather(1, gather_index), persistence=persistence
            )
            mu_full, logvar_full = self.decoder(
                z_post.gather(1, gather_index), persistence=persistence
            )

        # The per-lag attribution: K_t says how much the source moved the belief, the attention
        # weights say from which lag. Head-structured, so the split is an additive decomposition
        # rather than an arbitrary slice of a shared latent.
        kld_btd = self.kld_tensor(
            mu_prior=mu_prior,
            logvar_prior=logvar_prior,
            mu_post=mu_post,
            logvar_post=logvar_post,
        )
        kld_per_t, source_kl_lag_map, kld_per_t_per_head = self.te_analysis(
            kld_btd, alpha, head_structured=True
        )

        outputs = {
            "mu_prior": mu_prior,
            "logvar_prior": logvar_prior,
            "raw_logvar_prior": raw_logvar_prior,
            "mu_post": mu_post,
            "logvar_post": logvar_post,
            "z_prior": z_prior,
            "z_post": z_post,
            "target_state": h_y,
            "source_state": h_u,
            "attended_source_heads": attended_heads,
            "attn_weights": alpha,
            "kld_per_t": kld_per_t,
            "kld_per_t_per_head": kld_per_t_per_head,
            "source_kl_lag_map": source_kl_lag_map,
            "mu_prior_sat_frac": mu_prior_sat_frac,
            "delta_mu_sat_frac": delta_mu_sat_frac,
            "anchor_index": anchor_index,
            "anchor_valid": anchor_valid,
        }
        if decode:
            outputs["mu_base"] = mu_base
            outputs["logvar_base"] = logvar_base
            outputs["mu_full"] = mu_full
            outputs["logvar_full"] = logvar_full
        if persistence is not None:
            # Returned so the permutation control's re-decode carries the SAME matched, target-only
            # tensor: a shuffled forecast decoded without the residual would differ from the matched
            # one by the residual as well as by the source, and the shuffle gap would shift for a
            # reason that has nothing to do with the source. Present only under the flag, like every
            # other key whose mechanism a model may not have built.
            outputs["persistence"] = persistence
        if event_gate is not None:
            # Present only under ``posterior_event_gate``, for the reason ``persistence`` is.
            outputs["event_gate"] = event_gate
        if attended.invalid_mass is not None:
            # The soft mode closes nothing on its own, so without running-gap removal it returns
            # no ``source_open``: the objective and the task then treat every anchor as open. The
            # key mask is still returned, because every control must hand the attention the same
            # validity input the forward used.
            outputs["source_key_mask"] = key_mask
            outputs["source_invalid_mass"] = attended.invalid_mass
            # The adapter's per-channel flags, so the controls that re-encode a source (the null
            # and the occlusion arms) encode it with this recording's flags.
            outputs["source_quality"] = quality
        if source_open is not None:
            # Present only where an anchor can be closed: the hard mode, or running-gap removal.
            outputs["source_key_mask"] = key_mask
            outputs["source_open"] = source_open
            if event_gate_learned is not None:
                # Only where the mask can make it differ from ``event_gate``: without the mask the
                # two are one tensor, and a second key would carry a copy.
                outputs["event_gate_learned"] = event_gate_learned
        if source_key_removed is not None:
            # Under ``source_running_gap_keys='remove'`` only, so every control that re-attends
            # this forward's source removes the same keys.
            outputs["source_key_removed"] = source_key_removed.to(torch.bool)
        outputs.update(irf)
        return outputs

    # ------------------------------------------------------------------
    # The source-quality mask
    def _check_source_valid(
        self, source_valid: Optional[torch.Tensor], u_stream: torch.Tensor
    ) -> None:
        """Refuse a source-validity mask that disagrees with ``source_quality_mask`` or the stream.

        A model trained with the mask and run without it, or the reverse, would report a
        plausible number from a posterior it was never trained to be, so both directions raise.

        Raises:
            ValueError: As :meth:`forward` documents.
        """
        enabled = getattr(self, "source_quality_mask", False)
        if source_valid is None:
            if enabled:
                raise ValueError(
                    "source_quality_mask is on, so every forward needs source_valid: the source "
                    "steps the dataset's ua_step_mask marks usable. A caller that builds the "
                    "inputs itself must pass it as the sixth argument."
                )
            return
        if not enabled:
            raise ValueError(
                "source_valid was given to a model built without source_quality_mask. Build the "
                "model with source_quality_mask=True to apply it."
            )
        batch, steps, width = (int(n) for n in u_stream.shape)
        shape = tuple(source_valid.shape)
        if shape not in ((batch, steps), (batch, steps, width)):
            raise ValueError(
                f"source_valid has shape {shape}; expected ({batch}, {steps}) per step or "
                f"({batch}, {steps}, {width}) per declared source channel."
            )

    def _check_source_key_removed(
        self, source_key_removed: Optional[torch.Tensor], u_stream: torch.Tensor
    ) -> None:
        """Refuse a removal mask that disagrees with ``source_running_gap_keys`` or the stream.

        Both directions raise, for the reason :meth:`_check_source_valid` gives: a model trained
        with the removal and run without it, or the reverse, would attend over keys it was never
        trained to read, and the numbers would look plausible.

        Raises:
            ValueError: As :meth:`forward` documents.
        """
        enabled = getattr(self, "source_running_gap_keys", "keep") == "remove"
        if source_key_removed is None:
            if enabled:
                raise ValueError(
                    "source_running_gap_keys is 'remove', so every forward needs "
                    "source_key_removed: the keys whose value rests on bridged UA after the "
                    "anchor. A caller that builds the inputs itself must pass it as the seventh "
                    "argument (task._build_forward_inputs builds it from the batch's up_valid)."
                )
            return
        if not enabled:
            raise ValueError(
                "source_key_removed was given to a model built with source_running_gap_keys="
                f"{getattr(self, 'source_running_gap_keys', 'keep')!r}. Build the model with "
                "source_running_gap_keys='remove' to apply it."
            )
        batch, steps = int(u_stream.shape[0]), int(u_stream.shape[1])
        expected = (batch, steps, int(self.lag_attn.L))
        if tuple(source_key_removed.shape) != expected:
            raise ValueError(
                f"source_key_removed has shape {tuple(source_key_removed.shape)}; expected "
                f"{expected}, (batch, steps, lags) in lag order."
            )

    def source_key_mask(
        self,
        source_valid: torch.Tensor,
        lag_mask: torch.Tensor,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        r"""Turn a source-validity mask into the per-sample key mask of the lag attention.

        A per-channel mask is first passed through the source gate, so it is gathered to the
        surviving channels and delayed by each channel's $d_c$ exactly as the values are. A step
        is usable only if every surviving channel is, $m_{b,s} = \bigwedge_c v_{b,s,c}$. The key
        at lag $\ell$ of query $t$ is then

        $$K_{b,t,\ell} = \mathrm{lag\_mask}_{t,\ell} \wedge m_{b,\,t-\ell},$$

        with $m_{b,s}$ false for $s < 0$, where the lag mask is already false.

        **A key/value body with a reach widens the mask.** Under ``lag_kv_source='conv_stem'`` or
        ``'encoder'``, the key at step $s$ is computed from steps $s - R + 1, \dots, s$, where $R$
        is the body's ``receptive_field``. A key is usable only if every step it reads is, so
        $m_{b,s}$ becomes $\bigwedge_{j=0}^{R-1} m_{b,s-j}$, and a bad step closes the $R - 1$
        keys after it as well. Steps before $0$ count as usable: there the body reads its causal
        padding, not recorded UA. An unbounded body (``receptive_field`` ``None``) has
        $R = T$. The shipped ``'adapter'`` arm works step by step, so $R = 1$ and nothing changes.

        Args:
            source_valid: ``(B, T)`` or ``(B, T, c_u)`` boolean, ``True`` = usable.
            lag_mask: The lag-validity mask ``(T, L)`` from :meth:`build_lag_mask`.
            dtype: The float dtype the gate runs a per-channel mask through.

        Returns:
            The boolean key mask ``(B, T, L)`` in lag order.
        """
        valid = source_valid.to(torch.bool)
        if valid.dim() == 3:
            if self.source_gate is not None:
                valid = self.source_gate(valid.to(dtype)) > 0.5
            valid = valid.all(dim=-1)
        reach = self._source_kv_reach(int(valid.shape[1]))
        if reach > 1:
            bad = (~valid).to(dtype)[:, None, :]
            # A causal running maximum of the bad indicator over the body's reach.
            spread = F.max_pool1d(F.pad(bad, (reach - 1, 0)), kernel_size=reach, stride=1)
            valid = spread[:, 0, :] < 0.5
        num_lags = int(lag_mask.shape[-1])
        padded = torch.cat([valid.new_zeros(valid.shape[0], num_lags - 1), valid], dim=1)
        # Window j holds step t-(L-1-j), oldest first; flipped, index l holds step t-l.
        by_lag = padded.unfold(1, num_lags, 1).flip(-1)
        return lag_mask.to(torch.bool)[None] & by_lag

    def _source_kv_reach(self, num_steps: int) -> int:
        """The steps one source key reads: the K/V body's receptive field, capped at ``num_steps``.

        Args:
            num_steps: The sequence length $T$, which an unbounded body reaches in full.

        Returns:
            $R \\ge 1$; $1$ for a model with no K/V body (the per-step adapter).
        """
        body_of = getattr(self, "source_kv_body", None)
        body = body_of() if callable(body_of) else None
        if body is None:
            return 1
        reach = getattr(body, "receptive_field", 1)
        return int(num_steps) if reach is None else max(1, min(int(reach), int(num_steps)))

    def _build_soft_source_mask(self) -> None:
        r"""Build the soft mask's parameters, or set them to ``None`` in the hard mode.

        The ``'input'`` mode builds only the first one below, ``quality_proj``; its key bias and
        gate term are ``None``, so the validity reaches the model only through the UA adapter.

        Called by a composing constructor **after** the base constructor, because the parameters
        need the module machinery, the model width, the head count and the posterior's event gate.
        In the hard mode it registers nothing, so the state dict is the one a model built before
        the keyword existed holds.

        The three parameters, each zero-initialised so that at step $0$ the soft model treats an
        invalid UA step exactly like a valid one -- the "mark all UA valid" model -- and moves
        away from it only where the data pays for it:

        * ``source_adapter.quality_proj`` $W_q \in \mathbb R^{d_{\mathrm{model}} \times C_u}$, the
          UA adapter's per-channel quality input: $W_q (v_t - \mathbf 1)$ is added to the
          adapter's first projection, before its normalisation and nonlinearity, so the encoder
          can learn per channel what a bad value is worth. It is attached here rather than by the
          adapter's constructor, because the base's generic initialisation would refill a
          ``Linear`` built there.
        * ``source_invalid_key_bias`` $b \in \mathbb R^{M}$, one score offset per head on every
          invalid key. A negative $b_m$ is head $m$ learning to discount invalid UA.
        * ``source_invalid_gate``, a bias-free linear map $\mathbb R^{M} \to \mathbb R$ from the
          per-head attention mass on invalid keys to the event gate's logit, so the gate can
          close where the posterior would rest on invalid UA.

        Raises:
            ValueError: In the soft mode, if the model was built without ``posterior_event_gate``:
                the gate is the soft mode's only way to shut the posterior. In both the soft and
                the input mode, if the UA adapter cannot take a validity input.
        """
        mode = getattr(self, "source_mask_mode", "hard")
        self.source_invalid_key_bias = None
        self.source_invalid_gate = None
        if mode not in SOFT_MASK_MODES:
            return
        if mode == "soft" and getattr(self.posterior_head, "event_gate_head", None) is None:
            raise ValueError(
                "source_mask_mode='soft' needs posterior_event_gate=True: without the hard mask "
                "the learned event gate is the only way the model can shut its posterior where "
                "the UA is bad. source_mask_mode='input' has no gate term and does not need it."
            )
        if not hasattr(self.source_adapter, "quality_proj"):
            raise ValueError(
                f"source_mask_mode={mode!r} needs an availability-aware UA adapter; this model's "
                f"source_adapter is a {type(self.source_adapter).__name__}."
            )
        adapter = self.source_adapter
        adapter.quality_proj = nn.Linear(int(adapter.in_dim), int(self.d_model), bias=False)
        nn.init.zeros_(adapter.quality_proj.weight)
        if mode == "input":
            return
        num_heads = int(self.lag_attn.num_heads)
        self.source_invalid_key_bias = nn.Parameter(torch.zeros(num_heads))
        self.source_invalid_gate = nn.Linear(num_heads, 1, bias=False)
        nn.init.zeros_(self.source_invalid_gate.weight)

    def source_quality_input(
        self, source_valid: torch.Tensor, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        r"""The soft mode's per-channel UA validity at the adapter's width, $v \in \{0,1\}$.

        A per-channel mask goes through the source gate, so it is gathered to the surviving
        channels and delayed exactly as the values are; a per-step mask is broadcast to every
        surviving channel.

        Args:
            source_valid: ``(B, T)`` or ``(B, T, c_u)`` boolean, ``True`` = usable.
            dtype: The float dtype of the returned flags.

        Returns:
            ``(B, T, C_u)`` floats in $\{0, 1\}$, $C_u$ the surviving source width.
        """
        valid = source_valid.to(dtype)
        if valid.dim() == 2:
            return valid[..., None].expand(-1, -1, int(self.source_adapter.in_dim))
        if self.source_gate is not None:
            valid = (self.source_gate(valid) > 0.5).to(dtype)
        return valid

    def encode_source_kv(
        self, source: torch.Tensor, quality: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        r"""The architecture's key/value encode, with the soft mode's per-channel flags.

        Without ``quality`` this is the architecture's own method, unchanged. With it, the UA
        adapter receives the flags beside the values (:class:`AvailabilityInputAdapter`), and the
        key/value body, where the model has one, runs on the adapter's output as before.

        Args:
            source: The source stream after the channel gate, ``(B, T, C_u)``.
            quality: The flags from :meth:`source_quality_input`, ``(B, T, C_u)``, or ``None``.
                The prior clock passes ``None``: its stream carries no recording, so every value
                counts as valid and the flag term is zero.

        Returns:
            The K/V representation, ``(B, T, d_model)``.
        """
        if quality is None:
            return super().encode_source_kv(source)  # type: ignore[misc]
        encoded = self.source_adapter(source, quality=quality)
        body = self.source_kv_body()
        return encoded if body is None else body(encoded)

    def attend_lagged_source(
        self,
        query: torch.Tensor,
        h_u: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
        removed: Optional[torch.Tensor] = None,
        evidence: Optional[torch.Tensor] = None,
    ) -> LaggedSourceAttention:
        r"""Run the lag attention and the event gate under the configured UA mask mode.

        The one place the mask mode is applied. The forward and every source control
        (:func:`~teb_vae.lag_attn_rws.nets.controls._attend_and_pose`) call it, so the permuted,
        the null and the occluded arms see the validity input exactly as the forward does.

        **No quality mask** (``key_mask`` ``None``): the attention runs under the model's lag mask,
        and the gate is the learned gate.

        **Hard mode**: the keys of bad steps are removed, and the gate is closed where no key is
        left, $g^{\mathrm{eff}}_t = g_t\,o_t$ (:meth:`_close_gate`).

        **Soft mode**: every key the lag mask admits stays. The per-channel flags already entered
        $h^u$ through the UA adapter (:meth:`encode_source_kv`). Here, with
        $\bar v_{t\ell} = 1 - K_{t\ell}$ on the keys the lag mask admits,

        $$\mathrm{score}_{t,m,\ell} \mathrel{+}= b_m\,\bar v_{t\ell}, \qquad
          \rho_{t,m} = \sum_\ell \alpha_{t,m,\ell}\,\bar v_{t\ell}, \qquad
          g_t = \sigma\!\left(w^\top \tilde a_t + c + w_\rho^\top \rho_t\right).$$

        A key counts as invalid when any UA channel of its step is invalid, which is the hard
        mode's rule; the adapter's input keeps the per-channel detail.

        **Input mode**: every key the lag mask admits stays, the attention has no score bias and
        the gate has no invalid-mass term: $g_t = \sigma(w^\top \tilde a_t + c)$. The flags enter
        only through $h^u$, so whatever the model does with a bad step -- trust it, discount it,
        shut its gate -- it learns from the source representation. $\rho_{t,m}$ is still
        computed and returned as a readout.

        **Running-gap removal** (``removed`` given, ``source_running_gap_keys='remove'``): the
        keys with $R_{t\ell}$ leave the attention mask in both modes, because their value can rest
        on bridged UA after the anchor. In the soft mode the attention runs under
        $\mathrm{lag\_mask} \wedge \lnot R$ while $\bar v$ and the score bias stay as above, and
        an anchor with no key left gets $g_t \cdot \mathbb 1[\exists \ell: \lnot R_{t\ell}]$; the
        input mode does the same without the score bias. In
        the hard mode the attention runs under $K \wedge \lnot R$, and $o_t$ is computed from that
        reduced mask, so the gate closes where no key is left.

        Args:
            query: The projected query, ``query_proj`` of $\mu^p$ or of $[\mu^p \Vert \log\sigma^{2,p}]$.
            h_u: The source state ``(B, T, d_model)``, as :meth:`encode_source_kv` built it --
                with the soft mode's per-channel flags already in it.
            key_mask: The quality key mask ``(B, T, L)`` from :meth:`source_key_mask`, or ``None``
                for a model without ``source_quality_mask``.
            removed: The running-gap removal mask $R$ ``(B, T, L)`` in lag order, ``True`` =
                removed, or ``None`` -- every model without ``source_running_gap_keys='remove'``.
            evidence: Under ``irf_gate_evidence`` only (soft mode): the IRF head's two evidence
                numbers per step ``(B, T, 2)``, detached. ``irf_evidence_gate`` maps them to a
                term of the gate's logit, $g_t = \sigma(\dots + w_e^\top e_t)$, with $w_e$
                zero at the start. ``None`` adds nothing.

        Returns:
            A :class:`LaggedSourceAttention`.

        Raises:
            ValueError: If ``removed`` is given without ``key_mask``.
        """
        if removed is not None and key_mask is None:
            raise ValueError(
                "a running-gap removal mask needs the quality key mask beside it: the removal is "
                "applied to that mask, and a model built with source_running_gap_keys='remove' "
                "always has one."
            )
        lag_mask = self.build_lag_mask(h_u.shape[1], h_u.device)
        if key_mask is not None and getattr(self, "source_mask_mode", "hard") == "soft":
            lag_mask = lag_mask.to(torch.bool)
            key_mask = key_mask.to(torch.bool)
            invalid = (lag_mask[None] & ~key_mask).to(h_u.dtype)  # (B, T, L)
            bias = invalid[:, :, None, :] * self.source_invalid_key_bias[None, None, :, None]
            # The removed keys leave the attention; the invalid indicator and its bias do not
            # change, so a kept key is judged exactly as before.
            kept = lag_mask if removed is None else lag_mask[None] & ~removed.to(torch.bool)
            _, alpha, heads = self.lag_attn(query, h_u, kept, score_bias=bias)
            invalid_mass = (alpha * invalid[:, :, None, :]).sum(dim=-1)  # (B, T, M)
            logits = self.posterior_head.event_gate_logits(heads) + self.source_invalid_gate(invalid_mass)
            if evidence is not None:
                logits = logits + self.irf_evidence_gate(evidence)
            gate = torch.sigmoid(logits)
            if removed is None:
                return LaggedSourceAttention(alpha, heads, gate, gate, None, None, invalid_mass)
            # An anchor with no key left attends to nothing, but the gate reads a LayerNorm of a
            # zero summary and stays open; closing it keeps q = p there. The learned gate and
            # $o_t$ are returned, so a reader can tell a removal-shut anchor from a model-shut one.
            source_open = kept.any(dim=-1)
            applied = gate * source_open[..., None].to(gate.dtype)
            return LaggedSourceAttention(
                alpha, heads, applied, applied, gate, source_open, invalid_mass
            )

        if key_mask is not None and getattr(self, "source_mask_mode", "hard") == "input":
            lag_mask = lag_mask.to(torch.bool)
            invalid = (lag_mask[None] & ~key_mask.to(torch.bool)).to(h_u.dtype)  # (B, T, L)
            kept = lag_mask if removed is None else lag_mask[None] & ~removed.to(torch.bool)
            _, alpha, heads = self.lag_attn(query, h_u, kept)
            # A readout only: nothing in the model reads it.
            invalid_mass = (alpha * invalid[:, :, None, :]).sum(dim=-1)  # (B, T, M)
            gate = self.posterior_head.event_gate_values(heads)
            if removed is None:
                return LaggedSourceAttention(alpha, heads, gate, gate, None, None, invalid_mass)
            # As in the soft mode: an anchor with no key left keeps q = p. Without a learned gate,
            # the open indicator itself is the gate.
            source_open = kept.any(dim=-1)
            applied, _ = self._close_gate(gate, source_open, heads.dtype)
            return LaggedSourceAttention(
                alpha, heads, applied, applied, gate, source_open, invalid_mass
            )

        if removed is not None:
            key_mask = key_mask.to(torch.bool) & ~removed.to(torch.bool)
        _, alpha, heads = self.lag_attn(
            query, h_u, lag_mask if key_mask is None else key_mask
        )
        # The event gate, when the model built one: computed from the attended summary and
        # threaded into the head so it can be returned and charged. ``None`` otherwise.
        event_gate = self.posterior_head.event_gate_values(heads)
        if key_mask is None:
            return LaggedSourceAttention(alpha, heads, event_gate, event_gate, None, None, None)
        # The learned gate before the mask closes it. Kept so a reader can tell an anchor the
        # model shut ($o_t = 1$, $g_t$ small) from one the data shut ($o_t = 0$): the effective
        # gate is zero in both cases.
        source_open = key_mask.any(dim=-1)
        gate, closed = self._close_gate(event_gate, source_open, heads.dtype)
        return LaggedSourceAttention(alpha, heads, gate, closed, event_gate, source_open, None)

    @staticmethod
    def _close_gate(
        event_gate: Optional[torch.Tensor], source_open: torch.Tensor, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        r"""Close the posterior residual where no source key is valid: $g^{\mathrm{eff}}_t = g_t\,o_t$.

        Removing every key is not enough on its own. The attended summary is then zero, but
        LayerNorm of zero is the norm's bias, so the gate stays open and the fusion still moves
        the posterior. Closing the gate at those anchors is what makes $q = p$ there exactly, so
        their KL is zero and no gradient reaches the source pathway from them. A model built
        without an event gate gets $o_t$ itself as the gate.

        Args:
            event_gate: The learned gate ``(B, T, 1)``, or ``None``.
            source_open: $o_t$ ``(B, T)``, boolean.
            dtype: The gate's dtype.

        Returns:
            ``(gate, event_gate)``: the gate the posterior head applies, and the value returned as
            ``event_gate`` -- the effective gate, so the objective never charges a gate that had
            no effect, or ``None`` when the model built no gate.
        """
        open_steps = source_open[..., None].to(dtype)
        if event_gate is None:
            return open_steps, None
        effective = event_gate * open_steps
        return effective, effective


__all__ = [
    "CAUSAL_ONLY_KEYWORDS",
    "FORWARDED_EXCLUSIONS",
    "SOURCE_PATHS",
    "SOURCE_RUNNING_GAP_MODES",
    "CausalWarmupInputs",
]
