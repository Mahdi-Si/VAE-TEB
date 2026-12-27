"""New HDF5 dataset creation pipeline for CTG classification and VAE pretraining.

Self-contained script that:
  1. Prescreens all GUIDs for valid signal in the last 6 hours.
  2. Selects GUIDs for classification (a fraction of each healthy subgroup, TLO constraints)
     and a test set whose healthy subgroups have their population shares.
  3. Creates 10-fold stratified CV splits (80/10/10).
  4. Builds pretraining (unsupervised) HDF5 datasets from every healthy GUID outside
     classification.
  5. Builds classification k-fold HDF5 datasets (12.4h range, v3 scattering).
"""

import argparse
import dataclasses
import os
import sys
import math
import json
import pickle
import random
import hashlib
import logging
import traceback
from collections import defaultdict
from contextlib import contextmanager
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Dict, List, Mapping, Optional, Tuple

#: Repository root: ``hdf5_dataset/new_pipeline/create_new_pipeline.py`` -> up three.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

# Launched as a script -- an IDE's Run button -- this file's own directory goes on sys.path
# instead of the repository root, and the launch helper below cannot be found at all.
if not __package__ and _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import h5py
import numpy as np
import pandas as pd
import torch
import matplotlib
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from tqdm import tqdm

# The scattering modules, by the repository's own package name: the repository root is on
# sys.path above. Imported BEFORE early_maestra, because importing ``hdf5_dataset`` pins the
# vendored kymatio to the front of sys.path, and early_maestra imports kymatio itself; the other
# order would load another kymatio first, which causal_scattering refuses. The production prefix
# is the fallback for a checkout reached only as ``Variational_AutoEncoder/seqvae_teb``.
try:
    import hdf5_dataset.kymatio_phase_scattering as _kps
    import hdf5_dataset.causal_scattering as _causal
    import hdf5_dataset.causal_scattering_torch as _causal_torch
except ModuleNotFoundError as _exc:
    if not str(_exc.name).startswith("hdf5_dataset"):
        raise
    import Variational_AutoEncoder.seqvae_teb.hdf5_dataset.kymatio_phase_scattering as _kps
    import Variational_AutoEncoder.seqvae_teb.hdf5_dataset.causal_scattering as _causal
    import Variational_AutoEncoder.seqvae_teb.hdf5_dataset.causal_scattering_torch as _causal_torch

KymatioPhaseScattering1D = _kps.KymatioPhaseScattering1D
CAUSAL_KERNEL_TAPS = _causal.CAUSAL_KERNEL_TAPS
CAUSAL_WARMUP_QUANTILE = _causal.CAUSAL_WARMUP_QUANTILE
GAMMATONE_ORDER = _causal.GAMMATONE_ORDER
LEG_ALIGNMENT_MODES = _causal.LEG_ALIGNMENT_MODES
PHASE_OPERATOR_INTEGER = _causal.PHASE_OPERATOR_INTEGER
PHASE_OPERATOR_LEGACY = _causal.PHASE_OPERATOR_LEGACY
PHASE_OPERATORS = _causal.PHASE_OPERATORS
CausalChannelPlan = _causal.CausalChannelPlan
build_causal_bank = _causal.build_causal_bank
build_channel_plan = _causal.build_channel_plan
build_filter_bank = _causal.build_filter_bank
harmonic_index = _causal.harmonic_index
novelty_curve = _causal.novelty_curve
phase_k_steps_for = _causal.phase_k_steps_for
resolve_leg_alignment = _causal.resolve_leg_alignment
validate_phase_operator = _causal.validate_phase_operator
CausalTorchBank = _causal_torch.CausalTorchBank
transform_batch_numpy = _causal_torch.transform_batch_numpy

# early_maestra and the mimo package it imports live outside this repository; external_paths
# puts the folders that hold them on sys.path (edit EXTERNAL_ROOTS there, or set
# TEB_EXTERNAL_ROOTS).
try:
    import external_paths as _external_paths
except ModuleNotFoundError as _exc:
    if _exc.name != "external_paths":
        raise
    from hdf5_dataset.new_pipeline import external_paths as _external_paths
_external_paths.add_external_roots()

from early_maestra.adaptor.mimo_adaptor import EarlyMaestraMimoAdaptor  # noqa: E402

# The production box keeps the scripts and their two helper modules in one folder, beside the
# packages above; the repository keeps them in packages. Each import tries the folder first and
# falls back only when the module itself is absent, so an error inside it is not hidden.
try:
    import signal_quality as sq
except ModuleNotFoundError as _exc:
    if _exc.name != "signal_quality":
        raise
    from hdf5_dataset import signal_quality as sq
# Stdlib-only by design, and already imported this way by ``compare_causal_scattering.py``: the
# dependency direction from a dataset builder to the launch helper is established.
try:
    from teb_vae.lag_attn_rws.eval.launch import missing_required, resolve_launch_args
except ModuleNotFoundError as _exc:
    if not str(_exc.name).startswith("teb_vae"):
        raise
    from launch import missing_required, resolve_launch_args

# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
matplotlib.use("Agg")
torch.backends.cudnn.enabled = False

random.seed(42)
np.random.seed(42)
torch.manual_seed(42)
torch.cuda.manual_seed(42)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants & Mappings
# ---------------------------------------------------------------------------
FOLDER_TO_SUBGROUP = {
    "ACIDOSIS_NO_HIE_CS": "acidosis_cs",
    "ACIDOSIS_NO_HIE_NoCS": "acidosis_no_cs",
    "HEALTHY_NO_ACIDOSIS_CS": "healthy_bg_cs",
    "HEALTHY_NO_ACIDOSIS_NoCS": "healthy_bg_no_cs",
    "HEALTHY_NO_BG_CS": "healthy_no_bg_cs",
    "HEALTHY_NO_BG_NoCS": "healthy_no_bg_no_cs",
    "HIE_CS": "hie_cs",
    "HIE_NoCS": "hie_no_cs",
}

CSV_NAME_TO_SUBGROUP = {
    "HIE_NoCS": "hie_no_cs",
    "HIE_CS": "hie_cs",
    "ACIDOSIS_NO_HIE_CS": "acidosis_cs",
    "ACIDOSIS_NO_HIE_NoCS": "acidosis_no_cs",
    "HEALTHY_NO_ACIDOSIS_CS": "healthy_bg_cs",
    "HEALTHY_NO_ACIDOSIS_NoCS": "healthy_bg_no_cs",
    "HEALTHY_NO_BG_CS": "healthy_no_bg_cs",
    "HEALTHY_NO_BG_NoCS": "healthy_no_bg_no_cs",
}

SUBGROUP_TO_FOLDER = {v: k for k, v in FOLDER_TO_SUBGROUP.items()}

UNHEALTHY_SUBGROUPS = {"acidosis_cs", "acidosis_no_cs", "hie_cs", "hie_no_cs"}
HEALTHY_SUBGROUPS = {
    "healthy_bg_cs",
    "healthy_bg_no_cs",
    "healthy_no_bg_cs",
    "healthy_no_bg_no_cs",
}
BG_SUBGROUPS = {"healthy_bg_cs", "healthy_bg_no_cs"}
#: The healthy subgroups in a fixed order: every loop that draws from the seeded generator walks
#: this tuple, never a set, so the draws do not depend on ``PYTHONHASHSEED``.
HEALTHY_SUBGROUP_ORDER = ("healthy_bg_cs", "healthy_bg_no_cs", "healthy_no_bg_cs",
                          "healthy_no_bg_no_cs")

# (pre_defined_target, cs_label, bg_label)
SUBGROUP_META = {
    "healthy_no_bg_no_cs": (1, False, False),
    "healthy_no_bg_cs": (1, True, False),
    "healthy_bg_cs": (1, True, True),
    "healthy_bg_no_cs": (1, False, True),
    "acidosis_cs": (2, True, True),
    "acidosis_no_cs": (2, False, True),
    "hie_cs": (3, True, True),
    "hie_no_cs": (3, False, True),
}

BASE_BLOCK_SIZE = 3520
OVERLAP_PERCENTAGE = 0.5  # was 1 / 11 (a window every 20 min) up to and including the 2026-11-18 build
SIGNAL_LENGTH = int(BASE_BLOCK_SIZE * 1.5)  # 5280
SEQUENCE_LENGTH = SIGNAL_LENGTH // 16  # 330
SEGMENT_DURATION_SEC = SIGNAL_LENGTH / 4  # 1320 s = 22 min
STEP_SIZE = int(SIGNAL_LENGTH * (1 - OVERLAP_PERCENTAGE))  # 2640
STEP_DURATION_SEC = STEP_SIZE / 4  # 660 s = 11 min

SIX_HOURS_SEC = 21600
MIN_DOMAIN_START_SCREENING = -(SIX_HOURS_SEC + SEGMENT_DURATION_SEC)  # -22920
MIN_DOMAIN_START_DATASET = -44640  # ~12.4 hours

MIN_VALID_HOURS_UNHEALTHY = 2.0
MIN_VALID_HOURS_HEALTHY = 3.0
HEALTHY_BG_CLS_FRACTION = 0.10
#: ``None`` keeps the original rule: healthy no-BG GUIDs only fill the train/val deficit
#: $n_{\mathrm{unhealthy}} - n_{\mathrm{BG}}$. A float takes that fraction of each eligible no-BG
#: subgroup instead, like ``HEALTHY_BG_CLS_FRACTION`` does for BG.
HEALTHY_NO_BG_CLS_FRACTION = None
#: The screening column that makes a healthy GUID eligible for classification. The unhealthy
#: subgroups always use ``eligible_2h``; ``eligible_2h`` here applies the same rule to both
#: classes, so the amount of valid signal is no class cue.
HEALTHY_ELIGIBILITY = "eligible_3h"
ELIGIBILITY_COLUMNS = ("eligible_2h", "eligible_3h")
#: Pretraining keeps the 3 h rule whatever the classification rule, as ``build_fold_datasets``
#: does by default.
PRETRAIN_ELIGIBILITY_COLUMN = "eligible_3h"
TEST_HOLDOUT_FRACTION = 0.10
HEALTHY_NO_BG_TLO_RATIO = 0.75
WEIGHT_THRESHOLD = 0.90
FLAT_TOLERANCE = 1e-9

N_FOLDS = 10
VAL_RATIO = 1 / 9  # used in augmented mode: 80 / 10 / 10
RANDOM_STATE = 42
TLO_WITH_RATIO = 0.75
N_DURATION_BINS = 3  # quantile tertiles: short / medium / long labour

NO_BG_SUBGROUPS = {"healthy_no_bg_cs", "healthy_no_bg_no_cs"}

# ---------------------------------------------------------------------------
# Phase-harmonic channel selection
# ---------------------------------------------------------------------------
# A phase-harmonic coefficient pairs two wavelets $(\psi_i, \psi_j)$ and is
# large only when their phases are locked at ratio $p = \xi_j / \xi_i$. The
# selection is therefore a band in true Hz (which frequencies may participate)
# crossed with a set of harmonic steps $k$ on the $p = 2^{k/Q}$ power grid
# (which phase relationships to keep).
SCATTERING_Q = 4
SAMPLING_RATE_HZ = 4.0

# Band edges $(\min, \max)$ in true Hz, inclusive at both ends.
#
# Lower edge 0.008 Hz is the analysis-window floor (doc §3.1): a Gabor wavelet
# at $\xi$ has time envelope $\sigma_t = 1/(2\pi\sigma)$, and below ~0.008 Hz
# its $\pm 3\sigma_t$ support exceeds the 1200 s trimmed segment, so the
# coefficient measures reflection padding rather than signal.
#
# FHR upper edge 1.0 Hz is the beat-series Nyquist limit (doc §3.2): FHR is a
# rate derived from beat detection at 110-160 bpm and resampled to 4 Hz, so
# content above ~1 Hz is interpolation artifact, not physiology.
#
# UP upper edge 0.05 Hz is the contraction band (doc §3.2, §7): a contraction
# is a 45-90 s pulse recurring every 2-3 min, so essentially all uterine energy
# is below 0.05 Hz. This matches the cap already used by the cross-channel
# selector `select_fhr_up_cross_coefficients_v2`.
FHR_PHASE_BAND_HZ = (0.008, 1.00)
UP_PHASE_BAND_HZ = (0.008, 0.05)

# Harmonic steps $k$, giving powers $p = 2^{k/Q}$: k=4 -> p=2 (one octave,
# waveform asymmetry), k=6 -> p=2.83, k=8 -> p=4 (two octaves, coupling between
# well-separated rhythms).
#
# $k = 0$ (the diagonal, $p = 1$) is excluded: it reduces to
# $C_{i,i,1} = \phi * |z_i|^2$, which is near-collinear with the
# $\phi * |z_i|$ scattering channel already stored alongside it (doc §5,
# median $|r| = 0.967$ measured on synthetic FHR). The phase block earns its
# place through the off-diagonal terms, which encode what the scattering
# modulus discards.
#
# Yields fhr_ph = 66 and up_ph = 15 at the production geometry.
# To retain the diagonal, set this to (0, 4, 6, 8) -> fhr_ph = 94, up_ph = 26.
PHASE_HARMONIC_K_STEPS = (4, 6, 8)

# Relative tolerance on the power match $|p - 2^{k/Q}| < \text{tol} \cdot 2^{k/Q}$.
# Relative rather than absolute because the power grid is geometric: a fixed
# absolute window is far too permissive at large $p$ and too strict at small
# $p$. (An absolute tolerance is why the legacy selector's
# `harmonic_ratios=[2, 3]` silently matches zero harmonic-3 coefficients —
# $\log_2 3 = 1.585$ needs $k = 6.34$, which is off-grid. See doc §3.3.)
PHASE_POWER_REL_TOL = 0.05


# ---------------------------------------------------------------------------
# Transform variant
# ---------------------------------------------------------------------------
# The stored features are wavelet transforms, and the two-sided ones read raw samples on both
# sides of the step they are stored at -- so a model told it is conditioning on "the past up to
# $t$" reads part of the interval it is asked to forecast. The causal variant replaces the bank
# with a strictly one-sided one, drops the channels whose warm-up outruns the stored segment, and
# records the per-channel warm-up so every consumer can honour it.
#
# The variant is a root attribute of every file this pipeline writes from now on, which makes a
# file self-describing. A file **without** that attribute is a legacy two-sided file: absence is
# the normal, expected state of every dataset already on disk and is never a defect.
TWO_SIDED = "two_sided"
CAUSAL = "causal"
TRANSFORMS = (TWO_SIDED, CAUSAL)

# Blocks a file may store, and the two the causal variant does not produce. ``fhr_up_ph`` mixes
# both signals into one coefficient, no model loads it, and it is the one block with no ``sel_*``
# provenance to verify channel identity against.
COEFFICIENT_BLOCKS = ("fhr_st", "fhr_ph", "fhr_up_ph", "up_st", "up_ph")
CAUSAL_BLOCKS = ("fhr_st", "fhr_ph", "up_st", "up_ph")

# The optional signal-quality step (``hdf5_dataset/signal_quality.py``, causal builds only). A file
# built with it stores the bridged signals in ``fhr``/``up`` and adds the datasets below; the root
# attribute ``quality_version`` says which rules wrote them. A file without that attribute was
# built without the step.
#: ``<block>_rho`` stores the contamination $\rho \in [0, 1]$ as $\mathrm{round}(255\,\rho)$.
QUALITY_RHO_SCALE = 255
#: Raw samples per stored step, as in ``weight`` and the coefficient blocks.
QUALITY_DECIMATION = 16
#: Per-sample datasets ``(n, len_signal)`` and their dtypes. ``*_raw`` is the pre-fill signal;
#: ``float16`` holds the integer values the monitors write exactly.
QUALITY_SIGNAL_FIELDS = {"up_quality": "u2", "fhr_quality": "u1", "up_raw": "f2", "fhr_raw": "f2"}
#: Per-segment datasets ``(n,)`` and their dtypes.
QUALITY_SEGMENT_FIELDS = {"up_valid_frac": "f4", "up_censored_frac": "f4",
                          "fhr_valid_frac": "f4", "fhr_repair_exact": "u1",
                          "fhr_raw_match": "f4"}

# How the test split is formed. ``'augmented'`` puts a test partition in every fold and augments
# it; ``'holdout'`` fixes one test set across all folds.
AUGMENTED = "augmented"
HOLDOUT = "holdout"
TEST_MODES = (AUGMENTED, HOLDOUT)


def validate_transform(transform: str) -> str:
    """Refuse an unknown transform variant, naming both valid values.

    Args:
        transform: The requested variant.

    Returns:
        The variant, unchanged, so this can wrap an assignment.

    Raises:
        ValueError: If it is not one of :data:`TRANSFORMS`.
    """
    if transform not in TRANSFORMS:
        raise ValueError(
            f"unknown transform {transform!r}; use {TWO_SIDED!r} for the two-sided kymatio "
            f"bank or {CAUSAL!r} for the one-sided gammatone bank"
        )
    return transform


def validate_test_mode(test_mode: str) -> str:
    """Refuse an unknown test mode, naming both valid values.

    Worth a validator rather than a branch because the consumer is an ``if test_mode ==
    'holdout'`` with an implicit ``else``: a misspelling there does not fail, it silently produces
    an **augmented** build. The command line is guarded by ``choices=``, but the launch dict is
    not -- it never passes through the parser -- and the dict is the path an operator uses.

    Args:
        test_mode: The requested mode.

    Returns:
        The mode, unchanged, so this can wrap an assignment.

    Raises:
        ValueError: If it is not one of :data:`TEST_MODES`.
    """
    if test_mode not in TEST_MODES:
        raise ValueError(
            f"unknown test_mode {test_mode!r}; use {AUGMENTED!r} for a test partition in every "
            f"fold plus augmentation, or {HOLDOUT!r} for one fixed test set across all folds"
        )
    return test_mode


def validate_leg_alignment(leg_alignment: str) -> str:
    """Refuse an unknown phase-harmonic leg alignment, naming both valid values.

    Checked here, at the top of a build, rather than only inside the transform: the mode reaches
    a root attribute as well as the operator, so a typo caught at transform time would already
    have created a directory of files claiming to be something they are not.

    Args:
        leg_alignment: The requested mode.

    Returns:
        The mode, unchanged, so this can wrap an assignment.

    Raises:
        ValueError: If it is not one of
            :data:`~hdf5_dataset.causal_scattering.LEG_ALIGNMENT_MODES`.
    """
    if leg_alignment not in LEG_ALIGNMENT_MODES:
        raise ValueError(
            f"unknown leg_alignment {leg_alignment!r}; use 'none' to multiply a phase pair's two "
            f"legs at one stored index, as every shard on disk was built, or 'envelope' to put "
            f"them on one clock first"
        )
    return leg_alignment


@dataclass(frozen=True)
class PhaseChannelSelection:
    r"""A phase-harmonic channel selection together with its provenance.

    Bundles the boolean pair mask with per-channel metadata describing every
    selected coefficient, so the width written into the HDF5 and the metadata
    describing those channels cannot drift apart. Previously the ``fhr_ph``
    width was a literal ``44`` in :func:`create_initial_hdf5` while the data
    written was ``phase_mask.sum()`` wide — this type makes that desync
    unrepresentable.

    All arrays are ordered identically to the channel axis of the stored
    coefficient block, i.e. the order produced by boolean-indexing the
    phase-pair axis with :attr:`mask` (ascending pair index).

    Index convention follows
    ``KymatioPhaseScattering1D._build_coupling_indices``, which keeps pairs
    satisfying $\xi_i \le \xi_j$. So ``i`` is the **lower**-frequency filter of
    the pair, ``j`` the higher, and ``power`` $= \xi_j / \xi_i \ge 1$. This
    matches the ``freq_hz_secondary`` $= \xi_i$ / ``freq_hz_primary`` $= \xi_j$
    convention used in ``band_partition.py``.

    Attributes:
        mask: Bool tensor over the phase-pair axis, shape ``(n_pairs,)``.
        i: Lower-frequency filter index per channel, shape ``(n_channels,)``.
        j: Higher-frequency filter index per channel, shape ``(n_channels,)``.
        xi_i_hz: $\xi_i$ in Hz, shape ``(n_channels,)``.
        xi_j_hz: $\xi_j$ in Hz, shape ``(n_channels,)``.
        power: Harmonic ratio $p = \xi_j / \xi_i$, shape ``(n_channels,)``. Under the legacy
            operator this floating-point ratio IS the exponent applied; under the integer one it
            is provenance only and the exponent is :attr:`harmonic`.
        band_hz: The $(\min, \max)$ Hz band the mask was built from.
        k_steps: The harmonic steps $k$ the mask was built from.
        phase_operator: Which phase-harmonic operator version the selection is for, one of
            :data:`~hdf5_dataset.causal_scattering.PHASE_OPERATORS`. It decides ``k_steps`` and
            whether :attr:`harmonic` exists, so it travels with the selection rather than beside it.
        harmonic: The integer harmonic index $k_{ij}$ per channel, shape ``(n_channels,)``
            ``int32``, under the integer operator; ``None`` under the legacy one, whose $k = 6$
            family has no integer index. Stored as ``sel_harmonic`` and used as the exponent, so
            the operator never recomputes it from a floating-point ratio.
    """

    mask: torch.Tensor
    i: np.ndarray
    j: np.ndarray
    xi_i_hz: np.ndarray
    xi_j_hz: np.ndarray
    power: np.ndarray
    band_hz: Tuple[float, float]
    k_steps: Tuple[int, ...]
    phase_operator: str = PHASE_OPERATOR_LEGACY
    harmonic: Optional[np.ndarray] = None

    @property
    def n_channels(self) -> int:
        """Number of selected channels — the width of the stored block."""
        return int(self.i.shape[0])


# ============================================================================
# Verbosity helpers
# ============================================================================
@contextmanager
def suppress_stdout_stderr():
    """Redirect stdout and stderr to devnull temporarily."""
    with open(os.devnull, "w") as devnull:
        old_out, old_err = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = devnull, devnull
        try:
            yield
        finally:
            sys.stdout, sys.stderr = old_out, old_err


def setup_verbosity(verbose: bool):
    """Configure logging level.  Progress bars are always shown.

    Args:
        verbose: If True show INFO logs, else ERROR only.
            Progress bars (tqdm) are always enabled regardless of this flag.
    """
    level = logging.INFO if verbose else logging.ERROR
    logging.basicConfig(
        level=level,
        format="%(name)s - %(levelname)s - %(message)s",
        force=True,
    )
    logger.setLevel(level)


# ============================================================================
# Dataclasses
# ============================================================================
@dataclass
class GuidTrackingEntry:
    """Per-GUID tracking data collected during HDF5 creation."""

    all_domain_starts: List[float] = field(default_factory=list)
    included_domain_starts: List[float] = field(default_factory=list)
    skipped_low_weight: List[float] = field(default_factory=list)
    skipped_flat_region: List[float] = field(default_factory=list)
    skipped_scatter_failed: List[float] = field(default_factory=list)
    skipped_duplicate: List[float] = field(default_factory=list)
    skipped_post_delivery: List[float] = field(default_factory=list)
    error: bool = False
    error_msg: Optional[str] = None


# ============================================================================
# Signal utility functions
# ============================================================================
def _normalize_guid(guid_str: str) -> str:
    """Normalize a GUID string for matching: uppercase, remove hyphens.

    Args:
        guid_str: Raw GUID string from filename or CSV.

    Returns:
        Uppercased GUID with hyphens stripped.
    """
    return guid_str.strip().upper().replace("-", "")


def interpolate_bad_values(signal_2d: np.ndarray) -> np.ndarray:
    """Replace NaN/Inf values with linear interpolation, per row.

    For each row, valid samples serve as interpolation knots. Edge NaNs are
    extrapolated flat.  Rows that are entirely bad are filled with 0.
    Operates in-place.

    Args:
        signal_2d: 2-D array of shape ``(n_segments, n_samples)``.

    Returns:
        The same array, modified in-place.
    """
    bad = ~np.isfinite(signal_2d)
    if not bad.any():
        return signal_2d
    indices = np.arange(signal_2d.shape[1])
    for row_idx in range(signal_2d.shape[0]):
        row_bad = bad[row_idx]
        if not row_bad.any():
            continue
        row_good = ~row_bad
        if not row_good.any():
            signal_2d[row_idx] = 0.0
            continue
        signal_2d[row_idx, row_bad] = np.interp(
            indices[row_bad], indices[row_good], signal_2d[row_idx, row_good]
        )
    return signal_2d


def find_flat_regions(
    signal: np.ndarray, tolerance: float = 1e-3, min_length: int = 20
) -> List[Tuple[int, int]]:
    """Find flat regions in a 1-D signal.

    Args:
        signal: 1-D array.
        tolerance: Max abs difference between consecutive samples to be
            considered flat.
        min_length: Minimum number of consecutive flat samples to qualify.

    Returns:
        List of ``(start_idx, end_idx)`` tuples for qualifying flat regions.
    """
    flat_regions: List[Tuple[int, int]] = []
    start_idx = None
    for i in range(1, len(signal)):
        if abs(signal[i] - signal[i - 1]) <= tolerance:
            if start_idx is None:
                start_idx = i - 1
        else:
            if start_idx is not None:
                end_idx = i - 1
                if (end_idx - start_idx + 1) >= min_length:
                    flat_regions.append((start_idx, end_idx))
                start_idx = None
    if start_idx is not None:
        end_idx = len(signal) - 1
        if (end_idx - start_idx + 1) >= min_length:
            flat_regions.append((start_idx, end_idx))
    return flat_regions


def deduplicate_segments(
    domain_starts: list, sample_weights: np.ndarray
) -> Tuple[List[int], List[int], Dict]:
    """Remove duplicate segments sharing the same domain_start value.

    Keeps only the segment with the highest mean sample weight for each
    unique domain_start.

    Args:
        domain_starts: Per-segment domain_start values.
        sample_weights: 2-D array ``(n_segments, n_samples)``.

    Returns:
        ``(keep_indices, removed_indices, duplicate_groups)``
    """
    groups: Dict[float, List[int]] = defaultdict(list)
    for idx, ds in enumerate(domain_starts):
        groups[ds].append(idx)

    keep_indices: List[int] = []
    removed_indices: List[int] = []
    duplicate_groups: Dict[float, List[int]] = {}

    for ds, indices in groups.items():
        if len(indices) == 1:
            keep_indices.append(indices[0])
        else:
            duplicate_groups[ds] = indices
            best_idx = max(
                indices, key=lambda i: float(np.mean(sample_weights[i, :]))
            )
            keep_indices.append(best_idx)
            for i in indices:
                if i != best_idx:
                    removed_indices.append(i)

    keep_indices.sort()
    removed_indices.sort()
    return keep_indices, removed_indices, duplicate_groups


# ============================================================================
# HDF5 I/O
# ============================================================================
#: ``source_pickle_path`` when a build did not resume from a fold pickle. An explicit sentinel
#: rather than an empty string: ``""`` is indistinguishable from an attribute written out of an
#: unset variable, and this is the record that says whether two datasets are comparable at all.
NO_SOURCE_PICKLE = "<fresh run>"


def guid_set_digest(records_list: Optional[List[str]]) -> str:
    """A stable digest of the GUID set a shard is built from.

    Comparability with an existing dataset is the entire justification for the resumed-run path:
    a causal build is only comparable to the two-sided one segment for segment if both consumed
    the same fold pickle and therefore the same GUIDs. Nothing records that today, which makes the
    claim unverifiable once the run is over. Sorting before hashing makes the digest a property of
    the *set* rather than of the order the records happened to be discovered in, so two builds of
    the same shard agree whatever their variant.

    Args:
        records_list: The ``.mat`` paths this shard is built from; ``None`` is treated as empty.

    Returns:
        The SHA-256 hex digest of the sorted GUID stems.
    """
    stems = sorted({os.path.splitext(os.path.basename(r))[0] for r in (records_list or [])})
    return hashlib.sha256("\n".join(stems).encode("utf-8")).hexdigest()


def _write_selection_attrs(dataset, selection: PhaseChannelSelection) -> None:
    r"""Attach per-channel selection provenance to a coefficient dataset.

    Lets any consumer recover what each channel means — which wavelet pair, at
    which frequencies, at which harmonic ratio — without re-deriving the
    selection from the filter bank.

    Note:
        These attrs are currently **write-only**: nothing in the repository
        reads them yet. They exist so the re-derivation in
        ``band_partition.py`` (which calls the legacy
        ``select_fhr_phase_coefficients`` and would build a 44-channel map
        against 66-channel data) can be replaced by reading provenance off the
        dataset. That migration is outstanding and lives outside
        ``hdf5_dataset/``; until it lands, the stale-channel-map problem is
        still live — it just fails loudly on the count mismatch rather than
        silently.

    Per-channel arrays are ordered to match the channel axis. ``sel_i`` is the
    **lower**-frequency filter of the pair and ``sel_j`` the higher, so
    ``sel_power`` $= \xi_j / \xi_i \ge 1$.

    Args:
        dataset: Target HDF5 dataset (``fhr_ph`` or ``up_ph``).
        selection: The selection the dataset was sized from.
    """
    dataset.attrs["sel_i"] = selection.i
    dataset.attrs["sel_j"] = selection.j
    dataset.attrs["sel_xi_i_hz"] = selection.xi_i_hz
    dataset.attrs["sel_xi_j_hz"] = selection.xi_j_hz
    dataset.attrs["sel_power"] = selection.power
    dataset.attrs["sel_band_hz"] = np.asarray(selection.band_hz, dtype=np.float32)
    dataset.attrs["sel_k_steps"] = np.asarray(selection.k_steps, dtype=np.int32)
    # Which operator version the block's exponents follow, and -- under the integer one -- the
    # integer harmonic the operator actually applied. Written on the block as well as on the root
    # so a block read on its own still says what its values mean.
    dataset.attrs["sel_phase_operator"] = selection.phase_operator
    if selection.harmonic is not None:
        dataset.attrs["sel_harmonic"] = np.asarray(selection.harmonic, dtype=np.int32)


def _write_causal_attrs(
    dataset, plan: CausalChannelPlan, novelty_curve: Optional[np.ndarray] = None
) -> None:
    r"""Attach per-channel warm-up, delay and novelty curve to a causal coefficient dataset.

    ``causal_warmup_steps`` is the leading region in which a channel's output
    is a function of the assumed pre-recording history rather than of the
    recording, in **untrimmed** decimated steps — the storage geometry every
    other stored field uses, so a consumer reading the file at any trim rebases
    it itself. Storing it trimmed would make the attribute silently wrong for
    every other trim.

    It is an attribute and not a stored mask because it is a property of the
    filter bank and is therefore identical for every segment in every file: a
    per-sample $(C, T)$ boolean mask would replicate one constant array tens of
    thousands of times, about 76 KB per sample against about 600 bytes per file.

    ``causal_novelty_curve`` is :func:`~hdf5_dataset.causal_scattering.novelty_curve`:
    per channel, the share of its composed envelope $\lvert\psi\rvert \star \phi$
    (slow leg for a phase pair) within $w$ stored steps of the coefficient's own
    timestamp, tabulated for $w = 0, \ldots, T$ over the stored segment length. A
    property of the filter bank alone, and deliberately free of any forecast
    horizon or target clock: those are model-side choices, and the model looks
    its own $H + s_c$ up in this table rather than reading a number the dataset
    computed for a horizon it may not use. It is an envelope-mass proxy
    and not an exact "known/new" value fraction of a nonlinear coefficient.
    Older shards carry the scalar ``causal_novelty_frac`` instead, written at
    one fixed horizon; the loader reads either.

    Note:
        ``causal_delay_s`` — the composed group delay each channel is stale by —
        has **no reader inside this pipeline**, which does not compensate for
        it. It is written ahead of its consumer, exactly as the ``sel_*`` attrs
        were: the reader is
        ``hdf5_dataset.hdf5_dataset.read_causal_warmup``, which surfaces it
        beside the warm-up for a consumer that aligns channels onto one clock.

    Args:
        dataset: Target HDF5 coefficient dataset.
        plan: The block's channel plan, which the dataset was sized from.
        novelty_curve: The block's ``(C, W + 1)`` novelty curve, on the same
            stored channel axis. ``None`` omits the attribute, which is what a
            caller with no bank to measure it from writes.

    Raises:
        ValueError: If *novelty_curve* does not describe the plan's channel
            axis. It and the warm-up are read back as parallel arrays, so a row
            count disagreement would silently attribute one channel's curve to
            another.
    """
    dataset.attrs["causal_warmup_steps"] = plan.warmup_steps.astype(np.int32)
    dataset.attrs["causal_delay_s"] = plan.delay_s.astype(np.float32)
    if novelty_curve is not None:
        curve = np.asarray(novelty_curve)
        if curve.ndim != 2 or curve.shape[0] != plan.n_channels:
            raise ValueError(
                f"novelty curve for '{plan.name}' has shape {curve.shape} but the block stores "
                f"{plan.n_channels} channels; the attribute would describe a different channel "
                f"axis than the warm-up beside it"
            )
        # The file is written with libver='latest', whose dense attribute storage admits an
        # attribute past the 64 KB object-header limit; a (66, 331) float32 curve is 87 KB.
        dataset.attrs["causal_novelty_curve"] = curve.astype(np.float32)


def create_initial_hdf5(
    path: str,
    len_signal: int,
    len_sequence: int,
    fhr_ph_selection: PhaseChannelSelection,
    n_fhr_st_channels: int,
    n_cross_phase_channels: Optional[int],
    n_up_st_channels: int = 0,
    up_ph_selection: Optional[PhaseChannelSelection] = None,
    transform: str = TWO_SIDED,
    channel_plan: Optional[Dict[str, CausalChannelPlan]] = None,
    leg_alignment: str = LEG_ALIGNMENT_MODES[0],
    novelty_curve: Optional[Dict[str, np.ndarray]] = None,
    source_pickle_path: Optional[str] = None,
    source_guid_digest: Optional[str] = None,
    phase_operator: str = PHASE_OPERATOR_LEGACY,
    signal_quality: Optional[Mapping[str, Any]] = None,
) -> None:
    """Create a new empty HDF5 file with the full dataset schema.

    ``fhr_up_ph`` contains only the FHR↔UP cross-channel phase coefficients;
    the UP self-phase harmonics live in a separate first-class ``up_ph``
    dataset with their own per-channel asinh stats.

    Every block is sized from what will actually be written into it — the two
    self-phase blocks from their selections, the scattering blocks from the
    resolved width — so the stored width and the data written at write time
    cannot disagree. Both self-phase blocks carry ``sel_*`` provenance attrs
    describing every channel (see :func:`_write_selection_attrs`), identically
    on both variants: the causal build changes which *scattering* channels
    survive and changes no phase selection at all.

    The file is self-describing: ``transform`` is written on both variants, and
    a causal file additionally records the filter-bank constants its warm-up
    vectors were derived under. A file **without** ``transform`` is a legacy
    two-sided file — the normal state of every dataset already on disk — and
    needs no migration.

    Chunking follows the two read patterns the file serves. Every dataset of
    two or more dimensions is chunked one sample deep, because the training
    loader reads one random sample per call and a chunk is the unit HDF5
    decompresses; the one-dimensional datasets (``epoch``, ``guid``, the
    labels) are chunked ``chunk_n`` deep, because the loader's index build
    reads them whole.

    Args:
        path: Output HDF5 file path (overwrites if exists).
        len_signal: Raw signal length (e.g. 5760).
        len_sequence: Sequence dimension length.
        fhr_ph_selection: Selection for ``fhr_ph``; supplies its width and
            provenance attrs.
        n_fhr_st_channels: Channels for ``fhr_st``; 43 two-sided, 36 causal.
        n_cross_phase_channels: Channels for ``fhr_up_ph`` (pure cross-phase,
            equals ``masks["n_cross"]``); ``None`` = do not create the dataset,
            which is what the causal variant does.
        n_up_st_channels: Number of UP scattering channels (0 = do not create
            ``up_st`` dataset).
        up_ph_selection: Selection for ``up_ph``; ``None`` = do not create the
            ``up_ph`` dataset.
        transform: ``'two_sided'`` or ``'causal'``.
        channel_plan: Required for ``'causal'``: supplies the per-channel
            warm-up and delay attrs, and is cross-checked against the widths.
        leg_alignment: Causal only. Recorded as a root attribute, because an
            aligned file has exactly the widths, warm-ups and delays of an
            unaligned one and is otherwise indistinguishable from it — so a
            consumer that mixed the two, or normalised one with the other's
            statistics, would get no error and no warning. Absent on a file
            written before the attribute existed, which is read as unaligned.
        novelty_curve: Causal only. ``{block: (C, W + 1)}`` from
            :func:`~hdf5_dataset.causal_scattering.novelty_curve`, written per
            block beside the warm-up. ``None`` omits it.
        source_pickle_path: The fold pickle this build resumed from, recorded
            so comparability with the dataset that produced it is checkable
            afterwards. ``None`` records :data:`NO_SOURCE_PICKLE`.
        source_guid_digest: Digest of the GUID set written here, from
            :func:`guid_set_digest`. ``None`` records the digest of the empty
            set, which is what a file created without a records list contains.
        phase_operator: Causal only. Which phase-harmonic operator version the
            two phase blocks are built with; recorded as the root attribute
            ``causal_phase_operator``. The integer operator changes the phase
            widths (44/10 at the production bands), so unlike the leg
            alignment it is also visible in the shape -- but a width is not a
            version, and the attribute is what a consumer checks. Must agree
            with both selections' own ``phase_operator``.
        signal_quality: Causal only. ``masks["signal_quality"]`` from
            :func:`attach_signal_quality`; ``None`` creates no quality dataset. When given, the
            file also holds the datasets of :func:`quality_field_names` and the root attributes
            ``quality_version``, ``quality_lookahead_s``, every threshold as ``quality_<name>``,
            ``quality_rho_scale`` and ``quality_kernel_digest``.

    Raises:
        ValueError: On an unknown *transform* or *phase_operator*; on a causal
            file with no channel plan, with a cross-phase width, or whose
            widths disagree with the plan; on a selection built under another
            operator than the one being recorded; on the integer operator on a
            two-sided file; on *signal_quality* for a two-sided file.
    """
    validate_transform(transform)
    validate_phase_operator(phase_operator)
    if signal_quality is not None and transform != CAUSAL:
        raise ValueError(
            "signal_quality on a two-sided file: the contamination of a coefficient is defined "
            "by a one-sided kernel, so the step exists for the causal variant only"
        )
    if transform != CAUSAL and phase_operator != PHASE_OPERATOR_LEGACY:
        raise ValueError(
            f"phase_operator={phase_operator!r} on a {transform!r} file: the two-sided variant "
            f"reproduces the production kymatio operator, which is {PHASE_OPERATOR_LEGACY!r} by "
            f"definition, so an integer two-sided file would describe a transform nothing built"
        )
    for label, selection in (("fhr_ph", fhr_ph_selection), ("up_ph", up_ph_selection)):
        if selection is not None and selection.phase_operator != phase_operator:
            raise ValueError(
                f"the {label} selection was built under phase_operator="
                f"{selection.phase_operator!r} but the file is being recorded as "
                f"{phase_operator!r}; the root attribute would then misdescribe the block"
            )
    if transform == CAUSAL:
        validate_leg_alignment(leg_alignment)
        if channel_plan is None:
            raise ValueError(
                "a causal file needs its channel_plan: the stored warm-up vectors and the "
                "surviving channel set both come from it, and neither is recoverable afterwards"
            )
        if n_cross_phase_channels is not None:
            raise ValueError(
                f"the causal variant does not produce fhr_up_ph, so n_cross_phase_channels must "
                f"be None, not {n_cross_phase_channels}. Creating the dataset would leave it "
                f"empty for the whole build."
            )
        if up_ph_selection is None:
            raise ValueError("a causal file needs up_ph_selection; up_ph is not optional there")
        # The widths and the plan come from one resolver, so a disagreement here means the
        # parameters and the plan were resolved at different times or from different banks —
        # which would store a warm-up vector describing channels the data does not contain.
        for name, width in (
            ("fhr_st", n_fhr_st_channels),
            ("fhr_ph", fhr_ph_selection.n_channels),
            ("up_st", n_up_st_channels),
            ("up_ph", up_ph_selection.n_channels),
        ):
            if channel_plan[name].n_channels != width:
                raise ValueError(
                    f"channel plan for '{name}' has {channel_plan[name].n_channels} channels but "
                    f"the dataset is being created {width} wide"
                )

    try:
        os.remove(path)
    except OSError:
        pass

    # One sample per chunk on every dataset of two or more dimensions: the training loader reads
    # one random sample per call, and HDF5 decompresses a whole chunk to serve any part of it, so
    # a sample-batched chunk would decompress the whole batch for every sample served. The 1-D
    # datasets keep `chunk_n` because the loader's index build reads them whole, where a
    # one-element chunk would cost one B-tree lookup per sample.
    chunk_n = 32
    str_dt = h5py.string_dtype(encoding="utf-8")
    with h5py.File(path, "w", libver="latest") as h5f:
        h5f.attrs["transform"] = transform
        # Provenance, on both variants: which fold pickle the run resumed from and which GUIDs
        # landed here. A causal dataset is comparable to a two-sided one segment for segment only
        # if both were built from the same pickle, and after the run these two attributes are the
        # only surviving evidence either way. Absent on every file predating them, which means
        # unknown provenance rather than an error.
        h5f.attrs["source_pickle_path"] = (
            NO_SOURCE_PICKLE if source_pickle_path is None else str(source_pickle_path)
        )
        h5f.attrs["source_guid_digest"] = (
            guid_set_digest(None) if source_guid_digest is None else str(source_guid_digest)
        )
        if transform == CAUSAL:
            # What the warm-up vectors below mean: the bank they were measured on, and the energy
            # quantile they enclose. Recorded so the valid region is recoverable from the file
            # rather than only from the code that wrote it.
            h5f.attrs["causal_kernel_taps"] = np.int32(CAUSAL_KERNEL_TAPS)
            h5f.attrs["gammatone_order"] = np.int32(GAMMATONE_ORDER)
            h5f.attrs["causal_warmup_quantile"] = np.float32(CAUSAL_WARMUP_QUANTILE)
            # Which phase-harmonic operator built the two phase blocks. Unlike every other
            # constant here it changes no width and no warm-up, so it is the one property of an
            # aligned file that nothing else on it reveals.
            h5f.attrs["causal_leg_alignment"] = leg_alignment
            # Which phase-harmonic OPERATOR VERSION built the phase blocks. Absent on every file
            # written before the integer operator existed, all of which are the legacy ratio-power
            # operator; the loader reads absence as exactly that.
            h5f.attrs["causal_phase_operator"] = phase_operator
        h5f.create_dataset(
            "fhr",
            shape=(0, len_signal),
            maxshape=(None, len_signal),
            dtype="f4",
            chunks=(1, len_signal),
            compression="lzf",
        )
        h5f.create_dataset(
            "up",
            shape=(0, len_signal),
            maxshape=(None, len_signal),
            dtype="f4",
            chunks=(1, len_signal),
            compression="lzf",
        )
        # fhr_st width is fixed by the filter bank, not by a selection: one
        # order-0 channel plus one per first-order wavelet, less whichever the
        # causal drop rule removed. The whole block is stored unmasked.
        fhr_st_ds = h5f.create_dataset(
            "fhr_st",
            shape=(0, n_fhr_st_channels, len_sequence),
            maxshape=(None, n_fhr_st_channels, len_sequence),
            dtype="f4",
            chunks=(1, n_fhr_st_channels, len_sequence),
            compression="lzf",
        )
        # fhr_ph width comes from the selection, never a literal. A hardcoded
        # width here is what previously pinned this dataset to 44 channels
        # regardless of the mask actually applied at write time.
        n_fhr_ph = fhr_ph_selection.n_channels
        fhr_ph_ds = h5f.create_dataset(
            "fhr_ph",
            shape=(0, n_fhr_ph, len_sequence),
            maxshape=(None, n_fhr_ph, len_sequence),
            dtype="f4",
            chunks=(1, n_fhr_ph, len_sequence),
            compression="lzf",
        )
        _write_selection_attrs(fhr_ph_ds, fhr_ph_selection)
        # fhr_up_ph: cross-channel phase, two-sided only.
        if n_cross_phase_channels is not None:
            h5f.create_dataset(
                "fhr_up_ph",
                shape=(0, n_cross_phase_channels, len_sequence),
                maxshape=(None, n_cross_phase_channels, len_sequence),
                dtype="f4",
                chunks=(1, n_cross_phase_channels, len_sequence),
                compression="lzf",
            )
        # up_st: UP scattering coefficients (optional, same structure as fhr_st)
        up_st_ds = None
        if n_up_st_channels > 0:
            up_st_ds = h5f.create_dataset(
                "up_st",
                shape=(0, n_up_st_channels, len_sequence),
                maxshape=(None, n_up_st_channels, len_sequence),
                dtype="f4",
                chunks=(1, n_up_st_channels, len_sequence),
                compression="lzf",
            )
        # up_ph: UP self-phase harmonics (optional). First-class field with its
        # own per-channel asinh stats — no longer concatenated into fhr_up_ph.
        up_ph_ds = None
        if up_ph_selection is not None:
            n_up_ph = up_ph_selection.n_channels
            up_ph_ds = h5f.create_dataset(
                "up_ph",
                shape=(0, n_up_ph, len_sequence),
                maxshape=(None, n_up_ph, len_sequence),
                dtype="f4",
                chunks=(1, n_up_ph, len_sequence),
                compression="lzf",
            )
            _write_selection_attrs(up_ph_ds, up_ph_selection)
        if transform == CAUSAL:
            for name, dataset in (
                ("fhr_st", fhr_st_ds), ("fhr_ph", fhr_ph_ds),
                ("up_st", up_st_ds), ("up_ph", up_ph_ds),
            ):
                _write_causal_attrs(
                    dataset,
                    channel_plan[name],
                    None if novelty_curve is None else novelty_curve[name],
                )
        h5f.create_dataset(
            "target",
            shape=(0, len_sequence),
            maxshape=(None, len_sequence),
            dtype="f4",
            chunks=(1, len_sequence),
            compression="lzf",
        )
        h5f.create_dataset(
            "weight",
            shape=(0, len_sequence),
            maxshape=(None, len_sequence),
            dtype="f4",
            chunks=(1, len_sequence),
            compression="lzf",
        )
        h5f.create_dataset(
            "epoch",
            shape=(0,),
            maxshape=(None,),
            dtype="f4",
            chunks=(chunk_n,),
            compression="lzf",
        )
        h5f.create_dataset(
            "cs_label",
            shape=(0,),
            maxshape=(None,),
            dtype="u1",
            chunks=(chunk_n,),
            compression="lzf",
        )
        h5f.create_dataset(
            "bg_label",
            shape=(0,),
            maxshape=(None,),
            dtype="u1",
            chunks=(chunk_n,),
            compression="lzf",
        )
        h5f.create_dataset(
            "time_from_labor_onset",
            shape=(0,),
            maxshape=(None,),
            dtype="f4",
            chunks=(chunk_n,),
            compression="lzf",
        )
        h5f.create_dataset(
            "second_stage_onset",
            shape=(0,),
            maxshape=(None,),
            dtype="f4",
            chunks=(chunk_n,),
            compression="lzf",
        )
        h5f.create_dataset(
            "guid",
            shape=(0,),
            maxshape=(None,),
            dtype=str_dt,
            chunks=(chunk_n,),
        )
        if signal_quality is not None:
            _create_quality_datasets(
                h5f, signal_quality, channel_plan, len_signal, len_sequence, chunk_n
            )


def quality_field_names() -> List[str]:
    """Every dataset the signal-quality step adds to a file, in a fixed order.

    Returns:
        The per-sample fields, then ``<block>_rho`` for each causal block, then the per-segment
        fields.
    """
    return (list(QUALITY_SIGNAL_FIELDS) + [f"{block}_rho" for block in CAUSAL_BLOCKS]
            + list(QUALITY_SEGMENT_FIELDS))


def _create_quality_datasets(
    h5f: Any,
    quality: Mapping[str, Any],
    channel_plan: Dict[str, CausalChannelPlan],
    len_signal: int,
    len_sequence: int,
    chunk_n: int,
) -> None:
    r"""Create the quality datasets and write the quality root attributes.

    Chunked like the other datasets: one sample deep for the per-sample and per-step fields,
    ``chunk_n`` deep for the per-segment ones. ``up_quality`` and ``fhr_quality`` carry their bit
    names (``bits``, JSON) and the bits that make a sample invalid, so a reader needs no copy of
    ``signal_quality.py`` to decode them. For FHR the invalid bits depend on
    ``fhr_repair_exact``: ``invalid_bits_exact`` where the raw channel gave the repair mask,
    ``invalid_bits_rules`` where the rules stood in for it.

    Args:
        h5f: The open file.
        quality: ``masks["signal_quality"]``.
        channel_plan: The causal plan; it fixes the width of each ``<block>_rho``.
        len_signal: Raw signal length.
        len_sequence: Stored steps per segment.
        chunk_n: Chunk depth of the per-segment datasets.
    """
    for key, value in quality["config"].as_attrs().items():
        h5f.attrs[key] = value
    h5f.attrs["quality_rho_scale"] = np.int32(QUALITY_RHO_SCALE)
    h5f.attrs["quality_kernel_digest"] = quality["kernel_digest"]
    for name, dtype in QUALITY_SIGNAL_FIELDS.items():
        h5f.create_dataset(name, shape=(0, len_signal), maxshape=(None, len_signal), dtype=dtype,
                           chunks=(1, len_signal), compression="lzf")
    h5f["up_quality"].attrs["bits"] = json.dumps({flag.name: int(flag) for flag in sq.UaBit})
    h5f["up_quality"].attrs["invalid_bits"] = np.int32(sq.UA_INVALID)
    h5f["fhr_quality"].attrs["bits"] = json.dumps({flag.name: int(flag) for flag in sq.FhrBit})
    h5f["fhr_quality"].attrs["invalid_bits_exact"] = np.int32(sq.FHR_INVALID_EXACT)
    h5f["fhr_quality"].attrs["invalid_bits_rules"] = np.int32(sq.FHR_INVALID)
    for block in CAUSAL_BLOCKS:
        width = channel_plan[block].n_channels
        h5f.create_dataset(f"{block}_rho", shape=(0, width, len_sequence),
                           maxshape=(None, width, len_sequence), dtype="u1",
                           chunks=(1, width, len_sequence), compression="lzf")
    for name, dtype in QUALITY_SEGMENT_FIELDS.items():
        h5f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype, chunks=(chunk_n,),
                           compression="lzf")


def create_hdf5_for_masks(
    path: str,
    masks: Dict[str, Any],
    len_sequence: int,
    len_signal: int = SIGNAL_LENGTH,
    records_list: Optional[List[str]] = None,
    source_pickle_path: Optional[str] = None,
) -> None:
    """Create an empty file whose every width and provenance attr comes from one place.

    Both write paths — the per-partition classification files and the
    pre-training files, which bypass ``_build_hdf5_for_partition`` entirely —
    go through here, so a variant threaded into one of them cannot be missing
    from the other. That half-threaded state is the real failure mode: it
    produces a directory of files that disagree with each other about what they
    contain. The same argument applies to the provenance attrs, which is why
    the records list is taken here rather than written by whoever fills the
    file afterwards.

    Args:
        path: Output HDF5 file path.
        masks: Output of :func:`compute_scattering_masks`.
        len_sequence: Sequence dimension length.
        len_signal: Raw signal length.
        records_list: The ``.mat`` paths this shard will be built from; the
            stored GUID digest is taken from it.
        source_pickle_path: The fold pickle the run resumed from, or ``None``
            for a fresh run.
    """
    widths = resolve_channel_layout(masks)
    create_initial_hdf5(
        path=path,
        len_signal=len_signal,
        len_sequence=len_sequence,
        fhr_ph_selection=masks["fhr_ph_selection"],
        n_fhr_st_channels=widths["fhr_st"],
        # None on the causal variant, which does not produce the cross-phase block.
        n_cross_phase_channels=widths["fhr_up_ph"],
        n_up_st_channels=widths["up_st"],
        up_ph_selection=masks["up_ph_selection"],
        transform=masks.get("transform", TWO_SIDED),
        channel_plan=masks.get("channel_plan"),
        leg_alignment=masks.get("causal_leg_alignment", LEG_ALIGNMENT_MODES[0]),
        novelty_curve=masks.get("causal_novelty_curve"),
        source_pickle_path=source_pickle_path,
        source_guid_digest=guid_set_digest(records_list),
        phase_operator=masks.get("causal_phase_operator", PHASE_OPERATOR_LEGACY),
        signal_quality=masks.get("signal_quality"),
    )


def append_samples_batch(
    path: str,
    fhr_batch: np.ndarray,
    up_batch: np.ndarray,
    fhr_st_batch: np.ndarray,
    fhr_ph_batch: np.ndarray,
    target_batch: np.ndarray,
    weight_batch: np.ndarray,
    guid_batch: list,
    epoch_batch: np.ndarray,
    cs_label_batch: np.ndarray,
    bg_label_batch: np.ndarray,
    tlo_batch: np.ndarray,
    second_stage_batch: np.ndarray,
    fhr_up_ph_batch: Optional[np.ndarray] = None,
    up_st_batch: Optional[np.ndarray] = None,
    up_ph_batch: Optional[np.ndarray] = None,
    quality_batch: Optional[Mapping[str, np.ndarray]] = None,
) -> None:
    """Append K samples to an existing HDF5 file in a single open/close.

    ``fhr_up_ph`` is guarded in **both** directions, which the other optional
    blocks are not. Writing it unconditionally raises ``KeyError`` on a causal
    file, which has no such dataset; but skipping it when the dataset is absent
    — the pattern ``up_st`` and ``up_ph`` use — would silently discard a
    computed block on a two-sided file, which is the failure the geometry guard
    exists to prevent. So a batch without a dataset and a dataset without a
    batch both raise. The quality datasets are guarded the same way, as one
    group: a quality batch must name every field of :func:`quality_field_names`.

    Args:
        path: Path to existing HDF5 file.
        fhr_batch: Shape ``(K, len_signal)``.
        up_batch: Shape ``(K, len_signal)``.
        fhr_st_batch: Shape ``(K, n_fhr_st, len_seq)``.
        fhr_ph_batch: Shape ``(K, n_ph, len_seq)``.
        target_batch: Shape ``(K, len_seq)``.
        weight_batch: Shape ``(K, len_seq)``.
        guid_batch: List of GUID strings, length K.
        epoch_batch: Shape ``(K,)``, float32.
        cs_label_batch: Shape ``(K,)``, uint8.
        bg_label_batch: Shape ``(K,)``, uint8.
        tlo_batch: Shape ``(K,)``, float32.
        second_stage_batch: Shape ``(K,)``, float32.
        fhr_up_ph_batch: Shape ``(K, n_cross, len_seq)`` — cross-channel phase
            coefficients only; UP self-phase harmonics go in ``up_ph_batch``.
            ``None`` only for a causal file, which stores no such dataset.
        up_st_batch: Shape ``(K, n_up_st, len_seq)``. Optional — only written if
            the target HDF5 has the ``up_st`` dataset.
        up_ph_batch: Shape ``(K, n_up_phase, len_seq)``. Optional — only written
            if the target HDF5 has the ``up_ph`` dataset.
        quality_batch: ``{field: (K, ...)}`` for every quality dataset. ``None`` only for a
            file built without the signal-quality step.

    Raises:
        ValueError: If ``fhr_up_ph`` or the quality datasets exist in the file but no batch
            was given, or a batch was given but the datasets do not exist, or a quality batch
            misses a field or names an unknown one.
    """
    k = fhr_batch.shape[0]
    if k == 0:
        return
    with h5py.File(path, "a", libver="latest") as h5f:
        has_quality = "up_quality" in h5f
        if has_quality and quality_batch is None:
            raise ValueError(
                f"{path} has the quality datasets but no quality_batch was given; they would be "
                f"left empty for every sample written"
            )
        if quality_batch is not None:
            if not has_quality:
                raise ValueError(
                    f"{path} has no quality datasets but a quality_batch was given; create the "
                    f"file from masks that carry signal_quality"
                )
            expected = set(quality_field_names())
            if set(quality_batch) != expected:
                raise ValueError(
                    f"quality_batch for {path} misses {sorted(expected - set(quality_batch))} "
                    f"and names unknown fields {sorted(set(quality_batch) - expected)}"
                )
        has_cross = "fhr_up_ph" in h5f
        if has_cross and fhr_up_ph_batch is None:
            raise ValueError(
                f"{path} has an fhr_up_ph dataset but no fhr_up_ph_batch was given; it would be "
                f"left empty for every sample written. Create the file with "
                f"n_cross_phase_channels=None if this build does not produce it."
            )
        if fhr_up_ph_batch is not None and not has_cross:
            raise ValueError(
                f"{path} has no fhr_up_ph dataset but an fhr_up_ph_batch was given; the block "
                f"would be computed and dropped on the floor with no error"
            )

        idx = h5f["fhr"].shape[0]
        new_size = idx + k
        # Iterates the datasets that exist, so an absent fhr_up_ph is simply not resized.
        for _name, ds in h5f.items():
            ds.resize((new_size,) + ds.shape[1:])
        h5f["fhr"][idx:new_size] = fhr_batch
        h5f["up"][idx:new_size] = up_batch
        h5f["fhr_st"][idx:new_size] = fhr_st_batch
        h5f["fhr_ph"][idx:new_size] = fhr_ph_batch
        if fhr_up_ph_batch is not None:
            h5f["fhr_up_ph"][idx:new_size] = fhr_up_ph_batch
        if up_st_batch is not None and "up_st" in h5f:
            h5f["up_st"][idx:new_size] = up_st_batch
        if up_ph_batch is not None and "up_ph" in h5f:
            h5f["up_ph"][idx:new_size] = up_ph_batch
        h5f["target"][idx:new_size] = target_batch
        h5f["weight"][idx:new_size] = weight_batch
        h5f["epoch"][idx:new_size] = epoch_batch
        h5f["cs_label"][idx:new_size] = cs_label_batch.astype(np.uint8)
        h5f["bg_label"][idx:new_size] = bg_label_batch.astype(np.uint8)
        if "time_from_labor_onset" in h5f:
            h5f["time_from_labor_onset"][idx:new_size] = tlo_batch
        if "second_stage_onset" in h5f:
            h5f["second_stage_onset"][idx:new_size] = second_stage_batch
        for name, values in (quality_batch or {}).items():
            h5f[name][idx:new_size] = values
        for i, g in enumerate(guid_batch):
            h5f["guid"][idx + i] = g


# ============================================================================
# Signal quality
# ============================================================================
@contextmanager
def mimo_fill(enabled: bool):
    """Turn ``MimoSequence.interpolate_input`` off for the body of the ``with`` block.

    The MIMO fill writes interpolated values into the gaps of both channels, and in some segments
    over valid samples too; the quality step needs the signals before it. The patch is on the
    class, because ``prepare_data`` replaces the instance twice before it calls the method. The
    original method is restored on exit, also after an exception. Nothing under ``mimo/``
    changes on disk.

    Args:
        enabled: Keep the fill (``True``: the body runs unchanged) or replace it with the
            identity (``False``).
    """
    if enabled:
        yield
        return
    cls = sys.modules[EarlyMaestraMimoAdaptor.__module__].MimoSequence
    original = cls.interpolate_input
    cls.interpolate_input = lambda self: self
    try:
        yield
    finally:
        cls.interpolate_input = original


def quality_config(valid_boxes: bool = False) -> Any:
    """Return the quality thresholds of a build.

    Args:
        valid_boxes: Switch on ``QualityConfig.box_valid``: a UA run that the jump rules marked,
            that stands above the rest and that returns to it stays in the signal as a valid
            ``BOX``. Off gives the default thresholds, bit for bit.

    Returns:
        A ``signal_quality.QualityConfig``.
    """
    return dataclasses.replace(sq.DEFAULT_CONFIG, box_valid=True) if valid_boxes else sq.DEFAULT_CONFIG


def attach_signal_quality(masks: Dict[str, Any], cfg: Optional[Any] = None) -> Dict[str, Any]:
    r"""Turn the signal-quality step on for a causal build.

    The step reads every record with the MIMO fill off, gives every sample a UA and an FHR
    quality code, bridges the invalid spans, transforms the bridged signals, and stores with each
    coefficient its contamination $\rho_c[k]$ (``hdf5_dataset/signal_quality.py``). The
    contamination kernels come from the bank, the plan and the pairs in *masks*, so the
    ``<block>_rho`` written beside a block describes that block's channels by construction.
    Everything is stored as ``masks["signal_quality"]``, and every writer reads it from there:
    the files of one build agree on it as they agree on the transform.

    Args:
        masks: Output of :func:`compute_scattering_masks` with ``transform='causal'``; changed
            in place.
        cfg: A ``signal_quality.QualityConfig``; ``None`` uses the default thresholds.

    Returns:
        *masks*.

    Raises:
        ValueError: On a two-sided build.
    """
    if masks.get("transform", TWO_SIDED) != CAUSAL:
        raise ValueError(
            "the signal-quality step needs transform='causal': the contamination of a "
            "coefficient is defined by a one-sided kernel"
        )
    cfg = sq.DEFAULT_CONFIG if cfg is None else cfg
    bank, plan = masks["causal_bank"], masks["channel_plan"]
    pairs = {"fhr_ph": _selection_pairs(masks["fhr_ph_selection"]),
             "up_ph": _selection_pairs(masks["up_ph_selection"])}
    leg_alignment = masks.get("causal_leg_alignment", LEG_ALIGNMENT_MODES[0])
    resolved = {block: resolve_leg_alignment(bank, pairs[block], leg_alignment) for block in pairs}
    pair_shift = None
    if all(value is not None for value in resolved.values()):
        pair_shift = {block: value[0] for block, value in resolved.items()}
    kept = {block: np.asarray(plan[block].kept) for block in CAUSAL_BLOCKS}
    kernels = sq.magnitude_kernels(bank.psi, bank.phi, kept, pairs, pair_shift)
    digest = hashlib.sha256()
    for block in CAUSAL_BLOCKS:
        for kernel in kernels[block]:
            digest.update(np.ascontiguousarray(kernel, dtype=np.float64).tobytes())
    masks["signal_quality"] = {"config": cfg, "kernels": kernels,
                               "kernel_digest": digest.hexdigest()}
    return masks


def _validate_quality_fields(hdf5_path: str, masks: Dict[str, Any]) -> None:
    """Fail fast if the quality datasets of a file disagree with the build, before any transform.

    A quality build must find every quality dataset, each ``<block>_rho`` as wide as its block,
    and the version and kernel digest it writes. A build without the step must find no quality
    dataset: :func:`append_samples_batch` would refuse every batch, but only after the transform.

    Args:
        hdf5_path: The file about to be filled.
        masks: The build's masks.

    Raises:
        ValueError: Naming the dataset or the attribute that disagrees.
    """
    quality = masks.get("signal_quality")
    with h5py.File(hdf5_path, "r") as h5f:
        found = [name for name in quality_field_names() if name in h5f]
        if quality is None:
            if found:
                raise ValueError(
                    f"{hdf5_path} has the quality datasets {found} but this build does not write "
                    f"them; the file was created for a build with the signal-quality step"
                )
            return
        missing = sorted(set(quality_field_names()) - set(found))
        if missing:
            raise ValueError(
                f"{hdf5_path} lacks the quality datasets {missing}; create it with "
                f"create_hdf5_for_masks from masks that carry signal_quality"
            )
        version = h5f.attrs.get("quality_version")
        if version is None or int(version) != sq.QUALITY_VERSION:
            raise ValueError(
                f"{hdf5_path} records quality_version={version} but this build writes "
                f"{sq.QUALITY_VERSION}"
            )
        if h5f.attrs.get("quality_kernel_digest") != quality["kernel_digest"]:
            raise ValueError(
                f"{hdf5_path} was created with other contamination kernels than this build's"
            )
        widths = resolve_channel_layout(masks)
        for block in CAUSAL_BLOCKS:
            n_on_disk = int(h5f[f"{block}_rho"].shape[1])
            if n_on_disk != widths[block]:
                raise ValueError(
                    f"'{block}_rho' in {hdf5_path} is {n_on_disk} channels wide but '{block}' "
                    f"stores {widths[block]}"
                )


def _clean_record(
    record: str,
    fhr: np.ndarray,
    up: np.ndarray,
    weight: np.ndarray,
    domain_starts: List[float],
    quality: Mapping[str, Any],
    rho_banks: Mapping[str, Any],
    second_stage_s: float = float("nan"),
) -> Tuple[np.ndarray, np.ndarray, Dict[str, np.ndarray]]:
    r"""Code, bridge and measure the kept segments of one record.

    A sample is present when its weight is positive and its FHR is not 0, as in the profile. The
    FHR repair mask comes from the raw channel of the record (read again with ``scipy.io``); if
    that fails, the hold, ramp and jump rules stand in for it and ``fhr_repair_exact`` is 0.
    ``fhr_raw_match`` is the share of the record's present samples where the raw channel equals
    the stored FHR (``NaN`` when the channel was not read). It is one value per record: a low
    value says the raw channel is not the one the repair started from, so ``REPAIRED`` covers
    most of the record and the segment's FHR mask is not trustworthy.

    Sample $i$ of segment $j$ lies in the second stage when $t_j + i / f_s \ge t_{ss}$, with
    $t_j$ the segment start and $t_{ss}$ the onset, both in seconds relative to delivery. The UA
    push rule reads that mask. The UA contamination of each stored step is the larger of the
    invalid-sample term and :meth:`signal_quality.ContaminationBank.step_term` of the segment's
    level shifts.

    Args:
        record: The ``.mat`` file.
        fhr: Pre-fill FHR of the kept segments, ``(n, N)``; a non-finite sample is already 0.
        up: Pre-fill UA, same shape.
        weight: MIMO sample weights, ``(n, N / 16)``.
        domain_starts: Segment start times in seconds.
        quality: ``masks["signal_quality"]``.
        rho_banks: Block name -> ``signal_quality.ContaminationBank``.
        second_stage_s: Second-stage onset $t_{ss}$ in seconds relative to delivery; ``NaN``
            when it is unknown, which disables the push rule.

    Returns:
        ``(fhr_clean, up_clean, fields)``: the bridged signals, sanitised as the stored signals
        always are, and one ``(n, ...)`` array per quality dataset.
    """
    cfg = quality["config"]
    n, length = fhr.shape
    name = os.path.basename(record)
    present = np.repeat(np.asarray(weight) > 0, QUALITY_DECIMATION, axis=1)[:, :length] & (fhr != 0)
    starts = np.asarray(domain_starts, dtype=np.float64)
    stage2: List[Optional[np.ndarray]] = [None] * n
    if np.isfinite(second_stage_s):
        clock = np.arange(length) / cfg.fs
        stage2 = [starts[j] + clock >= second_stage_s for j in range(n)]
    repaired = None
    info: Dict[str, Any] = {}
    try:
        repaired, info = sq.raw_fhr_repaired(record, starts, fhr, present)
        if repaired is None:
            logger.warning(f"{name}: {info['raw_fhr']}; the FHR repair mask falls back to the "
                           f"rules")
    except Exception as exc:  # noqa: BLE001 -- the rules stand in for the exact mask
        logger.warning(f"{name}: the raw FHR channel could not be read ({exc!r}); the FHR "
                       f"repair mask falls back to the rules")
    results = [sq.clean_segment(fhr[j], up[j], present[j],
                                None if repaired is None else repaired[j], cfg, stage2[j])
               for j in range(n)]
    up_bits = np.stack([r.up_bits for r in results]).astype(np.uint16)
    up_bad = np.stack([r.up_invalid for r in results])
    fhr_bad = np.stack([r.fhr_invalid for r in results])
    fields: Dict[str, np.ndarray] = {
        "up_quality": up_bits,
        "fhr_quality": np.stack([r.fhr_bits for r in results]).astype(np.uint8),
        "up_raw": up.astype(np.float16),
        "fhr_raw": fhr.astype(np.float16),
        "up_valid_frac": np.mean(~up_bad, axis=1).astype(np.float32),
        "up_censored_frac": np.mean((up_bits & int(sq.UaBit.CENSORED)) != 0,
                                    axis=1).astype(np.float32),
        "fhr_valid_frac": np.mean(~fhr_bad, axis=1).astype(np.float32),
        "fhr_repair_exact": np.full(n, repaired is not None, dtype=np.uint8),
        "fhr_raw_match": np.full(n, info.get("raw_match", np.nan) if repaired is not None
                                 else np.nan, dtype=np.float32),
    }
    for block in CAUSAL_BLOCKS:
        if block.startswith("up"):
            bank = rho_banks[block]
            rho = bank(up_bad)
            for j, result in enumerate(results):
                if result.steps:
                    np.maximum(rho[j], bank.step_term([e.at for e in result.steps]), out=rho[j])
        else:
            rho = rho_banks[block](fhr_bad)
        fields[f"{block}_rho"] = np.rint(rho * QUALITY_RHO_SCALE).astype(np.uint8)
    inexact = int(np.count_nonzero(fields["up_raw"] != up)
                  + np.count_nonzero(fields["fhr_raw"] != fhr))
    if inexact:
        logger.warning(f"{name}: {inexact} raw samples are not exact in float16; up_raw and "
                       f"fhr_raw hold them rounded")
    fhr_clean, up_clean = _sanitize_signals(np.stack([r.fhr_clean for r in results]),
                                            np.stack([r.up_clean for r in results]))
    return fhr_clean, up_clean, fields


# ============================================================================
# Scattering masks
# ============================================================================
def _phase_pair_mask(
    model: KymatioPhaseScattering1D,
    min_hz: float,
    max_hz: Optional[float],
    k_steps: Tuple[int, ...],
    fs: Optional[float] = None,
    Q: Optional[int] = None,
    tol: Optional[float] = None,
) -> torch.Tensor:
    r"""Build a phase-pair mask over a true-Hz band and the $2^{k/Q}$ power grid.

    A pair $(i, j)$ is kept when both centre frequencies lie inside
    ``[min_hz, max_hz]`` and its power $p = \xi_j / \xi_i$ falls within a
    *relative* tolerance of $2^{k/Q}$ for some $k$ in ``k_steps``.

    ``model.center_freqs`` holds kymatio's normalised $\xi$ in cycles per
    sample, so the Hz thresholds are divided by ``fs`` here.

    This deliberately does **not** call
    ``KymatioPhaseScattering1D.select_fhr_phase_coefficients``: that selector
    omits the $f_s$ conversion (its ``min_freq`` behaves as a raw $\xi$
    threshold, so the nominal 0.006 Hz is really 0.024 Hz), has no upper band
    edge, and uses an absolute power tolerance. Correcting it in place would
    silently change behaviour at its four other call sites
    (``create_hdf5_dataset.py``, ``scattering_adapter.py``,
    ``band_partition.py``), so the selection is rebuilt from the filter bank
    here instead.

    Because pairs always satisfy $\xi_i \le \xi_j$, requiring both endpoints in
    band is equivalent to $\xi_i \ge$ ``min_hz`` and $\xi_j \le$ ``max_hz``.

    Args:
        model: Constructed transform, supplying ``center_freqs``, ``i_idx``,
            ``j_idx`` and ``powers``.
        min_hz: Inclusive lower band edge in Hz.
        max_hz: Inclusive upper band edge in Hz; ``None`` means unbounded.
        k_steps: Harmonic steps $k$ to admit.
        fs: Sampling rate in Hz; ``None`` reads ``SAMPLING_RATE_HZ``.
        Q: Wavelets per octave, setting the power-grid spacing; ``None`` reads
            ``SCATTERING_Q``.
        tol: Relative tolerance on the power match; ``None`` reads
            ``PHASE_POWER_REL_TOL``.

    Returns:
        Bool tensor of shape ``(n_pairs,)``, ``True`` for selected pairs.
    """
    # Resolved here rather than bound as default arguments, which Python
    # evaluates once at import: that would make these three constants
    # un-overridable at runtime while PHASE_HARMONIC_K_STEPS (read at call
    # time in compute_scattering_masks) stayed patchable — an inconsistency
    # that silently produces a selection nobody asked for.
    fs = SAMPLING_RATE_HZ if fs is None else fs
    Q = SCATTERING_Q if Q is None else Q
    tol = PHASE_POWER_REL_TOL if tol is None else tol

    cf = model.center_freqs
    hi = (max_hz / fs) if max_hz is not None else float("inf")
    in_band = (cf >= min_hz / fs) & (cf <= hi)
    # Both endpoints of the pair must sit inside the band.
    pair_ok = in_band[model.i_idx] & in_band[model.j_idx]

    mask = torch.zeros_like(pair_ok)
    for k in k_steps:
        target = 2.0 ** (k / Q)
        # Relative tolerance: the grid is geometric, so a fixed absolute
        # window would be far too permissive at the large-$p$ end.
        mask |= pair_ok & (torch.abs(model.powers - target) < tol * target)
    return mask


def _build_phase_selection(
    model: KymatioPhaseScattering1D,
    band_hz: Tuple[float, float],
    k_steps: Tuple[int, ...],
    fs: Optional[float] = None,
    label: str = "phase",
    phase_operator: str = PHASE_OPERATOR_LEGACY,
) -> PhaseChannelSelection:
    r"""Build a phase mask and its per-channel metadata in one pass.

    Args:
        model: Constructed transform.
        band_hz: $(\min, \max)$ band edges in Hz.
        k_steps: Harmonic steps $k$ to admit. Must be the steps the operator
            version admits (:func:`~hdf5_dataset.causal_scattering.phase_k_steps_for`).
        fs: Sampling rate in Hz, used to express the metadata in Hz; ``None``
            reads ``SAMPLING_RATE_HZ``.
        label: Field name used in the empty-selection error message.
        phase_operator: Which operator version the selection is for. Under the
            integer one the integer harmonic is derived here, once, from the
            bank's centre frequencies and refused if any admitted pair is not
            an integer harmonic.

    Returns:
        The selection, with metadata ordered to match the stored channel axis.

    Raises:
        ValueError: If the band and $k$-steps admit no pair at all, on an
            unknown operator, or if the steps are not the operator's own.
    """
    validate_phase_operator(phase_operator)
    if tuple(k_steps) != tuple(phase_k_steps_for(phase_operator)):
        raise ValueError(
            f"k_steps={tuple(k_steps)} are not the steps phase_operator={phase_operator!r} "
            f"admits, {phase_k_steps_for(phase_operator)}; a selection and the exponent applied "
            f"to it must come from one version"
        )
    fs = SAMPLING_RATE_HZ if fs is None else fs
    mask = _phase_pair_mask(model, band_hz[0], band_hz[1], k_steps, fs=fs)

    # An empty selection is always a misconfiguration, and it fails badly if
    # allowed through: a zero-width HDF5 dataset makes h5py reject the chunk
    # shape with "All chunk dimensions must be positive", naming neither the
    # field nor the band. Catch it here, where the band is in scope.
    if not bool(mask.any()):
        raise ValueError(
            f"Phase selection for '{label}' is empty: the band "
            f"{band_hz} Hz with k_steps={k_steps} matches no wavelet pair. "
            f"The band must span at least the widest harmonic step "
            f"(k={max(k_steps)} needs a factor of {2.0 ** (max(k_steps) / SCATTERING_Q):.2f} "
            f"between its edges)."
        )

    # Boolean indexing preserves ascending pair order, which is exactly the
    # order the coefficient block is sliced with at write time — so these
    # arrays line up channel-for-channel with the stored data.
    i = model.i_idx[mask].cpu().numpy().astype(np.int32)
    j = model.j_idx[mask].cpu().numpy().astype(np.int32)
    cf = model.center_freqs.cpu().numpy()
    # The integer harmonic, derived from the same centre frequencies the pairs were selected on
    # and refused if any admitted pair is fractional. ``None`` under the legacy operator, whose
    # k = 6 family has no integer index.
    harmonic = (
        harmonic_index(np.stack([i, j], axis=1), cf).astype(np.int32)
        if phase_operator == PHASE_OPERATOR_INTEGER
        else None
    )

    return PhaseChannelSelection(
        mask=mask,
        i=i,
        j=j,
        xi_i_hz=(cf[i] * fs).astype(np.float32),
        xi_j_hz=(cf[j] * fs).astype(np.float32),
        power=model.powers[mask].cpu().numpy().astype(np.float32),
        band_hz=band_hz,
        k_steps=tuple(k_steps),
        phase_operator=phase_operator,
        harmonic=harmonic,
    )


def compute_scattering_masks(
    signal_length: int,
    scattering_T: int = 16,
    device=None,
    transform: str = TWO_SIDED,
    leg_alignment: str = LEG_ALIGNMENT_MODES[0],
    phase_operator: str = PHASE_OPERATOR_LEGACY,
) -> Dict[str, Any]:
    r"""Compute every coefficient selection once, up front.

    The two self-phase blocks (``fhr_ph``, ``up_ph``) are selected by true-Hz
    band crossed with the $2^{k/Q}$ harmonic grid — see the constants at the
    top of this module. The cross-channel block (``fhr_up_ph``) is unchanged: it still
    uses the two-band selector, whose $k = 0$ term is a genuine UP-to-FHR
    coupling rather than the redundant self-energy diagonal.

    At the production geometry ($J=11$, $Q=4$, $T=16$, ``shape=5280``,
    $f_s = 4$ Hz) this yields ``fhr_ph`` = 66, ``fhr_up_ph`` = 79 and
    ``up_ph`` = 15.

    For ``transform='causal'`` it additionally builds the causal bank and its
    channel plan **here**, so that the widths written into the file, the
    warm-up vectors stored beside them, the channels the transform gathers and
    the operator's log all come from one object computed once. The plan's phase
    pairs are taken from the :class:`PhaseChannelSelection` objects above and
    never from a second selector, which is what makes channel $c$ of the data
    and channel $c$ of the ``sel_*`` provenance the same channel by
    construction rather than by agreement.

    Args:
        signal_length: Raw signal length (e.g. 5280).
        scattering_T: Decimation factor.
        device: Torch device.
        transform: ``'two_sided'`` or ``'causal'``.
        leg_alignment: Causal only. Carried in the returned dict rather than
            threaded separately, exactly as ``transform`` is, so the transform
            that computes a coefficient and the attribute that records what
            computed it are read from one object.
        phase_operator: Causal only. Which phase-harmonic operator version
            the two self-phase selections are built for; it fixes their
            harmonic steps (the integer operator drops the $k = 6$ family:
            44 ``fhr_ph`` / 10 ``up_ph`` at the production bands) and is
            carried in the returned dict as ``causal_phase_operator``. The
            two-sided variant is the production operator by definition and
            refuses any other value.

    Returns:
        Dict with two :class:`PhaseChannelSelection` objects
        (``fhr_ph_selection``, ``up_ph_selection``), the cross-phase mask
        (``cross_mask``), its channel count (``n_cross``), its selector
        metadata (``cross_metadata``), the scattering-block width
        (``n_scattering``) and the resolved ``transform``; plus
        ``causal_bank``, ``channel_plan``, ``causal_leg_alignment``,
        ``causal_phase_operator`` and ``causal_novelty_curve`` on the causal
        variant.

    Raises:
        ValueError: On an unknown *transform*, *leg_alignment* or
            *phase_operator*, or a non-legacy operator on the two-sided variant.
    """
    validate_transform(transform)
    validate_phase_operator(phase_operator)
    if transform != CAUSAL and phase_operator != PHASE_OPERATOR_LEGACY:
        raise ValueError(
            f"phase_operator={phase_operator!r} with transform={transform!r}: the two-sided "
            f"variant reproduces the production kymatio operator, which is "
            f"{PHASE_OPERATOR_LEGACY!r} by definition"
        )
    k_steps = phase_k_steps_for(phase_operator)
    tmp_model = KymatioPhaseScattering1D(
        J=11,
        Q=SCATTERING_Q,
        T=scattering_T,
        shape=signal_length,
        device=device,
        tukey_alpha=None,
        max_order=1,
    )
    fhr_ph_selection = _build_phase_selection(
        tmp_model, FHR_PHASE_BAND_HZ, k_steps, label="fhr_ph", phase_operator=phase_operator
    )
    up_ph_selection = _build_phase_selection(
        tmp_model, UP_PHASE_BAND_HZ, k_steps, label="up_ph", phase_operator=phase_operator
    )

    # fhr_up_ph is unchanged: still the two-band cross-channel selector with
    # the UP cap at 0.05 Hz. Its i/j semantics differ from the self-phase
    # blocks (UP filter vs FHR filter, not low vs high), so it is intentionally
    # not wrapped in a PhaseChannelSelection.
    cross_sel = tmp_model.select_fhr_up_cross_coefficients_v2(
        band_a_up_max_hz=0.05, band_b_up_max_hz=0.05
    )
    cross_mask = cross_sel["cross_mask"]

    masks: Dict[str, Any] = {
        "fhr_ph_selection": fhr_ph_selection,
        "up_ph_selection": up_ph_selection,
        "cross_mask": cross_mask,
        "n_cross": int(cross_mask.sum().item()),
        "cross_metadata": cross_sel.get("metadata", {}),
        # One order-0 channel plus one per first-order wavelet. Derived from the
        # bank rather than written as 43, so a J/Q change moves every width that
        # depends on it instead of leaving a literal behind.
        "n_scattering": 1 + len(tmp_model.center_freqs),
        "transform": transform,
    }

    if transform == CAUSAL:
        validate_leg_alignment(leg_alignment)
        causal_bank = build_causal_bank(build_filter_bank(signal_length))
        target_pairs = _selection_pairs(fhr_ph_selection)
        source_pairs = _selection_pairs(up_ph_selection)
        plan = build_channel_plan(
            causal_bank,
            target_pairs,
            source_pairs,
            sequence_length=signal_length // scattering_T,
            decimation=scattering_T,
        )
        masks["causal_bank"] = causal_bank
        masks["channel_plan"] = plan
        masks["causal_leg_alignment"] = leg_alignment
        masks["causal_phase_operator"] = phase_operator
        # Measured here, from the same bank and the same plan the widths come from, so the curve
        # written beside a block's warm-up describes that block's channels by construction.
        # Tabulated to the stored segment length: no label can sit further from an anchor than
        # that, and no forecast horizon is baked in -- the model side looks its own up.
        masks["causal_novelty_curve"] = novelty_curve(
            causal_bank, plan, target_pairs, source_pairs,
            max_window_steps=signal_length // scattering_T, decimation=scattering_T,
        )
    return masks


def _selection_pairs(selection: PhaseChannelSelection) -> np.ndarray:
    """The $(i, j)$ pair array of a stored selection, in stored channel order.

    The causal channel plan takes its pairs from here rather than from
    ``causal_scattering.selected_pairs``, which rebuilds the same rule
    independently. Two implementations that agree today could stop agreeing,
    and the failure would be a warm-up vector describing a different channel
    than the data and the ``sel_*`` attrs do — silently wrong rather than
    loudly broken. ``selected_pairs`` keeps its role as the independent rebuild
    used to *verify* a shard.

    Args:
        selection: The selection the block is sized from.

    Returns:
        ``(n_channels, 2)`` of filter indices, column 0 the lower frequency.
    """
    return np.stack(
        [np.asarray(selection.i, dtype=int), np.asarray(selection.j, dtype=int)], axis=1
    )


def resolve_channel_layout(masks: Dict[str, Any]) -> Dict[str, Optional[int]]:
    """Stored width of every coefficient block, or ``None`` for a block this variant omits.

    The one place a width is decided. Every consumer — the schema that creates
    the datasets, the guard that checks them, the operator log — reads it from
    here, so a file cannot be created at one width and filled at another.

    Args:
        masks: Output of :func:`compute_scattering_masks`.

    Returns:
        ``{block: width or None}`` for all five blocks.
    """
    if masks.get("transform", TWO_SIDED) == CAUSAL:
        plan = masks["channel_plan"]
        widths: Dict[str, Optional[int]] = {
            name: plan[name].n_channels for name in CAUSAL_BLOCKS
        }
        widths["fhr_up_ph"] = None
        return widths

    n_scattering = int(masks["n_scattering"])
    return {
        "fhr_st": n_scattering,
        "fhr_ph": masks["fhr_ph_selection"].n_channels,
        "fhr_up_ph": int(masks["n_cross"]),
        "up_st": n_scattering,
        "up_ph": masks["up_ph_selection"].n_channels,
    }


def describe_layout(masks: Dict[str, Any], device: Optional[Any] = None) -> Dict[str, Any]:
    r"""Everything an operator needs to confirm before a multi-hour build commits.

    Returned as a dict rather than formatted here, for two reasons. A test can assert the *layout*
    against the channel plan instead of asserting the wording of an f-string; and the no-data smoke
    check can print the same numbers the pipeline logs without a second copy of the derivation.
    :func:`format_layout` turns it into lines.

    Every value is derived at run time. The previous log carried ``43`` as a literal inside its
    f-string, twice, which a change to $J$ or $Q$ would have left silently stale.

    Args:
        masks: Output of :func:`compute_scattering_masks`.
        device: The torch device the transform will run on; ``None`` means the writer's own default.

    Returns:
        ``transform``, ``device``, per-block ``widths``, ``c_y``/``c_u``, and — on the causal
        variant — the bank constants (``gammatone_order``, ``causal_kernel_taps``,
        ``causal_warmup_quantile``), the ``dropped`` channels per block as
        ``{'count', 'first', 'last'}``, and the per-block ``warmup_steps`` and ``delay_s`` ranges
        as ``(min, max)``.
    """
    transform = masks.get("transform", TWO_SIDED)
    widths = resolve_channel_layout(masks)
    layout: Dict[str, Any] = {
        "transform": transform,
        "device": "default" if device is None else str(device),
        "widths": widths,
        "c_y": int(widths["fhr_st"] or 0) + int(widths["fhr_ph"] or 0),
        "c_u": int(widths["up_st"] or 0) + int(widths["up_ph"] or 0),
    }
    if transform != CAUSAL:
        return layout

    plan = masks["channel_plan"]
    # The undropped width per block: what the transform produces before the drop rule runs. The
    # plan holds only the survivors, so the dropped set is the complement against these.
    n_scattering = int(masks["n_scattering"])
    full_widths = {
        "fhr_st": n_scattering,
        "up_st": n_scattering,
        "fhr_ph": masks["fhr_ph_selection"].n_channels,
        "up_ph": masks["up_ph_selection"].n_channels,
    }
    layout["gammatone_order"] = int(GAMMATONE_ORDER)
    layout["causal_kernel_taps"] = int(CAUSAL_KERNEL_TAPS)
    layout["causal_warmup_quantile"] = float(CAUSAL_WARMUP_QUANTILE)
    layout["causal_leg_alignment"] = str(
        masks.get("causal_leg_alignment", LEG_ALIGNMENT_MODES[0])
    )
    layout["causal_phase_operator"] = str(
        masks.get("causal_phase_operator", PHASE_OPERATOR_LEGACY)
    )
    dropped: Dict[str, Dict[str, Optional[int]]] = {}
    warmup_range: Dict[str, Tuple[int, int]] = {}
    delay_range: Dict[str, Tuple[float, float]] = {}
    for name in CAUSAL_BLOCKS:
        block = plan[name]
        gone = sorted(set(range(full_widths[name])) - set(int(c) for c in block.kept))
        dropped[name] = {
            "count": len(gone),
            "first": gone[0] if gone else None,
            "last": gone[-1] if gone else None,
        }
        warmup_range[name] = (
            int(block.warmup_steps.min()), int(block.warmup_steps.max())
        )
        delay_range[name] = (float(block.delay_s.min()), float(block.delay_s.max()))
    layout["dropped"] = dropped
    layout["warmup_steps"] = warmup_range
    layout["delay_s"] = delay_range
    return layout


def format_layout(layout: Dict[str, Any]) -> List[str]:
    """Render :func:`describe_layout` as the lines the operator reads before a build starts.

    Args:
        layout: Output of :func:`describe_layout`.

    Returns:
        One string per line, in the order they should be emitted.
    """
    widths = layout["widths"]
    lines = []
    if layout["transform"] == CAUSAL:
        lines.append(
            f"Transform: {layout['transform']} (gammatone n={layout['gammatone_order']}, "
            f"{layout['causal_kernel_taps']} taps, "
            f"warm-up quantile {layout['causal_warmup_quantile']:g}, "
            f"leg alignment {layout['causal_leg_alignment']}, "
            f"phase operator {layout['causal_phase_operator']})"
        )
    else:
        lines.append(f"Transform: {layout['transform']}")
    lines.append(
        f"Channel layout: fhr_st={widths['fhr_st']} + fhr_ph={widths['fhr_ph']} "
        f"(c_y={layout['c_y']}), up_st={widths['up_st']} + up_ph={widths['up_ph']} "
        f"(c_u={layout['c_u']}), "
        f"fhr_up_ph={widths['fhr_up_ph'] if widths['fhr_up_ph'] is not None else 'absent'}"
    )
    if layout["transform"] == CAUSAL:
        for name in CAUSAL_BLOCKS:
            gone = layout["dropped"][name]
            if gone["count"]:
                lines.append(
                    f"Dropped {gone['count']} never-valid channels from {name} "
                    f"(channels {gone['first']}..{gone['last']})"
                )
        lines.append(
            "Warm-up range: "
            + ", ".join(
                f"{name} {layout['warmup_steps'][name][0]}..{layout['warmup_steps'][name][1]}"
                for name in CAUSAL_BLOCKS
            )
            + " steps"
        )
        # Recorded, never compensated: a consumer that forecasts from these channels is reading
        # each one as of this many seconds ago.
        lines.append(
            "Group delay: "
            + ", ".join(
                f"{name} {layout['delay_s'][name][0]:.1f}..{layout['delay_s'][name][1]:.1f}"
                for name in CAUSAL_BLOCKS
            )
            + " s"
        )
    lines.append(f"Device: {layout['device']}")
    return lines


def _validate_geometry(
    hdf5_path: str,
    expected_widths: Dict[str, Optional[int]],
    pair_masks: Optional[Dict[str, torch.Tensor]] = None,
    n_pairs: Optional[int] = None,
) -> None:
    """Fail fast on a geometry mismatch, before any transform work is done.

    Two independent things can disagree, and both are silent-until-late
    without this check:

    1. **Pair axis.** The masks are built against the filter bank inside
       :func:`compute_scattering_masks`; they are applied to the one built by
       the writer. If those banks differ (``J``, ``Q``, or ``shape``), the mask
       has the wrong length and ``phase_corr[mask, :]`` raises ``IndexError``.
       That raise lands in the per-record ``except Exception`` below, so
       *every* record fails identically, the run reports success, and a full
       set of empty HDF5 files ships as if validated. The causal path indexes
       responses by pair *index* rather than by a mask over a pair axis, so it
       supplies no model and this check is skipped rather than faked.
    2. **Stored widths.** Every dataset this writer fills must exist and be
       exactly as wide as the block written into it. A dataset that is absent
       is worse than one that is mis-sized: ``append_samples_batch`` skips
       missing optional fields silently, so the coefficients are computed and
       then dropped on the floor with no error and no warning.

    The required-block set is the *mapping*, not a branch: a width means the
    block must exist at that width, and ``None`` means it must be absent. That
    is how a missing ``fhr_up_ph`` stays fatal for a two-sided build and is
    correct for a causal one, with one implementation and no variant test
    inside.

    Args:
        hdf5_path: The file about to be filled.
        expected_widths: ``{block: width or None}`` from
            :func:`resolve_channel_layout`.
        pair_masks: Masks whose length must match the transform's pair axis.
        n_pairs: Pair-axis length of the transform the masks will index;
            ``None`` skips the pair-axis check.

    Raises:
        ValueError: On a pair-axis mismatch, a missing dataset, an unexpected
            dataset, or a width mismatch, naming the field and both numbers.
    """
    if n_pairs is not None:
        for field_name, mask in (pair_masks or {}).items():
            if int(mask.shape[0]) != n_pairs:
                raise ValueError(
                    f"Phase-pair axis mismatch for '{field_name}': the mask spans "
                    f"{int(mask.shape[0])} pairs but this transform produces "
                    f"{n_pairs}. The masks were built against a different filter "
                    f"bank — check that J, Q (SCATTERING_Q) and the signal length "
                    f"match between compute_scattering_masks and this writer."
                )

    with h5py.File(hdf5_path, "r") as h5f:
        for field_name, n_expected in expected_widths.items():
            if n_expected is None:
                if field_name in h5f:
                    raise ValueError(
                        f"Dataset '{field_name}' exists in {hdf5_path} but this build does not "
                        f"produce it, so it would stay empty for every sample. The file was "
                        f"created for a different transform variant."
                    )
                continue
            if field_name not in h5f:
                raise ValueError(
                    f"Dataset '{field_name}' is missing from {hdf5_path}, but "
                    f"this writer computes it for every segment. It would be "
                    f"silently discarded by append_samples_batch. Check that "
                    f"create_initial_hdf5 was given n_up_st_channels and "
                    f"up_ph_selection."
                )
            n_on_disk = int(h5f[field_name].shape[1])
            if n_on_disk != n_expected:
                raise ValueError(
                    f"Channel-count mismatch for '{field_name}' in "
                    f"{hdf5_path}: the dataset is {n_on_disk} channels wide "
                    f"but {n_expected} channels will be written. The HDF5 was "
                    f"created with a different selection or filter bank than "
                    f"the one being applied."
                )


# ============================================================================
# CSV metadata loading
# ============================================================================
def load_csv_metadata(
    csv_path: str, verbose: bool = True
) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Load labor onset and second stage data from the complete CSV.

    Args:
        csv_path: Path to CSV with columns ``trace_guid``,
            ``labor_onset_hours``, ``second_stage_onset_hours``.
        verbose: Whether to print summary info.

    Returns:
        Tuple of ``(labor_onset_map, second_stage_map)`` where each maps
        normalized GUID to seconds relative to delivery.
    """
    df = pd.read_csv(csv_path)
    labor_onset_map: Dict[str, float] = {}
    second_stage_map: Dict[str, float] = {}
    n_tlo_missing = 0
    n_ss_missing = 0

    for _, row in df.iterrows():
        guid = _normalize_guid(str(row["trace_guid"]))

        hours = row.get("labor_onset_hours")
        if pd.notna(hours) and str(hours).strip() != "":
            labor_onset_map[guid] = float(hours) * 3600.0
        else:
            n_tlo_missing += 1

        ss_hours = row.get("second_stage_onset_hours")
        if pd.notna(ss_hours) and str(ss_hours).strip() != "":
            second_stage_map[guid] = float(ss_hours) * 3600.0
        else:
            n_ss_missing += 1

    if verbose:
        logger.info(
            f"Loaded TLO for {len(labor_onset_map)} GUIDs "
            f"({n_tlo_missing} missing) from {csv_path}"
        )
        logger.info(
            f"Loaded second-stage for {len(second_stage_map)} GUIDs "
            f"({n_ss_missing} missing)"
        )
    return labor_onset_map, second_stage_map


# ============================================================================
# Step 1: GUID prescreening
# ============================================================================
def _run_mimo_pipeline(
    record_path: str,
    min_domain_start: float,
    verbose: bool,
) -> Tuple[np.ndarray, np.ndarray, list, np.ndarray]:
    """Load a .mat file through MIMO and return signals, domain_starts, weights.

    Args:
        record_path: Path to .mat file.
        min_domain_start: min_domain_start for prepare_data (both channels).
        verbose: If False, suppress MIMO stdout.

    Returns:
        ``(fhr, up, domain_starts, sample_weights)``
    """
    mimo_adaptor = EarlyMaestraMimoAdaptor(
        do_transpose=True,
        process_targets=True,
        n_aux_labels=None,
        signal_indices=range(0, 2),
        n_input_chan=2,
        labels=["HIE", "ACIDOSIS", "HEALTHY"],
        # The UP channel is shifted 20 s earlier HERE, at dataset creation, and the shifted
        # timeline is canonical: every consumer treats the stored signals as recorded this way.
        # Nothing downstream may add this back, subtract it, budget it or interpret it.
        up_shift_secs=-20,
        default_target_index=0,
    )
    if verbose:
        mimo_adaptor.read_single_input(
            record_path,
            out_dec_factor=16,
            out_dec_factor_offset=0,
            target_is_onehot=True,
            dtype=np.float32,
        )
        mimo_prepared, _ = mimo_adaptor.mimo.prepare_data(
            batch_size=1,
            do_evaluate=True,
            align_left=True,
            do_split=True,
            do_pad=True,
            do_reflect=True,
            base_length=BASE_BLOCK_SIZE,
            do_equalize=True,
            do_merge=True,
            min_domain_start=[min_domain_start, min_domain_start],
            max_domain_start=[np.inf, np.inf],
            overlap_percentage=OVERLAP_PERCENTAGE,
        )
    else:
        with suppress_stdout_stderr():
            mimo_adaptor.read_single_input(
                record_path,
                out_dec_factor=16,
                out_dec_factor_offset=0,
                target_is_onehot=True,
                dtype=np.float32,
            )
            mimo_prepared, _ = mimo_adaptor.mimo.prepare_data(
                batch_size=1,
                do_evaluate=True,
                align_left=True,
                do_split=True,
                do_pad=True,
                do_reflect=True,
                base_length=BASE_BLOCK_SIZE,
                do_equalize=True,
                do_merge=True,
                min_domain_start=[min_domain_start, min_domain_start],
                max_domain_start=[np.inf, np.inf],
                overlap_percentage=OVERLAP_PERCENTAGE,
            )

    fhr = mimo_prepared.block_input[:, :, 1].copy()
    up = mimo_prepared.block_input[:, :, 0].copy()
    domain_starts = list(mimo_prepared.domain_start)
    sample_weights = mimo_prepared.sample_weights
    return fhr, up, domain_starts, sample_weights


def _sanitize_signals(
    fhr: np.ndarray, up: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Interpolate bad values, clamp range, flush denormals. In-place.

    Args:
        fhr: FHR array ``(N, samples)``.
        up: UP array ``(N, samples)``.

    Returns:
        ``(fhr, up)`` sanitized in-place.
    """
    interpolate_bad_values(fhr)
    interpolate_bad_values(up)
    fhr = np.clip(fhr, 0, 500).astype(np.float32)
    up = np.clip(up, -50, 500).astype(np.float32)
    tiny = np.finfo(np.float32).tiny
    fhr[(fhr != 0) & (np.abs(fhr) < tiny)] = 0.0
    up[(up != 0) & (np.abs(up) < tiny)] = 0.0
    return fhr, up


def _quality_filter_segments(
    fhr: np.ndarray,
    up: np.ndarray,
    sample_weights: np.ndarray,
    domain_starts: list,
) -> Tuple[List[int], int, int]:
    """Apply weight threshold and flat region detection.

    Args:
        fhr: ``(N, samples)``
        up: ``(N, samples)``
        sample_weights: ``(N, n_dec)``
        domain_starts: Per-segment domain_start values.

    Returns:
        ``(valid_indices, n_low_weight, n_flat_region)``
    """
    n_low_weight = 0
    n_flat_region = 0
    valid_indices: List[int] = []

    for i in range(fhr.shape[0]):
        if np.mean(sample_weights[i, :]) < WEIGHT_THRESHOLD:
            n_low_weight += 1
            continue

        fhr_flat = find_flat_regions(fhr[i, :], tolerance=FLAT_TOLERANCE)
        up_flat = find_flat_regions(up[i, :], tolerance=FLAT_TOLERANCE)
        fhr_lens = [end - start + 1 for start, end in fhr_flat]
        up_lens = [end - start + 1 for start, end in up_flat]
        max_flat_fhr = max(fhr_lens, default=0)
        max_flat_up = max(up_lens, default=0)
        total_flat_fhr = sum(l for l in fhr_lens if l >= 240)

        if max_flat_fhr > 480 or max_flat_up > 1200 or total_flat_fhr > 1200:
            n_flat_region += 1
        else:
            valid_indices.append(i)

    return valid_indices, n_low_weight, n_flat_region


def prescreen_guid_6h(
    record_path: str,
    subgroup: str,
    tlo_hours: float,
    second_stage_hours: float,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Prescreen a single GUID for valid signal in the last 6 hours.

    Runs full MIMO + quality pipeline with a restricted domain range, then
    filters to the 6 h window and removes post-delivery segments.

    Args:
        record_path: Full path to .mat file.
        subgroup: Internal subgroup name.
        tlo_hours: Labor onset in hours (NaN if missing).
        second_stage_hours: Second stage onset in hours (NaN if missing).
        verbose: Suppress MIMO output when False.

    Returns:
        Dict with screening results (see output CSV schema in the plan).
    """
    guid_key = os.path.splitext(os.path.basename(record_path))[0]

    def _error(msg):
        return {
            "guid": guid_key,
            "subgroup": subgroup,
            "record_path": record_path,
            "n_total_segments": 0,
            "n_after_dedup": 0,
            "n_valid_segments_6h": 0,
            "n_low_weight": 0,
            "n_flat_region": 0,
            "n_duplicate": 0,
            "estimated_valid_hours_6h": 0.0,
            "has_tlo": not math.isnan(tlo_hours),
            "tlo_hours": tlo_hours,
            "has_second_stage": not math.isnan(second_stage_hours),
            "second_stage_hours": second_stage_hours,
            "domain_start_min": float("nan"),
            "domain_start_max": float("nan"),
            "n_post_delivery": 0,
            "eligible_2h": False,
            "eligible_3h": False,
            "error": True,
            "error_msg": msg,
        }

    try:
        fhr, up, domain_starts, sample_weights = _run_mimo_pipeline(
            record_path, MIN_DOMAIN_START_SCREENING, verbose
        )
        n_total = fhr.shape[0]

        fhr, up = _sanitize_signals(fhr, up)

        keep_idx, removed_idx, _ = deduplicate_segments(
            domain_starts, sample_weights
        )
        n_duplicate = len(removed_idx)
        if removed_idx:
            fhr = fhr[keep_idx]
            up = up[keep_idx]
            sample_weights = sample_weights[keep_idx]
            domain_starts = [domain_starts[i] for i in keep_idx]
        n_after_dedup = fhr.shape[0]

        valid_idx, n_low_weight, n_flat_region = _quality_filter_segments(
            fhr, up, sample_weights, domain_starts
        )

        # Filter to 6 h window and exclude post-delivery
        valid_6h_ds: List[float] = []
        n_post_delivery = 0
        for i in valid_idx:
            ds = domain_starts[i]
            if ds >= 0:
                n_post_delivery += 1
                continue
            if ds > MIN_DOMAIN_START_SCREENING:
                valid_6h_ds.append(ds)

        n_valid_6h = len(valid_6h_ds)
        if n_valid_6h > 0:
            est_hours = (
                (n_valid_6h - 1) * STEP_DURATION_SEC + SEGMENT_DURATION_SEC
            ) / 3600.0
            ds_min = min(valid_6h_ds)
            ds_max = max(valid_6h_ds)
        else:
            est_hours = 0.0
            ds_min = float("nan")
            ds_max = float("nan")

        return {
            "guid": guid_key,
            "subgroup": subgroup,
            "record_path": record_path,
            "n_total_segments": n_total,
            "n_after_dedup": n_after_dedup,
            "n_valid_segments_6h": n_valid_6h,
            "n_low_weight": n_low_weight,
            "n_flat_region": n_flat_region,
            "n_duplicate": n_duplicate,
            "estimated_valid_hours_6h": est_hours,
            "has_tlo": not math.isnan(tlo_hours),
            "tlo_hours": tlo_hours,
            "has_second_stage": not math.isnan(second_stage_hours),
            "second_stage_hours": second_stage_hours,
            "domain_start_min": ds_min,
            "domain_start_max": ds_max,
            "n_post_delivery": n_post_delivery,
            "eligible_2h": est_hours >= MIN_VALID_HOURS_UNHEALTHY,
            "eligible_3h": est_hours >= MIN_VALID_HOURS_HEALTHY,
            "error": False,
            "error_msg": "",
        }
    except Exception as e:
        return _error(str(e))


def prescreen_all_guids(
    records_base_path: str,
    tlo_csv_path: str,
    output_csv_path: str,
    verbose: bool = True,
    num_workers: Optional[int] = None,
) -> pd.DataFrame:
    """Discover all GUIDs and prescreen each for 6 h valid signal.

    Args:
        records_base_path: Root directory with StudyGroup subfolders.
        tlo_csv_path: Complete CSV with TLO + second stage data.
        output_csv_path: Where to save the screening results CSV.
        verbose: Verbosity flag.
        num_workers: Parallel workers (default ``min(cpu_count, 8)``).

    Returns:
        DataFrame with one row per GUID, full screening details.
    """
    if num_workers is None:
        num_workers = min(os.cpu_count() or 1, 8)
    # Load TLO/second-stage lookup
    labor_map, ss_map = load_csv_metadata(tlo_csv_path, verbose)

    # Discover .mat files
    all_jobs: List[Tuple[str, str, float, float]] = []
    for folder_name, subgroup in FOLDER_TO_SUBGROUP.items():
        efm_dir = os.path.join(records_base_path, folder_name, "EFMOut")
        if not os.path.isdir(efm_dir):
            logger.warning(f"Folder not found, skipping: {efm_dir}")
            continue
        for fname in sorted(os.listdir(efm_dir)):
            if not fname.endswith(".mat"):
                continue
            fpath = os.path.join(efm_dir, fname)
            guid_key = _normalize_guid(os.path.splitext(fname)[0])
            tlo_h = labor_map.get(guid_key, float("nan"))
            ss_h = ss_map.get(guid_key, float("nan"))
            if not math.isnan(tlo_h):
                tlo_h = tlo_h / 3600.0  # back to hours for storage
            if not math.isnan(ss_h):
                ss_h = ss_h / 3600.0
            all_jobs.append((fpath, subgroup, tlo_h, ss_h))

    logger.info(
        f"Prescreening {len(all_jobs)} GUIDs across "
        f"{len(FOLDER_TO_SUBGROUP)} subgroups (workers={num_workers})"
    )

    results: List[Dict[str, Any]] = []
    fn = partial(
        _prescreen_worker,
        verbose=verbose,
    )

    if num_workers <= 1:
        for job in tqdm(all_jobs, desc="Prescreening"):
            results.append(fn(job))
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {executor.submit(fn, job): job for job in all_jobs}
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc="Prescreening",
                disable=False,
            ):
                results.append(future.result())

    df = pd.DataFrame(results)
    os.makedirs(os.path.dirname(os.path.abspath(output_csv_path)), exist_ok=True)
    df.to_csv(output_csv_path, index=False)
    logger.info(f"Screening results saved to {output_csv_path}")

    # Summary
    n_eligible_2h = df["eligible_2h"].sum()
    n_eligible_3h = df["eligible_3h"].sum()
    n_error = df["error"].sum()
    logger.info(
        f"Prescreening done: {len(df)} total, "
        f"{n_eligible_2h} eligible(>=2h), {n_eligible_3h} eligible(>=3h), "
        f"{n_error} errors"
    )
    for sg in sorted(df["subgroup"].unique()):
        sg_df = df[df["subgroup"] == sg]
        sg_2h = sg_df["eligible_2h"].sum()
        sg_3h = sg_df["eligible_3h"].sum()
        sg_err = sg_df["error"].sum()
        logger.info(
            f"  {sg:<28} {len(sg_df):>5} total, "
            f"{sg_2h:>5} elig(2h), {sg_3h:>5} elig(3h), {sg_err:>3} errors"
        )

    return df


def _prescreen_worker(
    job: Tuple[str, str, float, float], verbose: bool = True
) -> Dict[str, Any]:
    """Worker wrapper for prescreen_guid_6h (unpacks tuple).

    Args:
        job: ``(record_path, subgroup, tlo_hours, second_stage_hours)``
        verbose: Verbosity flag.

    Returns:
        Screening result dict.
    """
    record_path, subgroup, tlo_h, ss_h = job
    return prescreen_guid_6h(record_path, subgroup, tlo_h, ss_h, verbose)


# ============================================================================
# Step 2: GUID selection for classification
# ============================================================================
def _sample_with_tlo_constraint(
    pool_df: pd.DataFrame,
    target_n: int,
    tlo_ratio: float,
    rng: random.Random,
) -> List[str]:
    """Sample GUIDs from a pool enforcing a target TLO-present ratio.

    Args:
        pool_df: DataFrame slice with ``has_tlo`` and ``record_path`` columns.
        target_n: Number of GUIDs to select.
        tlo_ratio: Desired fraction with TLO (e.g. 0.75).
        rng: Seeded random instance.

    Returns:
        List of selected record paths (length <= *target_n*).
    """
    if target_n <= 0 or pool_df.empty:
        return []
    pool_with = pool_df[pool_df["has_tlo"] == True]["record_path"].tolist()
    pool_without = pool_df[pool_df["has_tlo"] == False]["record_path"].tolist()

    n_with = round(target_n * tlo_ratio)
    n_without = target_n - n_with

    # Relax if insufficient TLO GUIDs
    if len(pool_with) < n_with:
        n_with = len(pool_with)
        n_without = min(target_n - n_with, len(pool_without))
    if len(pool_without) < n_without:
        n_without = len(pool_without)
        n_with = min(target_n - n_without, len(pool_with))

    rng.shuffle(pool_with)
    rng.shuffle(pool_without)
    return pool_with[:n_with] + pool_without[:n_without]


def select_classification_guids(
    screening_df: pd.DataFrame,
    test_mode: str = "augmented",
    bg_cls_fraction: float = HEALTHY_BG_CLS_FRACTION,
    test_holdout_fraction: float = TEST_HOLDOUT_FRACTION,
    no_bg_tlo_ratio: float = HEALTHY_NO_BG_TLO_RATIO,
    random_state: int = RANDOM_STATE,
    verbose: bool = True,
    no_bg_cls_fraction: Optional[float] = HEALTHY_NO_BG_CLS_FRACTION,
    n_folds: int = N_FOLDS,
    healthy_eligibility: str = HEALTHY_ELIGIBILITY,
) -> Dict[str, Any]:
    r"""Select GUIDs for classification, a population-proportional test set, and pretraining.

    Unhealthy: all eligible (>=2 h). Healthy: eligible by ``healthy_eligibility`` (>=3 h by
    default, >=2 h with ``'eligible_2h'``). Healthy BG: ``bg_cls_fraction`` of eligible per
    CS/NoCS, drawn at random. Healthy no-BG, two rules:

    * ``no_bg_cls_fraction`` set: that fraction of eligible per CS/NoCS, drawn at random, so
      every subgroup keeps its population TLO rate.
    * ``None``: only enough to fill the train/val deficit
      $n_{\mathrm{unhealthy}} - n_{\mathrm{BG}}$, drawn at ``no_bg_tlo_ratio`` TLO (the original
      rule, kept so that old builds reproduce).

    These GUIDs form the *pool*. The classes may be imbalanced; the classifier loss is expected
    to handle that.

    **Test.** Each healthy subgroup $g$ gets a test share equal to its share of the eligible
    healthy population, $p_g = E_g / \sum_h E_h$, where $E_g$ is the eligible count. Let $c_g$ be
    the pool GUIDs of $g$ in one fold's test partition: $n_g / K$ in augmented mode, the held-out
    count in holdout mode. The healthy test total per fold is the smallest that needs no pool
    GUID removed,

    $$T = \max_g \frac{c_g}{p_g},$$

    and subgroup $g$ gets $\mathrm{round}(T p_g - c_g)$ *extra* test GUIDs from its eligible GUIDs
    outside the pool. Extra GUIDs never appear in train/val. With equal fractions every extra
    count is about zero; a subgroup with a lower fraction than the others gets the extras.

    **Pretraining.** Every healthy GUID with ``eligible_3h`` outside the pool and the test set,
    all four subgroups, whatever ``healthy_eligibility`` is.

    Two test modes:
        * **holdout** — fixed test holdout (~10 % of each unhealthy and BG subgroup) before
          10-fold CV, plus the extra test GUIDs.
        * **augmented** — standard 10-fold 80/10/10 on the pool; each fold's test partition is
          augmented with the same extra test GUIDs.

    Args:
        screening_df: DataFrame from prescreening (all GUIDs).
        test_mode: ``"augmented"`` (default) or ``"holdout"``.
        bg_cls_fraction: Fraction of each eligible BG subgroup that goes to the pool, in
            $(0, 1]$.
        test_holdout_fraction: Fraction held out for test per subgroup (holdout mode).
        no_bg_tlo_ratio: Enforced TLO ratio of the no-BG draws, deficit rule only.
        random_state: Random seed.
        verbose: Verbosity flag.
        no_bg_cls_fraction: Fraction of each eligible no-BG subgroup that goes to the pool, in
            $[0, 1]$, or ``None`` for the deficit rule.
        n_folds: The fold count $K$ of the augmented test partition.
        healthy_eligibility: ``'eligible_3h'`` or ``'eligible_2h'``: the screening column
            that makes a healthy GUID eligible for classification.

    Returns:
        Dict with keys ``test_mode``, ``trainval`` (the pool), ``test`` (the extra test GUIDs in
        augmented mode; the holdout plus the extra test GUIDs in holdout mode), ``tlo_map``,
        ``pretraining`` (``{healthy subgroup: paths}``) and ``stats``.

    Raises:
        ValueError: If a fraction is outside its range or *healthy_eligibility* is unknown.
        RuntimeError: If the pool, the test set and the pretraining set overlap.
    """
    if not 0.0 < bg_cls_fraction <= 1.0:
        raise ValueError(f"bg_cls_fraction={bg_cls_fraction}; use a value in (0, 1]")
    if no_bg_cls_fraction is not None and not 0.0 <= no_bg_cls_fraction <= 1.0:
        raise ValueError(f"no_bg_cls_fraction={no_bg_cls_fraction}; use a value in [0, 1] "
                         f"or None")
    if healthy_eligibility not in ELIGIBILITY_COLUMNS:
        raise ValueError(f"healthy_eligibility={healthy_eligibility!r}; use one of "
                         f"{ELIGIBILITY_COLUMNS}")
    rng = random.Random(random_state)

    def sample_no_bg(pool_df: pd.DataFrame, n: int) -> List[str]:
        # Fraction mode draws at random, so the pool keeps the population TLO rate; the deficit
        # rule keeps its original TLO quota.
        if no_bg_cls_fraction is None:
            return _sample_with_tlo_constraint(pool_df, n, no_bg_tlo_ratio, rng)
        paths = pool_df["record_path"].tolist()
        rng.shuffle(paths)
        return paths[:max(n, 0)]

    # ------------------------------------------------------------------
    # A. Filter eligible pools with per-subgroup thresholds
    # ------------------------------------------------------------------
    no_err = screening_df["error"] == False

    unhealthy_eligible = screening_df[
        no_err
        & (screening_df["eligible_2h"] == True)
        & screening_df["subgroup"].isin(UNHEALTHY_SUBGROUPS)
    ].copy()

    healthy_bg_eligible = screening_df[
        no_err
        & (screening_df[healthy_eligibility] == True)
        & screening_df["subgroup"].isin(BG_SUBGROUPS)
    ].copy()

    healthy_no_bg_eligible = screening_df[
        no_err
        & (screening_df[healthy_eligibility] == True)
        & screening_df["subgroup"].isin(NO_BG_SUBGROUPS)
    ].copy()

    # ------------------------------------------------------------------
    # B. Unhealthy: ALL eligible
    # ------------------------------------------------------------------
    unhealthy_by_sg: Dict[str, List[str]] = {}
    for sg, grp in unhealthy_eligible.groupby("subgroup"):
        paths = grp["record_path"].tolist()
        rng.shuffle(paths)
        unhealthy_by_sg[sg] = paths
    n_unhealthy = sum(len(v) for v in unhealthy_by_sg.values())

    # ------------------------------------------------------------------
    # C. Healthy BG: 10 % per CS/NoCS, natural TLO ratio
    # ------------------------------------------------------------------
    bg_cls: Dict[str, List[str]] = {}
    bg_pretrain: Dict[str, List[str]] = {}
    for sg in ["healthy_bg_cs", "healthy_bg_no_cs"]:
        pool = healthy_bg_eligible[healthy_bg_eligible["subgroup"] == sg]
        pool_paths = pool["record_path"].tolist()
        rng.shuffle(pool_paths)
        n_cls = max(round(len(pool_paths) * bg_cls_fraction), 1) if pool_paths else 0
        bg_cls[sg] = pool_paths[:n_cls]
        bg_pretrain[sg] = pool_paths[n_cls:]

    n_bg_cls = sum(len(v) for v in bg_cls.values())

    # ------------------------------------------------------------------
    # D. Test holdout / core pool
    # ------------------------------------------------------------------
    trainval: Dict[str, List[str]] = {}
    test_guids: Dict[str, List[str]] = {}

    if test_mode == "holdout":
        # Hold out ~10 % per subgroup for test
        for sg, paths in unhealthy_by_sg.items():
            n_test = max(round(len(paths) * test_holdout_fraction), 1) if paths else 0
            test_guids[sg] = paths[:n_test]
            trainval[sg] = paths[n_test:]
        for sg in ["healthy_bg_cs", "healthy_bg_no_cs"]:
            paths = bg_cls[sg]
            n_test = max(round(len(paths) * test_holdout_fraction), 1) if paths else 0
            test_guids[sg] = paths[:n_test]
            trainval[sg] = paths[n_test:]
    else:
        # Augmented: all go to core pool
        for sg, paths in unhealthy_by_sg.items():
            trainval[sg] = list(paths)
        for sg in ["healthy_bg_cs", "healthy_bg_no_cs"]:
            trainval[sg] = list(bg_cls[sg])

    n_unhealthy_trainval = sum(
        len(v) for sg, v in trainval.items() if sg in UNHEALTHY_SUBGROUPS
    )
    n_bg_trainval = sum(
        len(v) for sg, v in trainval.items() if sg in BG_SUBGROUPS
    )

    # ------------------------------------------------------------------
    # E. Healthy no-BG pool: a fraction of each subgroup, or the deficit
    # ------------------------------------------------------------------
    deficit = n_unhealthy_trainval - n_bg_trainval

    # Eligible pools for no-BG subgroups
    no_bg_pools: Dict[str, pd.DataFrame] = {}
    for sg in NO_BG_SUBGROUPS:
        no_bg_pools[sg] = healthy_no_bg_eligible[
            healthy_no_bg_eligible["subgroup"] == sg
        ]

    total_no_bg_eligible = sum(len(p) for p in no_bg_pools.values())

    if no_bg_cls_fraction is not None:
        # Per subgroup, like the BG fraction, so CS : NoCS inside no-BG stays the population's.
        for sg in ("healthy_no_bg_cs", "healthy_no_bg_no_cs"):
            n_pool = len(no_bg_pools[sg])
            n_tv = round(n_pool * no_bg_cls_fraction)
            if n_pool and no_bg_cls_fraction > 0:
                n_tv = max(n_tv, 1)
            trainval[sg] = sample_no_bg(no_bg_pools[sg], n_tv)
    elif deficit > 0 and total_no_bg_eligible > 0:
        frac_cs = len(no_bg_pools["healthy_no_bg_cs"]) / total_no_bg_eligible
        n_no_bg_cs_tv = min(
            round(deficit * frac_cs), len(no_bg_pools["healthy_no_bg_cs"])
        )
        n_no_bg_no_cs_tv = min(
            deficit - n_no_bg_cs_tv, len(no_bg_pools["healthy_no_bg_no_cs"])
        )
        # If capped, try to compensate
        if n_no_bg_cs_tv + n_no_bg_no_cs_tv < deficit:
            extra_cs = min(
                deficit - n_no_bg_cs_tv - n_no_bg_no_cs_tv,
                len(no_bg_pools["healthy_no_bg_cs"]) - n_no_bg_cs_tv,
            )
            n_no_bg_cs_tv += max(extra_cs, 0)
            extra_no_cs = min(
                deficit - n_no_bg_cs_tv - n_no_bg_no_cs_tv,
                len(no_bg_pools["healthy_no_bg_no_cs"]) - n_no_bg_no_cs_tv,
            )
            n_no_bg_no_cs_tv += max(extra_no_cs, 0)

        for sg, n_tv in [
            ("healthy_no_bg_cs", n_no_bg_cs_tv),
            ("healthy_no_bg_no_cs", n_no_bg_no_cs_tv),
        ]:
            trainval[sg] = _sample_with_tlo_constraint(
                no_bg_pools[sg], n_tv, no_bg_tlo_ratio, rng
            )
    else:
        for sg in NO_BG_SUBGROUPS:
            trainval[sg] = []

    # ------------------------------------------------------------------
    # F. Extra test GUIDs: every healthy subgroup at its population share
    # ------------------------------------------------------------------
    healthy_eligible = pd.concat([healthy_bg_eligible, healthy_no_bg_eligible])
    eligible_healthy_counts = {
        sg: int((healthy_eligible["subgroup"] == sg).sum()) for sg in HEALTHY_SUBGROUP_ORDER
    }
    total_eligible_healthy = sum(eligible_healthy_counts.values())
    p = {
        sg: n / total_eligible_healthy if total_eligible_healthy else 0.0
        for sg, n in eligible_healthy_counts.items()
    }

    # c_g: the pool GUIDs of subgroup g that sit in one fold's test partition. The extra GUIDs
    # top each subgroup up to T * p_g, and T is the smallest total that needs no c_g reduced.
    if test_mode == "holdout":
        pool_test = {sg: float(len(test_guids.get(sg, []))) for sg in HEALTHY_SUBGROUP_ORDER}
    else:
        pool_test = {sg: len(trainval.get(sg, [])) / n_folds for sg in HEALTHY_SUBGROUP_ORDER}
    total_healthy_test = max(
        (pool_test[sg] / p[sg] for sg in HEALTHY_SUBGROUP_ORDER if p[sg] > 0), default=0.0
    )

    extra_test: Dict[str, List[str]] = {}
    for sg in HEALTHY_SUBGROUP_ORDER:
        used = set(trainval.get(sg, [])) | set(test_guids.get(sg, []))
        n_need = max(round(total_healthy_test * p[sg] - pool_test[sg]), 0)
        if sg in BG_SUBGROUPS:
            # Shuffled in step C, so the first n_need keep the natural TLO ratio.
            candidates: Any = [path for path in bg_pretrain[sg] if path not in used]
        else:
            candidates = no_bg_pools[sg][~no_bg_pools[sg]["record_path"].isin(list(used))]
        if n_need > len(candidates):
            logger.warning(
                f"{sg}: the test needs {n_need} extra GUIDs, only {len(candidates)} are outside "
                f"the pool; its test share falls below the population share {p[sg]:.3f}"
            )
            n_need = len(candidates)
        extra_test[sg] = (
            candidates[:n_need] if sg in BG_SUBGROUPS else sample_no_bg(candidates, n_need)
        )
        test_guids[sg] = test_guids.get(sg, []) + extra_test[sg]

    # ------------------------------------------------------------------
    # Pretraining: every 3 h healthy GUID outside the pool and the test set
    # ------------------------------------------------------------------
    pool_paths = {path for paths in trainval.values() for path in paths}
    test_paths = {path for paths in test_guids.values() for path in paths}
    pretrain_eligible = screening_df[
        no_err
        & (screening_df[PRETRAIN_ELIGIBILITY_COLUMN] == True)
        & screening_df["subgroup"].isin(HEALTHY_SUBGROUPS)
    ]
    pretraining = {
        sg: sorted(
            set(pretrain_eligible.loc[pretrain_eligible["subgroup"] == sg, "record_path"])
            - pool_paths - test_paths
        )
        for sg in HEALTHY_SUBGROUP_ORDER
    }
    pretrain_paths = {path for paths in pretraining.values() for path in paths}
    overlap = {
        "pool & test": len(pool_paths & test_paths),
        "pretraining & pool": len(pretrain_paths & pool_paths),
        "pretraining & test": len(pretrain_paths & test_paths),
    }
    if any(overlap.values()):
        raise RuntimeError(f"the classification and pretraining sets overlap: {overlap}")

    # ------------------------------------------------------------------
    # G. Build stats & log
    # ------------------------------------------------------------------
    n_trainval_healthy = sum(
        len(v) for sg, v in trainval.items() if sg in HEALTHY_SUBGROUPS
    )
    # Healthy GUIDs of one fold's test partition: the pool part plus the extra GUIDs.
    test_per_fold = {sg: pool_test[sg] + len(extra_test[sg]) for sg in HEALTHY_SUBGROUP_ORDER}
    n_healthy_test = sum(test_per_fold.values())
    test_share = {
        sg: n / n_healthy_test if n_healthy_test else 0.0 for sg, n in test_per_fold.items()
    }
    stats = {
        "n_unhealthy": n_unhealthy,
        "n_bg_cls": n_bg_cls,
        "n_unhealthy_trainval": n_unhealthy_trainval,
        "n_bg_trainval": n_bg_trainval,
        "n_trainval_healthy": n_trainval_healthy,
        "deficit_filled": deficit if no_bg_cls_fraction is None else None,
        "test_mode": test_mode,
        "bg_cls_fraction": bg_cls_fraction,
        "no_bg_cls_fraction": no_bg_cls_fraction,
        "healthy_eligibility": healthy_eligibility,
        "no_bg_sampling": ("random" if no_bg_cls_fraction is not None
                           else f"tlo_ratio={no_bg_tlo_ratio}"),
        "eligible_healthy": eligible_healthy_counts,
        "population_share": p,
        "healthy_test_per_fold": test_per_fold,
        "healthy_test_share": test_share,
        "n_extra_test": {sg: len(v) for sg, v in extra_test.items()},
        "n_pretraining": {sg: len(v) for sg, v in pretraining.items()},
    }

    if verbose:
        logger.info("=" * 96)
        logger.info("GUID SELECTION SUMMARY")
        logger.info("=" * 96)
        logger.info(
            f"  {'Subgroup':<22} {'Eligible':>8} {'Pool':>6} {'Test/fold':>9} {'Extra':>6} "
            f"{'Pretrain':>8} {'Test %':>7} {'Pop %':>7}"
        )
        logger.info("-" * 96)
        for sg in sorted(UNHEALTHY_SUBGROUPS) + list(HEALTHY_SUBGROUP_ORDER):
            tv = len(trainval.get(sg, []))
            if sg in UNHEALTHY_SUBGROUPS:
                el = len(unhealthy_eligible[unhealthy_eligible["subgroup"] == sg])
                ts = (len(test_guids.get(sg, [])) if test_mode == "holdout"
                      else tv / n_folds)
                logger.info(f"  {sg:<22} {el:>8} {tv:>6} {ts:>9.1f}")
                continue
            logger.info(
                f"  {sg:<22} {eligible_healthy_counts[sg]:>8} {tv:>6} "
                f"{test_per_fold[sg]:>9.1f} {len(extra_test[sg]):>6} "
                f"{len(pretraining[sg]):>8} {100 * test_share[sg]:>7.2f} {100 * p[sg]:>7.2f}"
            )
        logger.info("-" * 96)
        logger.info(f"  Pool: {n_unhealthy_trainval} unhealthy, {n_trainval_healthy} healthy "
                    f"(healthy : unhealthy = "
                    f"{n_trainval_healthy / max(n_unhealthy_trainval, 1):.2f})")
        logger.info(f"  Healthy test per fold: {n_healthy_test:.1f}; extra test GUIDs: "
                    f"{sum(len(v) for v in extra_test.values())}")
        logger.info(f"  Pretraining: {sum(len(v) for v in pretraining.values())} healthy GUIDs")
        logger.info(f"  Test mode: {test_mode}; bg_cls_fraction={bg_cls_fraction}, "
                    f"no_bg_cls_fraction={no_bg_cls_fraction}, "
                    f"healthy_eligibility={healthy_eligibility}")
        logger.info("=" * 96)

    # Build path -> tlo_hours lookup for stratification in create_cv_splits
    all_trainval_paths = set()
    for sg_paths in trainval.values():
        all_trainval_paths.update(sg_paths)
    path_to_tlo = screening_df.set_index("record_path")["tlo_hours"].to_dict()
    tlo_map = {p: path_to_tlo[p] for p in all_trainval_paths if p in path_to_tlo}

    return {
        "test_mode": test_mode,
        "trainval": trainval,
        "test": test_guids,
        "tlo_map": tlo_map,
        "pretraining": pretraining,
        "stats": stats,
    }


def _compute_duration_bins(
    paths: List[str],
    tlo_map: Dict[str, float],
    n_bins: int = N_DURATION_BINS,
) -> np.ndarray:
    """Bin labour durations into quantile-based groups for stratification.

    Args:
        paths: List of record file paths.
        tlo_map: Mapping ``record_path -> tlo_hours`` (negative hours
            before delivery, NaN if unknown).
        n_bins: Number of quantile bins for known durations.

    Returns:
        Integer array of bin labels aligned with *paths*.  Known durations
        are assigned to bins ``0 .. n_bins-1`` (quantile tertiles);
        unknown (NaN / missing) durations are assigned to bin ``n_bins``.
        If no known durations exist, returns all zeros so that
        stratification degenerates to plain KFold.
    """
    durations = np.array([
        abs(tlo_map.get(p, float("nan"))) for p in paths
    ])
    known_mask = ~np.isnan(durations)
    n_known = known_mask.sum()

    if n_known == 0:
        return np.zeros(len(paths), dtype=int)

    # Quantile boundaries from known durations
    known_durations = durations[known_mask]
    quantiles = np.linspace(1 / n_bins, 1 - 1 / n_bins, n_bins - 1)
    boundaries = np.quantile(known_durations, quantiles)

    bins = np.empty(len(paths), dtype=int)
    bins[known_mask] = np.digitize(known_durations, boundaries)  # 0..n_bins-1
    bins[~known_mask] = n_bins  # "unknown" bin
    return bins


# ============================================================================
# Step 3: K-Fold CV splits
# ============================================================================
def create_cv_splits(
    selection_result: Dict[str, Any],
    n_splits: int = N_FOLDS,
    val_ratio: float = VAL_RATIO,
    random_state: int = RANDOM_STATE,
) -> Dict[str, Any]:
    """Create stratified-by-subgroup K-fold CV splits.

    Within each subgroup, folds are stratified by **labour duration** (derived
    from TLO) using quantile-based bins.  If stratification is not feasible
    (too few GUIDs in a duration bin), falls back to plain ``KFold``.

    Supports two test modes:

    * **holdout** — ``KFold`` on the train/val pool gives 90/10 train/val per
      fold. The fixed test holdout is returned separately.
    * **augmented** (default) — Standard 80/10/10 via ``KFold`` + inner
      ``train_test_split``. Each fold's test partition is augmented with extra
      healthy GUIDs that never appear in train/val.

    Args:
        selection_result: Dict returned by ``select_classification_guids()``.
            Must contain ``tlo_map`` (path → tlo_hours) for duration
            stratification; if absent, falls back to plain KFold.
        n_splits: Number of CV folds.
        val_ratio: Inner val fraction (augmented mode only).
        random_state: Seed for reproducibility.

    Returns:
        Dict with ``test_mode``, ``folds``, and ``test`` (holdout) or
        ``test_augmentation`` (augmented).
    """
    test_mode = selection_result["test_mode"]
    trainval_data = selection_result["trainval"]
    test_data = selection_result["test"]
    tlo_map: Dict[str, float] = selection_result.get("tlo_map", {})

    skf = StratifiedKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state,
    )
    kf_fallback = KFold(
        n_splits=n_splits, shuffle=True, random_state=random_state,
    )

    # Only split subgroups that actually have GUIDs
    active_groups = {
        sg: paths for sg, paths in trainval_data.items() if paths
    }

    # Build per-subgroup splits, handling small subgroups (< n_splits)
    # that would crash KFold.  For those, use leave-one-out cycling:
    # first n folds each hold out one sample; remaining folds put
    # everything in train (empty held-out set).
    rng_state = np.random.RandomState(random_state)
    splits_per_group: Dict[str, List[Tuple]] = {}
    for sg, paths in active_groups.items():
        n = len(paths)
        if n >= n_splits:
            duration_bins = _compute_duration_bins(paths, tlo_map)
            bin_counts = np.bincount(duration_bins)
            if np.all(bin_counts[bin_counts > 0] >= n_splits):
                try:
                    splits_per_group[sg] = list(
                        skf.split(paths, duration_bins)
                    )
                except ValueError:
                    logger.warning(
                        f"StratifiedKFold failed for {sg}; "
                        f"falling back to KFold"
                    )
                    splits_per_group[sg] = list(kf_fallback.split(paths))
            else:
                logger.warning(
                    f"Subgroup {sg}: some duration bins too small for "
                    f"StratifiedKFold (bin counts: {bin_counts.tolist()}); "
                    f"using KFold"
                )
                splits_per_group[sg] = list(kf_fallback.split(paths))
        else:
            indices = np.arange(n)
            rng_state.shuffle(indices)
            sg_splits: List[Tuple] = []
            for fi in range(n_splits):
                if fi < n:
                    held = np.array([indices[fi]])
                    rest = np.concatenate(
                        [indices[:fi], indices[fi + 1:]]
                    )
                else:
                    held = np.array([], dtype=int)
                    rest = indices.copy()
                sg_splits.append((rest, held))
            splits_per_group[sg] = sg_splits
            logger.warning(
                f"Subgroup {sg} has only {n} GUIDs (< {n_splits} folds); "
                f"using leave-one-out cycling"
            )

    if test_mode == "holdout":
        # KFold directly gives 90 % train / 10 % val — no inner split
        folds: Dict[str, Dict] = {}
        for fold_idx in range(n_splits):
            fold_name = f"fold_{fold_idx + 1}"
            fold_data: Dict[str, Dict[str, List[str]]] = {
                "train": {}, "val": {},
            }
            for sg, splits in splits_per_group.items():
                train_idx, val_idx = splits[fold_idx]
                fold_data["train"][sg] = [
                    active_groups[sg][i] for i in train_idx
                ]
                fold_data["val"][sg] = [
                    active_groups[sg][i] for i in val_idx
                ]
            folds[fold_name] = fold_data

        return {
            "test_mode": "holdout",
            "folds": folds,
            "test": test_data,
        }

    else:  # augmented
        folds = {}
        for fold_idx in range(n_splits):
            fold_name = f"fold_{fold_idx + 1}"
            fold_data = {"train": {}, "val": {}, "test": {}}

            for sg, splits in splits_per_group.items():
                train_val_idx, test_idx = splits[fold_idx]
                core_test = [active_groups[sg][i] for i in test_idx]

                # Guard: inner split needs >= 2 samples in train_val
                if len(train_val_idx) >= 2:
                    # Stratify inner split by duration bins when feasible
                    tv_paths = [
                        active_groups[sg][i] for i in train_val_idx
                    ]
                    tv_bins = _compute_duration_bins(tv_paths, tlo_map)
                    tv_bin_counts = np.bincount(tv_bins)
                    try:
                        if tv_bin_counts[tv_bin_counts > 0].min() >= 2:
                            train_idx, val_idx = train_test_split(
                                train_val_idx,
                                test_size=val_ratio,
                                shuffle=True,
                                random_state=random_state,
                                stratify=tv_bins,
                            )
                        else:
                            raise ValueError("bin too small")
                    except ValueError:
                        train_idx, val_idx = train_test_split(
                            train_val_idx,
                            test_size=val_ratio,
                            shuffle=True,
                            random_state=random_state,
                        )
                else:
                    train_idx = train_val_idx
                    val_idx = np.array([], dtype=int)

                fold_data["train"][sg] = [
                    active_groups[sg][i] for i in train_idx
                ]
                fold_data["val"][sg] = [
                    active_groups[sg][i] for i in val_idx
                ]
                fold_data["test"][sg] = core_test

            # Append test augmentation GUIDs (always in test, never in
            # train/val)
            for sg, aug_paths in test_data.items():
                if sg in fold_data["test"]:
                    fold_data["test"][sg].extend(aug_paths)
                else:
                    fold_data["test"][sg] = list(aug_paths)

            folds[fold_name] = fold_data

        return {
            "test_mode": "augmented",
            "folds": folds,
            "test_augmentation": test_data,
        }


# ============================================================================
# Step 4: HDF5 dataset creation from records list
# ============================================================================
def _transform_causal_record(
    torch_bank: CausalTorchBank,
    fhr: np.ndarray,
    up: np.ndarray,
    target_pairs: np.ndarray,
    source_pairs: np.ndarray,
    channel_plan: Dict[str, CausalChannelPlan],
    scatter_batch_size: int,
    leg_alignment: str = LEG_ALIGNMENT_MODES[0],
    phase_operator: str = PHASE_OPERATOR_LEGACY,
) -> Tuple[List[Optional[Dict[str, np.ndarray]]], Dict[int, str]]:
    """Transform one record's segments causally, in batches, isolating any that fail.

    The whole causal chain is a single forward call, so where the two-sided path runs four passes
    and explodes each into four per-segment dicts, this is one call and a slice.

    A ``RuntimeError`` from the transform is an out-of-memory guard: it is a property of the batch,
    not of any one segment, so the batch is retried a segment at a time and only a segment that
    fails **alone** is given up on. Storing a retried segment beside its peers is only sound
    because the chain is batch-invariant — every operation in it is elementwise or an FFT along
    time — which is why that invariance is asserted rather than assumed.

    Args:
        torch_bank: The realised causal bank, already on the build device.
        fhr: Raw fetal heart rate for the record's kept segments, ``(n_valid, len_signal)``.
        up: Raw uterine pressure, same shape.
        target_pairs: ``(n, 2)`` phase pairs for ``fhr_ph``, in stored channel order.
        source_pairs: ``(n, 2)`` phase pairs for ``up_ph``.
        channel_plan: The stored plan; the transform gathers its channels.
        scatter_batch_size: Segments per forward pass.
        leg_alignment: The phase-harmonic leg alignment the two phase blocks are built with. It
            must be the one recorded on the file, which is why both come from the same masks.
        phase_operator: The phase-harmonic operator version, from the same masks for the same
            reason.

    Returns:
        ``(blocks, failures)``: one ``{block: (C, T)}`` dict per segment — ``None`` where the
        segment failed — and ``{segment_index: error message}`` for those that did.
    """
    n_valid = int(fhr.shape[0])
    blocks: List[Optional[Dict[str, np.ndarray]]] = [None] * n_valid
    failures: Dict[int, str] = {}

    def _run(start: int, stop: int) -> Dict[str, np.ndarray]:
        return transform_batch_numpy(
            torch_bank, fhr[start:stop], up[start:stop], target_pairs, source_pairs,
            plan=channel_plan, leg_alignment=leg_alignment, phase_operator=phase_operator,
        )

    for batch_start in range(0, n_valid, scatter_batch_size):
        batch_end = min(batch_start + scatter_batch_size, n_valid)
        try:
            batched = _run(batch_start, batch_end)
            for local_j, global_j in enumerate(range(batch_start, batch_end)):
                blocks[global_j] = {
                    name: batched[name][local_j] for name in CAUSAL_BLOCKS
                }
        except RuntimeError:
            for global_j in range(batch_start, batch_end):
                try:
                    alone = _run(global_j, global_j + 1)
                    blocks[global_j] = {name: alone[name][0] for name in CAUSAL_BLOCKS}
                except RuntimeError as segment_error:
                    failures[global_j] = str(segment_error)
    return blocks, failures


def create_hdf5_dataset_from_records_list(
    hdf5_path: str,
    records_list: List[str],
    cs_label: bool,
    bg_label: bool,
    pre_defined_target: int,
    precomputed_masks: Dict[str, Any],
    labor_onset_map: Dict[str, float],
    second_stage_map: Dict[str, float],
    base_block_size: int = BASE_BLOCK_SIZE,
    overlap_percentage: float = OVERLAP_PERCENTAGE,
    device: Optional[torch.device] = None,
    run_guid_analysis: bool = False,
    scatter_batch_size: int = 16,
    verbose: bool = True,
    transform: str = TWO_SIDED,
) -> List[str]:
    """Process a list of .mat files and write segments to an HDF5 file.

    Runs the full MIMO + sanitize + dedup + quality + post-delivery-skip +
    scattering v3 pipeline for each record, then batch-writes valid segments.

    Args:
        hdf5_path: Output HDF5 file (must already be created via
            ``create_initial_hdf5``).
        records_list: List of .mat file paths.
        cs_label: Caesarean section flag for all records.
        bg_label: Blood gas flag for all records.
        pre_defined_target: Class target (1=HEALTHY, 2=ACIDOSIS, 3=HIE).
        precomputed_masks: Dict from ``compute_scattering_masks``.
        labor_onset_map: Normalized GUID -> TLO in seconds.
        second_stage_map: Normalized GUID -> second stage in seconds.
        base_block_size: Base block size for MIMO.
        overlap_percentage: Overlap fraction.
        device: Torch device for scattering.
        run_guid_analysis: Collect per-GUID tracking data.
        scatter_batch_size: Scattering batch size.
        verbose: Verbosity flag.
        transform: ``'two_sided'`` or ``'causal'``; must match the variant the
            file was created for and the masks were computed for.

    With ``precomputed_masks["signal_quality"]`` (:func:`attach_signal_quality`) the record is
    read with the MIMO fill off, and the sanitising is replaced: the segment gates read the
    pre-fill signals (a flat run that the fill wrote no longer drops a segment), each kept
    segment is coded and bridged (:func:`_clean_record`), the transform reads the bridged
    signals, and ``fhr``/``up`` store them. The prescreen does not change.

    Returns:
        List of record paths that errored.

    Raises:
        ValueError: On an unknown *transform*, or if it disagrees with the one
            the masks were computed for.
    """
    validate_transform(transform)
    if precomputed_masks.get("transform", TWO_SIDED) != transform:
        raise ValueError(
            f"transform={transform!r} but the masks were computed for "
            f"{precomputed_masks.get('transform', TWO_SIDED)!r}; the causal variant needs its "
            f"channel plan, which only compute_scattering_masks(transform='causal') builds"
        )
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scattering_T = 16
    signal_length = int(base_block_size * 1.5)
    causal = transform == CAUSAL

    if causal:
        # No KymatioPhaseScattering1D on this path: the causal chain is a different filter bank,
        # and building the two-sided one anyway would hold a second bank's worth of device memory
        # for the whole build. The channel plan gathers the surviving channels inside the
        # transform, so the blocks come back at their stored widths.
        channel_plan = precomputed_masks["channel_plan"]
        torch_bank = CausalTorchBank(
            precomputed_masks["causal_bank"], device, n_signal=signal_length
        )
        # From the PhaseChannelSelection the sel_* provenance is written from, never from a second
        # selector: channel c of the data and channel c of the provenance are then the same channel
        # by construction rather than by two implementations agreeing.
        target_pairs = _selection_pairs(precomputed_masks["fhr_ph_selection"])
        source_pairs = _selection_pairs(precomputed_masks["up_ph_selection"])
        # From the masks, like the plan and the pairs: the coefficients written into a file and
        # the root attribute that says how they were built then cannot disagree.
        leg_alignment = precomputed_masks.get(
            "causal_leg_alignment", LEG_ALIGNMENT_MODES[0]
        )
        phase_operator = precomputed_masks.get("causal_phase_operator", PHASE_OPERATOR_LEGACY)
        # No pair-axis check: this path indexes responses by pair *index* rather than masking a
        # pair axis, so there is no mask length that could disagree with a transform.
        _validate_geometry(hdf5_path, resolve_channel_layout(precomputed_masks))
    else:
        # Q must match the bank the masks were built against in
        # compute_scattering_masks; the pair-axis check below enforces that, but
        # sharing the constant keeps the two from drifting in the first place.
        st_model = KymatioPhaseScattering1D(
            J=11, Q=SCATTERING_Q, T=scattering_T, shape=signal_length,
            device=device, tukey_alpha=None, max_order=1,
        )

        phase_mask = precomputed_masks["fhr_ph_selection"].mask.to(device)
        cross_mask = precomputed_masks["cross_mask"].to(device)
        up_phase_mask = precomputed_masks["up_ph_selection"].mask.to(device)

        _validate_geometry(
            hdf5_path,
            resolve_channel_layout(precomputed_masks),
            pair_masks={
                "fhr_ph": phase_mask, "fhr_up_ph": cross_mask, "up_ph": up_phase_mask,
            },
            n_pairs=len(st_model.i_idx),
        )

    # The quality step, if the masks carry it; both directions are checked against the file.
    quality = precomputed_masks.get("signal_quality")
    _validate_quality_fields(hdf5_path, precomputed_masks)
    rho_banks: Dict[str, Any] = {}
    if quality is not None:
        rho_banks = {
            block: sq.ContaminationBank(quality["kernels"][block], signal_length, QUALITY_DECIMATION)
            for block in CAUSAL_BLOCKS
        }

    errors_list: List[str] = []
    guid_tracking: Optional[Dict[str, GuidTrackingEntry]] = (
        {} if run_guid_analysis else None
    )

    for record in tqdm(records_list, desc=os.path.basename(hdf5_path)):
        try:
            default_ti = (
                (pre_defined_target - 1)
                if pre_defined_target is not None
                else None
            )
            mimo_adaptor = EarlyMaestraMimoAdaptor(
                do_transpose=True,
                process_targets=True,
                n_aux_labels=None,
                signal_indices=range(0, 2),
                n_input_chan=2,
                labels=["HIE", "ACIDOSIS", "HEALTHY"],
                # Same build-time shift as the prescreen adaptor; the stored timeline it produces
                # is canonical and is never undone downstream.
                up_shift_secs=-20,
                default_target_index=default_ti,
            )
            # The quality step needs the signals before the MIMO fill; without it the read is
            # unchanged.
            with mimo_fill(quality is None):
                if verbose:
                    mimo_adaptor.read_single_input(
                        record, out_dec_factor=16, out_dec_factor_offset=0,
                        target_is_onehot=True, dtype=np.float32,
                    )
                    mimo_prepared, _ = mimo_adaptor.mimo.prepare_data(
                        batch_size=1, do_evaluate=True, align_left=True,
                        do_split=True, do_pad=True, do_reflect=True,
                        base_length=base_block_size, do_equalize=True,
                        do_merge=True,
                        min_domain_start=[MIN_DOMAIN_START_DATASET, MIN_DOMAIN_START_DATASET],
                        max_domain_start=[np.inf, np.inf],
                        overlap_percentage=overlap_percentage,
                    )
                else:
                    with suppress_stdout_stderr():
                        mimo_adaptor.read_single_input(
                            record, out_dec_factor=16, out_dec_factor_offset=0,
                            target_is_onehot=True, dtype=np.float32,
                        )
                        mimo_prepared, _ = mimo_adaptor.mimo.prepare_data(
                            batch_size=1, do_evaluate=True, align_left=True,
                            do_split=True, do_pad=True, do_reflect=True,
                            base_length=base_block_size, do_equalize=True,
                            do_merge=True,
                            min_domain_start=[MIN_DOMAIN_START_DATASET, MIN_DOMAIN_START_DATASET],
                            max_domain_start=[np.inf, np.inf],
                            overlap_percentage=overlap_percentage,
                        )

            fhr = mimo_prepared.block_input[:, :, 1].copy()
            up = mimo_prepared.block_input[:, :, 0].copy()
            domain_starts = list(mimo_prepared.domain_start)
            sample_weights = mimo_prepared.sample_weights

            if quality is None:
                fhr, up = _sanitize_signals(fhr, up)
            else:
                # Pre-fill: the gates below read these, and _clean_record replaces the sanitising.
                # A non-finite sample is a gap, like a 0.
                fhr = np.nan_to_num(np.asarray(fhr, dtype=np.float64), nan=0.0, posinf=0.0,
                                    neginf=0.0)
                up = np.nan_to_num(np.asarray(up, dtype=np.float64), nan=0.0, posinf=0.0,
                                   neginf=0.0)

            guid_key = os.path.splitext(os.path.basename(record))[0]
            normalized_key = _normalize_guid(guid_key)
            labor_onset_sec = labor_onset_map.get(normalized_key, float("nan"))
            ss_sec = second_stage_map.get(normalized_key, float("nan"))

            if guid_tracking is not None:
                guid_tracking[guid_key] = GuidTrackingEntry(
                    all_domain_starts=[float(ds) for ds in domain_starts],
                )

            # Dedup
            keep_idx, removed_idx, _ = deduplicate_segments(
                domain_starts, sample_weights
            )
            if removed_idx:
                if guid_tracking is not None:
                    guid_tracking[guid_key].skipped_duplicate.extend(
                        float(domain_starts[i]) for i in removed_idx
                    )
                fhr = fhr[keep_idx]
                up = up[keep_idx]
                sample_weights = sample_weights[keep_idx]
                domain_starts = [domain_starts[i] for i in keep_idx]

            # Quality filter
            valid_indices: List[int] = []
            for i in range(fhr.shape[0]):
                if np.mean(sample_weights[i, :]) < WEIGHT_THRESHOLD:
                    if guid_tracking is not None:
                        guid_tracking[guid_key].skipped_low_weight.append(
                            float(domain_starts[i])
                        )
                    continue
                fhr_flat = find_flat_regions(fhr[i, :], tolerance=FLAT_TOLERANCE)
                up_flat = find_flat_regions(up[i, :], tolerance=FLAT_TOLERANCE)
                fhr_lens = [end - start + 1 for start, end in fhr_flat]
                up_lens = [end - start + 1 for start, end in up_flat]
                max_flat_fhr = max(fhr_lens, default=0)
                max_flat_up = max(up_lens, default=0)
                total_flat_fhr = sum(l for l in fhr_lens if l >= 240)
                if (
                    max_flat_fhr > 480
                    or max_flat_up > 1200
                    or total_flat_fhr > 1200
                ):
                    if guid_tracking is not None:
                        guid_tracking[guid_key].skipped_flat_region.append(
                            float(domain_starts[i])
                        )
                    continue
                # Skip post-delivery segments
                if domain_starts[i] >= 0:
                    if guid_tracking is not None:
                        guid_tracking[guid_key].skipped_post_delivery.append(
                            float(domain_starts[i])
                        )
                    continue
                valid_indices.append(i)

            if not valid_indices:
                continue

            # Batched scattering
            valid_fhr = fhr[valid_indices]
            valid_up = up[valid_indices]
            n_valid = len(valid_indices)
            quality_fields: Dict[str, np.ndarray] = {}
            if quality is not None:
                valid_fhr, valid_up, quality_fields = _clean_record(
                    record, valid_fhr, valid_up, sample_weights[valid_indices],
                    [domain_starts[i] for i in valid_indices], quality, rho_banks, ss_sec,
                )
            scatter_failed: set = set()
            causal_blocks: List[Optional[Dict[str, np.ndarray]]] = []

            st_phase_list = [None] * n_valid
            st_cross_list = [None] * n_valid
            st_up_phase_list = [None] * n_valid
            st_up_scatter_list = [None] * n_valid

            if causal:
                causal_blocks, causal_failures = _transform_causal_record(
                    torch_bank, valid_fhr, valid_up, target_pairs, source_pairs,
                    channel_plan, scatter_batch_size, leg_alignment, phase_operator,
                )
                for seg_j, message in causal_failures.items():
                    orig_idx = valid_indices[seg_j]
                    logger.error(
                        f"{guid_key} seg {orig_idx} "
                        f"(epoch={domain_starts[orig_idx]}): "
                        f"scattering failed: {message}"
                    )
                    scatter_failed.add(seg_j)
                    if guid_tracking is not None:
                        guid_tracking[guid_key].skipped_scatter_failed.append(
                            float(domain_starts[orig_idx])
                        )
            else:
                st_input = torch.from_numpy(
                    np.stack([valid_fhr, valid_up], axis=1)
                ).float().to(device)

                for batch_start in range(0, n_valid, scatter_batch_size):
                    batch_end = min(batch_start + scatter_batch_size, n_valid)
                    batch = st_input[batch_start:batch_end]
                    try:
                        bp = st_model(
                            x=batch, compute_phase=True,
                            compute_cross_phase=False,
                            scattering_channel=0, phase_channels=[0],
                        )
                        bc = st_model(
                            x=batch, compute_phase=False,
                            compute_cross_phase=True,
                            scattering_channel=0, phase_channels=[0, 1],
                        )
                        bup = st_model(
                            x=batch, compute_phase=True,
                            compute_cross_phase=False,
                            scattering_channel=0, phase_channels=[1],
                        )
                        bus = st_model(
                            x=batch, compute_phase=False,
                            compute_cross_phase=False,
                            scattering_channel=1,
                        )
                        bs = batch.shape[0]
                        for lj in range(bs):
                            gj = batch_start + lj
                            st_phase_list[gj] = {
                                k: (v[lj:lj+1] if isinstance(v, torch.Tensor) and v.shape[0] == bs else v)
                                for k, v in bp.items()
                            }
                            st_cross_list[gj] = {
                                k: (v[lj:lj+1] if isinstance(v, torch.Tensor) and v.shape[0] == bs else v)
                                for k, v in bc.items()
                            }
                            st_up_phase_list[gj] = {
                                k: (v[lj:lj+1] if isinstance(v, torch.Tensor) and v.shape[0] == bs else v)
                                for k, v in bup.items()
                            }
                            st_up_scatter_list[gj] = {
                                k: (v[lj:lj+1] if isinstance(v, torch.Tensor) and v.shape[0] == bs else v)
                                for k, v in bus.items()
                            }
                    except RuntimeError:
                        for lj in range(batch.shape[0]):
                            gj = batch_start + lj
                            seg = st_input[gj:gj+1]
                            try:
                                sp = st_model(x=seg, compute_phase=True, compute_cross_phase=False, scattering_channel=0, phase_channels=[0])
                                sc = st_model(x=seg, compute_phase=False, compute_cross_phase=True, scattering_channel=0, phase_channels=[0, 1])
                                su = st_model(x=seg, compute_phase=True, compute_cross_phase=False, scattering_channel=0, phase_channels=[1])
                                sus = st_model(x=seg, compute_phase=False, compute_cross_phase=False, scattering_channel=1)
                                st_phase_list[gj] = sp
                                st_cross_list[gj] = sc
                                st_up_phase_list[gj] = su
                                st_up_scatter_list[gj] = sus
                            except RuntimeError as seg_err:
                                orig_idx = valid_indices[gj]
                                logger.error(
                                    f"{guid_key} seg {orig_idx} "
                                    f"(epoch={domain_starts[orig_idx]}): "
                                    f"scattering failed: {seg_err}"
                                )
                                scatter_failed.add(gj)
                                if guid_tracking is not None:
                                    guid_tracking[guid_key].skipped_scatter_failed.append(
                                        float(domain_starts[orig_idx])
                                    )

            # Collect valid scattered segments
            b_fhr, b_up = [], []
            b_fhr_st, b_fhr_ph, b_fhr_up_ph = [], [], []
            b_up_st, b_up_ph = [], []
            b_target, b_weight = [], []
            b_guid, b_epoch = [], []
            b_cs, b_bg, b_tlo, b_ss = [], [], [], []
            b_quality: Dict[str, list] = {name: [] for name in quality_fields}

            record_name = os.path.splitext(os.path.basename(record))[0]

            for seg_j in range(n_valid):
                if seg_j in scatter_failed:
                    continue
                orig_idx = valid_indices[seg_j]

                # Both variants end here holding the same thing: one ``(C, T)`` numpy array per
                # stored block, already at its stored width. The causal path has no cross-phase
                # entry at all, which is what keeps ``b_fhr_up_ph`` empty and the append guard
                # below meaningful.
                if causal:
                    coefficients = causal_blocks[seg_j]
                else:
                    fhr_pass = st_phase_list[seg_j]
                    reduced = {
                        "fhr_st": fhr_pass["scattering"][0],
                        "fhr_ph": fhr_pass["phase_corr"][0][phase_mask, :],
                        # fhr_up_ph now carries ONLY the cross-channel phase
                        # coefficients. UP self-phase harmonics live in up_ph as a
                        # first-class field with their own per-channel asinh stats.
                        "fhr_up_ph": st_cross_list[seg_j]["cross_phase_corr"][0][cross_mask, :],
                        "up_st": st_up_scatter_list[seg_j]["scattering"][0],
                        "up_ph": st_up_phase_list[seg_j]["phase_corr"][0][up_phase_mask, :],
                    }
                    coefficients = {
                        name: value.detach().cpu().numpy() for name, value in reduced.items()
                    }

                if guid_tracking is not None:
                    guid_tracking[guid_key].included_domain_starts.append(
                        float(domain_starts[orig_idx])
                    )

                tflo = float(domain_starts[orig_idx]) - labor_onset_sec
                tss = float(domain_starts[orig_idx]) - ss_sec

                # The signals the transform read: the bridged ones under the quality step.
                b_fhr.append(valid_fhr[seg_j])
                b_up.append(valid_up[seg_j])
                for name, values in quality_fields.items():
                    b_quality[name].append(values[seg_j])
                b_fhr_st.append(coefficients["fhr_st"])
                b_up_st.append(coefficients["up_st"])
                b_fhr_ph.append(coefficients["fhr_ph"])
                b_up_ph.append(coefficients["up_ph"])
                if not causal:
                    b_fhr_up_ph.append(coefficients["fhr_up_ph"])
                b_target.append(pre_defined_target * sample_weights[orig_idx, :])
                b_weight.append(sample_weights[orig_idx, :])
                b_guid.append(record_name)
                b_epoch.append(domain_starts[orig_idx])
                b_cs.append(cs_label)
                b_bg.append(bg_label)
                b_tlo.append(tflo)
                b_ss.append(tss)

            if b_fhr:
                append_samples_batch(
                    path=hdf5_path,
                    fhr_batch=np.stack(b_fhr),
                    up_batch=np.stack(b_up),
                    fhr_st_batch=np.stack(b_fhr_st),
                    fhr_ph_batch=np.stack(b_fhr_ph),
                    # Explicitly None rather than an empty stack: the append guard raises when a
                    # file has the dataset and the batch is missing, so this must say "this build
                    # does not produce it" rather than "there happened to be nothing to write".
                    fhr_up_ph_batch=None if causal else np.stack(b_fhr_up_ph),
                    target_batch=np.stack(b_target),
                    weight_batch=np.stack(b_weight),
                    guid_batch=b_guid,
                    epoch_batch=np.array(b_epoch, dtype=np.float32),
                    cs_label_batch=np.array(b_cs, dtype=np.uint8),
                    bg_label_batch=np.array(b_bg, dtype=np.uint8),
                    tlo_batch=np.array(b_tlo, dtype=np.float32),
                    second_stage_batch=np.array(b_ss, dtype=np.float32),
                    up_st_batch=np.stack(b_up_st),
                    up_ph_batch=np.stack(b_up_ph),
                    quality_batch=(
                        None if quality is None
                        else {name: np.stack(values) for name, values in b_quality.items()}
                    ),
                )

        except Exception as e:
            errors_list.append(record)
            logger.error(f"Failed processing {record}:\n{traceback.format_exc()}")
            if guid_tracking is not None:
                err_guid = os.path.splitext(os.path.basename(record))[0]
                guid_tracking[err_guid] = GuidTrackingEntry(
                    error=True, error_msg=str(e)
                )

    # GUID analysis
    if run_guid_analysis and hdf5_path and guid_tracking:
        try:
            from guid_analysis import run_guid_analysis as _run_analysis
            segment_dur = signal_length / 4
            _run_analysis(hdf5_path, guid_tracking, segment_duration_sec=segment_dur)
        except Exception as e:
            logger.error(f"GUID analysis failed: {e}")

    return errors_list


# ============================================================================
# Step 5: Main orchestrator
# ============================================================================
def _build_hdf5_for_partition(
    part_dir: str,
    subgroups: Dict[str, List[str]],
    masks: Dict[str, Any],
    labor_onset_map: Dict[str, float],
    second_stage_map: Dict[str, float],
    sequence_length: int,
    run_guid_analysis: bool,
    scatter_batch_size: int,
    verbose: bool,
    transform: str = TWO_SIDED,
    device: Optional[torch.device] = None,
    source_pickle_path: Optional[str] = None,
) -> None:
    """Build HDF5 files for one partition (train, val, or test).

    Args:
        part_dir: Output directory for this partition.
        subgroups: ``{subgroup_name: [record_paths]}``.
        masks: Scattering masks dict.
        labor_onset_map: GUID -> TLO seconds.
        second_stage_map: GUID -> second stage seconds.
        sequence_length: Sequence dimension length.
        run_guid_analysis: Whether to run GUID analysis.
        scatter_batch_size: Scattering batch size.
        verbose: Verbosity flag.
        transform: ``'two_sided'`` or ``'causal'``.
        device: Torch device for the transform; ``None`` lets the writer pick.
        source_pickle_path: The fold pickle this run resumed from, recorded in
            every shard it writes.
    """
    os.makedirs(part_dir, exist_ok=True)
    for sg, records in subgroups.items():
        if not records:
            continue
        target, cs, bg = SUBGROUP_META[sg]
        hdf5_file = os.path.join(part_dir, f"{sg}.hdf5")
        create_hdf5_for_masks(
            hdf5_file, masks, len_sequence=sequence_length,
            records_list=records, source_pickle_path=source_pickle_path,
        )
        create_hdf5_dataset_from_records_list(
            hdf5_path=hdf5_file,
            records_list=records,
            cs_label=cs,
            bg_label=bg,
            pre_defined_target=target,
            precomputed_masks=masks,
            labor_onset_map=labor_onset_map,
            second_stage_map=second_stage_map,
            base_block_size=BASE_BLOCK_SIZE,
            overlap_percentage=OVERLAP_PERCENTAGE,
            device=device,
            run_guid_analysis=run_guid_analysis,
            scatter_batch_size=scatter_batch_size,
            verbose=verbose,
            transform=transform,
        )


def run_selection_steps(
    records_base_path: str,
    output_base_path: str,
    tlo_csv_path: str,
    test_mode: str = "augmented",
    verbose: bool = True,
    num_workers: Optional[int] = None,
    screening_csv_path: Optional[str] = None,
    bg_cls_fraction: float = HEALTHY_BG_CLS_FRACTION,
    no_bg_cls_fraction: Optional[float] = HEALTHY_NO_BG_CLS_FRACTION,
    healthy_eligibility: str = HEALTHY_ELIGIBILITY,
) -> Tuple[Dict[str, Any], Dict[str, List[str]]]:
    """Steps 1-3: prescreen, select the classification GUIDs, and cut the folds.

    Writes into *output_base_path*: ``guid_screening_results.csv`` (only when step 1 runs),
    ``classification_guid_selection_summary.json`` and
    ``classification_dataset_records.pickle``. Writes no HDF5 file and needs no scattering
    masks.

    Args:
        records_base_path: Root dir with StudyGroup subfolders (step 1 only).
        output_base_path: Output directory.
        tlo_csv_path: CSV with the TLO and second-stage columns (step 1 only).
        test_mode: ``"augmented"`` or ``"holdout"``.
        verbose: Verbosity flag.
        num_workers: Parallel prescreening workers.
        screening_csv_path: Skip step 1 and load this screening CSV.
        bg_cls_fraction: See :func:`select_classification_guids`.
        no_bg_cls_fraction: See :func:`select_classification_guids`.
        healthy_eligibility: See :func:`select_classification_guids`.

    Returns:
        ``(cv_result, pretraining)``: the folds, as pickled, and ``{healthy subgroup: paths}``
        of the pretraining GUIDs.
    """
    # --- Step 1: Prescreening ---
    if screening_csv_path is not None:
        logger.info(f"Loading screening CSV: {screening_csv_path}")
        screening_df = pd.read_csv(screening_csv_path)
    else:
        screening_csv_out = os.path.join(output_base_path, "guid_screening_results.csv")
        screening_df = prescreen_all_guids(
            records_base_path, tlo_csv_path, screening_csv_out,
            verbose=verbose, num_workers=num_workers,
        )

    # --- Step 2: GUID selection ---
    selection_result = select_classification_guids(
        screening_df, test_mode=test_mode, verbose=verbose,
        bg_cls_fraction=bg_cls_fraction, no_bg_cls_fraction=no_bg_cls_fraction,
        healthy_eligibility=healthy_eligibility,
    )

    # Save selection summary
    summary_path = os.path.join(output_base_path, "classification_guid_selection_summary.json")
    summary: Dict[str, Any] = {"test_mode": test_mode, "stats": selection_result["stats"]}
    for pool_name in ["trainval", "test", "pretraining"]:
        summary[pool_name] = {
            sg: {"count": len(paths), "paths_sample": paths[:3]}
            for sg, paths in selection_result[pool_name].items()
        }
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    # --- Step 3: Fold creation ---
    cv_result = create_cv_splits(
        selection_result, n_splits=N_FOLDS, val_ratio=VAL_RATIO, random_state=RANDOM_STATE,
    )
    pickle_path = os.path.join(output_base_path, "classification_dataset_records.pickle")
    with open(pickle_path, "wb") as f:
        pickle.dump(cv_result, f, protocol=pickle.HIGHEST_PROTOCOL)
    logger.info(f"CV result saved to {pickle_path}")
    return cv_result, selection_result["pretraining"]


def create_new_pipeline(
    records_base_path: str,
    output_base_path: str,
    tlo_csv_path: str,
    test_mode: str = "augmented",
    verbose: bool = True,
    scatter_batch_size: int = 16,
    num_workers: Optional[int] = None,
    screening_csv_path: Optional[str] = None,
    classification_pickle_path: Optional[str] = None,
    transform: str = TWO_SIDED,
    leg_alignment: str = LEG_ALIGNMENT_MODES[0],
    device: Optional[str] = None,
    phase_operator: str = PHASE_OPERATOR_LEGACY,
    signal_quality: bool = False,
    quality_valid_boxes: bool = False,
    bg_cls_fraction: float = HEALTHY_BG_CLS_FRACTION,
    no_bg_cls_fraction: Optional[float] = HEALTHY_NO_BG_CLS_FRACTION,
    selection_only: bool = False,
    healthy_eligibility: str = HEALTHY_ELIGIBILITY,
):
    """Run the complete new dataset creation pipeline.

    Steps:
        1. Prescreen all GUIDs for valid signal in last 6 hours.
        2. Select GUIDs for classification (a fraction of each healthy
           subgroup, population-proportional healthy test).
        3. Create 10-fold stratified CV splits (stratified by labour
           duration within each subgroup).
        4. Build pretraining (unsupervised) HDF5 datasets from every healthy
           GUID that classification does not use, all four healthy subgroups.
        5. Build classification k-fold HDF5 datasets.

    Steps 4 and 5 are independent: both consume only the masks, the CSV maps
    and the GUID lists that steps 1-3 (or the resumed pickle) already fixed,
    and neither reads what the other writes. The pretraining set is built
    first because it is what VAE pretraining needs, and the k-fold build is
    the far longer of the two -- an interrupted run then still leaves a
    complete unsupervised dataset behind.

    Args:
        records_base_path: Root dir with StudyGroup subfolders.
        output_base_path: Output directory for all generated files.
        tlo_csv_path: Path to complete CSV with TLO + second stage data.
        test_mode: ``"augmented"`` (test in each fold + augmentation,
            default) or ``"holdout"`` (fixed test set).
        verbose: If False, suppress all output except errors.
        scatter_batch_size: Scattering batch size.
        num_workers: Parallel prescreening workers.
        screening_csv_path: Skip Step 1, load this pre-computed CSV.
        classification_pickle_path: Skip Steps 1-3, load this pickle. Recorded
            in every shard this run writes, together with a digest of that
            shard's GUID set: a causal dataset is comparable to a two-sided one
            segment for segment only if both resumed from the same pickle, and
            afterwards those two attributes are the only evidence of it.
        transform: ``'two_sided'`` (the shipped kymatio bank) or ``'causal'``
            (the one-sided gammatone bank, narrower scattering blocks, no
            ``fhr_up_ph``). Written into every file as a root attribute.
        leg_alignment: Causal only. ``'none'`` multiplies a phase pair's two
            legs at one stored index, which is how every shard on disk was
            built; ``'envelope'`` puts them on one clock first. Written into
            every causal file as a root attribute, because it changes no width
            and no warm-up and is otherwise unrecoverable from the file. Write
            an aligned build to a **separate** output path: it is a new variant
            beside the existing one, not a replacement for it.
        device: Torch device for the transform, e.g. ``'cuda:3'`` to pin one
            GPU of eight. ``None`` keeps today's behaviour: the first CUDA
            device if one exists, else the CPU.
        phase_operator: Causal only. ``'ratio_power_v0'`` is the operator
            every shard on disk was built with (fractional $2^{3/2}$ family
            included, branch discontinuity included); ``'integer_harmonic_v1'``
            is the corrected integer-harmonic operator, which narrows the
            phase blocks to 44/10 and stores each pair's integer index.
            Written into every causal file as ``causal_phase_operator``. Write
            an integer build to a **separate** output path with its own
            statistics: its channel axis is a different one.
        signal_quality: Causal only. Read the records with the MIMO fill off, code and bridge
            every kept segment, and store the quality datasets beside the coefficients (see
            :func:`attach_signal_quality`). ``fhr``/``up`` then hold the bridged signals, so
            write such a build to a **separate** output path with its own statistics.
        quality_valid_boxes: Only with *signal_quality*. Keep a UA box that returns to the rest
            as valid data (:func:`quality_config`). The stored UA fields differ from a build
            without it, so it needs its **own** output path too.
        bg_cls_fraction: Step 2: fraction of each eligible healthy BG subgroup in the
            classification pool. Ignored when resuming from a pickle.
        no_bg_cls_fraction: Step 2: fraction of each eligible healthy no-BG subgroup in the
            classification pool; ``None`` fills only the train/val deficit. Ignored when
            resuming from a pickle. See :func:`select_classification_guids`.
        selection_only: Run steps 1-3 only (see :func:`run_selection_steps`) and stop: no
            masks, no HDF5 file. Needs ``classification_pickle_path=None``.
        healthy_eligibility: Step 2: ``'eligible_3h'`` or ``'eligible_2h'``, the screening
            column that makes a healthy GUID eligible for classification. Ignored when
            resuming from a pickle.

    Raises:
        ValueError: On an unknown *transform*, *leg_alignment* or
            *phase_operator*, *signal_quality* on a two-sided build, a fraction out of range,
            or *selection_only* with a pickle, before anything is created.
    """
    # First statements, before os.makedirs and before the CSV is read: a refusal that arrives
    # later leaves an output directory behind and reports a CSV problem instead of the real one.
    validate_transform(transform)
    validate_leg_alignment(leg_alignment)
    validate_phase_operator(phase_operator)
    validate_test_mode(test_mode)
    if signal_quality and transform != CAUSAL:
        raise ValueError("signal_quality=True needs transform='causal'")
    if quality_valid_boxes and not signal_quality:
        raise ValueError("quality_valid_boxes=True needs signal_quality=True")
    if not 0.0 < bg_cls_fraction <= 1.0:
        raise ValueError(f"bg_cls_fraction={bg_cls_fraction}; use a value in (0, 1]")
    if no_bg_cls_fraction is not None and not 0.0 <= no_bg_cls_fraction <= 1.0:
        raise ValueError(f"no_bg_cls_fraction={no_bg_cls_fraction}; use a value in [0, 1] or None")
    if healthy_eligibility not in ELIGIBILITY_COLUMNS:
        raise ValueError(f"healthy_eligibility={healthy_eligibility!r}; use one of "
                         f"{ELIGIBILITY_COLUMNS}")

    if selection_only and classification_pickle_path is not None:
        raise ValueError("selection_only=True runs steps 1-3, which classification_pickle_path "
                         "skips; set classification_pickle_path to None")
    existing = os.path.join(output_base_path, "classification_dataset_records.pickle")
    if selection_only and os.path.exists(existing):
        raise FileExistsError(f"{existing} exists; a selection-only run never replaces a fold "
                              f"pickle. Choose a NEW output_base_path.")

    setup_verbosity(verbose)
    os.makedirs(output_base_path, exist_ok=True)
    if selection_only:
        # Before the masks and the TLO maps: a selection-only run needs neither.
        run_selection_steps(
            records_base_path, output_base_path, tlo_csv_path, test_mode=test_mode,
            verbose=verbose, num_workers=num_workers, screening_csv_path=screening_csv_path,
            bg_cls_fraction=bg_cls_fraction, no_bg_cls_fraction=no_bg_cls_fraction,
            healthy_eligibility=healthy_eligibility,
        )
        logger.info("selection_only: steps 1-3 done, no HDF5 file written.")
        return
    torch_device = None if device is None else torch.device(device)

    # Load CSV metadata (needed for HDF5 creation in all paths)
    labor_onset_map, second_stage_map = load_csv_metadata(tlo_csv_path, verbose)

    # Compute scattering masks once
    logger.info("Computing scattering masks (v3)...")
    masks = compute_scattering_masks(
        SIGNAL_LENGTH, scattering_T=16, device=torch_device, transform=transform,
        leg_alignment=leg_alignment, phase_operator=phase_operator,
    )
    if signal_quality:
        attach_signal_quality(masks, quality_config(quality_valid_boxes))
        logger.info(
            f"Signal quality: rules version {sq.QUALITY_VERSION}, look-ahead "
            f"{masks['signal_quality']['config'].lookahead_s:g} s, valid boxes "
            f"{'on' if quality_valid_boxes else 'off'}. The MIMO fill is off, and fhr/up store "
            f"the bridged signals."
        )
    # Log the resolved layout and the active selection parameters: this is the
    # operator's confirmation that the intended variant is running, and it
    # surfaces c_y / c_u so a stale model config is caught before the run ends.
    # Every number is derived, so a geometry change moves the log rather than
    # leaving a stale literal in it.
    for line in format_layout(describe_layout(masks, torch_device)):
        logger.info(line)
    logger.info(
        f"Phase selection: operator={phase_operator}, "
        f"k_steps={phase_k_steps_for(phase_operator)}, "
        f"fhr_band={FHR_PHASE_BAND_HZ} Hz, up_band={UP_PHASE_BAND_HZ} Hz"
    )

    sequence_length = SIGNAL_LENGTH // 16

    # Shared kwargs for _build_hdf5_for_partition
    hdf5_kw = dict(
        masks=masks,
        labor_onset_map=labor_onset_map,
        second_stage_map=second_stage_map,
        sequence_length=sequence_length,
        scatter_batch_size=scatter_batch_size,
        verbose=verbose,
        transform=transform,
        device=torch_device,
        source_pickle_path=classification_pickle_path,
    )

    # ------------------------------------------------------------------
    # Resolve starting point based on skip flags
    # ------------------------------------------------------------------
    if classification_pickle_path is not None:
        # Skip Steps 1-3: load pre-computed CV result
        logger.info(
            f"Loading pre-computed CV result from: "
            f"{classification_pickle_path}"
        )
        with open(classification_pickle_path, "rb") as f:
            cv_result = pickle.load(f)

        # Backward compatibility: old pickle is a flat dict of folds
        if "test_mode" not in cv_result:
            logger.warning(
                "Legacy pickle format detected — treating as augmented mode"
            )
            cv_result = {
                "test_mode": "augmented",
                "folds": cv_result,
                "test_augmentation": {},
            }

        logger.info(
            f"Loaded {len(cv_result['folds'])} folds "
            f"(mode={cv_result['test_mode']})"
        )

        # Pretraining takes every healthy file of the four healthy folders that classification
        # does not use (union across all folds, partitions and the test dict). No screening is
        # at hand here, so the per-segment quality filter of the transform is the only filter.
        cls_paths: set = set()
        for fold_data in cv_result["folds"].values():
            for part in fold_data.values():
                for paths in part.values():
                    cls_paths.update(paths)
        test_dict = cv_result.get("test", cv_result.get("test_augmentation", {}))
        for paths in test_dict.values():
            cls_paths.update(paths)
        pretraining = {
            sg: [f for f in _discover_mat_files(records_base_path, SUBGROUP_TO_FOLDER[sg])
                 if f not in cls_paths]
            for sg in HEALTHY_SUBGROUP_ORDER
        }

    else:
        cv_result, pretraining = run_selection_steps(
            records_base_path, output_base_path, tlo_csv_path, test_mode=test_mode,
            verbose=verbose, num_workers=num_workers, screening_csv_path=screening_csv_path,
            bg_cls_fraction=bg_cls_fraction, no_bg_cls_fraction=no_bg_cls_fraction,
            healthy_eligibility=healthy_eligibility,
        )

    # ------------------------------------------------------------------
    # Step 4: Pretraining (unsupervised) HDF5 creation
    # ------------------------------------------------------------------
    # Runs before the k-fold build, not after it. The GUID lists both steps consume are already
    # fixed above, so the order changes nothing either one writes -- it only decides which
    # dataset exists first, and the unsupervised one is both the smaller build and the one
    # pretraining waits on.
    pretrain_path = os.path.join(output_base_path, "pre_training_dataset")
    os.makedirs(pretrain_path, exist_ok=True)

    logger.info(
        "Pretraining leftovers: "
        + ", ".join(f"{sg}={len(pretraining[sg])}" for sg in HEALTHY_SUBGROUP_ORDER)
    )

    # The BG files keep their original names, so existing configs still find them.
    file_stem = {"healthy_bg_cs": "cs", "healthy_bg_no_cs": "no_cs",
                 "healthy_no_bg_cs": "no_bg_cs", "healthy_no_bg_no_cs": "no_bg_no_cs"}
    pretrain_splits = {}
    for sg in HEALTHY_SUBGROUP_ORDER:
        records = list(pretraining[sg])
        random.shuffle(records)
        n_train = int(len(records) * 0.9)
        pretrain_splits[sg] = {"train": records[:n_train], "test": records[n_train:]}
    pretrain_sets = [
        (f"{split}_dataset_{file_stem[sg]}.hdf5", pretrain_splits[sg][split],
         SUBGROUP_META[sg][1], SUBGROUP_META[sg][2])
        for sg in HEALTHY_SUBGROUP_ORDER
        for split in ("train", "test")
    ]

    # These eight bypass _build_hdf5_for_partition entirely, which is exactly why they go through
    # the same create_hdf5_for_masks: a variant threaded into the partition path alone would
    # produce a directory whose classification and pre-training files disagree.
    for fname, records, cs, bg in pretrain_sets:
        hdf5_file = os.path.join(pretrain_path, fname)
        logger.info(f"Creating {fname} ({len(records)} GUIDs)...")
        create_hdf5_for_masks(
            hdf5_file, masks, len_sequence=sequence_length,
            records_list=records, source_pickle_path=classification_pickle_path,
        )
        create_hdf5_dataset_from_records_list(
            hdf5_path=hdf5_file,
            records_list=records,
            cs_label=cs,
            bg_label=bg,
            pre_defined_target=1,  # all healthy
            precomputed_masks=masks,
            labor_onset_map=labor_onset_map,
            second_stage_map=second_stage_map,
            base_block_size=BASE_BLOCK_SIZE,
            overlap_percentage=OVERLAP_PERCENTAGE,
            device=torch_device,
            run_guid_analysis=False,
            scatter_batch_size=scatter_batch_size,
            verbose=verbose,
            transform=transform,
        )

    logger.info("Pretraining datasets complete.")

    # ------------------------------------------------------------------
    # Step 5: Classification (k-fold) HDF5 creation
    # ------------------------------------------------------------------
    actual_mode = cv_result["test_mode"]
    kfold_path = os.path.join(output_base_path, "k_fold_cross_validation_dataset")
    os.makedirs(kfold_path, exist_ok=True)

    if actual_mode == "holdout":
        # --- Build shared test HDF5 once ---
        test_dir = os.path.join(kfold_path, "test")
        test_data = cv_result["test"]
        logger.info(
            f"Creating shared test HDF5 "
            f"({sum(len(v) for v in test_data.values())} GUIDs)..."
        )
        _build_hdf5_for_partition(
            part_dir=test_dir,
            subgroups=test_data,
            run_guid_analysis=False,
            **hdf5_kw,
        )

        # --- Build fold train/val ---
        run_ga = True
        run_eda = True
        for fold_name, fold_data in cv_result["folds"].items():
            logger.info(f"Processing {fold_name}...")
            fold_dir = os.path.join(kfold_path, fold_name)
            for partition_name in ["train", "val"]:
                _build_hdf5_for_partition(
                    part_dir=os.path.join(fold_dir, partition_name),
                    subgroups=fold_data[partition_name],
                    run_guid_analysis=(run_ga and partition_name == "train"),
                    **hdf5_kw,
                )
            if run_eda:
                try:
                    from fold_eda_analysis import run_fold_eda
                    eda_dir = os.path.join(fold_dir, "fold_eda")
                    run_fold_eda(fold_dir, eda_dir, test_dir=test_dir)
                    logger.info(f"Fold EDA saved to {eda_dir}")
                except Exception as e:
                    logger.error(f"Fold EDA failed: {e}")
                run_eda = False
            run_ga = False

    else:  # augmented
        run_ga = True
        run_eda = True
        for fold_name, fold_data in cv_result["folds"].items():
            logger.info(f"Processing {fold_name}...")
            fold_dir = os.path.join(kfold_path, fold_name)
            for partition_name in ["train", "val", "test"]:
                _build_hdf5_for_partition(
                    part_dir=os.path.join(fold_dir, partition_name),
                    subgroups=fold_data[partition_name],
                    run_guid_analysis=(run_ga and partition_name == "train"),
                    **hdf5_kw,
                )
            if run_eda:
                try:
                    from fold_eda_analysis import run_fold_eda
                    eda_dir = os.path.join(fold_dir, "fold_eda")
                    run_fold_eda(fold_dir, eda_dir)
                    logger.info(f"Fold EDA saved to {eda_dir}")
                except Exception as e:
                    logger.error(f"Fold EDA failed: {e}")
                run_eda = False
            run_ga = False

    logger.info("Classification datasets complete.")
    logger.info("Pipeline finished.")


def _discover_mat_files(records_base_path: str, folder_name: str) -> List[str]:
    """List all .mat files in a StudyGroup subfolder.

    Args:
        records_base_path: Root dir with StudyGroup subfolders.
        folder_name: e.g. ``"HEALTHY_NO_ACIDOSIS_CS"``.

    Returns:
        Sorted list of full .mat file paths.
    """
    efm_dir = os.path.join(records_base_path, folder_name, "EFMOut")
    if not os.path.isdir(efm_dir):
        return []
    return sorted(
        os.path.join(efm_dir, f) for f in os.listdir(efm_dir) if f.endswith(".mat")
    )


# ============================================================================
# Entry point
# ============================================================================
def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    No argument is ``required`` and none carries a non-``None`` default, both deliberately. A
    ``required=True`` fires before :data:`RUN_ARGS` is ever consulted, which would make the Run
    button unusable whatever the dict said; and the merge treats any non-``None`` parsed value as
    having come from the command line, so an argparse default would make that key's ``RUN_ARGS``
    entry silently unreachable. The real defaults are applied in :func:`main`, after the merge.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(
        prog="python hdf5_dataset/new_pipeline/create_new_pipeline.py",
        description="Build the HDF5 classification and pretraining datasets from raw records.",
    )
    parser.add_argument("--records-base-path", dest="records_base_path",
                        help="Root directory holding the StudyGroup subfolders. Required.")
    parser.add_argument("--output-base-path", dest="output_base_path",
                        help="Output directory for every file this run writes. Required. Point a "
                             "causal or an aligned build at a SEPARATE directory: each is a new "
                             "variant beside the existing one, never a replacement for it.")
    parser.add_argument("--tlo-csv-path", dest="tlo_csv_path",
                        help="CSV with the labour-onset and second-stage columns. Required.")
    parser.add_argument("--test-mode", dest="test_mode", choices=("augmented", "holdout"),
                        help="Default: augmented.")
    parser.add_argument("--verbose", dest="verbose", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="Per-record progress output. Default: on.")
    parser.add_argument("--scatter-batch-size", dest="scatter_batch_size", type=int,
                        help="Segments per forward pass of the transform. Default: 128.")
    parser.add_argument("--num-workers", dest="num_workers", type=int,
                        help="Parallel prescreening workers. Default: min(cpu_count, 8).")
    parser.add_argument("--screening-csv-path", dest="screening_csv_path",
                        help="Skip step 1 and load this pre-computed screening CSV.")
    parser.add_argument("--classification-pickle-path", dest="classification_pickle_path",
                        help="Skip steps 1-3 and resume from this fold pickle. Recorded in every "
                             "shard written, with a digest of its GUID set: a causal build is "
                             "comparable to a two-sided one segment for segment only if both "
                             "resumed from the same pickle.")
    parser.add_argument("--transform", dest="transform", choices=TRANSFORMS,
                        help=f"Wavelet bank. Default: {TWO_SIDED}.")
    parser.add_argument("--leg-alignment", dest="leg_alignment", choices=LEG_ALIGNMENT_MODES,
                        help="Causal only: the phase-harmonic operator. 'none' multiplies a "
                             "pair's two legs at one stored index, as every shard on disk was "
                             "built; 'envelope' puts them on one clock first. Recorded as a root "
                             f"attribute. Default: {LEG_ALIGNMENT_MODES[0]}.")
    parser.add_argument("--device", dest="device",
                        help="Torch device for the transform, e.g. 'cuda:3' to pin one GPU of "
                             "eight. Default: the first CUDA device if one exists, else the CPU.")
    parser.add_argument("--phase-operator", dest="phase_operator", choices=PHASE_OPERATORS,
                        help="Causal only: the phase-harmonic operator version. "
                             f"'{PHASE_OPERATOR_LEGACY}' is every shard on disk (fractional "
                             f"2^(3/2) family, branch discontinuity); '{PHASE_OPERATOR_INTEGER}' "
                             "stores integer harmonics k in {2, 4} and applies them exactly "
                             f"(44/10 phase channels). Default: {PHASE_OPERATOR_LEGACY}.")
    parser.add_argument("--signal-quality", dest="signal_quality",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Causal only: read with the MIMO fill off, store the bridged signals "
                             "and the quality datasets. Default: off.")
    parser.add_argument("--quality-valid-boxes", dest="quality_valid_boxes",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Only with --signal-quality: keep a UA box that returns to the rest "
                             "as valid data. Needs its own output path. Default: off.")
    parser.add_argument("--bg-cls-fraction", dest="bg_cls_fraction", type=float,
                        help="Step 2: fraction of each eligible healthy BG subgroup in the "
                             f"classification pool. Default: {HEALTHY_BG_CLS_FRACTION}.")
    parser.add_argument("--no-bg-cls-fraction", dest="no_bg_cls_fraction", type=float,
                        help="Step 2: fraction of each eligible healthy no-BG subgroup in the "
                             "classification pool. Default: fill only the train/val deficit.")
    parser.add_argument("--selection-only", dest="selection_only",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Run steps 1-3 only: screening CSV, selection summary and fold "
                             "pickle; no HDF5 file. Default: off.")
    parser.add_argument("--healthy-eligibility", dest="healthy_eligibility",
                        choices=ELIGIBILITY_COLUMNS,
                        help="Step 2: the screening column that makes a healthy GUID eligible "
                             f"for classification. Default: {HEALTHY_ELIGIBILITY}.")
    return parser


def main(
    records_base_path: Optional[str] = None,
    output_base_path: Optional[str] = None,
    tlo_csv_path: Optional[str] = None,
    test_mode: Optional[str] = None,
    verbose: Optional[bool] = None,
    scatter_batch_size: Optional[int] = None,
    num_workers: Optional[int] = None,
    screening_csv_path: Optional[str] = None,
    classification_pickle_path: Optional[str] = None,
    transform: Optional[str] = None,
    leg_alignment: Optional[str] = None,
    device: Optional[str] = None,
    phase_operator: Optional[str] = None,
    signal_quality: Optional[bool] = None,
    quality_valid_boxes: Optional[bool] = None,
    bg_cls_fraction: Optional[float] = None,
    no_bg_cls_fraction: Optional[float] = None,
    selection_only: Optional[bool] = None,
    healthy_eligibility: Optional[str] = None,
) -> int:
    """Apply the defaults the parser is not allowed to carry, then run the build.

    A thin wrapper on :func:`create_new_pipeline`, which is not refactored: the builder's own
    signature keeps its defaults for every in-process caller, and this restates them only because
    the merge above must see ``None`` for "not supplied".

    Args:
        records_base_path: Root directory holding the StudyGroup subfolders.
        output_base_path: Output directory for this run.
        tlo_csv_path: CSV with the labour-onset and second-stage columns.
        test_mode: ``'augmented'`` or ``'holdout'``.
        verbose: Per-record progress output.
        scatter_batch_size: Segments per forward pass.
        num_workers: Parallel prescreening workers.
        screening_csv_path: Pre-computed screening CSV to resume from.
        classification_pickle_path: Fold pickle to resume from.
        transform: Wavelet bank.
        leg_alignment: Causal phase-harmonic leg alignment.
        device: Torch device for the transform.
        phase_operator: Causal phase-harmonic operator version.
        signal_quality: Causal only: the signal-quality step.
        quality_valid_boxes: Only with *signal_quality*: keep a UA box that returns to the rest
            as valid data.
        bg_cls_fraction: Fraction of each eligible healthy BG subgroup in the classification
            pool.
        no_bg_cls_fraction: Fraction of each eligible healthy no-BG subgroup in the
            classification pool; ``None`` fills only the train/val deficit.
        selection_only: Run steps 1-3 only; no HDF5 file.
        healthy_eligibility: ``'eligible_3h'`` or ``'eligible_2h'`` for healthy GUIDs.

    Returns:
        The process exit code.
    """
    create_new_pipeline(
        records_base_path=records_base_path,
        output_base_path=output_base_path,
        tlo_csv_path=tlo_csv_path,
        test_mode=test_mode or "augmented",
        # The builder's own default is True; the shipped operator invocation has always run quiet,
        # so the launch dict below carries False and this leaves that choice to it.
        verbose=True if verbose is None else verbose,
        scatter_batch_size=scatter_batch_size or 128,
        num_workers=num_workers,
        screening_csv_path=screening_csv_path,
        classification_pickle_path=classification_pickle_path,
        transform=transform or TWO_SIDED,
        leg_alignment=leg_alignment or LEG_ALIGNMENT_MODES[0],
        device=device,
        phase_operator=phase_operator or PHASE_OPERATOR_LEGACY,
        signal_quality=bool(signal_quality),
        quality_valid_boxes=bool(quality_valid_boxes),
        bg_cls_fraction=HEALTHY_BG_CLS_FRACTION if bg_cls_fraction is None else bg_cls_fraction,
        no_bg_cls_fraction=no_bg_cls_fraction,
        selection_only=bool(selection_only),
        healthy_eligibility=healthy_eligibility or HEALTHY_ELIGIBILITY,
    )
    return 0


def _cli(argv: Optional[List[str]] = None) -> int:
    """Merge the command line over the launch dict and run. Returns the process exit code.

    Args:
        argv: Command-line arguments; ``None`` reads ``sys.argv[1:]``.

    Returns:
        The process exit code.

    Raises:
        SystemExit: If a required path was supplied by neither route, with a message naming both.
    """
    values, sources = resolve_launch_args(build_parser(), RUN_ARGS, argv)
    refusal = missing_required(
        values, ("records_base_path", "output_base_path", "tlo_csv_path")
    )
    if refusal:
        raise SystemExit(refusal)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Logged, not merely resolved: a build runs for hours and the only durable record of what it
    # was asked for is what it said at the start.
    logger.info(
        "resolved arguments: "
        + ", ".join(f"{key}={values[key]!r} (from {sources[key]})" for key in sorted(values))
    )
    return main(**values)


#: **Edit the values below and press Run. There is no command line to type.**
#:
#: This dict is the whole operator surface of this file. Every key is used verbatim when the
#: corresponding flag is absent from the command line, so with no arguments at all the run is
#: exactly what is written here. (The parser above exists so the same build is also scriptable and
#: so a one-off can override a single value without editing the file; nothing requires using it.)
#:
#: Each line below states the value's **type or allowed values**, and what ``None`` falls back to.
#: The four enumerated keys are re-checked after the merge -- by :func:`validate_transform`,
#: :func:`validate_leg_alignment`, :func:`validate_phase_operator` and :func:`validate_test_mode`,
#: each of which names the valid values in its refusal. That re-check is not redundant: the parser's ``choices=`` guards the
#: command line only, and a value set here never passes through the parser.
#:
#: **Point each variant at its own ``output_base_path``.** Nothing here modifies an existing
#: dataset. A causal build narrows the scattering blocks to 36 channels, produces no
#: ``fhr_up_ph``, and gives every block its per-channel warm-up, group delay and novelty curve.
#: An **aligned** build additionally puts the two legs of every phase-harmonic pair on one clock:
#: it changes no width, no warm-up and no stored delay -- only the values inside ``fhr_ph`` and
#: ``up_ph`` -- so the root attribute is the only thing separating it from an unaligned one, and
#: the loader refuses a file list that mixes the two.
RUN_ARGS: Dict[str, Any] = {
    # =========================== FILL IN: the four paths ===========================
    # str -- root directory holding the StudyGroup subfolders. Required.
    "records_base_path": r"/data/deid/datafabric/fetal-heart-tracing/StudyGroup2022_v4/",

    # str -- output directory for every file this run writes. Required. Must be a NEW directory
    #        for a causal or aligned build, never an existing dataset's. This is the
    #        integer-operator build both CFS default.yaml files expect: after the build, replace
    #        their REPOINT_ME_causal_int placeholders (four shard paths + stat_path, and the k-fold
    #        test paths in eval/configs/eval_overrides.yaml) with this directory.
    "output_base_path": r"/data1/fetal-heart-tracing/HDF5_Datasets/new_pipeline_6h_causal_int",

    # str -- CSV carrying the labour-onset and second-stage columns. Required.
    "tlo_csv_path": r"/data/deid/datafabric/fetal-heart-tracing/processing/labor_onset/labor_onset_by_dataset.csv",

    # str | None -- the two-sided run's classification_dataset_records.pickle. Skips steps 1-3 and
    #        pins the SAME GUIDs, folds, partitions and segments, which is what makes this build
    #        comparable to that one segment for segment. None = run the full pipeline from
    #        scratch, producing a dataset comparable to nothing. The path below is the one the
    #        existing causal shards record in their source_pickle_path root attribute, so the
    #        integer build covers exactly the segments the legacy build did.
    "classification_pickle_path": r"/data1/fetal-heart-tracing/HDF5_Datasets/last_12_hours_new_up_channels_tlo/classification_dataset_records.pickle",

    # ============================= The variant to build =============================
    # "two_sided" | "causal"        (None -> "two_sided")    -- see TRANSFORMS
    #   "two_sided" : the shipped kymatio bank.
    #   "causal"    : the one-sided gammatone bank.
    "transform": "causal",

    # "none" | "envelope"           (None -> "none")         -- see LEG_ALIGNMENT_MODES
    #   Causal builds only; ignored when transform is "two_sided".
    #   "none"     : multiply a phase pair's two legs at one stored index, as every shard on disk
    #                was built.
    #   "envelope" : delay the faster leg onto the slower one's clock and de-rotate its carrier
    #                first. Recorded as the root attribute causal_leg_alignment.
    "leg_alignment": "envelope",

    # "ratio_power_v0" | "integer_harmonic_v1"   (None -> "ratio_power_v0")  -- see PHASE_OPERATORS
    #   Causal builds only; ignored when transform is "two_sided".
    #   "ratio_power_v0"      : the operator every shard on disk was built with. Its k = 6 family
    #                           (p = 2^(3/2)) is discontinuous across the principal-angle branch.
    #   "integer_harmonic_v1" : integer harmonics k in {2, 4} only, applied as integers and stored
    #                           per pair as sel_harmonic; 44 fhr_ph / 10 up_ph channels. Needs its
    #                           OWN output path and its own statistics file.
    #   Recorded as the root attribute causal_phase_operator.
    "phase_operator": "integer_harmonic_v1",

    # bool | None -- causal builds only: the signal-quality step.  (None -> False)
    #   True : read with the MIMO fill off; code, bridge and measure every kept segment; store the
    #          bridged signals in fhr/up and the quality datasets beside them. Recorded as the root
    #          attribute quality_version. Needs its OWN output path and statistics file.
    #   build_fold_datasets.py has the same switch for the minimization-fold build.
    "signal_quality": False,

    # bool | None -- only with signal_quality: the valid-box rule.  (None -> False)
    #   True : a UA run that the jump rules marked, that stands at least 10 units above the rest
    #          for 16-64 s and returns to it, stays in the signal as a valid BOX. Without it the
    #          run is invalid and the bridge draws a line through it. The stored up, up_st and
    #          up_ph differ from a build without it: use its OWN output path. Recorded as the
    #          root attribute quality_box_valid.
    "quality_valid_boxes": False,

    # ========================= Everything below has a default =========================
    # str | None -- torch device for the transform, e.g. "cuda:3" to pin one GPU of eight.
    #        (None -> the first CUDA device if one exists, else the CPU)
    "device": None,

    # "augmented" | "holdout"       (None -> "augmented")    -- see TEST_MODES
    #   "augmented" : a test partition in every fold, plus augmentation.
    #   "holdout"   : one fixed test set across all folds.
    "test_mode": None,

    # bool | None -- per-record progress output.  (None -> True)
    #        False is what the shipped operator invocation has always used.
    "verbose": False,

    # int | None -- segments per forward pass of the transform; memory against speed.
    #        (None -> 128)
    "scatter_batch_size": 128,

    # int | None -- parallel prescreening workers.  (None -> min(cpu_count, 8))
    "num_workers": None,

    # str | None -- a pre-computed guid_screening_results.csv to skip step 1 with.
    #        (None -> run step 1)
    "screening_csv_path": None,

    # bool | None -- run steps 1-3 only and stop: guid_screening_results.csv (only if step 1
    #        runs), classification_guid_selection_summary.json and
    #        classification_dataset_records.pickle. No masks, no HDF5 file. Needs
    #        classification_pickle_path=None and a NEW output_base_path.  (None -> False)
    #        This is the input of build_minimization_folds.py; build_fold_datasets.py then
    #        writes the HDF5 files.
    "selection_only": None,

    # ================== Step 2: the classification pool (fresh runs only) ==================
    # Both are ignored when classification_pickle_path is set: the pickle already fixes the
    # GUIDs. Set it to None (and screening_csv_path to the CSV) to run a new selection.
    # choose_selection_fractions.py prints the consequences of each pair of values.
    # The healthy test share of every healthy subgroup always equals its share of the eligible
    # healthy population; every eligible healthy GUID outside classification goes to
    # pretraining.
    # float | None -- fraction of each eligible healthy BG subgroup (CS and NoCS alike) in the
    #        pool, in (0, 1].  (None -> 0.10)
    "bg_cls_fraction": None,
    # float | None -- fraction of each eligible healthy no-BG subgroup in the pool, in [0, 1].
    #        Equal to bg_cls_fraction gives a train/val healthy mix equal to the population's.
    #        (None -> only enough no-BG GUIDs to give healthy = unhealthy in train/val)
    #        A fraction draws the no-BG GUIDs at random (population TLO rate); None keeps the
    #        old 75/25 TLO quota.
    "no_bg_cls_fraction": None,
    # "eligible_3h" | "eligible_2h" | None -- the screening column that makes a healthy GUID
    #        eligible for classification. Unhealthy GUIDs always use eligible_2h, so
    #        "eligible_2h" gives both classes the same signal rule. Pretraining keeps 3 h.
    #        (None -> "eligible_3h")
    "healthy_eligibility": None,
}


if __name__ == "__main__":
    sys.exit(_cli())
