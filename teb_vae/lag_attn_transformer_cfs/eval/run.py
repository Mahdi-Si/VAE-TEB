r"""The evaluation command line for this cell: a checkpoint in, ``summary.json`` out.

.. code-block:: bash

    python -m teb_vae.lag_attn_transformer_cfs.eval.run --checkpoint <path> [--output-dir <dir>]

**Every line of the pipeline behind this is the cfs cell's.**
:func:`teb_vae.lag_attn_cfs.eval.run.main` takes the model it is evaluating as a
:class:`~teb_vae.lag_attn_cfs.eval.binding.ModelBinding`, so what this module supplies is
:data:`~teb_vae.lag_attn_transformer_cfs.eval.binding.TRF_CFS_BINDING` and a ``prog=`` string. It is
not a thin wrapper for tidiness: the two cells exist to be compared -- that is what the cross-cell
table in ``verify.py`` is for -- and a second copy of the runner is how two things that must stay
comparable stop being comparable, because the first fix to an analysis lands on one side and the two
summaries quietly stop meaning the same thing.

What the cfs module's docstring says about a run therefore holds here verbatim: the resolved config
beside the checkpoint is the authority and this package's committed delta is merged over it, the
loader is forced single-process and fixed-seed shuffled, the forward is called densely at
``anchor_phase=0, anchor_stride=1`` regardless of the tiling the run trained at, the pass happens
once per run directory and writes durable tables, every analysis runs inside a failure-isolating
wrapper while preflight deliberately does not, and a checkpoint is not required for a re-run against
a finished directory.

The one thing this module owns is the **registry it names in its own help text**. ``--only`` and
``--skip`` interpolate the analyses *this* binding resolves to, which is why the parser is
enumerated here rather than borrowed: a borrowed parser would list the cfs cell's registry under
this cell's usage line, and the two are only identical because a test says so rather than because
one is the other.
"""
from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

#: Repository root: ``teb_vae/lag_attn_transformer_cfs/eval/run.py`` -> up four.
_REPO_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

# Launched as a script (an IDE's Run button) this file's own directory goes on sys.path instead
# of the repository root, and every absolute import below fails before __main__ is reached.
if not __package__ and _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from loguru import logger  # noqa: E402

from teb_vae.lag_attn_cfs.eval import run as shared_run  # noqa: E402
from teb_vae.lag_attn_transformer_cfs.eval.binding import TRF_CFS_BINDING  # noqa: E402

#: Re-exported so a caller of this entry point does not have to reach into the cfs cell for the
#: names its own output directory is described by.
RESULTS_DIRNAME = shared_run.RESULTS_DIRNAME
SUMMARY_FILENAME = shared_run.SUMMARY_FILENAME
STEPS_FILENAME = shared_run.STEPS_FILENAME
LOG_FILENAME = shared_run.LOG_FILENAME

#: Steps that always run and are **not** selectable. The cfs cell's, unchanged: the target channel
#: map describes the *data* -- the shards' own ``sel_*`` provenance and per-block causal attributes
#: -- so a model-specific addition here would be a category error.
UNSKIPPABLE_ANALYSES: Dict[str, Any] = shared_run.UNSKIPPABLE_ANALYSES


def analysis_registry() -> Dict[str, Any]:
    """Return this model's analyses: the shared registry, then this binding's own.

    Derived on every call rather than frozen at import, so the help text below, the selection
    ``main`` makes and the ``summary.json`` record all read one mapping -- and so an analysis
    registered on the binding appears in all three by being registered in one place.

    Returns:
        The merged registry, in run order.
    """
    return shared_run.merged_analysis_functions(TRF_CFS_BINDING)


#: Selectable analysis names, in run order. Derived, never a literal: a hand-written list is one
#: that goes stale silently the first time the shared registry gains an entry.
ANALYSES: Tuple[str, ...] = tuple(analysis_registry())


def main(*args: Any, **kwargs: Any) -> int:
    """Evaluate a conv-Transformer cfs checkpoint, or re-read a finished run of one.

    Delegates to :func:`teb_vae.lag_attn_cfs.eval.run.main` with this model's binding. Every
    argument is that function's; see its docstring for what each one shapes.

    Args:
        *args: Positional arguments for the shared runner: ``checkpoint``, ``output_dir``.
        **kwargs: Keyword arguments for the shared runner. ``binding`` is supplied here and may be
            overridden only by a caller that means to evaluate a different model through this
            entry point -- which the offline-re-run tests do, to prove no model is built.

    Returns:
        The process exit code: non-zero when any step failed. **Not** the sanity block's warning
        flag -- that asymmetry is why ``verify.py`` exists separately.
    """
    kwargs.setdefault("binding", TRF_CFS_BINDING)
    return shared_run.main(*args, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser: the cfs cell's flags, this package's name and registry.

    The flags are enumerated here rather than borrowed from the cfs parser because ``--only`` and
    ``--skip`` interpolate *this* model's registry into their help text, and a borrowed parser
    would name the other cell's.

    Returns:
        The parser. Every ``dest`` is also a valid :data:`RUN_ARGS` key.
    """
    parser = argparse.ArgumentParser(
        prog="python -m teb_vae.lag_attn_transformer_cfs.eval.run",
        description=f"Evaluate a trained {TRF_CFS_BINDING.model_cls.__name__} checkpoint.",
    )
    parser.add_argument(
        "--checkpoint", default=None,
        help="Path to the checkpoint to evaluate. Required unless --output-dir names a finished "
             "run whose tables the analyses can be re-run against.",
    )
    parser.add_argument(
        "--output-dir", dest="output_dir", default=None,
        help="Run directory. Default: a timestamped directory under out_dir_base/<tag>-eval.",
    )
    parser.add_argument(
        "--overrides", default=None,
        help="Evaluation override delta merged over the checkpoint's own resolved config. "
             "Default: this package's committed eval_overrides.yaml.",
    )
    parser.add_argument(
        "--device", default=None, help="Torch device. Default: cuda:0 when available, else cpu."
    )
    parser.add_argument(
        "--num-samples", dest="num_samples", type=int, default=None,
        help="Monte Carlo draws per anchor. Default: eval_config.num_mc_samples.",
    )
    parser.add_argument(
        "--max-batches", dest="max_batches", type=int, default=None,
        help="Stop after this many batches. For a smoke run only.",
    )
    # Derived from the registry rather than restated, so ``--help`` names exactly what is
    # registered today. An unskippable step is NOT valid for either flag: it always runs and is
    # not selectable, so naming it raises rather than being read as a typo.
    selectable = ", ".join(ANALYSES)
    parser.add_argument(
        "--only", default=None,
        help=f"Comma-separated analyses to run exclusively. Default: all of them. One or more "
             f"of: {selectable}.",
    )
    parser.add_argument(
        "--skip", default=None,
        help=f"Comma-separated analyses to skip. Default: skip none. One or more of: "
             f"{selectable}.",
    )
    return parser


def _cli(argv: Optional[List[str]] = None) -> int:
    """Parse arguments and run. Returns the process exit code."""
    # The cfs cell's resolver, handed this package's parser: the merge rule, the source record and
    # the unknown-key refusal are one implementation, while the usage line and the ``--only`` help
    # name this model's entry point and this model's own registry.
    values, sources = shared_run.resolve_arguments(
        argv, run_args=RUN_ARGS, parser=build_parser()
    )
    if values["checkpoint"] is None and not shared_run._finished_run(values["output_dir"]):
        raise SystemExit(
            "--checkpoint is required unless --output-dir names a finished run directory: the "
            "analyses read the tables the collection pass wrote, and there are none here to read."
        )
    if os.path.abspath(os.getcwd()) != _REPO_ROOT:
        # The shard paths inside a resolved config are repo-root-relative for the tiny variant,
        # and a relative path resolved against an arbitrary working directory surfaces as "no
        # samples match the specified filters" with no mention of the real cause.
        logger.info(f"changing working directory to the repo root: {_REPO_ROOT}")
        os.chdir(_REPO_ROOT)
    logger.info(
        "resolved arguments: "
        + ", ".join(f"{key}={values[key]!r} (from {sources[key]})" for key in sorted(values))
    )
    return main(**values, argument_sources=sources)


#: Values used for arguments absent from the command line -- i.e. an IDE's Run button.
#:
#: Keyed by argparse ``dest``. Resolution is per key, so varying only the checkpoint works without
#: editing anything else here, and a key that is not an argparse ``dest`` raises at startup.
#:
#: **Running this file directly needs exactly one of two things filled in below**: ``checkpoint``,
#: or an ``output_dir`` naming a finished run whose tables the analyses re-read. With both left
#: ``None`` the run refuses at startup, because there is then neither a model to collect the tables
#: with nor tables to read. Nothing else is required: the working directory is moved to the
#: repository root for you, and every other value falls back to the merged configuration.
#:
#: Do not add run settings here. The seed, the caps, the draw count and the availability-clock
#: margin belong in the override delta (``configs/eval_overrides.yaml``), which is dumped into the
#: run directory as the durable record; a value injected from Python would appear in no artifact
#: and could not be recovered from the output afterwards.
RUN_ARGS: Dict[str, Any] = {
    # The quality-mask experiment: use eval/run_quality_arms.py instead. It takes both arms'
    # checkpoints and output folders by exact path and runs this module once per arm.
    # Fill in one of the two.
    "checkpoint": r"/data/deid/isilon/MS_model/q3_2026/lag_attn_transformer_cfs_new/2026-12-02--[18-31]-lag_attn_trf_cfs_s8_revised/model_checkpoints/lag-attn-trf-cfs-epoch=285 - Copy.ckpt",
    "output_dir": r"/data/deid/isilon/MS_model/q3_2026/lag_attn_transformer_cfs_new/2026-12-02--[18-31]-lag_attn_trf_cfs_s8_revised/test_results",
    # The override file must match the build the checkpoint was trained on: it replaces the test
    # files, and the stats stay the run's own. The 2026-11-18 build (run_s8_*.yaml, S8 epoch 369 and
    # its continuations) uses the file below. A 2026-10-27 checkpoint uses eval_overrides_prod_q4.yaml.
    "overrides": r"teb_vae/lag_attn_transformer_cfs/eval/configs/eval_overrides_prod_2026_11_18.yaml",
    "device": "cuda:0",
    "num_samples": None,
    "max_batches": None,
    # Which analyses run. Both keys take a comma-separated string of registered names and both
    # default to ``None``, which runs **every** one of them, in registry order. ``band_partition``
    # runs regardless and is not selectable by either key. An unknown name raises at startup,
    # before the checkpoint is loaded, so a misspelling costs a parse rather than a first pass
    # over the shards.
    #
    # The list is the cfs cell's, entry for entry: this cell registers no analysis of its own,
    # because replacing both history encoders changes what produces the numbers and not which
    # numbers there are. ``teb_vae/lag_attn_cfs/eval/run.py`` documents what each one answers, and
    # a second gloss here would be a second thing to keep true.
    #
    # Valid names for both keys, in registry order (a snapshot of ``ANALYSES``; ``--help`` prints
    # the live list if the registry changes):
    #   forecast, coupling, perm_control, latent, lag_kl, attention, calibration, residual,
    #   distributions, trajectory, time_to_delivery, second_stage, events, sufficiency, samples,
    #   recording_traces, warmup, source_null, time_shift, occlusion, lag_extent, lag_clocks,
    #   lag_kld_scaled,
    #   event_gate, gate_open, lag_high_kl, spectral_skill, attribution, cross_subgroup
    # ``event_gate`` and ``gate_open`` read the per-anchor tables only, so
    # "only": "event_gate,gate_open" re-runs them against a finished output_dir with no checkpoint.
    # Every pass also rewrites ``eval_results/dashboard.html``, the interactive page of the run.
    # Not valid for either key: band_partition (always runs).
    # Example: "only": "samples,recording_traces"  or  "skip": "attribution,occlusion"
    "only": None,
    "skip": None,
}


if __name__ == "__main__":
    sys.exit(_cli())
