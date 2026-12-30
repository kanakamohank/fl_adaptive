#!/usr/bin/env python3
"""
Pilot: trust-based skip vs uniform-random skip, all honest clients.

Answers ONE question before we spend on a full grid:
  With verification cost fixed (same skip rate across policies), does the trust
  signal decide who to skip better than a coin flip?

Three arms at matched skip rate:
  - full_verify: no skips (control, upper bound on cost, upper bound on accuracy)
  - tavs_skip: trust-EMA promotes; skip rate emerges from the trust dynamics
  - random_skip: same expected skip rate as tavs_skip's target, uniform-random selection

Success signal: tavs_skip's accuracy sits at or near full_verify's; random_skip
trails. Failure signal: tavs_skip and random_skip overlap -- trust is not doing
work a coin flip could not.

This is the FAIR baseline the existing tavs_vs_full_seeded harness lacked: the
gap between TAVS and Full mixes "skipping helped" with "trust-based skipping
helped", and only random_skip separates them.

Small by design: 100 clients total, 20 per round, 20 rounds, 2 seeds, honest
only. Runs end-to-end in about an hour on CPU. If the signal is there we scale;
if it is not we redesign, not spend more compute.

Usage:
    python -m experiments.pilot_skip_comparison
    python -m experiments.pilot_skip_comparison --seeds 1,2 --rounds 20 --skip-rate 0.4
"""

import argparse
import json
import logging
import os
import statistics
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tavs_v2 import PipelineConfig, TavsEspConfig, TAVSESPPipeline
from src.tavs_v2.tavs_esp_strategy import FullVerificationStrategy, RandomSkipStrategy

logger = logging.getLogger(__name__)


def _config_tag(args) -> str:
    """Directory component encoding the DATA-side config, so runs at different
    split / cohort / noise settings do not collide.

    Encodes: split mode; non-Dirichlet-alpha when the split uses it; client
    pool size and per-round cohort when they differ from the historical
    100/20 defaults; label-noise fraction/rate and type when non-clean;
    num_classes when it departs from CIFAR-10's 10.

    Every non-default segment is added only when the arg is set away from the
    default so existing run paths (100 clients, 20/round, uniform noise, 10
    classes) remain byte-identical -- ONLY those runs share directories with
    prior identical runs. Any change to any encoded knob produces a fresh
    directory, matching the caller's "do not override unless strictly same
    config" invariant.
    """
    split = getattr(args, "data_split", "dirichlet")
    parts = [f"split-{split}"]
    # Backbone. Untagged at the historical cifar_cnn so every run already on
    # disk keeps its path; any other model gets its own directory, because a
    # different architecture shares nothing meaningful with those results.
    _model = str(getattr(args, "model_type", "cifar_cnn") or "cifar_cnn")
    if _model != "cifar_cnn":
        parts.append(f"model-{_model}")
    if split == "dirichlet":
        parts.append(f"a{args.data_alpha:g}")

    # Client-count and cohort-size segments. Kept out of the tag when they
    # match the historical defaults 100 pool / 20 per-round so existing
    # results at r20/split-iid_noiseC40_R30/ remain reachable without
    # migration. Changing either bumps the tag and produces a fresh dir --
    # e.g. Priority 2's 50-client run lands in a new subtree, not on top of
    # the 100-client baseline.
    num_clients = getattr(args, "num_clients", 100)
    cpr = getattr(args, "clients_per_round", 20)
    if num_clients != 100 or cpr != 20:
        parts.append(f"N{num_clients}_C{cpr}")
    # Dataset in the tag so CIFAR-100 runs do not clobber CIFAR-10 paths.
    _ds = getattr(args, "dataset", "cifar10")
    if _ds != "cifar10":
        parts.append(_ds)

    # Noise is active only when BOTH knobs are > 0 -- exactly one of them
    # being zero produces zero flips per client, so it is a "clean" run and
    # we drop into the clean branch. But the previous version was permissive
    # -- ANY zero produced the "clean" tag -- which meant
    # `--noisy-client-fraction 0.4 --label-noise-rate 0` collided with a
    # genuinely clean run AND with any other config sharing a zero knob.
    # Guard by requiring both to be strictly zero for a clean run; a partial
    # zero raises because it is not a config anyone should be running (the
    # noise is dead but the path would advertise otherwise).
    nf_gt = args.noisy_client_fraction > 0
    nr_gt = args.label_noise_rate > 0
    if nf_gt != nr_gt:
        raise ValueError(
            f"noise knobs disagree: --noisy-client-fraction "
            f"{args.noisy_client_fraction} and --label-noise-rate "
            f"{args.label_noise_rate}. Set BOTH to 0 for a clean run, or "
            f"both to positive for noise. A single zero silently produces "
            f"no flips and would collide with existing paths."
        )
    if nf_gt and nr_gt:
        nf = int(round(args.noisy_client_fraction * 100))
        nr = int(round(args.label_noise_rate * 100))
        parts.append(f"noiseC{nf:02d}_R{nr:02d}")
        noise_type = getattr(args, "label_noise_type", "uniform")
        if noise_type != "uniform":
            # For cifar10n, encode the chosen annotator stream too so runs at
            # different noise characteristics (worst vs aggre vs random1 ...)
            # do not collide at the same path. For pairflip/uniform the type
            # alone is sufficient.
            if noise_type == "cifar10n":
                parts.append(
                    f"type-cifar10n-{getattr(args, 'cifar10n_label_set', 'random1')}"
                )
            else:
                parts.append(f"type-{noise_type}")
        if getattr(args, "label_noise_num_classes", 10) != 10:
            parts.append(f"K{args.label_noise_num_classes}")
    else:
        parts.append("clean")
    # Non-default trust signal lands in its own directory so a bvd baseline
    # and a small-loss-fraction run never collide on disk even at identical
    # noise config.
    trust_signal = getattr(args, "trust_signal", "bvd")
    if trust_signal != "bvd":
        parts.append(f"trust-{trust_signal.replace('_', '-')}")
    # Encode a non-default small-loss rescale so SLF runs at different
    # rescale windows do not collide on disk.
    rescale = getattr(args, "small_loss_rescale", None)
    if rescale and trust_signal == "small_loss_fraction":
        parts_r = [p.strip() for p in str(rescale).split(",") if p.strip()]
        if len(parts_r) == 2:
            lo = int(round(float(parts_r[0]) * 100))
            hi = int(round(float(parts_r[1]) * 100))
            parts.append(f"rescale-{lo:02d}-{hi:02d}")
    # Only tagged for "pretrain_loss_var"; "per_class_loss_var" is
    # self-normalising and ignores the window entirely, so tagging it would
    # imply a knob that did nothing.
    pv_rescale = getattr(args, "pretrain_loss_var_rescale", None)
    if pv_rescale and trust_signal == "pretrain_loss_var":
        parts_r = [p.strip() for p in str(pv_rescale).split(",") if p.strip()]
        if len(parts_r) == 2:
            lo = int(round(float(parts_r[0]) * 10))
            hi = int(round(float(parts_r[1]) * 10))
            parts.append(f"pv-rescale-{lo:02d}-{hi:02d}")
    # Encode non-default local_epochs so oracle runs do not clobber pilot
    # runs at the same noise config but different epoch counts.
    _le = getattr(args, "local_epochs", None)
    if _le is not None:
        parts.append(f"ep{int(_le)}")
    if getattr(args, "log_oracle_signals", False):
        parts.append("oracle")
    # Non-default alpha / initial_trust / aggregation-mode go in the tag so
    # a sweep over these knobs does not collide on disk.
    if abs(float(getattr(args, "alpha_trust", 0.9)) - 0.9) > 1e-9:
        parts.append(f"alpha{int(round(float(args.alpha_trust)*100)):02d}")
    if abs(float(getattr(args, "initial_trust", 0.25)) - 0.25) > 1e-9:
        parts.append(f"it{int(round(float(args.initial_trust)*100)):02d}")
    if bool(getattr(args, "trust_weighted_aggregation", False)):
        parts.append("twagg")
        # Only meaningful alongside twagg, and only when delayed, so an
        # undelayed run keeps its existing tag and stays --skip-completed
        # compatible with results already on disk.
        _start = int(getattr(args, "trust_weighting_start_round", 1) or 1)
        if _start > 1:
            parts.append(f"twstart{_start}")
        _str = float(getattr(args, "trust_weight_strength", 1.0))
        if abs(_str - 1.0) > 1e-9:
            parts.append(f"twstr{int(round(_str * 100)):03d}")
        # Tagged whenever the flag is GIVEN, not only when it differs from
        # 0.05. Passing 0.05 explicitly is not the historical setting: it
        # also lifts the promoted floor from 0.0 to 0.05. Tagging on
        # "value != 0.05" would give that run the same directory name as an
        # untouched one while behaving differently.
        _flr = getattr(args, "trust_weight_floor", None)
        if _flr is not None:
            parts.append(f"twflr{int(round(float(_flr) * 100)):03d}")
    # Staleness caps are OUTSIDE the twagg block: they govern routing, which
    # applies whether or not trust is translated into aggregation weight.
    # Staleness caps are a NO-OP under the backoff policy (its scheduler
    # never calls is_stale), so tagging them there would name a directory
    # after a setting that did nothing -- and would split two behaviourally
    # identical runs across two directories.
    if str(getattr(args, "verification_policy", "tiered") or "tiered") == "tiered":
        _sa = int(getattr(args, "s_max_appearances", 4) or 4)
        if _sa != 4:
            parts.append(f"sa{_sa:02d}")
        _sr = int(getattr(args, "s_max_rounds", 10) or 10)
        if _sr != 10:
            parts.append(f"sr{_sr:02d}")
    # Also outside the twagg block: the streak cutoff gates Tier-3 ENTRY, so
    # it changes routing whether or not trust is translated into weight.
    _ssc = float(getattr(args, "streak_score_cutoff", 0.8))
    if abs(_ssc - 0.8) > 1e-9:
        parts.append(f"ssc{int(round(_ssc * 100)):03d}")
    # gamma_budget bounds the aggregate weight unverified clients may hold.
    # Untagged at 0.35 so every run already on disk keeps its path.
    _gb = float(getattr(args, "gamma_budget", 0.35))
    if abs(_gb - 0.35) > 1e-9:
        parts.append(f"gb{int(round(_gb * 100)):03d}")
    # Byzantine clients. Untagged at 0.0 -- every existing result is honest-only,
    # and an attacked run shares nothing meaningful with them.
    # Verification policy. Untagged at "tiered" so every run on disk keeps
    # its path; a backoff run shares nothing meaningful with a tiered one.
    _pol = str(getattr(args, "verification_policy", "tiered") or "tiered")
    if _pol != "tiered":
        parts.append(f"pol-{_pol}")
        parts.append(f"bs{int(round(float(getattr(args,'backoff_s',1.0))*100)):03d}")
        parts.append(f"bpm{int(round(float(getattr(args,'backoff_p_min',0.05))*100)):03d}")
        _bk = str(getattr(args, "backoff_key", "streak") or "streak")
        if _bk != "streak":
            parts.append(f"bk-{_bk}")
            # k_scale only changes behaviour for the trust-keyed variant.
            # Omitting it collided k_scale=20 and k_scale=50 in one
            # directory, which --skip-completed would then silently reuse.
            _ks = float(getattr(args, "backoff_k_scale", 20.0))
            if abs(_ks - 20.0) > 1e-9:
                parts.append(f"bks{int(round(_ks)):03d}")
    _bf = float(getattr(args, "byzantine_fraction", 0.0))
    if _bf > 0:
        parts.append(f"byz{int(round(_bf * 100)):03d}")
        _at = str(getattr(args, "attack_types", "null_space") or "null_space")
        parts.append("atk-" + _at.replace(",", "-"))
        # Tag the non-default schedule only. Every directory already on disk
        # was produced by the always-on schedule, so adding a segment for it
        # would orphan them from --skip-completed; omitting a segment for a
        # real schedule would let --skip-completed reuse an always-on run as
        # if it were a clean_surge run. Same failure mode as atk-, byz, floor
        # and refall.
        _sch = str(getattr(args, "attack_schedule", "always") or "always")
        if _sch != "always":
            parts.append("sch-" + _sch.replace("_", ""))
    # Only tag the non-default family. Every directory on disk was produced
    # by the dense Gaussian, so adding a segment for it would orphan them
    # from --skip-completed; omitting a segment for count_sketch would let
    # --skip-completed reuse a dense run as if it were a sketch run.
    if str(getattr(args, "projection_type", "dense_gaussian")) == "count_sketch":
        parts.append("proj-cs")
    # Tag the non-default only, so every directory already on disk keeps its
    # path and stays --skip-completed. This flag CHANGES THE DETECTOR, so
    # without a segment a repaired run would land in the same directory as an
    # unrepaired one and --skip-completed would silently reuse it. That is the
    # same failure as floor / tlow+noise / rescale / detector+recall / byz.
    if bool(getattr(args, "bvd_reference_all_sampled", False)):
        parts.append("refall")
    # Tag the instrumented run. It does NOT change the model or the
    # schedule, so the numbers should match an untagged run seed for seed --
    # which is exactly the check worth being able to make, and it needs the
    # two runs to live in different directories rather than one overwriting
    # or --skip-completed reusing the other.
    if bool(getattr(args, "log_kets_temporal", False)):
        parts.append("kets")
    # Only tag a non-default alpha_sigma, for the same reason: every
    # directory on disk was produced at 0.9, and adding a segment for it
    # would orphan them from --skip-completed.
    _as = float(getattr(args, "alpha_sigma", 0.9))
    if abs(_as - 0.9) > 1e-9:
        parts.append(f"as{int(round(_as * 100)):03d}")
    # Same rule again: tag only the unsafe non-default, so directories made
    # before the fix are not orphaned from --skip-completed.
    if bool(getattr(args, "allow_signal_to_override_detector", False)):
        parts.append("sigovr")
    # A synthetic/oracle detector reads ground truth, so its runs are NOT a
    # defence result. Tagging is what keeps them physically separate from
    # real-detector runs on disk: without it --skip-completed would let a
    # bvd run satisfy a synthetic cell, or a frontier table could silently
    # mix the two. The recall/fpr go in the tag because they ARE the
    # experimental condition.
    _ra = str(getattr(args, "robust_aggregator", "") or "")
    if _ra:
        seg = "agg-" + _ra.replace("_", "-")
        # The aggregator's own hyperparameter MUST be in the tag. Without
        # it --trimmed-mean-ratio 0.1 and 0.4 wrote the same directory and
        # --skip-completed silently reused one for the other. Same class of
        # bug this file already fixed for backoff_k_scale.
        if _ra == "trimmed_mean":
            seg += "-t%03d" % int(round(
                float(getattr(args, "trimmed_mean_ratio", 0.2)) * 100))
        elif _ra == "krum":
            _mk = int(getattr(args, "krum_multi_k", 1))
            if _mk != 1:
                seg += "-m%d" % _mk
        parts.append(seg)
    if str(getattr(args, "verification_policy", "")) == "uniform":
        # 4 digits, not 3: at 3 everything below p=0.005 collapsed to
        # unif000, and the literature baselines go down to p=0.01.
        parts.append("unif%04d" % int(round(
            float(getattr(args, "uniform_verify_p", 0.1)) * 1000)))
        if bool(getattr(args, "uniform_apply_trust_floor", False)):
            parts.append("unif-tlow")
    # theta_low changes which client-rounds reach the schedule at all, so a
    # run at a non-default floor is a different experiment and must not share
    # a directory with the default one -- otherwise --skip-completed would
    # treat the first as a cached copy of the second.
    _tl = float(getattr(args, "theta_low", 0.3))
    if abs(_tl - 0.3) > 1e-9:
        parts.append("tlow%03d" % int(round(_tl * 100)))
    _q = float(getattr(args, "audit_floor_q", 0.0))
    if _q > 0.0:
        parts.append("q%03d" % int(round(_q * 100)))
    _dm = str(getattr(args, "detector_mode", "bvd") or "bvd")
    if _dm != "bvd":
        # Oracle pins recall/fpr regardless of the knobs, so the tag must
        # report what RAN, not what was asked for. Otherwise
        # `--detector oracle --detector-recall 0.3` writes a directory
        # named det-oracle-r030 describing a run that never happened.
        if _dm == "oracle":
            _r, _f = 1.0, 0.0
        else:
            _r = float(getattr(args, "synthetic_detector_recall", 1.0))
            _f = float(getattr(args, "synthetic_detector_fpr", 0.0))
        parts.append("det-%s-r%03d-f%03d" % (_dm, int(round(_r * 100)),
                                             int(round(_f * 100))))
    # Both of these change what the run MEANS, so neither may share a
    # directory with a run that used the other value.
    _ai = str(getattr(args, "attack_intensities", "1.0") or "1.0")
    if _bf > 0 and _ai not in ("1.0", "1"):
        parts.append("ai-" + _ai.replace(",", "-").replace(".", ""))
    if _bf > 0 and bool(getattr(args, "no_adaptive_evasion", False)):
        parts.append("naive")
    return "_".join(parts)


def build_arm(name: str, args, seed: int, skip_rate: float):
    """Return (strategy_class, extra_kwargs) for the requested arm.

    Kept out of a module-level ARMS constant because RandomSkipStrategy takes
    two per-run kwargs (skip_rate, skip_seed) that a frozen dict would freeze
    away. skip_seed is bound to the run's seed here specifically: without it
    RandomSkipStrategy.__init__ defaults skip_seed=0 and every seed of the
    random arm draws the identical Bernoulli sequence, silently killing half
    the intended seed variance.
    """
    if name == "full_verify":
        return FullVerificationStrategy, {}
    if name == "tavs_skip":
        return None, {}   # None -> pipeline uses TavsEspStrategy directly
    if name == "random_skip":
        return RandomSkipStrategy, {"skip_rate": skip_rate, "skip_seed": seed}
    raise ValueError(f"unknown arm: {name}")


ARM_ORDER = ["full_verify", "tavs_skip", "random_skip"]
ARM_COLOURS = {"full_verify": "#d95f02",
               "tavs_skip":   "#1b9e77",
               "random_skip": "#7570b3"}
ARM_NAMES = {"full_verify": "Full verify",
             "tavs_skip":   "TAVS skip",
             "random_skip": "Random skip"}


def run_one(arm: str, seed: int, args, skip_rate: float):
    """One end-to-end pipeline run; returns the fields we plot and score on."""
    strategy_class, strategy_kwargs = build_arm(arm, args, seed, skip_rate)

    # tavs_skip inherits the dataclass defaults from TavsEspConfig for the
    # knobs that used to be per-arm overrides:
    #   * disable_trust_weighted_aggregation: default True (num_examples only).
    #     At n=10 pair-flip 6% pilots the trust-weighted variant was mildly
    #     WORSE than num_examples-only on late accuracy (delta +0.0021,
    #     uncorrected p=0.027, does NOT survive multi-test Bonferroni). Trust
    #     EMA also fails to separate noisy from clean in this regime (Cohen's
    #     d ~= 0 in every arm including full_verify), so trust-weighted
    #     aggregation has no signal to leverage. Occam's razor: drop the knob.
    #     The tavs_skip_noweight ablation is retired because tavs_skip now
    #     runs the exact same aggregation.
    #   * initial_trust=0.25, tau_ramp=5.0, bootstrap_verify_new_clients=True:
    #     the "Tier-1 floor" defaults. The tavs_skip_nofloor ablation that
    #     tried to remove them is retired: raising initial_trust to 0.5 to
    #     bypass Tier 1 pushed the bayesian_posterior_weight per client from
    #     ~0.2 to ~0.5, which slammed the gamma_budget=0.35 phase-2 constraint
    #     and demoted almost everyone BACK to V. Empirically nofloor verified
    #     MORE than tavs (skip 0.368 vs 0.461), opposite of the ablation's
    #     stated intent. Cleanly isolating the floor requires co-moving
    #     gamma_budget/c_lambda too, which is a separate design pass.
    rescale = getattr(args, "small_loss_rescale", None)
    rescale_lo, rescale_hi = 0.0, 1.0
    if rescale:
        parts_r = [p.strip() for p in rescale.split(",")]
        if len(parts_r) != 2:
            raise ValueError(f"--small-loss-rescale must be 'lo,hi'; got {rescale!r}")
        rescale_lo = float(parts_r[0])
        rescale_hi = float(parts_r[1])
    # pretrain_loss_var defaults to (0.5, 3.0) -- see TavsEspConfig docstring
    # on why pass-through would clamp everything to zero trust. Override via
    # --pretrain-loss-var-rescale.
    pv_rescale = getattr(args, "pretrain_loss_var_rescale", None)
    pv_lo, pv_hi = 0.5, 3.0
    if pv_rescale:
        parts_r = [p.strip() for p in pv_rescale.split(",")]
        if len(parts_r) != 2:
            raise ValueError(
                f"--pretrain-loss-var-rescale must be 'lo,hi'; got {pv_rescale!r}"
            )
        pv_lo = float(parts_r[0])
        pv_hi = float(parts_r[1])
    # alpha_trust and initial_trust default to the historical pilot values
    # (0.9, 0.25) but are overridable from the CLI so a tuning sweep can
    # test the EMA-convergence hypothesis without a code edit per run.
    _alpha_trust = float(getattr(args, "alpha_trust", 0.9))
    _initial_trust = float(getattr(args, "initial_trust", 0.25))
    # Trust-weighted aggregation. Historical default: True (num_examples only;
    # trust not used). The 5-seed test 2 run (r40, ep5, IID, CIFAR-10N
    # random1, pretrain_loss_var trust) found that under this default all
    # three arms land at 0.770 ± 0.004 regardless of trust separation --
    # TAVS routes noisy to verified correctly (rank 17.2/20) but the routing
    # has no aggregation consequence. Flipping to False routes trust into
    # the verified-bucket weight (behavior_score × num_examples).
    # CLI exposes the positive polarity (`--trust-weighted-aggregation`) because
    # the double-negative "disable" flag reads badly. Config field keeps the
    # historical name so the dataclass default (True = off) stays stable.
    _disable_trust_wagg = not bool(getattr(args, "trust_weighted_aggregation", False))
    tavs_config = TavsEspConfig(
        theta_low=float(getattr(args, "theta_low", 0.3)),
        theta_high=0.7, alpha_trust=_alpha_trust,
        gamma_budget=float(getattr(args, "gamma_budget", 0.35)),
        initial_trust=_initial_trust,
        bvd_reference_all_sampled=bool(
            getattr(args, "bvd_reference_all_sampled", False)),
        tau_ramp=5.0,
        k_trust=3, target_k=150,
        # target_k=150 is BELOW the projector's floor of M * k_min_per_block
        # (160 for cifar_cnn's 10 blocks, 992 for resnet18's 62), so
        # EphemeralStructuredProjection silently raises it and this literal
        # has never had an effect on any run. Left as-is rather than
        # "corrected" to the floor: changing it would change nothing, and
        # writing 992 here would break cifar_cnn runs by inflating the
        # largest block's k_m. See _allocate_k_m.
        projection_type=str(getattr(args, "projection_type",
                                    "dense_gaussian")
                            or "dense_gaussian"),
        detection_threshold=5.0,
        alpha_sigma=float(getattr(args, "alpha_sigma", 0.9)),
        detector_mode=str(getattr(args, "detector_mode", "bvd") or "bvd"),
        log_kets_temporal=bool(getattr(args, "log_kets_temporal", False)),
        audit_floor_q=float(getattr(args, "audit_floor_q", 0.0)),
        robust_aggregator=str(getattr(args, "robust_aggregator", "") or ""),
        trimmed_mean_ratio=float(getattr(args, "trimmed_mean_ratio", 0.2)),
        byzantine_fraction_hint=float(getattr(args, "byzantine_fraction", 0.0)),
        uniform_verify_p=float(getattr(args, "uniform_verify_p", 0.1)),
        uniform_apply_trust_floor=bool(
            getattr(args, "uniform_apply_trust_floor", False)),
        krum_multi_k=int(getattr(args, "krum_multi_k", 1)),
        # Same reason as the tag: store what will run, so the saved config
        # and the directory name agree with the behaviour.
        synthetic_detector_recall=(
            1.0 if str(getattr(args, "detector_mode", "bvd")) == "oracle"
            else float(getattr(args, "synthetic_detector_recall", 1.0))),
        synthetic_detector_fpr=(
            0.0 if str(getattr(args, "detector_mode", "bvd")) == "oracle"
            else float(getattr(args, "synthetic_detector_fpr", 0.0))),
        detector_verdict_is_final=not bool(
            getattr(args, "allow_signal_to_override_detector", False)),
        clip_promoted_updates=True, promoted_clip_factor=2.0,
        cosine_filter_promoted=False,
        enable_outlier_detection=True,
        disable_trust_weighted_aggregation=_disable_trust_wagg,
        trust_weighting_start_round=int(
            getattr(args, "trust_weighting_start_round", 1) or 1),
        trust_weight_strength=float(
            getattr(args, "trust_weight_strength", 1.0)),
        streak_score_cutoff=float(getattr(args, "streak_score_cutoff", 0.8)),
        verification_policy=str(getattr(args, "verification_policy", "tiered")
                                or "tiered"),
        backoff_s=float(getattr(args, "backoff_s", 1.0)),
        backoff_p_min=float(getattr(args, "backoff_p_min", 0.05)),
        backoff_key=str(getattr(args, "backoff_key", "streak") or "streak"),
        backoff_k_scale=float(getattr(args, "backoff_k_scale", 20.0)),
        s_max_appearances=int(getattr(args, "s_max_appearances", 4) or 4),
        s_max_rounds=int(getattr(args, "s_max_rounds", 10) or 10),
        # One CLI flag sets BOTH floors. Omitted -> the dataclass defaults
        # (0.05 inlier, 0.0 promoted), which are the historical pair.
        **({} if getattr(args, "trust_weight_floor", None) is None else {
            "trust_weight_floor": float(args.trust_weight_floor),
            "promoted_weight_floor": float(args.trust_weight_floor),
        }),
        trust_signal=getattr(args, "trust_signal", "bvd"),
        small_loss_rescale_lo=rescale_lo,
        small_loss_rescale_hi=rescale_hi,
        pretrain_loss_var_rescale_lo=pv_lo,
        pretrain_loss_var_rescale_hi=pv_hi,
        log_oracle_signals=bool(getattr(args, "log_oracle_signals", False)),
        log_per_sample_losses_at_rounds=tuple(
            int(t.strip()) for t in str(getattr(args, "log_per_sample_losses_at_rounds", "")).split(",")
            if t.strip()
        ),
    )

    # EMA-convergence preflight for non-BVD trust signals. BVD's inlier
    # default (~0.9) trivially clears theta_low; non-BVD signals (e.g.
    # small-loss-fraction, val-accuracy) live in different numerical
    # ranges and can leave trust pinned below theta_low for the whole
    # pilot, which collapses the skip rate (what we saw at SLF seed=1).
    # Project the midpoint of the rescale window and refuse to launch
    # if even that fails to clear theta_low + 0.02 margin.
    if tavs_config.trust_signal != "bvd":
        from src.tavs_v2 import TavsEspStrategy as _S
        _probe = _S(config=tavs_config)
        # Pick the right rescale window: SLF uses small-loss window,
        # pretrain_loss_var uses its own (inverted) window. For an inverted
        # signal the "midpoint" is the raw midpoint, and the rescaled
        # trust at that midpoint is 1 - 0.5 = 0.5, same as SLF's midpoint
        # by symmetry -- so the arithmetic below needs only the right lo/hi.
        if tavs_config.trust_signal == "per_class_loss_var":
            # Cohort-relative and already bounded in [0, 1]: the median
            # client sits at the middle of the cohort by construction, so
            # there is no window to mis-size and the projected midpoint is
            # 0.5. Reported as such rather than skipping the preflight, so
            # the theta_low check below still runs.
            win_lo, win_hi, invert = 0.0, 1.0, False
            rescaled_mid = 0.5
        else:
            if tavs_config.trust_signal == "pretrain_loss_var":
                win_lo, win_hi = pv_lo, pv_hi
                invert = True
            else:
                win_lo, win_hi = rescale_lo, rescale_hi
                invert = False
            raw_mid = (win_lo + win_hi) / 2.0
            rescaled_mid = ((raw_mid - win_lo) / (win_hi - win_lo)
                            if win_hi > win_lo else 0.5)
            if invert:
                rescaled_mid = 1.0 - rescaled_mid
        projected = _probe.scheduler.expected_trust_from_participation(
            expected_raw=rescaled_mid,
            total_rounds=args.rounds,
            clients_per_round=args.clients_per_round,
            num_clients=args.num_clients,
            initial_trust=tavs_config.initial_trust,
        )
        margin = 0.02
        print(f"[preflight] trust_signal={tavs_config.trust_signal} "
              f"rescale=[{win_lo:.2f},{win_hi:.2f}]{'(inverted)' if invert else ''} "
              f"midpoint_rescaled={rescaled_mid:.2f} "
              f"projected_trust_after_pilot={projected:.3f} "
              f"theta_low={tavs_config.theta_low:.2f}")
        if projected < tavs_config.theta_low + margin:
            raise RuntimeError(
                f"preflight: midpoint signal {rescaled_mid:.2f} projects "
                f"trust={projected:.3f} < theta_low+margin="
                f"{tavs_config.theta_low + margin:.3f} after "
                f"{args.rounds} rounds with ~"
                f"{args.rounds * args.clients_per_round / max(1, args.num_clients):.1f} "
                f"verifications per client. Expected skip collapse. "
                f"Fix: pass --small-loss-rescale lo,hi to stretch the "
                f"signal range, or lower alpha_trust / initial_trust."
            )

    # PipelineConfig takes a strategy CLASS, not an instance, and the pipeline
    # calls strategy_class(config=..., model_structure=...). RandomSkipStrategy
    # takes an extra skip_rate arg the pipeline doesn't know how to pass. Bind
    # it in a lightweight subclass rather than functools.partial, because the
    # pipeline reads strategy_class.__name__ for its log line -- partials have
    # no __name__ and that path crashes at run start.
    if strategy_kwargs:
        base_cls = strategy_class
        bound_kwargs = dict(strategy_kwargs)

        class _BoundStrategy(base_cls):
            def __init__(self, config, model_structure=None):
                super().__init__(config, model_structure=model_structure,
                                 **bound_kwargs)

        _BoundStrategy.__name__ = f"{base_cls.__name__}_r{int(skip_rate * 100)}"
        strategy_class = _BoundStrategy

    _client_epochs_override = getattr(args, "local_epochs", None)
    _pipeline_kwargs = {}
    if _client_epochs_override is not None:
        _pipeline_kwargs["client_epochs"] = int(_client_epochs_override)
    config = PipelineConfig(
        num_rounds=args.rounds,
        num_clients=args.num_clients,
        clients_per_round=args.clients_per_round,
        byzantine_fraction=float(getattr(args, "byzantine_fraction", 0.0)),
        attack_schedule=str(getattr(args, "attack_schedule", "always")
                            or "always"),
        attack_types=[a.strip() for a in
                      str(getattr(args, "attack_types", "null_space")
                          or "null_space").split(",") if a.strip()],
        attack_intensities=[float(x) for x in
                            str(getattr(args, "attack_intensities", "1.0")
                                or "1.0").split(",") if x.strip()],
        adaptive_evasion=not bool(getattr(args, "no_adaptive_evasion", False)),
        # Refuse non-deterministic kernels rather than warning. Off by
        # default: a missing deterministic kernel then raises mid-run.
        deterministic_strict=bool(
            getattr(args, "deterministic_strict", False)),
        tavs_config=tavs_config,
        strategy_class=strategy_class,
        model_type=str(getattr(args, "model_type", "cifar_cnn") or "cifar_cnn"),
        dataset=getattr(args, "dataset", "cifar10"),
        label_noise_num_classes=int(getattr(args, "label_noise_num_classes", 10)),
        **_pipeline_kwargs,
        data_split=args.data_split,
        data_alpha=args.data_alpha,
        # Label noise on a subset of clients: the only source of client-level
        # DIFFERENTIATION in this otherwise-honest pilot. Without it TAVS's
        # trust EMA has no signal to converge on (see the r20/skip49 result).
        label_noise_client_fraction=args.noisy_client_fraction,
        label_noise_rate=args.label_noise_rate,
        label_noise_type=args.label_noise_type,
        cifar10n_path=getattr(args, "cifar10n_path", None),
        cifar10n_label_set=getattr(args, "cifar10n_label_set", "random1"),
        seed=seed,
        # Encode the label-noise config in the path so IID+noise runs do not
        # overwrite the earlier no-noise r20/skip49 results the analysis
        # already cites.
        output_dir=str(Path(args.results_dir) / f"r{args.rounds}" /
                       _config_tag(args) /
                       f"skip{int(skip_rate * 100):02d}" /
                       f"{arm}_seed{seed}"),
    )

    # Skip re-execution if the pipeline already dropped a completed
    # pipeline_results.json into this arm's output_dir. Used for --skip-completed
    # when resuming from an interrupted run. The row we return is reconstructed
    # from the cached JSON so downstream analysis is oblivious to the resume.
    #
    # A cached run is treated as valid iff pipeline_results.json exists AND has
    # a non-empty server_accuracies list -- a half-written file from a crash
    # (empty accuracies, or missing keys) is re-run rather than silently
    # accepted as complete.
    output_dir = Path(config.output_dir)
    cached_path = output_dir / "pipeline_results.json"
    if getattr(args, "skip_completed", False) and cached_path.exists():
        try:
            cached = json.loads(cached_path.read_text())
            server_accuracies = cached.get("server_accuracies") or []
            sched = cached.get("scheduling_history") or []
        except (OSError, json.JSONDecodeError):
            server_accuracies, sched = [], []
        if server_accuracies:
            total_verified = sum(s.get("num_verified", 0) for s in sched)
            total_promoted = sum(s.get("num_promoted", 0) for s in sched)
            total_cohort = total_verified + total_promoted
            observed_skip = (total_promoted / total_cohort) if total_cohort else 0.0
            late_window = max(1, int(round(args.rounds * 0.25)))
            diag = {}
            try:
                s = json.loads((output_dir / "experiment_summary.json").read_text())
                diag = s.get("noise_diagnostic", {}) or {}
            except (OSError, json.JSONDecodeError):
                pass
            print(f"\n{'=' * 70}\n{arm}  seed={seed}   [CACHED, skipping re-run]"
                  f"\n{'=' * 70}")
            return {
                "arm": arm, "seed": seed,
                "final_accuracy": server_accuracies[-1],
                "late_window": late_window,
                "late_accuracy": statistics.mean(server_accuracies[-late_window:]),
                "accuracy_trajectory": server_accuracies,
                "total_verified": total_verified,
                "total_promoted": total_promoted,
                "observed_skip_rate": observed_skip,
                "elapsed_seconds": 0.0,   # cached: no measurable execution cost
                "noise_diagnostic": diag,
                "cached": True,
            }

    print(f"\n{'=' * 70}\n{arm}  seed={seed}  "
          f"(rounds={args.rounds}, skip_target={skip_rate:.2f})\n{'=' * 70}")
    started = time.time()
    results = TAVSESPPipeline(config).run_simulation()

    sched = results.scheduling_history
    total_verified = sum(s["num_verified"] for s in sched)
    total_promoted = sum(s["num_promoted"] for s in sched)
    total_cohort = total_verified + total_promoted
    observed_skip = (total_promoted / total_cohort) if total_cohort else 0.0

    # Slurp the diagnostic that the pipeline dropped into experiment_summary.json.
    # Reading it here (rather than recomputing) keeps the pilot's report in
    # sync with what the pipeline actually persisted -- if the two ever
    # diverge, that is a bug worth catching, not a difference to paper over.
    diag = {}
    try:
        with open(Path(config.output_dir) / "experiment_summary.json") as f:
            diag = json.load(f).get("noise_diagnostic", {}) or {}
    except FileNotFoundError:
        pass

    return {
        "arm": arm,
        "seed": seed,
        "final_accuracy": results.server_accuracies[-1],
        # Match the pre-specified late-window used in tavs_vs_full_seeded.
        "late_window": max(1, int(round(args.rounds * 0.25))),
        "late_accuracy": statistics.mean(
            results.server_accuracies[-max(1, int(round(args.rounds * 0.25))):]
        ),
        "accuracy_trajectory": results.server_accuracies,
        "total_verified": total_verified,
        "total_promoted": total_promoted,
        "observed_skip_rate": observed_skip,
        "elapsed_seconds": time.time() - started,
        # Noise diagnostic -- see PipelineResults._noise_diagnostic docstring.
        # Absent (None) fields signal "no noise injected" or "no clients seen".
        "noise_diagnostic": diag,
    }


def make_plot(rows, args, out_path, matched_rate):
    """Two panels: accuracy trajectory (headline) and observed skip rate."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    noise_tag = ("clean" if args.noisy_client_fraction * args.label_noise_rate == 0
                 else f"{int(args.noisy_client_fraction*100)}% clients @ "
                      f"{int(args.label_noise_rate*100)}% label noise")
    fig.suptitle(
        f"Pilot: trust-based vs random skip at matched rate\n"
        f"{len(args.seed_list)} seeds, {args.rounds} rounds, "
        f"CIFAR-10 alpha={args.data_alpha}, {noise_tag}, "
        f"matched skip={matched_rate:.2f}",
        fontsize=12, fontweight="bold",
    )

    # Panel 1: accuracy per round.
    ax = axes[0]
    for arm in ARM_ORDER:
        traj = np.array([r["accuracy_trajectory"] for r in rows if r["arm"] == arm])
        if traj.size == 0:
            continue
        x = np.arange(traj.shape[1])
        ax.plot(x, traj.mean(0), color=ARM_COLOURS[arm], lw=2, label=ARM_NAMES[arm])
        ax.fill_between(x, traj.min(0), traj.max(0),
                        color=ARM_COLOURS[arm], alpha=0.15)
    ax.axhline(0.1, ls=":", c="grey", lw=1)
    ax.text(0.5, 0.105, "random guess", fontsize=8, color="grey")
    ax.set_xlabel("Round"); ax.set_ylabel("Test accuracy")
    ax.set_title("Test accuracy (shaded = min-max across seeds)")
    ax.legend(loc="lower right"); ax.grid(alpha=0.3)

    # Panel 2: verifications vs promotions per arm, seed-level dots.
    ax = axes[1]
    for i, arm in enumerate(ARM_ORDER):
        v = [r["total_verified"] for r in rows if r["arm"] == arm]
        p = [r["total_promoted"] for r in rows if r["arm"] == arm]
        ax.bar(i - 0.18, np.mean(v), 0.35, color=ARM_COLOURS[arm],
               edgecolor="black", label="verified" if i == 0 else None)
        ax.bar(i + 0.18, np.mean(p), 0.35, color=ARM_COLOURS[arm],
               edgecolor="black", hatch="///",
               label="promoted (skipped)" if i == 0 else None)
        ax.scatter([i - 0.18] * len(v), v, color="black", zorder=3, s=15)
        ax.scatter([i + 0.18] * len(p), p, color="black", zorder=3, s=15)
    ax.set_xticks(range(len(ARM_ORDER)))
    ax.set_xticklabels([ARM_NAMES[a] for a in ARM_ORDER])
    ax.set_ylabel(f"Client-rounds over {args.rounds} rounds")
    ax.set_title("Where the compute went")
    ax.legend(loc="upper right"); ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()


def summarise(rows, arm, key):
    vals = [r[key] for r in rows if r["arm"] == arm]
    return {
        "mean": statistics.mean(vals) if vals else float("nan"),
        "std":  statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "values": vals,
    }


def paired_delta(rows, seeds, key, a, b):
    """Paired arm_a minus arm_b, matched by seed. Small-n paired means:
    with two seeds the CI is uninformative but the sign is real, so we report
    the per-seed values and the mean, no test statistic."""
    xa = [next(r[key] for r in rows if r["arm"] == a and r["seed"] == s) for s in seeds]
    xb = [next(r[key] for r in rows if r["arm"] == b and r["seed"] == s) for s in seeds]
    diffs = [x - y for x, y in zip(xa, xb)]
    return {
        "per_seed": {str(s): d for s, d in zip(seeds, diffs)},
        "mean": statistics.mean(diffs),
        "n_negative": sum(1 for d in diffs if d < 0),
        "n_positive": sum(1 for d in diffs if d > 0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="1,2,3,4,5,6,7,8,9,10",
                        help="Comma-separated seed list. Default is 10 seeds. "
                             "Pilot 3 at 3 seeds showed a consistent +0.3pp TAVS "
                             "advantage over random skip on late accuracy but a "
                             "seed-3 inversion in the trust-vs-noise mechanism "
                             "diagnostic (rank-biserial correlation flipped sign). "
                             "10 seeds resolves whether that inversion is a tail "
                             "event or ~1-in-3 mechanism instability -- a stability "
                             "question, not a power question. Reduce only for "
                             "quick smoke tests; do not report on <5 seeds.")
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--num-clients", type=int, default=100,
                        help="Client pool size (default 100).")
    parser.add_argument("--clients-per-round", type=int, default=20,
                        help="Cohort size per round (default 20 -- 20%% participation).")
    parser.add_argument("--skip-rate", type=float, default=None,
                        help="Target skip rate for the random_skip arm. If unset "
                             "(the recommended path), matched to TAVS's OBSERVED mean "
                             "skip rate across seeds -- a two-pass run: TAVS first, "
                             "read its observed rate, RandomSkip second at that rate. "
                             "The one-pass fixed-rate variant is available for "
                             "sensitivity checks and is not the matched comparison.")
    parser.add_argument("--data-split", default="iid", choices=("iid", "dirichlet"),
                        help="Client split. 'iid' (default) shards CIFAR-10 evenly "
                             "so every client gets len(dataset)/num_clients samples "
                             "with no class skew -- required for the label-noise "
                             "pilot, because label noise is the only client-level "
                             "differentiation signal and Dirichlet at num_clients=100 "
                             "leaves clients with ~50 samples each (some down to a "
                             "1-sample fallback where 20%% noise rounds to zero). "
                             "'dirichlet' uses --data-alpha and is available for "
                             "sensitivity checks.")
    parser.add_argument("--data-alpha", type=float, default=0.3,
                        help="Dirichlet alpha, only used when --data-split=dirichlet. "
                             "Default 0.3 for continuity with tavs_vs_full_seeded.py.")
    parser.add_argument("--noisy-client-fraction", type=float, default=0.4,
                        help="Fraction of the client pool that gets noisy labels. "
                             "Default 0.4 (=40 of 100 clients) -- STRONGER than the "
                             "0.2 pilot 2 setting, which produced only a +0.17pp "
                             "TAVS-vs-random gap on late accuracy. This pilot tests "
                             "whether the mechanism scales with the differentiation "
                             "signal or hits a ceiling.")
    parser.add_argument("--label-noise-rate", type=float, default=0.3,
                        help="Fraction of a noisy client's labels flipped to a "
                             "wrong class (default 0.3). Combined with "
                             "--noisy-client-fraction=0.4 that is 12%% of total labels "
                             "corrupted, up from 4%% in pilot 2.")
    parser.add_argument("--label-noise-type", default="uniform",
                        choices=("uniform", "pairflip", "cifar10n"),
                        help="Noise TYPE. 'uniform': wrong label drawn uniformly "
                             "at random. 'pairflip': noisy sample swapped with its "
                             "confusable partner (CIFAR-10 default map). 'cifar10n': "
                             "use real human-annotator labels from Wei et al. ICLR "
                             "2022; noise is NON-collusive because different "
                             "annotators make different mistakes, which is the "
                             "regime pair-flip at 30%% broke BVD in. Requires "
                             "--cifar10n-path and --cifar10n-label-set.")
    parser.add_argument("--cifar10n-path", default=None,
                        help="Path to CIFAR-10_human.pt (download from "
                             "github.com/UCSC-REAL/cifar-10-100n). Required when "
                             "--label-noise-type=cifar10n.")
    parser.add_argument("--cifar10n-label-set", default="random1",
                        choices=("clean", "aggre", "worst",
                                 "random1", "random2", "random3"),
                        help="Which CIFAR-10N annotator stream to use. Approximate "
                             "noise rates against clean labels: aggre ~9%% (3-worker "
                             "majority), random1/2/3 ~17-18%% (single worker), worst "
                             "~40%%. Ignored unless --label-noise-type=cifar10n.")
    parser.add_argument("--trust-signal", default="bvd",
                        choices=("bvd", "small_loss_fraction", "pretrain_loss_var",
                                 "per_class_loss_var"),
                        help="Which signal drives the trust EMA. 'bvd' (default) "
                             "uses the BVD outlier Z-score. 'small_loss_fraction' "
                             "swaps in a per-client scalar: the fraction of a "
                             "local 10%% held-out val split that the INCOMING "
                             "global model predicts correctly against the "
                             "client's own labels. Co-teaching-style "
                             "(Han et al. 2018), adapted for FL as a drop-in "
                             "replacement for BVD when BVD does not separate "
                             "noisy from clean clients. "
                             "'pretrain_loss_var' uses the per-sample loss "
                             "variance from ONE no-grad forward pass on the "
                             "incoming global model (winner of the n=5-seed "
                             "oracle sweep at AUROC >=0.98 for effective flip "
                             "rates >=3%%). Higher variance => lower trust; "
                             "see --pretrain-loss-var-rescale. BVD still runs "
                             "and its diagnostics stay in scheduling_history "
                             "regardless, so the two can be compared on one "
                             "run. "
                             "'per_class_loss_var' computes that variance "
                             "SEPARATELY PER CLASS and normalises each class "
                             "against the rest of the round's cohort "
                             "(FedNoRo IJCAI 2023). Pooled variance collapses "
                             "under class imbalance -- measured AUROC 0.734 on "
                             "Dirichlet(0.3), and 0.436 on milder noise -- "
                             "where the per-class form reaches 0.899 on the "
                             "same logs. Self-normalising, so "
                             "--pretrain-loss-var-rescale does not apply.")
    parser.add_argument("--small-loss-rescale", default=None,
                        help="Optional 'lo,hi' linear rescale of the raw "
                             "small_loss_fraction value before it enters the "
                             "trust EMA. e.g. '0.3,0.7' stretches val_acc "
                             "0.3-0.7 across trust [0, 1]. Needed because "
                             "raw val-accuracy on a mid-training model "
                             "(~0.3-0.6) never climbs above theta_low=0.3 under "
                             "the default EMA; without rescaling the Tier-1 "
                             "floor clamps everyone to Verified and collapses "
                             "the skip rate. Ignored unless --trust-signal="
                             "small_loss_fraction. Default: no rescale.")
    parser.add_argument("--pretrain-loss-var-rescale", default=None,
                        help="Optional 'lo,hi' linear rescale of raw "
                             "pretrain_loss_var before it enters the trust "
                             "EMA. Mapping is INVERTED: raw in [lo, hi] -> "
                             "trust in [1, 0]. Default when --trust-signal="
                             "pretrain_loss_var is '0.5,3.0' (from the oracle "
                             "sweep on CIFAR). Ignored for other signals.")
    parser.add_argument("--dataset", default="cifar10",
                        choices=("cifar10", "cifar100"),
                        help="Which dataset to run. cifar10 (default, 10 classes) "
                             "or cifar100 (100 classes). CIFAR-100 uses the same "
                             "small cifar_cnn with its final FC resized to 100.")
    parser.add_argument("--label-noise-num-classes", type=int, default=10,
                        help="Number of classes the dataset has. Required to be "
                             "set to 100 when --dataset=cifar100. Also used by "
                             "the uniform-noise flipper so a flipped label lands "
                             "on one of the (K-1) wrong classes. Default: 10.")
    parser.add_argument("--log-per-sample-losses-at-rounds", type=str, default="",
                        help="Comma-separated list of rounds at which to dump "
                             "each verified client's full per-sample pretrain "
                             "loss list into oracle_signal_history. e.g. "
                             "'10' for one round, '5,10,15,20,30' for the "
                             "mechanism sweep across training phases. Empty "
                             "string disables. Payload is bounded (~15 kB "
                             "per client per listed round).")
    parser.add_argument("--log-oracle-signals", action="store_true",
                        help="Opt-in diagnostic logging for the oracle "
                             "noise-detection experiment. Each client logs "
                             "pre-training per-class loss / variance, "
                             "memorization gap (epoch_1 loss - epoch_last), "
                             "update norm, first-batch grad norm; the strategy "
                             "logs cosine vs weighted/simple mean per client "
                             "per round. All dumped into "
                             "pipeline_results['oracle_signal_history']. "
                             "Zero cost when off. Does not change scheduling.")
    parser.add_argument("--trust-weighted-aggregation", action="store_true",
                        dest="trust_weighted_aggregation",
                        help="Enable trust-weighted aggregation (sets "
                             "disable_trust_weighted_aggregation=False). "
                             "By default verified clients contribute "
                             "num_examples only; with this flag they contribute "
                             "behavior_score × num_examples, which under "
                             "trust_signal=pretrain_loss_var downweights noisy "
                             "clients in the verified bucket proportional to "
                             "their inverted pretrain variance. Needed to translate "
                             "trust routing into aggregation weight.")
    parser.add_argument("--arms", default=",".join(ARM_ORDER),
                        help="Comma-separated arms to train. Default is all "
                             "three, which is the historical behaviour. "
                             "Restricting this saves real time: a job is "
                             "len(arms) x len(seeds) runs, so an analysis "
                             "that reads only tavs_skip pays for 3x what it "
                             "uses. '--arms tavs_skip' also avoids the "
                             "matched-rate pass entirely, and with it the "
                             "skip{rate} directory whose name depends on the "
                             "mean observed skip rate of the seeds just run "
                             "-- a different seed set can round to a "
                             "different integer and split or overwrite an "
                             "earlier matched-rate record. Dropping "
                             "random_skip also drops the matched-rate plot "
                             "and the tavs-vs-random delta, which are the "
                             "point of the full pilot.")
    parser.add_argument("--trust-weighting-start-round", type=int, default=1,
                        dest="trust_weighting_start_round",
                        help="Delay trust-weighted aggregation until this round. "
                             "Rounds before it aggregate by num_examples only. "
                             "Default 1 = weight from the first round (existing "
                             "behaviour). FedCNI (ICME 2023) uses a switching "
                             "round Ts=15 of 100 for exactly this reason: the "
                             "early phase is when the network learns the common "
                             "patterns, the late phase is when it memorises noise. "
                             "Trust EMA and routing keep updating during the "
                             "delay, so weighting switches on with warm trust "
                             "scores. No effect without "
                             "--trust-weighted-aggregation.")
    parser.add_argument("--trust-weight-strength", type=float, default=1.0,
                        dest="trust_weight_strength",
                        help="How hard trust weighting pulls, in [0, 1]. The "
                             "score entering the aggregation weight becomes "
                             "1 - strength*(1 - score). 1.0 (default) is the "
                             "existing behaviour; 0.0 reproduces "
                             "weighting-off exactly and is a useful self-check "
                             "arm; 0.5 halves the pull. Use this to sweep the "
                             "weighting dose at a FIXED partition and signal, "
                             "which is the controlled version of comparing two "
                             "different trust signals. No effect without "
                             "--trust-weighted-aggregation.")
    parser.add_argument("--s-max-appearances", type=int, default=4,
                        dest="s_max_appearances",
                        help="Force re-verification after this many rounds in "
                             "which a client was SAMPLED but not verified. "
                             "Default 4. Together with --s-max-rounds this is "
                             "the hard expiry on trust: it fires regardless of "
                             "how trustworthy a client is. SUPERSEDED CLAIM: "
                             "this help once said raising it was the main "
                             "lever on the skip rate and that the weight "
                             "budget was not. The 10-seed sweep disproved "
                             "both. Lifting both caps to 40/40 so the expiry "
                             "never fires moves the skip rate by +0.0 points "
                             "(95%% CI +-0.4). The budget is the limiter: "
                             "pre-demotion gamma is 0.815 against a 0.35 cap "
                             "and it demotes ~5 of every 10 sampled clients. "
                             "See findings/prediction_staleness_sweep.md.")
    parser.add_argument("--s-max-rounds", type=int, default=10,
                        dest="s_max_rounds",
                        help="Force re-verification this many rounds after the "
                             "last verification, regardless of sampling. "
                             "Default 10. The wall-clock half of the staleness "
                             "cap: a rarely-sampled client trips this one long "
                             "before it accumulates appearances, so both caps "
                             "must be raised together to test the expiry at "
                             "all. Doing so does NOT lift the skip rate -- see "
                             "--s-max-appearances.")
    parser.add_argument("--verification-policy", default="tiered",
                        choices=["tiered", "backoff", "uniform"],
                        dest="verification_policy",
                        help="How the scheduler decides who is verified. "
                             "'tiered' (default) is the three-tier scheme "
                             "plus the Phase-2 weight budget -- every result "
                             "on disk used it. 'backoff' replaces Tier 1/2/3, "
                             "the constant p_decoy and the budget with one "
                             "rule: p(verify) = max(p_min, k ** -s) where k "
                             "is the clean streak + 1. Replaying the real "
                             "scheduler over the logged cohorts, backoff at "
                             "s=1.0 skips 53.3%% of client-rounds against "
                             "tiered's 32.2%%, while keeping +6.3 points of "
                             "selectivity (noisy share among verified minus "
                             "among skipped) against tiered's +11.6 and "
                             "+0.7 for simply switching the budget off. That "
                             "replay freezes model weights, so it says "
                             "NOTHING about accuracy -- that is what this "
                             "flag exists to measure.")
    parser.add_argument("--backoff-s", type=float, default=1.0,
                        dest="backoff_s",
                        help="Backoff exponent. p(verify) = k ** -s, so "
                             "higher s backs off faster. MUST be in "
                             "(0.0, 1.0]: sum_k k**-s diverges for s <= 1 "
                             "(every client re-checked forever) and "
                             "CONVERGES for s > 1 (at s=2 a client is "
                             "checked ~1.64 times EVER, then never again). "
                             "The scheduler rejects s > 1. Lower s trades "
                             "skipping for selectivity: s=0.5 gave 36.4%% "
                             "skip at +7.1 points, s=1.0 gave 53.3%% at "
                             "+6.3. No effect unless "
                             "--verification-policy backoff.")
    parser.add_argument("--theta-low", type=float, default=0.3,
                        dest="theta_low",
                        help="Trust floor: a client below it is verified "
                             "unconditionally, BEFORE the backoff roll "
                             "(algo1_tavs_scheduler.py:547-549). Set 0.0 to "
                             "disable the floor and measure the backoff rule "
                             "on its own. Measured at the default 0.3, the "
                             "floor decides 57-58%% of client-rounds and "
                             "backoff only 41-42%%, because label-noise "
                             "clients sit permanently below it (86.9%% of "
                             "their appearances at "
                             "--noisy-client-fraction 0.4). With "
                             "--verification-policy backoff and "
                             "--backoff-key streak this changes ONLY that "
                             "floor; the tiered policy and the trust-span "
                             "backoff key also read theta_low, so it is not "
                             "a clean floor switch for those.")
    parser.add_argument("--backoff-p-min", type=float, default=0.05,
                        dest="backoff_p_min",
                        help="Floor on the verification probability, in "
                             "[0, 1]. This is what replaces the staleness "
                             "caps: without it the backoff tail is unbounded "
                             "and a long-lived client could go very long "
                             "unchecked by luck. At 0.05 a settled client is "
                             "checked about 1 round in 20. No effect unless "
                             "--verification-policy backoff.")
    parser.add_argument("--backoff-key", default="streak",
                        choices=["streak", "trust"],
                        dest="backoff_key",
                        help="What the backoff level k is derived from. "
                             "'streak' (default) uses the clean streak; "
                             "'trust' uses the trust EMA. MEASURED: trust is "
                             "much worse (+0.1 points of selectivity vs "
                             "+6.3), because it is an EMA at alpha=0.7 so "
                             "one bad check moves p(verify) from 0.051 to "
                             "only 0.088, where a streak reset takes it from "
                             "0.050 straight to 1.0. Responsiveness beats "
                             "discriminative power here. Kept for ablation.")
    parser.add_argument("--backoff-k-scale", type=float, default=20.0,
                        dest="backoff_k_scale",
                        help="Only used with --backoff-key trust: scales how "
                             "fast the level rises with trust. Ignored for "
                             "the default streak key. Exposed so the "
                             "trust-keyed ablation is reproducible -- "
                             "without it two runs at different k_scale "
                             "shared one results directory.")
    parser.add_argument("--gamma-budget", type=float, default=0.35,
                        dest="gamma_budget",
                        help="Max share of AGGREGATE WEIGHT that unverified "
                             "(skipped) clients may hold in a round: "
                             "gamma = sum(p_i) / (|V| + sum(p_i)). Default "
                             "0.35. This is the binding limiter on the skip "
                             "rate -- measured over 10 seeds it demotes 200.4 "
                             "of 400 sampled client-rounds, against trust "
                             "eligibility's 10.7. Pre-demotion demand is "
                             "0.815, so the budget is refusing most of it. "
                             "1.0 disables the constraint entirely, which is "
                             "the same as removing it. Raising it WITHOUT a "
                             "--byzantine-fraction arm shows only that "
                             "checking less saves more, which is trivially "
                             "true: pair the two.")
    parser.add_argument("--byzantine-fraction", type=float, default=0.0,
                        dest="byzantine_fraction",
                        help="Fraction of the client pool that is Byzantine. "
                             "Default 0.0 -- every result on disk is "
                             "honest-only, so the staleness, dose, floor and "
                             "schedule findings say NOTHING about behaviour "
                             "under attack. Required to make a gamma_budget "
                             "sweep meaningful, since gamma exists precisely "
                             "to bound unverified influence.")
    parser.add_argument("--attack-types", default="null_space",
                        dest="attack_types",
                        metavar="sign_flip[,alie,...]",
                        help="Comma-separated attacks for the Byzantine "
                             "clients: sign_flip, alie, gaussian, scaling (all "
                             "projection-independent), or the legacy "
                             "null_space / layerwise. Ignored when "
                             "--byzantine-fraction is 0. NOTE these are "
                             "GRADIENT attacks; they are a different threat "
                             "from the label noise the rest of the pipeline "
                             "studies.")
    parser.add_argument("--attack-intensities", default="1.0",
                        dest="attack_intensities",
                        metavar="1.0[,2.0]",
                        help="Comma-separated intensities, CYCLED across the "
                             "attackers. Previously unreachable from here and "
                             "defaulted to '1.0,2.0', which for the scaling "
                             "attack means half the attackers ran the IDENTITY "
                             "transform. What the number means depends on the "
                             "attack: eta for sign_flip (1 = classic flip, <1 "
                             "= inner-product manipulation), lambda for "
                             "scaling, noise fraction for gaussian, z for "
                             "alie. Default '1.0' = one intensity for all.")
    parser.add_argument("--attack-schedule", default="always",
                        dest="attack_schedule",
                        metavar="always|clean_surge|gradual_infiltration|multi_regime",
                        help="WHEN the attackers poison, as opposed to HOW. "
                             "'always' (default) is every round, this repo's "
                             "historical behaviour, so existing results "
                             "reproduce unchanged. The other three are "
                             "ADAPT's on-off threat models (arXiv "
                             "2612.34076v1 pp. 22-23): clean_surge "
                             "(0 -> 0.4 -> 0 of the population, boundaries at "
                             "T/3 and 2T/3), gradual_infiltration (0.1 -> 0.5 "
                             "linear), multi_regime (0.10/0.30/0.50/0.20 over "
                             "four equal blocks). An attacker the schedule "
                             "leaves inactive TRAINS HONESTLY that round. "
                             "--byzantine-fraction must fund the schedule's "
                             "peak (>= 0.4 for clean_surge, >= 0.5 for the "
                             "other two) or the run is refused before it "
                             "starts rather than silently clipped.")
    parser.add_argument("--no-adaptive-evasion", action="store_true",
                        dest="no_adaptive_evasion",
                        help="Make attackers NAIVE: poison every round, even "
                             "when told they are verified. Default is the "
                             "adaptive adversary (stands down under "
                             "inspection), which is the threat model decoy "
                             "verification exists for -- but it cuts the "
                             "EFFECTIVE attack fraction well below the "
                             "nominal --byzantine-fraction, so report the "
                             "effective figure. Use this flag for the "
                             "headline '20%% Byzantine' arm.")
    parser.add_argument("--allow-signal-to-override-detector",
                        action="store_true",
                        dest="allow_signal_to_override_detector",
                        help="Let the trust_signal overwrite the behaviour "
                             "score of clients BVD flagged as outliers. This "
                             "is the pre-fix behaviour and is UNSAFE: measured "
                             "on results/atk_a10_twagg, it left attackers with "
                             "HIGHER trust than honest clients (0.7859 vs "
                             "0.7083), because attackers hold clean labels and "
                             "so score better on pretrain_loss_var. Use only "
                             "to reproduce runs made before the fix.")
    parser.add_argument("--robust-aggregator", default="",
                        dest="robust_aggregator",
                        choices=("", "krum", "trimmed_mean"),
                        help="P5 baseline aggregator replacing the "
                             "trust-weighted path. Sees every update, "
                             "verified or not, which is what these "
                             "algorithms are. Empty (default) keeps TAVS.")
    parser.add_argument("--trimmed-mean-ratio", type=float, default=0.2,
                        dest="trimmed_mean_ratio",
                        help="Fraction trimmed from EACH tail per coordinate.")
    parser.add_argument("--uniform-verify-p", type=float, default=0.1,
                        dest="uniform_verify_p",
                        help="With --verification-policy uniform: the fixed "
                             "verification probability. This is the "
                             "matched-budget comparator every prior FL "
                             "scheme uses.")
    parser.add_argument("--uniform-apply-trust-floor", action="store_true",
                        dest="uniform_apply_trust_floor",
                        help="Give the fixed-rate baseline the same "
                             "theta_low trust floor backoff has. OFF by "
                             "default because the published comparators are "
                             "pure fixed-rate; turn it ON for the paired "
                             "comparison that isolates the decay curve, "
                             "since without it a client the detector has "
                             "punished escapes re-verification under the "
                             "baseline but never under backoff.")
    parser.add_argument("--krum-multi-k", type=int, default=1,
                        dest="krum_multi_k",
                        help="Average the k best-scoring updates "
                             "(multi-Krum). 1 is single Krum, which is the "
                             "WEAKER variant; most of the literature "
                             "reports multi-Krum.")
    parser.add_argument("--audit-floor-q", type=float, default=0.0,
                        dest="audit_floor_q",
                        help="Detector-independent audit floor: every client "
                             "is verified with probability at least q, "
                             "whatever its clean streak. Bounds exposure; "
                             "does not identify anyone. 0.0 (default) is the "
                             "current behaviour.")
    parser.add_argument("--validate-only", action="store_true",
                        dest="validate_only",
                        help="Parse and validate everything, print the "
                             "resolved settings, then exit 0 WITHOUT "
                             "training. Use it before any long run: an "
                             "11-hour job that dies on a mistyped flag "
                             "wastes a night, and argparse errors (e.g. "
                             "--seeds taking a comma-separated list, not "
                             "spaces) are only reported once the command "
                             "is actually run.")
    parser.add_argument("--log-kets-temporal", action="store_true",
                        dest="log_kets_temporal",
                        help="Log KeTS's temporal signal: each client's "
                             "cosine and L2 distance to ITS OWN previous "
                             "update. This is an INSTRUMENT -- it changes "
                             "nothing about aggregation, trust, verification "
                             "or selection, it only records. The point is to "
                             "score a second, orthogonal detector on the same "
                             "runs as BVD, so 'the detector is the ceiling' "
                             "rests on more than one detector. OFF by "
                             "default, and when off no key is written, so "
                             "the per-round record is unchanged. COST: one "
                             "previous update retained per client, "
                             "218.9 MiB at 50 clients on the CIFAR-10 CNN "
                             "(1,147,466 params, float32, measured).")
    parser.add_argument("--detector", default="bvd", dest="detector_mode",
                        choices=("bvd", "synthetic", "oracle"),
                        help="Detector used for the outlier verdict. 'bvd' is "
                             "the real one. 'synthetic' and 'oracle' are "
                             "EXPERIMENTAL CONTROLS that read ground truth so "
                             "detector strength can be swept; they are not "
                             "deployable and their runs are tagged det-*.")
    parser.add_argument("--deterministic-strict", action="store_true",
                        help="Refuse non-deterministic kernels instead of "
                             "warning about them. The existing setting used "
                             "torch.use_deterministic_algorithms(warn_only="
                             "True), which PERMITS a non-deterministic op to "
                             "run after logging a warning -- so a run could "
                             "record deterministic: True and still not be "
                             "reproducible. With this flag the op raises "
                             "instead and names itself, which is the only "
                             "way to find out which one is responsible. "
                             "Expect it to abort the run if such an op is "
                             "reached; that abort IS the diagnosis.")
    parser.add_argument("--bvd-reference-all-sampled", action="store_true",
                        help="Compute BVD's reference centre from every "
                             "SAMPLED client instead of only the verified "
                             "ones. Repairs two measured holes: at a "
                             "verified cohort of 1 the centre is the "
                             "client itself and max_z is 0 by construction "
                             "(12.92%% of scored client-rounds), and at "
                             "cohort 3 the median over 2 others is an "
                             "elementwise MINIMUM, giving a 0.3019 flag "
                             "rate against 0.1435 overall. OFF by default: "
                             "it changes the detector, so a campaign must "
                             "not mix runs with and without it, and tau_z "
                             "was calibrated on the old sigma scale.")
    parser.add_argument("--detector-recall", type=float, default=1.0,
                        dest="synthetic_detector_recall",
                        help="With --detector synthetic: probability an "
                             "ATTACKING client is flagged (the d in the "
                             "renewal analysis).")
    parser.add_argument("--detector-fpr", type=float, default=0.0,
                        dest="synthetic_detector_fpr",
                        help="With --detector synthetic: probability a "
                             "non-attacking client is flagged.")
    parser.add_argument("--alpha-sigma", type=float, default=0.9,
                        dest="alpha_sigma",
                        help="EMA factor for BVD's per-block variance "
                             "estimate. 0.9 (default) is what every run on "
                             "disk used -- it was hardcoded in "
                             "BlockVarianceDetector and unreachable from "
                             "here. Its own measured false-positive rate "
                             "through the early variance ramp is 66.7%% at "
                             "0.9, 24.0%% at 0.5 and 9.3%% at 0.0, and 0.9 "
                             "was chosen for a 100-round horizon; at the 40 "
                             "rounds we actually run, the transient spans "
                             "roughly rounds 6-20. Sweep {0.0, 0.5, 0.9} to "
                             "separate 'BVD is unsuited to this data' from "
                             "'BVD is mis-calibrated for this horizon'.")
    parser.add_argument("--projection-type", default="dense_gaussian",
                        choices=["dense_gaussian", "count_sketch"],
                        dest="projection_type",
                        help="Which ESP projection family generates R_m. "
                             "'dense_gaussian' (default) materialises a "
                             "k_m x d_m table and is what produced every "
                             "result on disk. 'count_sketch' is matrix-free: "
                             "same k_m and same E||y||^2, but O(1) memory "
                             "instead of k_bar x the model (70 MiB for "
                             "cifar_cnn, 0.67 GiB for resnet18 at k_m=16). "
                             "Distortion is set by k_m, not by the family, "
                             "so this is a cost change, NOT a fidelity one.")
    parser.add_argument("--model-type", default="cifar_cnn",
                        choices=["cifar_cnn", "resnet18"],
                        dest="model_type",
                        help="Backbone. Default cifar_cnn (1.15M params), the "
                             "model every result on disk used. 'resnet18' is "
                             "the CIFAR variant (3x3 stride-1 stem, no "
                             "maxpool) with GroupNorm, 11.17M params, and is "
                             "what FedCorr, FedGR and FNBench all use for "
                             "CIFAR-10 -- so it is the setting that makes our "
                             "accuracies comparable with theirs. GroupNorm "
                             "rather than BatchNorm is REQUIRED, not "
                             "stylistic: transport moves weights via "
                             "zip(model.parameters(), ndarrays) and "
                             "BatchNorm's running stats are buffers, so they "
                             "would never reach the server and the evaluated "
                             "global model would keep its initial statistics "
                             "all run. Expect roughly 10x the per-round "
                             "compute of cifar_cnn.")
    parser.add_argument("--streak-score-cutoff", type=float, default=0.8,
                        dest="streak_score_cutoff",
                        help="Behaviour score at or below which a "
                             "verification RESETS the clean streak instead of "
                             "extending it, gating entry to Tier 3. Default "
                             "0.8, which until now was a literal in "
                             "algo1_tavs_scheduler.update_trust -- the only "
                             "threshold in the scheduler with no knob, while "
                             "firing on 19.9%% of all verifications. NOT "
                             "independent of --pretrain-loss-var-rescale: with "
                             "a linear rescale, 'score > cutoff' is exactly "
                             "'raw < t*' for t* = lo + (1 - cutoff)*(hi - lo), "
                             "so the two are one threshold in two "
                             "parameterisations. At (0.6, 1.5) and 0.8, "
                             "t* = 0.780, which keeps 91.2%% of clean "
                             "client-rounds against 62.8%% of noisy ones "
                             "(+28.4 points). Sweeping t* reaches +31.9 at "
                             "0.60, but that optimum was found against "
                             "GROUND-TRUTH noisy labels, so adopting it is "
                             "tuning on the test signal for 3.5 points, on "
                             "one configuration. The shipped 0.780 was not "
                             "chosen that way and is within 3.5 points of it; "
                             "it needs no change. Sweep t*, not one side, and "
                             "report any swept value as label-tuned.")
    parser.add_argument("--trust-weight-floor", type=float, default=None,
                        dest="trust_weight_floor",
                        help="Smallest weight multiplier an ACCEPTED client "
                             "can be reduced to, in [0, 1]. Sets the floor "
                             "for verified inliers AND for promoted clients, "
                             "because promoted clients are about 31%% of "
                             "contributions and their multiplier bottoms out "
                             "at 0.018 -- lifting only inliers would change "
                             "the promoted:verified balance at the same time "
                             "as the inlier dose. Omit it for the historical "
                             "pair (0.05 inlier, 0.0 promoted). Raising it at "
                             "full "
                             "strength separates two explanations the "
                             "strength sweep cannot: whether the harm grows "
                             "with how hard the weighting pulls, or comes "
                             "specifically from clients crushed toward zero "
                             "(the floor can only bind when strength > 1 - "
                             "floor, so full strength is the only arm in that "
                             "sweep where any accepted client nears zero). "
                             "For reference, FedCNI and FedClean weight by "
                             "detected-clean sample count, so a 40%%-noise "
                             "client keeps about 0.6 weight. Does NOT touch "
                             "the outlier branch, so it carries no security "
                             "cost, unlike --trust-weight-strength. No effect "
                             "without --trust-weighted-aggregation.")
    parser.add_argument("--alpha-trust", type=float, default=0.9,
                        help="Trust-EMA damping factor. Default 0.9 (historical). "
                             "Lower (e.g. 0.7) accelerates EMA convergence when the "
                             "cohort visits each client only ~4 times at 20r/10-of-50 "
                             "sampling, at the cost of a noisier trust trajectory.")
    parser.add_argument("--initial-trust", type=float, default=0.25,
                        help="Starting trust for every client. Default 0.25 "
                             "(below theta_low=0.3, so every fresh client is "
                             "verified via the Tier-1 floor). Raising it to e.g. "
                             "0.35 lets the EMA start inside the Tier-2 band and "
                             "trust the per-round signal from round 1 onwards.")
    parser.add_argument("--local-epochs", type=int, default=None,
                        help="Override local_epochs for the oracle experiment. "
                             "Default pulls from PipelineConfig (currently 2).")
    parser.add_argument("--results-dir", default="results/pilot_skip_comparison")
    parser.add_argument("--skip-completed", action="store_true",
                        help="For each (arm, seed), skip re-execution if the arm's "
                             "output_dir already contains a valid pipeline_results.json "
                             "(non-empty server_accuracies). Reconstructs the row from "
                             "the cached JSON so downstream stats and plots match a "
                             "fresh run. Use to resume from an interrupted run without "
                             "redoing completed work. A half-written cache from a "
                             "crash is treated as invalid and re-run.")
    args = parser.parse_args()
    args.seed_list = [int(s) for s in args.seeds.split(",") if s.strip()]
    # Parsed here rather than with argparse `choices` because the value is a
    # comma-separated subset, not one of a fixed set of strings.
    args.arm_list = [a.strip() for a in args.arms.split(",") if a.strip()]
    _unknown = [a for a in args.arm_list if a not in ARM_ORDER]
    if _unknown:
        raise SystemExit(
            f"--arms: unknown arm(s) {_unknown}. Choose from "
            f"{','.join(ARM_ORDER)}."
        )
    if not args.arm_list:
        raise SystemExit("--arms must name at least one arm.")
    # Keep canonical order regardless of how they were typed, so the summary
    # filename for a given arm set is stable.
    args.arm_list = [a for a in ARM_ORDER if a in args.arm_list]
    # Guard: cifar100 has 100 classes and the noise flipper + model head both
    # consult --label-noise-num-classes. A mismatch silently produces a 10-way
    # head on 100-class data (training degenerates) and a noise map that only
    # flips among the first 10 labels. Refuse at parse time.
    _expected_k = {"cifar10": 10, "cifar100": 100}
    _exp = _expected_k.get(getattr(args, "dataset", "cifar10"))
    # Range guards on the two new float flags. Both have a value that is
    # silently destructive rather than loud: gamma_budget=0 empties the
    # promoted set every round (verified 10/10, measured), which IS the
    # full_verify arm wearing a TAVS directory name (gb000); and
    # byzantine_fraction=1.0 leaves num_honest=0, a run with no honest
    # client at all whose accuracy collapse reads as a defence failure.
    if not 0.0 < args.gamma_budget <= 1.0:
        raise SystemExit(
            f"--gamma-budget must be in (0.0, 1.0], got {args.gamma_budget}. "
            f"0 or below demotes every promoted client every round, which "
            f"silently turns TAVS into full verification. Use 1.0 to disable "
            f"the constraint."
        )
    if not 0.0 <= args.byzantine_fraction < 1.0:
        raise SystemExit(
            f"--byzantine-fraction must be in [0.0, 1.0), got "
            f"{args.byzantine_fraction}. At 1.0 there are no honest clients "
            f"left, and above 1.0 num_honest goes negative."
        )
    # Sourced from the registry, not written out again: a hardcoded list
    # here is exactly how sign_flip/alie/gaussian/scaling were rejected
    # after being implemented and wired into the dispatch.
    from src.attacks.projection_independent import (
        PROJECTION_INDEPENDENT_ATTACKS)
    _KNOWN_ATTACKS = ({"null_space", "layerwise", "distributed"}
                      | set(PROJECTION_INDEPENDENT_ATTACKS))
    _bad = [a.strip() for a in str(args.attack_types or "").split(",")
            if a.strip() and a.strip() not in _KNOWN_ATTACKS]
    if _bad:
        raise SystemExit(
            f"--attack-types: unknown {_bad}. Known: "
            f"{sorted(_KNOWN_ATTACKS)}. Without this check the typo reaches "
            f"the Ray worker and raises 'Unknown client type' only after the "
            f"run has started."
        )
    # Refuse an unknown or unfundable schedule HERE, not inside the Ray
    # worker: a clipped run completes and its numbers look like the
    # schedule's, which is worse than a crash.
    _sch = str(getattr(args, "attack_schedule", "always") or "always")
    from src.attacks.attack_schedule import SCHEDULES as _SCHEDULES
    if _sch not in _SCHEDULES:
        raise SystemExit(
            f"--attack-schedule: unknown {_sch!r}. Known: "
            f"{sorted(_SCHEDULES)}."
        )
    if _sch != "always":
        from src.attacks.attack_schedule import schedule_shortfall
        _pool = int(args.num_clients * args.byzantine_fraction)
        _rep = schedule_shortfall(_sch, int(args.rounds),
                                  int(args.num_clients), _pool)
        if _rep["is_clipped"]:
            raise SystemExit(
                f"--attack-schedule={_sch} needs up to "
                f"{_rep['peak_requested_attackers']} attackers active at "
                f"once, but --byzantine-fraction={args.byzantine_fraction} "
                f"gives a pool of {_pool} out of {args.num_clients}. "
                f"{len(_rep['clipped_rounds'])} of {args.rounds} rounds "
                f"would be clipped. Set --byzantine-fraction "
                f">= {_rep['required_byzantine_fraction']}."
            )
    if _exp is not None and int(getattr(args, "label_noise_num_classes", 10)) != _exp:
        raise SystemExit(
            f"--dataset={args.dataset} requires --label-noise-num-classes={_exp}; "
            f"got {args.label_noise_num_classes}."
        )

    # Everything above is validation. Stop here if asked, so a long run's
    # command can be proven correct in a second rather than at hour zero.
    if bool(getattr(args, "validate_only", False)):
        print("VALIDATE-ONLY: the command parses and every check passed.")
        print(f"  seeds            : {args.seed_list}")
        print(f"  arms             : {args.arm_list}")
        print(f"  rounds           : {args.rounds}")
        print(f"  clients          : {args.num_clients} "
              f"(cohort {args.clients_per_round})")
        print(f"  attack           : byz={args.byzantine_fraction} "
              f"types={args.attack_types} "
              f"schedule={getattr(args, 'attack_schedule', 'always')}")
        print(f"  policy           : {args.verification_policy} "
              f"s={getattr(args, 'backoff_s', None)} "
              f"p_min={getattr(args, 'backoff_p_min', None)} "
              f"theta_low={getattr(args, 'theta_low', None)}")
        print(f"  trust signal     : {args.trust_signal} "
              f"rescale={getattr(args, 'pretrain_loss_var_rescale', None)}")
        print(f"  kets temporal    : "
              f"{bool(getattr(args, 'log_kets_temporal', False))}")
        print(f"  results dir      : {args.results_dir}")
        print(f"  output tag       : {_config_tag(args)}")
        return 0

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Two-pass to keep the comparison honest. First pass: every arm that
    # produces its OWN skip rate (full_verify skips 0%; tavs_skip's skip rate
    # emerges from the scheduler). Read TAVS's observed rate, then run
    # random_skip at that rate in pass two.
    #
    # The one-pass fixed-rate mode is preserved via --skip-rate for
    # sensitivity checks but is not a matched-rate comparison.
    # Which arms to actually train. Default is all three (historical
    # behaviour, byte-identical). Restricting matters because an analysis
    # that reads only one arm still pays for all three: at 3 arms x 5 seeds
    # a job is 15 runs, and a tavs_skip-only study wastes 10 of them.
    wanted = list(args.arm_list)

    rows = []
    for seed in args.seed_list:
        for arm in ("full_verify", "tavs_skip"):
            if arm in wanted:
                rows.append(run_one(arm, seed, args, skip_rate=0.0))

    if "random_skip" in wanted:
        tavs_rates = [r["observed_skip_rate"] for r in rows
                      if r["arm"] == "tavs_skip"]
        if args.skip_rate is None and not tavs_rates:
            raise SystemExit(
                "--arms includes random_skip without tavs_skip and no "
                "--skip-rate was given, so there is no rate to match to. "
                "Add tavs_skip to --arms or pass --skip-rate."
            )
        matched_rate = (args.skip_rate if args.skip_rate is not None
                        else float(np.mean(tavs_rates)))
        print(f"\n[matched-rate] tavs_skip     observed skip = {tavs_rates}")
        print(f"[matched-rate] -> random_skip target = {matched_rate:.3f}  "
              f"(matched to tavs_skip mean)")

        for seed in args.seed_list:
            rows.append(run_one("random_skip", seed, args,
                                skip_rate=matched_rate))
        # Path uses the matched rate so different runs do not collide.
        out_dir = (Path(args.results_dir) / f"r{args.rounds}" / _config_tag(args)
                   / f"skip{int(matched_rate*100):02d}")
        summary_name = "pilot_results.json"
    else:
        # No random arm, so there is no matched rate. Writing the summary
        # under skip{rate} would be meaningless, and writing it under the
        # usual name could CLOBBER a matched-rate record from an earlier
        # run: the rate is the mean of the seeds just run, so a different
        # seed set can round to a different integer. That edge is live --
        # sweep_a10_twagg already sits in skip31 while dose_a10_str050 and
        # sched_a10_start15 sit in skip32, from skip rates of 0.3185-0.3210.
        # So park it beside the per-run directories under skip00, named for
        # the arms it covers, where it cannot collide with anything.
        matched_rate = None
        out_dir = (Path(args.results_dir) / f"r{args.rounds}" / _config_tag(args)
                   / "skip00")
        summary_name = f"pilot_results_{'-'.join(sorted(wanted))}.json"

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / summary_name).write_text(json.dumps(
        {"config": {k: v for k, v in vars(args).items()
                    if k not in ("seed_list", "arm_list")},
         "seeds": args.seed_list, "arms": wanted,
         "matched_skip_rate": matched_rate,
         "runs": rows}, indent=2))

    if matched_rate is not None:
        plot_path = out_dir / "pilot_skip_comparison.png"
        make_plot(rows, args, plot_path, matched_rate)
    else:
        plot_path = None
        print(f"\n[arms={','.join(wanted)}] matched-rate plot skipped: it "
              f"compares tavs_skip against random_skip at a matched rate, "
              f"and random_skip was not run.")

    # Compact console report.
    print(f"\n{'=' * 80}")
    print(f"PILOT: trust-based skip vs random skip, no attack, "
          f"{len(args.seed_list)} seeds x {args.rounds} rounds")
    print(f"{'=' * 80}")
    print(f"{'arm':>14} {'late acc (mean+-std)':>26} "
          f"{'verified':>10} {'promoted':>10} {'obs skip':>10}")
    # Only arms that actually ran. summarise() returns nan for a missing arm
    # and paired_delta() has nothing to pair, so printing them would fill the
    # report with nan rows and invite someone to read a blank as a zero.
    for a in [x for x in ARM_ORDER if any(r["arm"] == x for r in rows)]:
        la = summarise(rows, a, "late_accuracy")
        v  = summarise(rows, a, "total_verified")
        p  = summarise(rows, a, "total_promoted")
        os_ = summarise(rows, a, "observed_skip_rate")
        print(f"{a:>14} {la['mean']:>17.3f} +-{la['std']:.3f} "
              f"{v['mean']:>10.0f} {p['mean']:>10.0f} {os_['mean']:>10.2%}")

    # Paired deltas -- the actual test the pilot is trying to run.
    _ran = {r["arm"] for r in rows}
    for a, b in (("tavs_skip", "full_verify"),
                 ("random_skip", "full_verify"),
                 ("tavs_skip", "random_skip")):
        if a not in _ran or b not in _ran:
            continue
        d = paired_delta(rows, args.seed_list, "late_accuracy", a, b)
        signs = f"{max(d['n_negative'], d['n_positive'])}/{len(args.seed_list)} same-sign"
        print(f"\n  {a} - {b}  late-acc delta")
        print("    per seed: " + "  ".join(
            f"s{k}:{v:+.3f}" for k, v in d["per_seed"].items()))
        print(f"    mean {d['mean']:+.4f}   ({signs})")

    # Noise diagnostic: did TAVS put lower trust on the actually-noisy clients?
    # Only meaningful for tavs_skip (full_verify has no scheduler decision and
    # random_skip's trust EMA is not used by the policy). Reported per seed
    # from experiment_summary.json's noise_diagnostic block.
    tavs_rows = [r for r in rows if r["arm"] == "tavs_skip"]
    if tavs_rows and any((r["noise_diagnostic"] or {}).get("noise_injected") for r in tavs_rows):
        print("\n  MECHANISM DIAGNOSTIC (tavs_skip): did trust find the noisy clients?")
        print(f"    {'seed':>4} {'n_noisy':>8} {'mean_trust_noisy':>18} "
              f"{'mean_trust_clean':>18} {'gap(C-N)':>10}    {'bottom-k overlap'}")
        for r in tavs_rows:
            d = r["noise_diagnostic"] or {}
            if not d.get("noise_injected"):
                continue
            mn = d.get("mean_trust_noisy", float("nan")) or float("nan")
            mc = d.get("mean_trust_clean", float("nan")) or float("nan")
            gap = d.get("trust_gap_clean_minus_noisy")
            gap_s = f"{gap:+.4f}" if gap is not None else "   n/a"
            ov = d.get("bottom_k_overlap_with_noisy", 0) or 0
            ovp = d.get("bottom_k_overlap_pct", 0.0) or 0.0
            print(f"    {r['seed']:>4} {d['n_noisy']:>8} "
                  f"{mn:>18.4f} {mc:>18.4f} {gap_s:>10}    "
                  f"{ov}/{d['n_noisy']} ({ovp:.0f}%)")

    print(f"\nPlot: {plot_path}")
    print(f"JSON: {out_dir / 'pilot_results.json'}")


def _reexec_with_hash_seed() -> None:
    """Restart this process with PYTHONHASHSEED set, once.

    WHY A RE-EXEC AND NOT AN ASSIGNMENT. CPython reads PYTHONHASHSEED once,
    at interpreter start-up, to pick its string-hash salt. Setting
    os.environ["PYTHONHASHSEED"] from inside a running process changes only
    what CHILD processes inherit; this interpreter keeps the randomised
    salt it started with. end_to_end_pipeline did exactly that for months,
    so every run recorded `deterministic: True` while string-keyed set and
    dict iteration order still varied run to run. A re-run of one cell
    moved its detector AUC by 0.0718, which is larger than any effect this
    project is trying to measure.

    The only fix available to a Python program is to start a new
    interpreter with the variable already in the environment. The guard is
    the variable itself, so this happens at most once; `os.execve` replaces
    the process, so there is no parent left to wait on and no extra memory.

    Set PYTHONHASHSEED yourself to override, including to "random" if you
    deliberately want the old behaviour.
    """
    if os.environ.get("PYTHONHASHSEED") is not None:
        return
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    print("[determinism] PYTHONHASHSEED was unset; re-executing with "
          "PYTHONHASHSEED=0 so string hashing is stable. "
          "Set it yourself to skip this.", flush=True)
    try:
        os.execve(sys.executable, [sys.executable] + sys.argv, env)
    except Exception as exc:  # noqa: BLE001 - never lose a run to this
        print(f"[determinism] re-exec failed ({type(exc).__name__}); "
              f"continuing WITHOUT a stable hash seed. This run is not "
              f"reproducible.", flush=True)


if __name__ == "__main__":
    _reexec_with_hash_seed()
    main()
