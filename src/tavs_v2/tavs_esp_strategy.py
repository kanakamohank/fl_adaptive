import logging
import random
import time
from typing import Dict, List, Optional, Tuple, Union, Callable
from dataclasses import dataclass
import numpy as np
import torch

import flwr as fl
from flwr.common import (
    FitIns, FitRes, GetPropertiesIns, Parameters, Scalar,
    ndarrays_to_parameters, parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import Strategy

# Import our mathematically proven V2 core
from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler
from src.tavs_v2.algo2_esp_projection import EphemeralStructuredProjection
from src.tavs_v2.algo3_bvd_aggregation import BlockVarianceDetector, UnifiedBayesianAggregator
from src.tavs_v2.per_class_score import decode_vector, per_class_cohort_scores

logger = logging.getLogger(__name__)

@dataclass
class TavsEspConfig:
    gamma_budget: float = 0.35
    theta_low: float = 0.3
    theta_high: float = 0.7
    alpha_trust: float = 0.9
    tau_ramp: float = 5.0

    # Staleness caps: how long a promoted client may go unverified before it is
    # forced back to verification regardless of trust. Trust no longer decays on
    # promotion, so without these a client that once earned high trust would stay
    # promoted forever and never be checked again.
    #
    # These are a SAFETY bound, not a throughput dial. s_max binds only when
    # s_max < gamma_budget/(1-gamma_budget); at gamma_budget=0.35 that needs
    # s_max < 0.54, which is impossible. So the budget sets the saving and these
    # caps set the worst-case exposure window. Both are wanted.
    s_max_appearances: int = 4
    s_max_rounds: int = 10
    # Restores the pre-split trust decay, for before/after comparison only.
    decay_trust_on_promotion: bool = False
    # Bayesian weight steepness. Previously hardcoded at the scheduler default
    # and unreachable from config, despite governing the budget arithmetic.
    c_lambda: float = 8.0
    k_trust: int = 10
    p_decoy: float = 0.15
    decoy_probability: float = 0.15 
    detection_threshold: float = 5.0
    
    # CORNER CASE 1 FIXED: Safe mathematical default for JL Projections
    target_k: int = 2048 
    
    projection_type: str = "structured"
    # EMA factor for BVD's per-block variance estimate sigma_sq. Higher is
    # smoother and slower to adapt. See the forwarding comment in
    # __init__ and algo3_bvd_aggregation.py:200-217 for the measured
    # false-positive table; 0.9 preserves the historical behaviour of every
    # run on disk.
    alpha_sigma: float = 0.9
    # When True (default), a client BVD flagged as an outlier keeps the
    # detector's own behaviour score: no trust_signal branch may raise it.
    # False restores the pre-fix behaviour, where a client-reported
    # statistic overwrote the Byzantine verdict -- needed only to reproduce
    # runs made before this guard existed. See the precedence comment in
    # aggregate_fit for the measured reason this defaults to True.
    detector_verdict_is_final: bool = True
    scheduling_type: str = "csprng"
    min_fit_clients: int = 2
    # Declared explicitly because configure_fit now samples against it. It was
    # previously only ever attached dynamically by the pipeline, which works for
    # a plain dataclass but leaves the contract invisible at the definition.
    min_available_clients: int = 2
    master_key: bytes = b'default_key'
    evaluate_fn: Optional[Callable] = None
    min_inlier_fraction_for_agg: float = 0.25

    # Down-weight flagged clients instead of dropping them outright.
    #
    # Detection is a hard gate: one flagged round costs a client its entire
    # contribution. That is the right response to a confirmed attacker and the
    # wrong one to an honest client near the threshold, and the detector cannot
    # tell them apart -- it reports a continuous distance, then thresholds it.
    #
    # The graded behaviour score already exists and already expresses exactly
    # this: 1.0 for a client the detector considers normal, falling linearly to
    # 0.0 one tau_z beyond the threshold. Weighting by it means a marginal
    # client keeps most of its weight, a clearly anomalous one keeps almost
    # none, and a grossly anomalous one reaches zero -- the same outcome as
    # exclusion, reached continuously.
    #
    # This also removes the cliff that made min_inlier_fraction_for_agg
    # necessary: no round can lose most of its data to the threshold, so there
    # is nothing for the fallback to rescue.
    soft_outlier_weighting: bool = True

    # Tier-1-floor ablation knobs (all three must co-vary to actually
    # remove the floor -- see comments on the corresponding TavsScheduler
    # parameters for why).
    #
    # initial_trust default 0.25 sits below theta_low=0.3, forcing fresh
    # clients into Tier 1 (verified) via tier logic. Raising it above
    # theta_low is necessary but NOT sufficient -- the ramp cap (tau_ramp)
    # and the is_stale bootstrap branch also gate fresh clients.
    initial_trust: float = 0.25
    # bootstrap_verify_new_clients default True preserves the anti-Sybil
    # rule "cannot be promoted on no evidence" -- every fresh client's
    # first appearance goes to V via is_stale, before tier logic even
    # runs. False disables that branch, and is required for the Tier-1
    # floor to actually be removable through initial_trust + tau_ramp.
    bootstrap_verify_new_clients: bool = True

    # Aggregation-weight switch. True = num_examples-only (pure FedAvg).
    # False = legacy behaviour_score/bayesian_posterior-scaled weights.
    #
    # DEFAULT FLIPPED TO TRUE after the n=6 partial ablation. The comparison
    # was (paired seeds 1-6, IID + 40%x30% label noise):
    #   noweight - tavs   : +0.0026 late-acc (5/6 same-sign, p=0.10)
    #   noweight - random : +0.0059 late-acc (5/6 same-sign, p=0.01)
    #   noweight - full   : +0.0009 late-acc (4/6 same-sign, p=0.58)
    # i.e. removing trust weighting did not cost TAVS its edge over random,
    # and on 5/6 seeds slightly improved it. Set False to reproduce the
    # legacy weighting (kept for the ablation arm and for any experiment
    # comparing against an earlier weighted-aggregation result).
    #
    # What the flag does, precisely: when True, both verified_weights and
    # promoted_weights become num_examples-only in aggregate_fit. Under
    # enable_outlier_detection=True in a benign setup, BVD scores nearly
    # every verified client at behaviour_score ~ 1.0, so the verified
    # branch changes little; the dominant effect is that promoted clients
    # are no longer downweighted by bayesian_posterior_weight(trust).
    #
    # Note on isolation: setting this OFF while every other TAVS mechanism
    # stays intact only cleanly isolates the aggregation weight at round 1.
    # From round 2 onwards, the aggregate diverges between the two settings,
    # so downstream trust EMA and scheduling drift. Interpret "one knob" as
    # strict only at t=0.
    disable_trust_weighted_aggregation: bool = True

    # Round at which trust weighting starts taking effect. Rounds strictly
    # BEFORE this use num_examples only, exactly as if
    # disable_trust_weighted_aggregation were True.
    #
    # Why this exists: FedCNI (Wu et al., ICME 2023, Sec. III-E) does not
    # weight by reliability from round 1. It aggregates by data size until a
    # switching round Ts, then switches to clean-count weighting, on the
    # grounds that the early phase is when the network "learns the correct
    # samples which have common patterns" and the late phase is when it
    # memorises noise. They set Ts = 15 of 100 rounds. FedLAW (ICLR 2026)
    # reaches the opposite schedule -- it learns weights only during the
    # first 20 rounds and then freezes them -- so the two published systems
    # agree that WHEN the weighting applies matters, and disagree on which
    # half. Our runs have applied it from round 1 throughout, which is
    # neither. This flag makes the schedule a measurable variable.
    #
    # 1 (the default) means "from the first round", i.e. the existing
    # behaviour, so this field is a no-op unless set. Values <= 1 are
    # treated as 1 rather than rejected, since "start at round 0" is the
    # same request.
    #
    # Scope: this gates the WEIGHT only. The trust EMA, BVD, routing and
    # tiering all keep running and updating during the delay, so by the
    # time weighting switches on, trust scores are already warm. That is
    # deliberate -- it matches FedCNI, whose noise levels are tracked from
    # the start and only enter the aggregation at Ts -- but it does mean
    # this flag does not isolate "no trust machinery at all before Ts".
    trust_weighting_start_round: int = 1

    # How far trust weighting is allowed to move a client from its fair
    # (num_examples) share. The score entering the weight becomes
    #
    #     score' = 1 - strength * (1 - score)
    #
    # so strength=1.0 is the existing behaviour, strength=0.0 reproduces
    # weighting-off exactly (every score' = 1), and 0.5 halves the pull.
    #
    # Why a continuous dial rather than another on/off arm: the claim that
    # the harm under a skewed partition grows WITH how hard the weighting
    # pulls currently rests on one matched pair of runs that happen to use
    # two different trust signals, so signal and strength are confounded.
    # This dial varies strength alone, inside one signal, at one partition,
    # which is the controlled form of that comparison. strength=0 is also a
    # self-check: it must land on the weighting-off result, and if it does
    # not, something other than the weight is differing between the arms.
    #
    # Applied BEFORE the 0.05 inlier floor, so the floor still protects a
    # client the detector accepted. Note the floor binds very unevenly by
    # partition -- 49% of IID clients score 0 and get floored, versus 0.3%
    # at Dirichlet(0.3) -- so a strength sweep moves the IID and non-IID
    # arms by different absolute amounts even at the same strength.
    #
    # SAFETY: this scales the OUTLIER down-weighting as well, so at 0.5 a
    # client BVD flagged keeps half a clean client's weight, and at 0.0 it
    # keeps all of it. That is forced by the strength=0 == weighting-off
    # requirement (see the verified_weights comment in aggregate_fit) and is
    # fine for a benign dose study, but it means a value below 1.0 partially
    # disables the Byzantine defence. aggregate_fit logs a warning at round 1
    # when this is set. Never use strength < 1.0 for a run making a security
    # claim; sweep the dose with byzantine_fraction=0 only.
    trust_weight_strength: float = 1.0

    # Smallest weight multiplier an ACCEPTED (inlier) client can be reduced
    # to. 0.05 is the historical value, so this field is a no-op unless set.
    #
    # Why it is worth varying: the strength sweep showed the harm is
    # super-linear -- strength 0.25 and 0.50 cost nothing while 1.0 costs
    # ~0.007 at the last10 endpoint. But the inlier weight is
    # max(floor, 1 - strength*(1 - score)), so the floor can only ever bind
    # when strength > 1 - floor: at strength 0.5 the minimum multiplier is
    # already 0.5, well above 0.05. Full strength is therefore the ONLY arm
    # in the sweep where any accepted client's weight approaches zero, which
    # leaves two explanations indistinguishable:
    #
    #   (a) harm grows super-linearly with how hard the weighting pulls, or
    #   (b) harm comes specifically from clients crushed toward zero.
    #
    # Raising this floor at full strength separates them. Under (a), the
    # floor should not matter. Under (b), the harm should shrink as the floor
    # rises. (b) is the interesting case because it is exactly how the
    # published methods differ from us: FedCNI (ICME 2023) and FedClean
    # (ICML 2025) weight by the client's count of detected-clean samples, so
    # a client with 40% label noise keeps roughly 0.6 weight and can never
    # be silenced, whereas our score can take it to 0.05 -- about 12x more
    # aggressive.
    #
    # Scope: this does NOT touch the outlier branch, which stays unfloored
    # so a flagged update can still reach zero weight (see the
    # soft_outlier_weighting comment in aggregate_fit). So a floor sweep
    # bounds the contribution of crushed INLIERS only; if the harm survives
    # a high floor, flagged clients are the remaining candidate and need a
    # separate arm. Keeping the Byzantine path untouched is deliberate --
    # unlike trust_weight_strength, this flag carries no security cost.
    #
    # Values are clamped to [0, 1]. A floor of 1.0 disables inlier
    # down-weighting entirely without disabling the outlier path, which is a
    # cleaner control than turning weighting off wholesale.
    trust_weight_floor: float = 0.05

    # Smallest weight multiplier a PROMOTED client can be reduced to.
    #
    # Default 0.0 is the historical behaviour: promoted weights were never
    # floored. That is not the same as "never small" -- the multiplier is
    # sigmoid(c_lambda*(trust - 0.5)), which at the default c_lambda=8
    # bottoms out at 0.018, BELOW the 0.05 inlier floor.
    #
    # It exists as its own field so the default pair (0.05, 0.0) reproduces
    # every historical run exactly. The pilot CLI sets BOTH from one
    # --trust-weight-floor flag, because a floor sweep that lifted only
    # verified inliers would change the promoted:verified balance at the
    # same time as the inlier dose -- promoted clients are about 31% of
    # contributing clients on these runs, so that is a first-order
    # confound, not a detail.
    promoted_weight_floor: float = 0.0

    # Master switch for BVD outlier detection.
    #
    # Off means every verified client is treated as an inlier and scores 1.0.
    # Two uses:
    #   1. A true centralised-vs-federated comparison. With detection on, the
    #      federated arm discards updates, so the comparison measures the
    #      detector as much as it measures federation.
    #   2. Isolating the detector's cost. With zero attackers every rejection is
    #      a false positive by construction -- 26.3% of verified clients under
    #      IID data, where clients are near-identical and nothing should be
    #      flagged at all.
    # Leave ON for any run making a security claim: this disables the Byzantine
    # defence entirely.
    enable_outlier_detection: bool = True
    # Compute BVD's reference centre from every SAMPLED client rather than
    # only the verified ones. Default False so the committed long500 cells
    # stay reproducible; see detect_outliers() for what it repairs and why
    # a campaign must not mix the two settings.
    bvd_reference_all_sampled: bool = False

    # Which signal drives the trust EMA when a client is verified.
    #   "bvd"                 (default, historical) -- BVD's behavior_score from
    #                         detect_outliers (Z-score vs cohort median). Across
    #                         pair-flip 15/30% and CIFAR-10N random1 (5 seeds),
    #                         this did not separate noisy from clean clients.
    #   "small_loss_fraction" -- the client's self-reported fraction of a local
    #                         held-out val set the INCOMING global model fits
    #                         (correct predictions / val_size). Clean clients
    #                         should report higher; noisy clients lower because
    #                         ~17% of their val labels disagree with what the
    #                         federation taught the model. One scalar per client
    #                         per round; keeps the T1/T2/T3 structure unchanged.
    #                         Honest-but-noisy threat model only: a malicious
    #                         client could spoof the number.
    #   "pretrain_loss_var"   -- per-sample loss variance from ONE no-grad
    #                         forward pass on the fresh global weights before
    #                         any local step. Winner of the n=5-seed oracle
    #                         sweep (AUROC 0.98+ at effective flip rates
    #                         >=3%, same math on CIFAR-10 and CIFAR-100).
    #                         HIGHER variance => NOISIER client => LOWER
    #                         trust, so the raw signal is inverted before the
    #                         EMA. BVD's max_z / behavior_score keep being
    #                         computed and logged in scheduling_history even
    #                         under this signal, so the two can be compared
    #                         side by side without a second run.
    #   "per_class_loss_var"  -- the same per-sample loss variance, but
    #                         computed SEPARATELY PER CLASS and normalised
    #                         against what the rest of the cohort reports for
    #                         that same class (FedNoRo IJCAI 2023 Sec. 4.1).
    #                         Pooled variance collapses under class imbalance
    #                         -- a clean client holding rare classes shows a
    #                         wide spread that mimics a noisy one -- which is
    #                         why it scores AUROC 0.734 on Dirichlet(0.3) and
    #                         inverts to 0.436 on milder noise. Measured on
    #                         the same logs, the per-class form reaches 0.899.
    #                         Self-normalising: needs no rescale window,
    #                         unlike "pretrain_loss_var". Cohort-relative, so
    #                         it assumes each round's cohort is a mix of clean
    #                         and noisy clients -- see per_class_score.py.
    trust_signal: str = "bvd"
    # Optional linear rescaling of the raw small_loss_fraction (val-accuracy)
    # value BEFORE it enters the trust EMA. Needed because raw val-accuracy
    # on a 55%-trained model lands around 0.3-0.6, which under
    # (alpha_trust=0.9, initial_trust=0.25) never climbs above theta_low=0.3
    # in 20 rounds -- the Tier-1 floor then routes everyone to Verified and
    # the signal is clamped out of existence. (This is what we saw at the
    # first SLF seed=1 run: skip rate collapsed from 46% to 9%.)
    #
    # When rescale_lo < rescale_hi, maps val_acc linearly into [0, 1]:
    #   rescaled = clip((val_acc - rescale_lo) / (rescale_hi - rescale_lo), 0, 1)
    # So setting (0.3, 0.7) stretches the useful 0.3-0.7 window of val-acc
    # across the full trust range and sends clients outside it to the floor
    # or ceiling. Default (0.0, 1.0) is a no-op pass-through.
    small_loss_rescale_lo: float = 0.0
    small_loss_rescale_hi: float = 1.0
    # Linear rescale window for the pretrain_loss_var signal before it enters
    # the trust EMA. Maps raw variance in [lo, hi] -> trust in [1, 0] (note:
    # inverted; higher variance = lower trust). Values outside [lo, hi] clip
    # at the ends. Provisional CIFAR default (0.5, 3.0) based on the oracle
    # sweep: clean clients land ~0.6-1.5, noisy ~1.8-3.5 at effective flip
    # rates >=10%. (0.0, 1.0) is a no-op pass-through that would clamp every
    # realistic variance to zero trust, so the pilot's default is the useful
    # window, not pass-through.
    pretrain_loss_var_rescale_lo: float = 0.5
    pretrain_loss_var_rescale_hi: float = 3.0
    # Behaviour score at or below which a verification RESETS the clean
    # streak rather than extending it, gating entry to Tier 3. Previously a
    # literal 0.8 in algo1_tavs_scheduler.update_trust, which made it the
    # only threshold in the scheduler with no knob -- while firing on 19.9%
    # of all verifications.
    #
    # It is NOT independent of the two fields above. With a linear rescale,
    # "score > cutoff" is exactly "raw < t*" for
    #
    #     t* = rescale_lo + (1 - streak_score_cutoff) * (hi - lo)
    #
    # so the window and the cutoff are two parameterisations of one
    # threshold. At the pilot's window (0.6, 1.5) and cutoff 0.8, t* = 0.780.
    # Measured over 2716 verifications of the a=1.0 runs, that keeps 91.2% of
    # clean client-rounds against 62.8% of noisy ones (+28.4 points).
    #
    # Sweeping t* reaches +31.9 at t* = 0.60, but that optimum was found by
    # maximising separation against ground-truth noisy labels, which the
    # scheduler cannot see and which the experiment exists to test. Chasing
    # it is tuning on the test signal for 3.5 points, measured on one
    # configuration. The shipped 0.780 was not chosen that way and is within
    # 3.5 points of it. Sweep t*, not one side of it -- and if you do, say
    # in the writeup that the value was label-tuned.
    streak_score_cutoff: float = 0.8
    # Which scheduling policy the scheduler runs. "tiered" is the historical
    # three-tier scheme plus the Phase-2 weight budget and is the default, so
    # every result on disk keeps its meaning. "backoff" replaces Tier 1/2/3,
    # the constant p_decoy AND the budget with one rule:
    #     p(verify) = max(backoff_p_min, k ** -backoff_s),  k = streak + 1
    # See docs/PARAMETERS.md and algo1_tavs_scheduler for why backoff_s may
    # not exceed 1.0 (above 1 the total expected checks per client converges,
    # so a client stops being verified at all after finitely many checks).
    verification_policy: str = "tiered"
    backoff_s: float = 1.0
    backoff_p_min: float = 0.05
    backoff_key: str = "streak"
    backoff_k_scale: float = 20.0
    # Detector-independent audit floor (P4): p(verify) >= q for every
    # client whatever its streak. Bounds exposure; does not identify
    # anyone. Default 0.0 leaves every existing run unchanged.
    audit_floor_q: float = 0.0
    # P5 baselines. "" keeps the trust-weighted path (default, unchanged).
    robust_aggregator: str = ""
    trimmed_mean_ratio: float = 0.2
    # Krum's assumed attacker count f, as a fraction. The simulation knows
    # the truth, so passing it makes Krum a GENEROUS baseline -- stronger
    # than a real defender who must guess. Report it as such.
    byzantine_fraction_hint: float = 0.0
    # KeTS temporal signal: log each client's cosine and L2 distance to ITS
    # OWN previous update, so a second, orthogonal detector can be scored on
    # the same runs as BVD. See src/tavs_v2/kets_temporal_signal.py.
    #
    # DEFAULT FALSE. When off, nothing is stored and no key is written, so a
    # run is byte-identical to one produced before this existed. It is an
    # INSTRUMENT: it never changes aggregation, trust, verification or
    # selection.
    log_kets_temporal: bool = False
    # NOTE on scope of "byte-identical": the per-round scheduling_history
    # record is unchanged when this is off (no key is written). The run's
    # stored CONFIG is not: pipeline_results.json dumps asdict(tavs_config),
    # so every run now carries log_kets_temporal=False. That is a config
    # key, not a measurement, and no analysis reads it -- but the honest
    # claim is "the per-round record is unchanged", not "byte-identical".
    uniform_verify_p: float = 0.1
    uniform_apply_trust_floor: bool = False
    krum_multi_k: int = 1
    # Oracle-only: config-ids ("honest_XX") of clients the pipeline KNOWS to
    # be clean (did not inject label noise). Pushed by the pipeline before
    # the simulation starts; empty means no oracle info is available and the
    # clean-oracle cosine block is a no-op. Used ONLY for diagnostic logging
    # in aggregate_fit's oracle block (`cosine_vs_clean_oracle_mean`) -- MUST
    # NOT affect scheduling or aggregation. The field is a frozenset to make
    # it visually and syntactically obvious that scheduling code touching it
    # would be a type error.
    oracle_clean_client_config_ids: frozenset = frozenset()

    # DETECTOR STRENGTH AS A CONTROLLED VARIABLE (thesis plan P3).
    #
    # The scheduler's cost/delay trade-off is a function of the detector's
    # per-check detection probability d (docs/ANALYSIS.md P0.1). With only
    # BVD we observe one value of d and cannot tell a scheduler result from
    # a detector artefact -- the obvious examiner objection to the
    # skip-rate-parity finding. These modes make d a dial.
    #
    #   "bvd"       the real detector. Default; every result on disk used it
    #               and nothing below runs.
    #   "synthetic" flags each verified client by a coin weighted on GROUND
    #               TRUTH: an attacking client is flagged with probability
    #               `synthetic_detector_recall`, a non-attacking one with
    #               `synthetic_detector_fpr`. This is the only way to sweep d
    #               while holding the schedule fixed.
    #   "oracle"    synthetic with recall 1.0 and fpr 0.0.
    #
    # THESE ARE EXPERIMENTAL CONTROLS AND NOT DEPLOYABLE. They read whether
    # a client actually attacked, which no real server knows. A run using
    # them is tagged in its results directory and warns every round, so a
    # synthetic-detector number can never be mistaken for a defence result.
    detector_mode: str = "bvd"
    synthetic_detector_recall: float = 1.0
    synthetic_detector_fpr: float = 0.0
    # Opt-in diagnostic logging for the oracle noise-detection experiment.
    # When True, clients add per-(round, cid) signals to fit metrics and the
    # strategy dumps them into pipeline_results['oracle_signal_history'].
    # Signals logged: per_class_pretrain_loss (len=num_classes, NaN for absent
    # classes), per_class_pretrain_count, pretrain_loss_mean/var,
    # memorization_gap (first-epoch loss minus last), update_norm,
    # first_batch_grad_norm, and server-side cosine_vs_weighted/simple_mean.
    # Not used for scheduling; off by default so existing runs are unchanged.
    log_oracle_signals: bool = False
    # One-off: dump per-sample pretrain losses at these specific rounds for
    # EVERY verified client. Used only to produce the mechanism
    # visualisation (clean = unimodal loss hist; noisy = bimodal/shifted).
    # Empty tuple disables; e.g. (10,) replicates the earlier single-round
    # dump, and (5, 10, 15, 20, 30) collects at multiple phases across
    # training. Bounded: ~5 rounds × 10 clients × 900 samples ≈ 45k floats
    # per seed per round.
    log_per_sample_losses_at_rounds: Tuple[int, ...] = ()

    # Re-draw the per-round cohort with our own seeded RNG instead of relying on
    # Flower's module-level one, which the run seed does not reach. Without this
    # the same seed produced different cohorts across runs.
    deterministic_sampling: bool = True
    sampling_seed: int = 0

    # Reject unverified updates pointing against the verified cohort's proposed
    # direction. Complements clipping, which bounds distance but not direction:
    # an update inside the clip ball can still point the opposite way.
    # Default OFF on measured evidence. With zero attackers present the gate
    # rejected 42.9% of promoted updates at 20 rounds and 25.8% at 60 -- all
    # honest, since there was nothing else to reject. Logging the raw cosines
    # showed why: the threshold of 0.0 would also reject 20.9% of VERIFIED
    # clients, i.e. it cuts through the middle of the honest distribution rather
    # than isolating anomalies (honest verified median was only +0.155 at
    # data_alpha=0.3, so honest clients are near-orthogonal to their own
    # consensus). Against that measured cost stands no measured benefit: the gate
    # has never been observed catching an attack that clipping missed, because
    # every attack in the suite is large-magnitude and clipping already contains
    # it. Re-enable when there is an adversary it demonstrably catches.
    cosine_filter_promoted: bool = False
    # Minimum cosine to the verified movement. 0.0 rejects only updates actively
    # pulling backwards, which is the unambiguous case; raising it also rejects
    # merely-orthogonal updates and will start catching honest heterogeneity.
    # Calibrating from the logged distribution: admitting 95% of verified clients
    # needs -0.152, not 0.0.
    promoted_cosine_min: float = 0.0

    # Bound how far an unverified (promoted) update may deviate from the verified
    # consensus before it is projected back onto that ball. gamma_budget bounds
    # only the WEIGHT promoted clients carry, never the MAGNITUDE of what they
    # carry, so without this a promoted client inside the budget can still
    # dominate the aggregate outright. Exposed as a flag so the clipped and
    # unclipped variants can be run as a controlled ablation.
    clip_promoted_updates: bool = True
    # Radius as a multiple of the verified cohort's median deviation.
    #
    # 2.0 measured on CIFAR-10 at data_alpha=0.3 with layerwise/distributed
    # attackers: it clipped 0 of 57 promoted updates with no attacker present
    # and 16 of 48 under a 25% Byzantine fraction, i.e. it fires on roughly the
    # attacker population and is inert on honest cohorts. At 1.0 it clipped
    # ~97% in BOTH cases, behaving as blanket normalisation rather than an
    # outlier filter. Containment is nearly independent of the factor in this
    # range, so the looser radius costs nothing against gross attacks.
    #
    # This is an empirical value for that setup, not a universal constant: it
    # depends on the ratio between honest heterogeneity and attack magnitude.
    # The radius itself is self-calibrating (a multiple of the cohort's own
    # median deviation), which is what makes it transfer at all.
    promoted_clip_factor: float = 2.0

class LegacyAnalyticsBridge:
    def __init__(self, round_num, outliers, trust_scores, p_ids, execution_time_ms,
                 tiers=None):
        self.round_number = round_num
        self.byzantine_detected = list(outliers)
        self.consensus_achieved = True
        self.projection_time_ms = 0.0   
        self.detection_time_ms = 0.0
        self.aggregation_time_ms = execution_time_ms
        self.promoted_count = len(p_ids)
        
        class MockSchedulingDecision:
            def __init__(self, scores, p_ids, tiers):
                self.trust_scores = scores.copy()
                # Real tier from the scheduler when available. The old fallback
                # (3 if promoted else 1) is kept only for callers that cannot
                # supply it, and is a promoted flag, NOT a tier.
                self.tier_assignments = dict(tiers) if tiers else {
                    cid: (3 if cid in p_ids else 1) for cid in scores.keys()}

        self.scheduling_decision = MockSchedulingDecision(trust_scores, p_ids, tiers)

class TavsEspStrategy(Strategy):
    def __init__(self, config, model_structure=None):
        super().__init__()
        self.config = config.tavs_config if hasattr(config, 'tavs_config') else config
        
        self.model_blocks = {}
        self.block_shapes = {}
        self.model_structure = model_structure
        
        if model_structure and hasattr(model_structure, 'blocks'):
            for b in model_structure.blocks:
                self.model_blocks[b['name']] = b['num_params']
                self.block_shapes[b['name']] = b['shape']
        else:
            self.model_blocks = {"full_model": 150000}
            self.block_shapes = {"full_model": (150000,)}

        self.scheduler = TavsScheduler(
            gamma_budget=getattr(self.config, 'gamma_budget', 0.35),
            theta_low=getattr(self.config, 'theta_low', 0.3),
            theta_high=getattr(self.config, 'theta_high', 0.8),
            alpha_trust=getattr(self.config, 'alpha_trust', 0.9),
            tau_ramp=getattr(self.config, 'tau_ramp', 5.0),
            k_trust=getattr(self.config, 'k_trust', 10),
            p_decoy=getattr(self.config, 'p_decoy', getattr(self.config, 'decoy_probability', 0.15)),
            c_lambda=getattr(self.config, 'c_lambda', 8.0),
            master_key=getattr(self.config, 'master_key', b'default_key'),
            s_max_appearances=getattr(self.config, 's_max_appearances', 4),
            s_max_rounds=getattr(self.config, 's_max_rounds', 10),
            decay_trust_on_promotion=getattr(self.config, 'decay_trust_on_promotion', False),
            initial_trust=getattr(self.config, 'initial_trust', 0.25),
            bootstrap_verify_new_clients=getattr(
                self.config, 'bootstrap_verify_new_clients', True),
            streak_score_cutoff=getattr(
                self.config, 'streak_score_cutoff', 0.8),
            verification_policy=getattr(
                self.config, 'verification_policy', 'tiered'),
            backoff_s=getattr(self.config, 'backoff_s', 1.0),
            backoff_p_min=getattr(self.config, 'backoff_p_min', 0.05),
            backoff_key=getattr(self.config, 'backoff_key', 'streak'),
            backoff_k_scale=getattr(self.config, 'backoff_k_scale', 20.0),
            audit_floor_q=getattr(self.config, 'audit_floor_q', 0.0),
            uniform_verify_p=getattr(self.config, 'uniform_verify_p', 0.1),
            uniform_apply_trust_floor=getattr(
                self.config, 'uniform_apply_trust_floor', False),
        )
        
        self.projector = EphemeralStructuredProjection(
            target_k=getattr(self.config, 'target_k', 2048),
            model_blocks=self.model_blocks,
            master_key=getattr(self.config, 'master_key', b'default_key'),
            # projection_type was previously NOT forwarded, so the config
            # field existed and selected nothing: every run on disk used the
            # dense Gaussian whatever it said. Forwarding it keeps that
            # behaviour ("structured" maps to dense_gaussian in the
            # projector) and makes "count_sketch" selectable.
            projection_type=getattr(self.config, 'projection_type',
                                    'dense_gaussian'),
        )
        
        self.detector = BlockVarianceDetector(
            tau_z=getattr(self.config, 'detection_threshold', 5.0),
            # alpha_sigma was previously NOT forwarded, so BVD always ran at
            # its constructor default of 0.9 and the constant was
            # unreachable from any config or CLI. Its own docstring records a
            # 66.7% false-positive rate through the early variance ramp at
            # 0.9, versus 24.0% at 0.5 and 9.3% at 0.0, and justifies 0.9 on
            # a 100-ROUND horizon ("~16 updates out of ~520"). Every run on
            # disk is 40 rounds, where the transient covers roughly rounds
            # 6-20. Making it settable is what lets that be tested instead
            # of assumed.
            alpha_sigma=float(getattr(self.config, 'alpha_sigma', 0.9)),
        )
        
        self.round_analytics = []

        # Attack provenance, accumulated across the whole run and ALWAYS ON
        # (not gated behind log_oracle_signals). Attacker clients report
        # attack_executed in their fit metrics; nothing persisted it, so a
        # run whose attackers were never armed was indistinguishable from a
        # no-attack run in the output. results/atk_a10_twagg is exactly that
        # case: 20% null-space attackers, none armed, accuracy delta -0.0021,
        # and the only way to find out was to read the attacker's source.
        self._attack_execution = {
            "client_rounds_reporting": 0,
            "attacker_client_rounds": 0,
            "executed": 0,
            "unarmed": 0,
            "unarmed_reasons": {},
            "attack_types": {},
            # An attacker standing down because it believed it was under
            # inspection is the evasion mechanism working, not a broken
            # attack. Counted separately so the two never get conflated.
            "evaded": 0,
        }

        # DETECTION DELAY: rounds from a client's first EXECUTED attack to the
        # first round the detector flags it.
        #
        # The schedule's whole trade-off is cost against this quantity
        # (docs/ANALYSIS.md P0.1), and nothing measured it, so the delay axis
        # of every claim was analytical only.
        #
        # Two clocks, because they answer different questions and conflating
        # them overstates the defence badly:
        #   communication rounds -- wall-clock exposure, what a deployment
        #       cares about;
        #   appearance-rounds -- rounds in which the client was sampled, the
        #       unit the renewal analysis is written in. At 10-of-50
        #       participation one appearance-round is about 5 communication
        #       rounds, so quoting the analysis's number as if it were
        #       wall-clock understates exposure roughly five-fold.
        #
        # CENSORING IS THE POINT, not an afterthought. An attacker never
        # flagged has no delay, and averaging over only the detected ones is
        # the classic survivorship bias: it would make a detector that
        # catches 14% of attackers look better than one that catches all of
        # them slowly. The censored count is reported alongside, and any
        # consumer that ignores it is reading a biased mean.
        self._detection_delay = {}

        # Centralised evaluation results, recorded per round by evaluate().
        #
        # flwr.simulation.run_simulation() returns None (its signature is
        # literally `-> None`), unlike the legacy start_simulation() which
        # returned a History. Every centralised loss/accuracy the server computed
        # was therefore discarded the moment evaluate() returned, leaving the
        # pipeline with no metrics to extract. The strategy is the only object
        # that observes every evaluation AND survives the simulation, so it is
        # the correct place to accumulate them.
        self.evaluation_history: List[Dict[str, object]] = []

        # Per-round verified/promoted counts as actually scheduled. Consumed by
        # the comparison experiment so its resource claims are measurements.
        self.scheduling_history: List[Dict[str, int]] = []

        # Per-round count of clients the staleness cap forced back to
        # verification, keyed by round. Populated in configure_fit.
        self._forced_stale: Dict[int, int] = {}

        # Server-side record of each round's verified/promoted/decoy sets, so
        # aggregate_fit never has to trust a client's self-report.
        self._round_assignments: Dict[int, Dict[str, set]] = {}

        # Round index, set by configure_fit so cohort sampling can be keyed on it.
        self._current_round = 0

        # Cohort sampling is done in partition-id space, NOT cid space.
        #
        # Flower's simulation runtime assigns each ClientProxy a 64-bit random
        # integer as its cid, and those integers are fresh for every
        # run_simulation() call. Two runs with identical Python seeds and
        # identical strategy config still see different cid strings, so any
        # sampling that keys on cid (including "sorted(cids) + seeded
        # rng.sample") lands on a different set of clients in each arm --
        # verified by a Flower-only probe with the model and data removed.
        #
        # The fix is to sample in a namespace that is identical across arms
        # by construction: the partition-id that we hand each client via
        # node_config. _ensure_partition_map() populates these bidirectional
        # maps once from a GetProperties sweep at the top of round 1; the
        # cohort selector then draws partition-ids and translates back to cids.
        #
        # Status values:
        #   "unbuilt"         - not yet attempted
        #   "ready"           - map built successfully
        #   "not_applicable"  - client manager is a mock (no get_properties on
        #                       its proxies); legacy sorted-cid path is used
        #                       and cross-arm alignment is out of scope
        #                       (unit-test-only)
        #   "failed"          - real Flower manager but the sweep failed. In
        #                       deterministic_sampling mode this raises rather
        #                       than silently falling back, so a Ray race or
        #                       proxy timeout can never invisibly reintroduce
        #                       the cohort-divergence bug the fix targets.
        # Once "ready", "not_applicable", or "failed", the status is latched
        # for the run.
        self._partition_to_cid: Dict[int, str] = {}
        self._cid_to_partition: Dict[str, int] = {}
        self._partition_map_status: str = "unbuilt"

        # Global parameters handed out this round, kept as blocks. The cosine
        # gate needs them as the origin: clients send full parameters, so a
        # "direction" only exists relative to where the round started.
        self._previous_global: Dict[str, torch.Tensor] = {}

    def initialize_parameters(self, client_manager):
        from src.core.models import get_model

        # Dynamically instantiate the correct model type (safe for both Phase 4 and Phase 5)
        model_type = getattr(self.config, "model_type", "cifar_cnn")
        # num_classes was previously hardcoded 10, which forced the server to
        # ship a 10-class model to all clients regardless of dataset. On the
        # CIFAR-100 run this produced a shape mismatch that was silently
        # tolerated on some paths but broke others; align by reading the
        # pipeline-side `num_classes` the pilot pushes into TavsEspConfig.
        num_classes = int(getattr(self.config, "num_classes", 10))
        model = get_model(model_type, num_classes=num_classes)
        
        # ---> THE FIX: Force copy=True and float32 for clean Ray serialization
        return ndarrays_to_parameters(
            [np.array(p.detach().cpu().numpy(), dtype=np.float32, copy=True) for p in model.parameters()]
        ) 

    def _parameters_to_blocks(self, parameters) -> Dict[str, torch.Tensor]:
        """
        Split the global parameter vector into the same blocks client updates use.

        Kept so the cosine gate has an origin: clients submit full parameters, so
        the update client i proposes is (g_i - w_prev), and without w_prev there
        is no direction to compare.
        """
        if parameters is None:
            return {}
        try:
            ndarrays = parameters_to_ndarrays(parameters)
        except Exception:
            return {}

        blocks: Dict[str, torch.Tensor] = {}
        items = list(self.model_blocks.items())
        if len(ndarrays) == 1:
            flat = np.asarray(ndarrays[0], dtype=np.float32).flatten()
            if flat.size != sum(sz for _, sz in items):
                return {}
            off = 0
            for name, size in items:
                blocks[name] = torch.tensor(flat[off:off + size], dtype=torch.float32)
                off += size
        else:
            for i, (name, size) in enumerate(items):
                if i >= len(ndarrays):
                    break
                arr = np.asarray(ndarrays[i], dtype=np.float32).flatten()
                if arr.size != size:
                    return {}
                blocks[name] = torch.tensor(arr, dtype=torch.float32)
        return blocks

    def _ensure_partition_map(self, client_manager) -> None:
        """
        Build cid <-> partition-id maps once, from a synchronous GetProperties
        sweep of every registered ClientProxy.

        The partition-id is what makes cohorts comparable across arms: it is
        assigned deterministically by Flower's simulation node_config and is
        echoed by each client's get_properties(). The cid is a fresh random
        64-bit integer per simulation call, so it cannot be used as a stable
        identity across arms.

        Latches its result into self._partition_map_status:
            "ready"          -- map built, sampling can key on partition-ids
            "not_applicable" -- mock client manager (unit tests); sample
                                cohort falls back to the legacy sorted-cid
                                path with no cross-arm alignment guarantee
            "failed"         -- real manager but the sweep failed; _sample_cohort
                                REFUSES to silently fall back in deterministic
                                mode and raises instead. The point of this
                                latch is that a Ray race or proxy timeout can
                                never invisibly reintroduce the cohort-
                                divergence bug this method was written to fix.

        Once latched, the method is a no-op (which also prevents a failed
        first attempt from being retried at 30s cost every round).

        Deliberately does NOT require partition-ids to form a contiguous
        0..N-1 range. Whatever pids answer are what we sample from -- as long
        as the set is the same across arms (which is true because
        node_config partition-ids are assigned by Flower, not by the
        strategy), sampling on that set gives identical cohorts across arms.
        """
        if self._partition_map_status != "unbuilt":
            return
        if not hasattr(client_manager, "all"):
            self._partition_map_status = "not_applicable"
            return

        expected = getattr(self.config, "min_available_clients", 0) or 0
        if expected and hasattr(client_manager, "wait_for"):
            try:
                client_manager.wait_for(num_clients=expected, timeout=30)
            except Exception as e:
                # wait_for failing means we cannot trust we have all clients;
                # do not silently push through with a partial map.
                logger.error(
                    "partition-map bootstrap: wait_for(%s, timeout=30) raised %s: %s",
                    expected, type(e).__name__, e,
                )
                self._partition_map_failure = (
                    f"wait_for({expected}) raised {type(e).__name__}: {e}")
                self._partition_map_status = "failed"
                return

        proxies = client_manager.all()
        if not proxies:
            logger.error("partition-map bootstrap: client_manager.all() returned empty")
            self._partition_map_failure = "client_manager.all() returned empty"
            self._partition_map_status = "failed"
            return

        # Detect the mock-manager case: at least one proxy without a real
        # get_properties method means we are in a unit test. That is fine but
        # we cannot align cohorts across arms, so mark not_applicable.
        for _cid, proxy in proxies.items():
            if not hasattr(proxy, "get_properties"):
                self._partition_map_status = "not_applicable"
                return

        pid_to_cid: Dict[int, str] = {}
        cid_to_pid: Dict[str, int] = {}
        for cid, proxy in proxies.items():
            try:
                res = proxy.get_properties(
                    ins=GetPropertiesIns(config={}), timeout=30, group_id=None
                )
            except Exception as e:
                logger.error(
                    "partition-map bootstrap: get_properties on cid=%s raised %s: %s",
                    cid, type(e).__name__, e,
                )
                self._partition_map_failure = (
                    f"get_properties on cid={cid} raised {type(e).__name__}: {e}")
                self._partition_map_status = "failed"
                return
            pid = res.properties.get("partition-id") if getattr(res, "properties", None) else None
            if pid is None:
                logger.error("partition-map bootstrap: cid=%s reported no partition-id", cid)
                self._partition_map_failure = f"cid={cid} reported no partition-id"
                self._partition_map_status = "failed"
                return
            pid_int = int(pid)
            if pid_int in pid_to_cid:
                # Two proxies claiming the same partition-id is not a benign
                # skew; refuse rather than silently pick one.
                logger.error(
                    "partition-map bootstrap: duplicate partition-id %s (cids %s and %s)",
                    pid_int, pid_to_cid[pid_int], cid,
                )
                self._partition_map_failure = (
                    f"duplicate partition-id {pid_int} "
                    f"(cids {pid_to_cid[pid_int]} and {cid})")
                self._partition_map_status = "failed"
                return
            pid_to_cid[pid_int] = cid
            cid_to_pid[cid] = pid_int

        if not pid_to_cid:
            self._partition_map_failure = "no proxy reported a partition-id"
            self._partition_map_status = "failed"
            return

        self._partition_to_cid = pid_to_cid
        self._cid_to_partition = cid_to_pid
        self._partition_map_status = "ready"

        # Hand the SCHEDULER the same stable namespace the sampler uses.
        #
        # Measured 2026-12-30: _sample_cohort draws partition-ids and so
        # picked an identical cohort in 500/500 rounds across two runs,
        # while the scheduler's verification roll hashed the cid -- which
        # Flower regenerates from os.urandom every run -- and so differed
        # for 25,000 of 25,000 client-rounds, leaving the verified set
        # agreeing on only 71 of 500 rounds. Fixing the sampler without
        # the scheduler left the run non-reproducible; this closes it.
        if getattr(self, "scheduler", None) is not None:
            self.scheduler.identity_resolver = self._cid_to_partition.get
            # Strict when the run asked to be deterministic, by EITHER
            # flag. Reading only `deterministic_sampling` was fragile:
            # end_to_end_pipeline.py:792 sets it from `config.deterministic`,
            # which ALSO gates torch.use_deterministic_algorithms and
            # cuDNN. Someone turning that off for faster kernels would
            # have silently reverted the verification roll to cid-keying
            # and got one RuntimeWarning in a 45-minute log.
            self.scheduler.require_stable_identity = bool(
                getattr(self.config, "deterministic_sampling", True)
                or getattr(self.config, "deterministic_strict", False))
            logger.info(
                "Scheduler verification roll keyed on partition-id for %d "
                "clients (strict=%s)", len(self._cid_to_partition),
                self.scheduler.require_stable_identity)

    def _partition_of(self, cid):
        """This client's partition-id, or None if the map cannot resolve it.

        THE one resolution point. `_stable_id` and `_stable_order` both go
        through here; an earlier version of `_order_results` did its own
        `(self._cid_to_partition or {}).get(...)` and so would have
        drifted from `_stable_id` the moment either gained normalisation.
        """
        return (getattr(self, "_cid_to_partition", None) or {}).get(cid)

    def _stable_order(self, cids):
        """`cids` in an order that is the SAME in every run of this config.

        Sorted by partition-id. Clients the map cannot resolve are KEPT
        and sorted last, by cid -- dropping a client would silently change
        the experiment, which is worse than the bug this fixes. That tail
        is cid-ordered and therefore run-random, so it warns: with a real
        partition map it is empty.
        """
        mapped, unmapped = [], []
        for c in cids:
            pid = self._partition_of(c)
            (unmapped if pid is None else mapped).append(c)
        if unmapped and not getattr(self, "_warned_unstable_order", False):
            self._warned_unstable_order = True
            logger.warning(
                "_stable_order: %d of %d clients have no partition-id (map "
                "status=%s); they are ordered by cid, which Flower "
                "regenerates every run, so aggregation over them is NOT "
                "run-invariant.", len(unmapped), len(mapped) + len(unmapped),
                getattr(self, "_partition_map_status", "?"))
        return (sorted(mapped, key=lambda c: self._partition_of(c))
                + sorted(unmapped, key=str))

    def _stable_id(self, cid):
        """The run-invariant identity of a client, for seeding anything.

        Flower's cid is drawn from os.urandom per simulation call, so ANY
        randomness keyed on it is a fresh draw every run. The partition-id
        is assigned by node_config and is the same in every run of the same
        config. Every seed, hash and roll that mentions a client must go
        through here.

        Falls back to the cid when the partition map is not ready (mock
        client managers in unit tests). Under deterministic sampling the
        scheduler refuses that fallback outright -- see
        algo1_tavs_scheduler._csprng_roll -- but this helper is also used
        by paths that must keep working without a map, so it warns rather
        than raising and lets the caller decide.
        """
        pid = self._partition_of(cid)
        if pid is None:
            if not getattr(self, "_warned_stable_id_fallback", False):
                self._warned_stable_id_fallback = True
                logger.warning(
                    "_stable_id: no partition-id for cid %r (map status=%s); "
                    "falling back to the cid, which Flower regenerates every "
                    "run. Anything seeded from this is NOT reproducible "
                    "across runs.", cid, self._partition_map_status)
            return cid
        return pid

    def _sample_cohort(self, client_manager) -> Dict[str, ClientProxy]:
        """
        Select this round's participating clients, keyed by client id.

        Sampling happens in partition-id space whenever the partition map
        builds (`_partition_map_status == "ready"`). That is the path that
        aligns cohorts across arms with the same seed.

        The three failure modes are handled explicitly, NOT by silently
        falling through:
          * "ready"          -> sample partition-ids, translate to cids.
                                Every selected pid MUST resolve to a proxy;
                                if any does not, raise, because the alt-path
                                is exactly the divergent behaviour this
                                method was written to eliminate.
          * "not_applicable" -> legacy sorted-cid path. Unit tests with mock
                                ClientManagers land here; they are already
                                out of scope for cross-arm alignment.
          * "failed"         -> raise in deterministic_sampling mode. Silent
                                fallback here is what would reintroduce the
                                cohort-divergence bug invisibly.
        """
        if not hasattr(client_manager, "sample") or not hasattr(client_manager, "num_available"):
            return dict(client_manager.all())

        num_available = client_manager.num_available()
        requested = getattr(self.config, "min_fit_clients", num_available)
        sample_size = max(1, min(requested, num_available))
        min_num = min(getattr(self.config, "min_available_clients", sample_size), num_available)
        deterministic = getattr(self.config, "deterministic_sampling", True)

        if deterministic:
            self._ensure_partition_map(client_manager)
            status = self._partition_map_status

            if status == "ready":
                # Sort available pids so the rng draws from a stable ordering
                # across arms (the pid SET is stable by construction, but the
                # dict insertion order isn't guaranteed to be).
                available_pids = sorted(self._partition_to_cid.keys())
                k = min(sample_size, len(available_pids))
                if k <= 0:
                    raise RuntimeError(
                        f"_sample_cohort: computed sample_size={sample_size} with "
                        f"{len(available_pids)} partitions available; cannot sample."
                    )
                rng = random.Random(
                    f"{getattr(self.config, 'sampling_seed', 0)}_{self._current_round}"
                )
                selected_pids = rng.sample(available_pids, k)
                proxies = client_manager.all()
                sampled = []
                missing_pids = []
                for pid in selected_pids:
                    cid = self._partition_to_cid[pid]
                    proxy = proxies.get(cid)
                    if proxy is None:
                        missing_pids.append(pid)
                    else:
                        sampled.append(proxy)
                if missing_pids:
                    raise RuntimeError(
                        f"_sample_cohort: partition-map contained {len(missing_pids)} "
                        f"partition-ids whose cids are no longer in client_manager.all(): "
                        f"{missing_pids}. Refusing to fall back to a divergent "
                        f"code path silently."
                    )
                return {p.cid: p for p in sampled}

            if status == "failed":
                # Loud on purpose. Do NOT let the divergent legacy path run
                # under deterministic sampling.
                # Carry the ORIGINATING failure into the message. Without
                # it this reads as a TAVS bug when the real cause is usually
                # environmental -- e.g. Ray refusing to create objects
                # because the local disk is over its 95% threshold, which
                # fails get_properties and only then trips this guard.
                raise RuntimeError(
                    "Partition-map bootstrap failed; refusing to fall back to "
                    "the legacy sorted-cid path in deterministic_sampling mode "
                    "because that path does not align cohorts across arms. "
                    f"Underlying cause: "
                    f"{getattr(self, '_partition_map_failure', 'unknown')}"
                )
            # status == "not_applicable" (mock manager): fall through to the
            # legacy path below.

        sampled = client_manager.sample(num_clients=sample_size, min_num_clients=min_num)

        # Legacy fallback: sort cids and re-draw with our own seeded RNG.
        # Only reached for mock ClientManagers (not_applicable) or with
        # deterministic_sampling explicitly disabled. Not stable across arms
        # in a real Flower simulation; that is what the partition-id path is
        # for.
        if deterministic and hasattr(client_manager, "all"):
            pool = sorted(client_manager.all().values(), key=lambda p: p.cid)
            if len(pool) >= sample_size:
                rng = random.Random(
                    f"{getattr(self.config, 'sampling_seed', 0)}_{self._current_round}"
                )
                sampled = rng.sample(pool, sample_size)

        return {proxy.cid: proxy for proxy in sampled}

    def configure_fit(self, server_round: int, parameters: Parameters, client_manager: fl.server.client_manager.ClientManager):
        self._current_round = server_round
        self._previous_global = self._parameters_to_blocks(parameters)
        # Sample the per-round cohort BEFORE scheduling.
        #
        # This previously used client_manager.all(), which made every client in
        # the federation train every round and silently ignored
        # clients_per_round / min_fit_clients. Partial participation is a
        # defining property of FL, and it also changes what TAVS is measured on:
        # with full participation the scheduler never has to choose between
        # clients, so the verification budget it manages is unrepresentative.
        available_clients = self._sample_cohort(client_manager)
        client_ids = list(available_clients.keys())

        if not client_ids:
            return []

        # Snapshot who the staleness cap forced into V, BEFORE aggregate_fit's
        # update_trust resets the clocks. Measured after the fact this is always
        # zero, because verification is exactly what clears staleness.
        forced = sum(1 for cid in client_ids
                     if self.scheduler.is_stale(cid, server_round))

        V, P, D = self.scheduler.schedule_verifications(client_ids, server_round)
        self._forced_stale[server_round] = forced
        logger.info(
            f"Round {server_round} Scheduling: {len(V)} Verified "
            f"({len(D)} of them decoys), {len(P)} Promoted"
        )

        # `sampled` records the full cohort this round, independent of how
        # the scheduler split it. Previously omitted; cohort-composition
        # analyses that want "who was in the cohort" would otherwise need to
        # reconstruct it from V ∪ P ∪ D round-by-round, and ad-hoc probes
        # that read `.get("sampled")` would silently see no cohort. Decoys
        # live inside V (D is a subset of V) so the union here is just V ∪ P.
        self._round_assignments[server_round] = {
            "verified": set(V), "promoted": set(P), "decoy": set(D),
            "sampled": set(V) | set(P),
        }

        fit_configurations = []
        for cid, client_proxy in available_clients.items():
            if cid not in V and cid not in P:
                continue

            # What the client is TOLD, which is not always what the server DOES.
            #
            # A decoy is verified server-side but told it was promoted. That
            # asymmetry is the entire mechanism: an adaptive attacker that
            # behaves honestly whenever it knows it is being checked would
            # otherwise evade every check, and announcing is_verified=True to a
            # decoy hands it exactly that signal. Telling it "promoted" means it
            # attacks, and the hidden verification catches it.
            told_verified = (cid in V) and (cid not in D)

            config_dict = {
                "server_round": server_round,
                "is_verified": told_verified,
                "tavs_assignment": "verified" if told_verified else "promoted",
                "trust_score": float(self.scheduler.get_effective_trust(cid, server_round)),
                "log_oracle_signals": bool(getattr(self.config, "log_oracle_signals", False)),
                "log_per_sample_losses_at_rounds": ",".join(str(r) for r in getattr(self.config, "log_per_sample_losses_at_rounds", ()) or ()),
                "trust_signal": str(getattr(self.config, "trust_signal", "bvd")),
            }
            fit_configurations.append((client_proxy, FitIns(parameters, config_dict)))

        return fit_configurations

    def _parse_client_updates(self, results: List[Tuple[ClientProxy, FitRes]]) -> Dict[str, Dict[str, torch.Tensor]]:
        parsed = {}
        block_items = list(self.model_blocks.items())
        total_expected_params = sum(size for _, size in block_items)

        # Lazy-init the cid -> config-id bridge. Kept per-strategy so it
        # persists across rounds; a client seen once in round 1 stays in the
        # map even if it is not sampled in round 2, which is exactly what a
        # late-run analysis needs to reconstruct trust-vs-noise correlations.
        if not hasattr(self, "cid_to_client_config_id"):
            self.cid_to_client_config_id = {}

        for client_proxy, fit_res in results:
            cid = client_proxy.cid
            # Record cid -> "honest_XX" as soon as we see the client's metric
            # in a FitRes. Falls back to cid itself for clients that never
            # report client_id, which keeps downstream keys well-defined
            # rather than silently missing.
            reported = fit_res.metrics.get("client_id") if fit_res.metrics else None
            if reported:
                self.cid_to_client_config_id[cid] = str(reported)
            elif cid not in self.cid_to_client_config_id:
                self.cid_to_client_config_id[cid] = cid
            ndarrays = parameters_to_ndarrays(fit_res.parameters)
            client_blocks: Dict[str, torch.Tensor] = {}
            
            if len(ndarrays) == 1:
                flat = np.asarray(ndarrays[0], dtype=np.float64).flatten()
                
                # CORNER CASE 4 FIXED: Protect against malformed attacker tensors
                if flat.size != total_expected_params:
                    logger.warning(f"Client {cid} sent {flat.size} params, expected {total_expected_params}. Dropping.")
                    continue
                    
                offset = 0
                for block_name, size in block_items:
                    client_blocks[block_name] = torch.tensor(flat[offset : offset + size], dtype=torch.float32)
                    offset += size
            else:
                # Reject a client whose tensor COUNT does not match the
                # model, the same way the single-array branch above rejects a
                # wrong total size. Without this the loop below just stopped
                # early and produced a partial update: the aggregator seeds
                # its output from the first client's keys, so the missing
                # blocks vanished silently and aggregate_fit died hundreds of
                # lines later on `aggregated_blocks[name]` with a KeyError
                # naming a block and nothing naming the client. That is how
                # the ResNet-18 switch failed -- clients sent 10 tensors
                # against 62 blocks -- and it cost four instrumented runs to
                # find. Fail where the fault is.
                if len(ndarrays) != len(block_items):
                    logger.warning(
                        f"Client {cid} sent {len(ndarrays)} tensors, expected "
                        f"{len(block_items)} blocks. Dropping. (A model-type "
                        f"mismatch between server and client looks exactly "
                        f"like this.)"
                    )
                    continue
                for i, (block_name, size) in enumerate(block_items):
                    if i >= len(ndarrays): break
                    arr = np.asarray(ndarrays[i], dtype=np.float64).flatten()
                    n = min(arr.size, size)
                    t = torch.zeros(size, dtype=torch.float32)
                    if n > 0:
                        t[:n] = torch.tensor(arr[:n], dtype=torch.float32)
                    client_blocks[block_name] = t
            parsed[cid] = client_blocks
        return parsed

    @staticmethod
    def _drop_failed_clients(results, server_round=None):
        """Split results into (kept, failed_cids) on the `error` metric.

        TAVSFlowerClient.fit() catches every training exception and returns
        the UNCHANGED incoming parameters with num_examples=0 and an `error`
        metric. Aggregating that is a silent vote for no-op, and the
        `max(1, int(num_examples))` below would even restore a crashed client
        to full aggregation weight. Nothing else reads the error metric, so
        this is the only place the failure can surface.

        A separate method so it can be tested on its own: an earlier version
        lived inline and a test that merely grepped aggregate_fit's source
        for `.get("error")` passed against a mutation that had removed the
        filtering entirely.
        """
        failed = [proxy.cid for proxy, res in results
                  if (res.metrics or {}).get("error")]
        if not failed:
            return results, failed
        logger.warning(
            f"Round {server_round}: dropping {len(failed)} client(s) whose "
            f"training failed: {failed[:5]}"
        )
        kept = [(proxy, res) for proxy, res in results
                if not (res.metrics or {}).get("error")]
        return kept, failed

    def _order_results(self, results):
        """Client results in a RUN-INVARIANT order.

        MEASURED 2026-12-30/31. With the verification roll already keyed
        on the partition-id, two runs of identical code still differed:
        round 1's per-client detector values were IDENTICAL, but
        server_losses[1] came out 2.304313577664126 vs 2.304313565515409
        -- 1.2e-08 apart. From round 2 every client then trained from a
        slightly different global model, drift accumulated, and at round
        12 it crossed a threshold and flipped a client's verification.
        21 of 500 rounds ended with a different verified set.

        The cause is not a random draw. `aggregate_fit` consumed
        `results` in whatever order Ray delivered them, and floating-point
        addition is not associative: changing the summation order moves
        the sum in the last bits.

        Ordered by `_stable_id`, i.e. the partition-id -- NOT by cid.
        Sorting by cid is what `RandomSkipStrategy` did and it is exactly
        as run-random, because Flower regenerates the cid every run.

        A client with no partition-id is KEPT and sorted last by cid:
        dropping a client would silently change the experiment, which is a
        worse failure than the one being fixed.
        """
        if not results:
            return results
        # Through _stable_order, so there is ONE ordering rule in this
        # class rather than two that can drift apart.
        by_cid = {}
        for proxy, res in results:
            by_cid.setdefault(getattr(proxy, "cid", None), []).append(
                (proxy, res))
        out = []
        for cid in self._stable_order(by_cid.keys()):
            out.extend(by_cid[cid])
        return out

    def aggregate_fit(self, server_round: int, results: List[Tuple[ClientProxy, FitRes]], failures: List[Union[Tuple[ClientProxy, FitRes], BaseException]]):
        if not results:
            return None, {}

        # BEFORE anything reads them. Everything downstream -- the parse
        # below, the nine iteration sites after it, and the rebinding by
        # _drop_failed_clients (which filters without reordering) --
        # inherits this order. See _order_results for the measurement.
        results = self._order_results(results)

        start_time = time.time()
        all_updates = self._parse_client_updates(results)

        # Sample counts, for FedAvg-style weighting below. Flower already carries
        # these in FitRes; they were simply never read.
        # Drop any client whose fit() raised: TAVSFlowerClient's handler
        # returns the UNCHANGED incoming parameters with num_examples=0, so
        # without this the server aggregates a crashed client's stale weights
        # as though they were a real update -- a silent vote for no-op. The
        # `max(1, ...)` below would even restore it to a full aggregation
        # weight. The error never surfaced anywhere, which is why the
        # ResNet-18 failure presented as a KeyError rather than as "every
        # client failed to train".
        results, failed = self._drop_failed_clients(results, server_round)
        if not results:
            logger.error(
                f"Round {server_round}: EVERY client failed to train; "
                f"skipping aggregation rather than inventing an update."
            )
            return None, {"all_clients_failed": len(failed)}
        if failed:
            all_updates = self._parse_client_updates(results)

        num_examples = {proxy.cid: max(1, int(res.num_examples))
                        for proxy, res in results}
        
        # Verified/promoted split comes from the SERVER's own record of what it
        # scheduled, never from the client.
        #
        # This previously read res.metrics["is_verified"], i.e. it asked each
        # client which bucket to put it in. A Byzantine client only had to report
        # is_verified=False to be routed into P_ids -- and promoted clients are
        # never projected and never passed to the detector, so the poison went
        # straight into the aggregate weighted by p_i. The attacker could opt out
        # of the defence by setting one boolean.
        #
        # Clients whose assignment the server has no record of (a stale round, a
        # late reply) fall back to verified, the conservative choice.
        scheduled = self._round_assignments.get(server_round)
        # `returned` is set on BOTH branches: the reference-set logic below
        # reads it, and defining it only in the else branch was a NameError on
        # the stale-round path.
        returned = {proxy.cid for proxy, _res in results}
        if scheduled is None:
            V_ids = set(returned)
            P_ids = set()
        else:
            P_ids = returned & scheduled["promoted"]
            V_ids = returned - P_ids
        
        # WHOSE UPDATES GET PROJECTED. Normally only the verified clients,
        # which is also BVD's reference set -- and that starves the reference
        # when verification is rationed (see detect_outliers' docstring: at a
        # verified cohort of 1, the centre becomes the client itself and
        # max_z is 0 by construction, which covered 12.92% of scored
        # client-rounds and 178 unflaggable attacker-checks in the long500
        # campaign).
        #
        # With bvd_reference_all_sampled, every RETURNED client is projected
        # and used for the centre, while only V_ids are scored and can be
        # flagged. Under server-side detection the server already holds all
        # of these updates, so this costs projections, not trust.
        #
        # DEFAULT FALSE: the committed long500 cells were produced without
        # it and must stay reproducible. A campaign must not mix the two.
        _ref_all = bool(getattr(self.config, "bvd_reference_all_sampled", False))
        _proj_ids = (returned if _ref_all else V_ids)
        projected_updates = {}
        for cid in _proj_ids:
            if cid in all_updates:
                projected_updates[cid] = self.projector.project_client_update(all_updates[cid], server_round)
        # The reference must contain every scored client; a promoted client
        # that did not return is in neither set.
        _reference_ids = (set(projected_updates) if _ref_all else None)
        
        # ---- KeTS temporal signal (instrument only; changes nothing) ----
        # Observes EVERY returned client, not just the verified ones: the
        # signal needs no cohort reference, only the client's own past. That
        # is a real coverage difference from BVD, which can only score where
        # it verified, and measuring it is half the point of logging this.
        _kets_on = bool(getattr(self.config, "log_kets_temporal", False))
        _kets_row = {}
        if _kets_on:
            if getattr(self, "_kets", None) is None:
                from src.tavs_v2.kets_temporal_signal import KeTSTemporalSignal
                self._kets = KeTSTemporalSignal(enabled=True)
            for _cid in sorted(all_updates):
                try:
                    _out = self._kets.observe(_cid, all_updates[_cid],
                                              server_round)
                except Exception as _e:
                    # An instrument must never take the run down. Record the
                    # failure rather than swallowing it: a silently absent
                    # signal would look like "this client was never seen".
                    # Warn ONCE per round, not per client, so a systematic
                    # failure is visible in the log without 10,000 lines.
                    if not _kets_row:
                        logger.warning("KeTS temporal signal failed at round "
                                       "%s for client %s: %s",
                                       server_round, _cid, _e)
                    _kets_row[str(_cid)] = {"kets_error": str(_e)}
                    continue
                # A client seen for the FIRST time has nothing to compare
                # to. Record that explicitly. An absent entry would be
                # indistinguishable from "the flag was off", and an
                # analysis replaying KeTS's trust recursion -- whose
                # cosine<0 branch depends on the running score -- needs a
                # row for every observed client-round or the replay breaks.
                _kets_row[str(_cid)] = (
                    _out if _out is not None else {"kets_first_sight": True})

        _det_mode = str(getattr(self.config, "detector_mode", "bvd") or "bvd")
        if _det_mode not in ("bvd", "synthetic", "oracle"):
            raise ValueError(
                f"detector_mode must be 'bvd', 'synthetic' or 'oracle'; "
                f"got {_det_mode!r}")
        if _det_mode != "bvd" and getattr(
                self.config, "enable_outlier_detection", True):
            # Ground truth for THIS round: who actually executed an attack.
            # Read from the clients' own fit metrics, which is where
            # attack_executed already travels.
            _attacked_now = {
                str(_p.cid) for _p, _r in results
                if (_r.metrics or {}).get("attack_executed")
            }
            inliers, outliers, behavior_scores = self.synthetic_detect(
                V_ids, _attacked_now, server_round)
            # RECALL CAN BE INERT, and silently so.
            #
            # Ground truth is "executed an attack this round". Under
            # adaptive_evasion (default True) a verified non-decoy attacker
            # stands down, so it is drawn against fpr, not recall -- and in
            # the full_verify arm, which uses no decoys, recall is reached by
            # NOBODY. The sweep would then compare arms at different
            # effective d, which is the confound P3 exists to remove.
            _attackers_here = {str(_p.cid) for _p, _r in results
                               if (_r.metrics or {}).get("is_attacker")}
            if _attackers_here and not (_attacked_now & set(map(str, V_ids))):
                logger.warning(
                    f"Round {server_round}: detector_mode={_det_mode!r} but "
                    f"NO verified client executed an attack, so "
                    f"--detector-recall did nothing this round and every "
                    f"draw used the false-positive rate. If this persists, "
                    f"run with --no-adaptive-evasion and "
                    f"--byzantine-fraction > 0, or the swept d is not the d "
                    f"the analysis means.")
            logger.warning(
                f"Round {server_round}: detector_mode={_det_mode!r} -- "
                f"EXPERIMENTAL CONTROL using ground truth (recall="
                f"{getattr(self.config, 'synthetic_detector_recall', 1.0)}, "
                f"fpr={getattr(self.config, 'synthetic_detector_fpr', 0.0)}). "
                f"BVD did not run. These results measure the SCHEDULER under "
                f"a chosen detector strength and are NOT a defence result.")
        elif getattr(self.config, "enable_outlier_detection", True):
            inliers, outliers, behavior_scores = self.detector.detect_outliers(
                projected_updates, V_ids, reference_clients=_reference_ids)
        else:
            # Detection disabled: everyone verified is an inlier at full trust.
            inliers, outliers = set(V_ids), set()
            behavior_scores = {cid: 1.0 for cid in V_ids}
        logger.info(f"Round {server_round} Detection: {len(inliers)} Inliers, {len(outliers)} Outliers")

        # Replace BVD's behavior_scores with each client's self-reported
        # small-loss fraction, if the client sent one AND the config asks for
        # it. BVD still ran (we keep its inlier/outlier set for the cosine +
        # magnitude gates in aggregation), but the TRUST EMA update below is
        # driven by this signal instead of BVD's Z-score.
        #
        # Keyed by cid; fallback is BVD's own score for clients that did not
        # report one. Clients that reported a score but weren't verified in
        # this round are ignored -- trust only updates on verification.
        trust_signal = getattr(self.config, "trust_signal", "bvd")
        # A synthetic/oracle detector IS the signal; nothing may overwrite it.
        #
        # Without this the branches below replace the synthetic 1.0 for every
        # non-flagged verified client with a client-reported statistic, and
        # the streak then also resets through `behavior_score <= cutoff`
        # (algo1_tavs_scheduler:489) at a rate that has nothing to do with
        # the detection probability we set. d would stop meaning what
        # docs/ANALYSIS.md says it means, which is the whole point of P3 --
        # and with trust_signal=pretrain_loss_var, the value the thesis runs
        # use, that second path is live for every clean client.
        if str(getattr(self.config, "detector_mode", "bvd") or "bvd") != "bvd":
            if trust_signal not in ("bvd", None, ""):
                logger.warning(
                    f"Round {server_round}: trust_signal={trust_signal!r} is "
                    f"IGNORED because detector_mode is not 'bvd'. The "
                    f"synthetic detector's own verdict drives trust, so the "
                    f"schedule is driven by exactly one mechanism.")
            trust_signal = "bvd"
        # Snapshot BVD's own output BEFORE any trust_signal branch overwrites
        # `behavior_scores`. Oracle logging later needs the pristine BVD score
        # per client -- without this snapshot the "compare both signals on one
        # run" promise is broken because the field logged as bvd_behavior_score
        # is actually the overridden signal.
        bvd_behavior_scores_snapshot = dict(behavior_scores)

        # OVERRIDE PRECEDENCE: the Byzantine detector's verdict is final.
        #
        # Every trust_signal branch below replaces behavior_scores for the
        # verified clients. Until this guard existed it replaced them for ALL
        # verified clients, including the ones BVD had just flagged as
        # outliers -- so a client-reported statistic could overrule the
        # server-side Byzantine detector.
        #
        # That is not hypothetical. Measured on results/atk_a10_twagg (10
        # seeds, 20% Byzantine): attackers finished with HIGHER trust than
        # honest clients, 0.7859 vs 0.7083 (+0.0776 over 100 attacker and 400
        # honest client-instances). Cause: the attackers hold clean labels
        # while half the honest clients hold noisy ones, so attackers score
        # BETTER on pretrain_loss_var than honest clients do (AUROC 0.290,
        # i.e. inverted) and the override rewarded them for it. Under backoff
        # trust feeds clean_streak, which sets each client's own verification
        # probability, so a forgeable self-report could buy a client less
        # scrutiny.
        #
        # Flagged clients keep BVD's own (low) score. BVD's binary is_outlier
        # flag was already authoritative -- it is passed to update_trust
        # separately and resets the streak regardless -- so this closes the
        # score half of the same hole.
        #
        # NOTE this changes results for any run where BVD flags anyone and
        # trust_signal != "bvd", which is every run on disk (BVD fires on
        # 17.6% of verifications). Set detector_verdict_is_final=False to
        # reproduce the old behaviour exactly.
        _verdict_final = bool(getattr(self.config,
                                      "detector_verdict_is_final", True))
        _protected = set(outliers) if _verdict_final else set()
        if _protected:
            logger.info(
                f"Round {server_round} override precedence: {len(_protected)} "
                f"BVD-flagged client(s) keep the detector's score; "
                f"trust_signal='{trust_signal}' may not raise them")

        def _may_override(cid: str) -> bool:
            """False when BVD flagged this client, so its score stands."""
            return cid not in _protected

        if trust_signal == "small_loss_fraction":
            lo = float(getattr(self.config, "small_loss_rescale_lo", 0.0))
            hi = float(getattr(self.config, "small_loss_rescale_hi", 1.0))
            # Guard a degenerate (hi <= lo) config as "no rescale" rather
            # than crashing on division: the pass-through (0, 1) is the
            # correct no-op.
            if hi <= lo:
                lo, hi = 0.0, 1.0
            overridden = 0
            for proxy, fit_res in results:
                cid = proxy.cid
                if cid not in V_ids or not _may_override(cid):
                    continue
                reported = (fit_res.metrics or {}).get("small_loss_fraction")
                if reported is None:
                    continue
                try:
                    val = float(reported)
                except (TypeError, ValueError):
                    continue
                # Linear rescale, then clip to [0, 1]. See
                # small_loss_rescale_* config docstring for why rescaling
                # is sometimes required to clear theta_low in 20 rounds.
                val = (val - lo) / (hi - lo)
                val = max(0.0, min(1.0, val))
                behavior_scores[cid] = val
                overridden += 1
            logger.info(f"Round {server_round} trust_signal='small_loss_fraction': "
                        f"overrode {overridden}/{len(V_ids)} verified clients' "
                        f"behavior_score from BVD to client-reported val fit "
                        f"(rescale: [{lo:.2f}, {hi:.2f}] -> [0, 1])")
        elif trust_signal == "pretrain_loss_var":
            # pretrain_loss_var: variance of per-sample losses on the INCOMING
            # global model, before any local step. Higher variance => noisier
            # client, so the raw value is INVERTED after rescaling.
            # BVD still ran (max_z, behavior_score, inlier/outlier sets kept
            # for cosine + magnitude gates), but the trust EMA below is driven
            # by the inverted-pretrain-var signal instead of BVD's Z-score.
            lo = float(getattr(self.config, "pretrain_loss_var_rescale_lo", 0.5))
            hi = float(getattr(self.config, "pretrain_loss_var_rescale_hi", 3.0))
            if hi <= lo:
                lo, hi = 0.5, 3.0
            overridden = 0
            for proxy, fit_res in results:
                cid = proxy.cid
                if cid not in V_ids or not _may_override(cid):
                    continue
                reported = (fit_res.metrics or {}).get("pretrain_loss_var")
                if reported is None:
                    continue
                try:
                    raw = float(reported)
                except (TypeError, ValueError):
                    continue
                # Rescale raw variance into [0, 1], then INVERT so high
                # variance maps to low trust. Clip at both ends.
                scaled = (raw - lo) / (hi - lo)
                scaled = max(0.0, min(1.0, scaled))
                behavior_scores[cid] = 1.0 - scaled
                overridden += 1
            logger.info(f"Round {server_round} trust_signal='pretrain_loss_var': "
                        f"overrode {overridden}/{len(V_ids)} verified clients' "
                        f"behavior_score from BVD to inverted pretrain variance "
                        f"(rescale: [{lo:.2f}, {hi:.2f}] -> trust [1, 0])")
        elif trust_signal == "per_class_loss_var":
            # Per-class variance, normalised against the cohort for each
            # class (see per_class_score.py for why, and for the
            # cohort-relative caveat). Higher score => more anomalous, so
            # trust is 1 - score. Needs no rescale window: the score is
            # already bounded in [0, 1] by construction.
            #
            # The normalising cohort is EVERY client that returned this
            # round, not just the verified ones: a wider cohort gives a
            # better per-class min/max estimate, and it matches how the
            # offline analysis measured AUROC 0.899 on this signal. The
            # OVERRIDE still applies only to verified clients, because trust
            # updates only on verification.
            cohort = []
            for proxy, fit_res in results:
                vec = decode_vector((fit_res.metrics or {}).get("per_class_pretrain_var"))
                if vec:
                    cohort.append((proxy.cid, vec))
            pc_scores = per_class_cohort_scores(cohort)
            overridden = 0
            for proxy, _fit_res in results:
                cid = proxy.cid
                if (cid not in V_ids or cid not in pc_scores
                        or not _may_override(cid)):
                    continue
                behavior_scores[cid] = 1.0 - pc_scores[cid]
                overridden += 1
            logger.info(f"Round {server_round} trust_signal='per_class_loss_var': "
                        f"overrode {overridden}/{len(V_ids)} verified clients' "
                        f"behavior_score from BVD to inverted per-class variance "
                        f"(cohort of {len(cohort)} reporting clients)")

        if getattr(self.config, "soft_outlier_weighting", True):
            # Everyone verified contributes; behaviour_score sets how much.
            inliers_for_agg = set(V_ids)
        else:
            min_frac = getattr(self.config, "min_inlier_fraction_for_agg", 0.25)
            inliers_for_agg = set(inliers)
            if V_ids and len(inliers) < max(1, int(min_frac * len(V_ids))):
                inliers_for_agg = set(V_ids)

        # Record attack provenance for every client that replied this round,
        # verified or not. Done before the trust updates so an exception
        # later still leaves the tally.
        for _proxy, _res in results:
            _m = _res.metrics or {}
            if "is_attacker" not in _m and "attack_executed" not in _m:
                continue
            ae = self._attack_execution
            ae["client_rounds_reporting"] += 1
            if _m.get("is_attacker"):
                ae["attacker_client_rounds"] += 1
            if _m.get("attack_executed"):
                ae["executed"] += 1
            else:
                ae["unarmed"] += 1
                _r = str(_m.get("attack_unarmed_reason", "unspecified"))
                if _m.get("evaded_this_round"):
                    ae["evaded"] = ae.get("evaded", 0) + 1
                ae["unarmed_reasons"][_r] = ae["unarmed_reasons"].get(_r, 0) + 1
            _t = str(_m.get("attack_type", "unknown"))
            ae["attack_types"][_t] = ae["attack_types"].get(_t, 0) + 1

            # Detection-delay clocks for this client.
            #
            # Keyed on the SUBMITTING client id so it can be joined to the
            # detector's own verdict below; _res.metrics is the only place
            # attack_executed is visible, so the first-attack round has to be
            # recorded here rather than from the outlier set.
            _cid = str(_proxy.cid)
            _d = self._detection_delay.get(_cid)
            if _d is None:
                _d = self._detection_delay[_cid] = {
                    "first_attack_round": None,
                    "first_flag_round": None,
                    "appearances_since_first_attack": 0,
                    "attacked_rounds": 0,
                    "flagged": False,
                    "last_round_observed": None,
                }
            _d["last_round_observed"] = server_round
            if _m.get("attack_executed"):
                _d["attacked_rounds"] += 1
                if _d["first_attack_round"] is None:
                    _d["first_attack_round"] = server_round
            # Counts THIS round too, so a client flagged on the same round it
            # first attacks has a delay of 1 appearance-round, not 0: it did
            # get one unverified-or-verified shot at the model.
            if _d["first_attack_round"] is not None and not _d["flagged"]:
                _d["appearances_since_first_attack"] += 1
        _ae = self._attack_execution
        if _ae["attacker_client_rounds"] and not _ae["executed"]:
            logger.warning(
                f"Round {server_round}: {_ae['attacker_client_rounds']} "
                f"attacker client-round(s) so far and ZERO executed attacks "
                f"(reasons: {_ae['unarmed_reasons']}). This run is "
                f"behaviourally a NO-ATTACK run; do not read its results as "
                f"evidence that a defence worked.")

        # Stop the delay clocks for anyone the detector flagged this round.
        # Placed before update_trust so the flag that resets the streak and
        # the flag that stops the clock are provably the same event.
        for _cid in outliers:
            _d = self._detection_delay.get(str(_cid))
            if _d is not None and _d["first_attack_round"] is not None \
                    and not _d["flagged"]:
                _d["flagged"] = True
                _d["first_flag_round"] = server_round

        # Count WHY each streak reset. The measured roll-conditional rate
        # implies a reset rate the known paths did not account for, and the
        # gap could not be closed by reading the code: a verified client
        # absent from behavior_scores silently takes the 0.0 default, which
        # is <= streak_score_cutoff and therefore resets its streak just as
        # a detector hit would. Whether that happens, and how often, is a
        # measurement, not something to reason about.
        _cut = float(getattr(self.scheduler, "streak_score_cutoff", 0.8))
        _rs = {"missing_score": 0, "outlier": 0, "low_score": 0, "kept": 0}
        _streaks_before = []
        for cid in V_ids:
            _have = cid in behavior_scores
            _score = behavior_scores.get(cid, 0.0)
            _streaks_before.append(self.scheduler.clean_streaks.get(cid, 0))
            if not _have:
                _rs["missing_score"] += 1
            elif cid in outliers:
                _rs["outlier"] += 1
            elif _score <= _cut:
                _rs["low_score"] += 1
            else:
                _rs["kept"] += 1
            self.scheduler.update_trust(cid, behavior_score=_score,
                                        was_verified=True, is_outlier=cid in outliers,
                                        round_num=server_round)
        self._streak_diag = {
            f"reset_{k}": v for k, v in _rs.items()}
        self._streak_diag["streak_mean_before"] = (
            sum(_streaks_before) / len(_streaks_before)) if _streaks_before else 0.0
        self._streak_diag["streak_mean_after"] = (
            sum(self.scheduler.clean_streaks.get(c, 0) for c in V_ids) / len(V_ids)
        ) if V_ids else 0.0
        for cid in P_ids:
            self.scheduler.update_trust(cid, behavior_score=0.0, was_verified=False,
                                        round_num=server_round)

        # THE SUMMATION ORDER LIVES HERE, not in aggregate_fit's argument.
        #
        # `inliers_for_agg` is a SET of cids (line ~1595) and `P_ids` a set
        # too. The dicts below inherit that set's iteration order, and
        # algo3_bvd_aggregation.py:689 then folds them with
        #   aggregated_update[m] += (v_i * g_i_m)
        # in exactly that order. CPython orders a set by its elements'
        # hashes, and the elements are cids, which Flower redraws from
        # os.urandom every run. Float addition is not associative, so the
        # aggregate moved in the last bits between runs.
        #
        # MEASURED: two cid namespaces with identical partition-ids and
        # identical payloads produced aggregates differing by up to
        # 2.98e-08 across 107,359 of 150,000 coordinates -- the same order
        # as the 1.2e-08 observed in round-1 server loss between two real
        # runs of identical code.
        #
        # Ordering aggregate_fit's `results` list does NOT fix this: the
        # set is downstream of it. That was the first attempt and it
        # changed nothing here (byte-identical aggregates), which is why
        # the ordering is applied at the dict construction as well.
        verified_updates = {cid: all_updates[cid]
                            for cid in self._stable_order(inliers_for_agg)
                            if cid in all_updates}
        promoted_updates = {cid: all_updates[cid]
                            for cid in self._stable_order(P_ids)
                            if cid in all_updates}
        
        # Aggregation weight = trust factor x dataset size.
        #
        # The dataset-size term is standard FedAvg (w_i proportional to n_i) and
        # was missing: weighting came from trust alone, so a client holding 811
        # samples had exactly the same vote as one holding 5261. Under a Dirichlet
        # split at alpha=0.3 that spread is real -- measured 6.5x between the
        # smallest and largest client -- and it systematically over-weights the
        # small, label-skewed clients whose local optimum sits furthest from the
        # global one.
        #
        # The trust factor is retained as a multiplier, so TAVS still discounts
        # unverified clients; it now discounts them relative to a correct base
        # weight instead of replacing it.
        # Ablation switch. When on, every included client gets weight
        # num_examples only (pure FedAvg) -- no trust, no behaviour score.
        # Turning this on and leaving everything else intact tests whether
        # TAVS's win over random-skip comes from trust-weighted aggregation
        # or from something else (staleness caps, skip schedule, tier
        # structure). Cosine gate and magnitude clip still run because they
        # act on updates before this line and are inherited by random-skip.
        disable_trust_agg = getattr(self.config,
                                    "disable_trust_weighted_aggregation", False)

        # Schedule gate (FedCNI-style switching round). Before the start
        # round, behave exactly as if weighting were off. Folding this into
        # the existing flag rather than adding a second branch keeps the two
        # weight expressions below single-sourced.
        _twagg_start = max(1, int(getattr(self.config,
                                          "trust_weighting_start_round", 1) or 1))
        _twagg_delayed = (not disable_trust_agg) and server_round < _twagg_start
        if _twagg_delayed:
            disable_trust_agg = True
            if server_round == 1 or server_round == _twagg_start - 1:
                logger.info(
                    f"Round {server_round} trust weighting DELAYED: "
                    f"num_examples-only until round {_twagg_start} "
                    f"(trust_weighting_start_round). Trust EMA and routing "
                    f"continue to update during the delay."
                )

        # Shrink a score toward 1.0 (no pull) by the configured strength.
        # Clamped to [0, 1]: a strength above 1 would amplify the pull past
        # what the signal supports, and a negative one would invert it.
        _strength = max(0.0, min(1.0, float(getattr(
            self.config, "trust_weight_strength", 1.0))))
        # Defined here, before BOTH weight blocks. The two floors are
        # separate fields so their DEFAULTS (0.05 inlier, 0.0 promoted) are
        # exactly the historical behaviour; the pilot CLI sets both from one
        # flag when a sweep actually wants to move them together.
        _floor = max(0.0, min(1.0, float(getattr(
            self.config, "trust_weight_floor", 0.05))))
        _pfloor = max(0.0, min(1.0, float(getattr(
            self.config, "promoted_weight_floor", 0.0))))

        # Short-circuit at full strength. `1.0 - 1.0*(1.0 - s)` is NOT
        # bit-identical to `s` in IEEE754 -- it differs for 335 of the 999
        # scores s = 0.001..0.999, e.g. 0.001 -> 0.0010000000000000009. At
        # the default strength this field is advertised as a no-op, and a
        # 1-ULP change in an aggregation weight compounds chaotically over
        # 40 rounds, so without this branch every run made after the flag
        # landed would be subtly incomparable with every run made before it.
        if _strength >= 1.0:
            def _pull(score: float) -> float:
                return score
        else:
            def _pull(score: float) -> float:
                return 1.0 - _strength * (1.0 - score)

        # A strength below 1.0 scales the Byzantine down-weighting as well as
        # the trust weighting (see the verified_weights comment for why they
        # cannot be separated without destroying the strength=0 control), so
        # a flagged client keeps 1 - strength of a clean client's weight.
        # That is acceptable in a benign dose study and NOT acceptable in any
        # run making a security claim, so say so once, loudly, rather than
        # leaving it to be discovered in the results.
        if not disable_trust_agg and _strength < 1.0 and server_round == 1:
            logger.warning(
                f"trust_weight_strength={_strength:.2f} < 1.0: this scales the "
                f"outlier down-weighting too, so a FLAGGED client retains "
                f"{1.0 - _strength:.0%} of a clean client's weight. Intended for "
                f"benign dose studies (byzantine_fraction=0) only -- do not use "
                f"for a security claim."
            )

        if disable_trust_agg:
            promoted_weights = {cid: num_examples.get(cid, 1) for cid in P_ids}
        else:
            # The floor covers promoted clients too. They are ACCEPTED
            # clients -- trusted on reputation rather than verified this
            # round -- and leaving them unfloored would have made the floor
            # sweep measure two things at once. Their multiplier is
            # sigmoid(c_lambda*(trust - 0.5)), which at the default
            # c_lambda=8 bottoms out at 0.018, BELOW the historical 0.05
            # inlier floor. Promoted clients are about 31% of contributing
            # clients on these runs, so raising the inlier floor to 0.50
            # while leaving them at 0.018 would shift the promoted:verified
            # balance as well as the inlier dose, and the experiment could
            # not tell those apart.
            #
            # promoted_weight_floor defaults to 0.0, so max(0.0, x) == x
            # for the non-negative sigmoid and the default path is
            # bit-identical to the historical one.
            promoted_weights = {
                cid: max(_pfloor, _pull(self.scheduler.bayesian_posterior_weight(
                    self.scheduler.get_effective_trust(cid, server_round)
                ))) * num_examples.get(cid, 1)
                for cid in P_ids
            }

        # The floor guarantees a client the detector accepted is never
        # silenced by a marginal score. It is deliberately NOT applied to a
        # flagged client: an update far enough out must be able to reach zero
        # weight, or soft weighting would leave every attacker a residual voice.
        # Default 0.05 is the historical value; see trust_weight_floor for why
        # it is now configurable.
        soft = getattr(self.config, "soft_outlier_weighting", True)
        if disable_trust_agg:
            verified_weights = {
                cid: num_examples.get(cid, 1) for cid in verified_updates.keys()
            }
        else:
            # trust_weight_strength scales BOTH branches, including the
            # outlier one, and that is a deliberate trade with a sharp edge.
            #
            # The alternative -- dial the inlier branch only, leaving flagged
            # clients at raw score -- keeps a detected attacker at zero
            # weight, but then strength=0.0 no longer reproduces
            # weighting-off: the off path (disable_trust_agg) gives EVERY
            # client num_examples, outliers included, so the two differ
            # whenever anything is flagged. BVD flags clients even with zero
            # attackers (26% of verified clients under IID, see
            # enable_outlier_detection), so that divergence would show up in
            # every run and the strength=0 self-check arm -- the thing that
            # makes the whole sweep interpretable -- would be worthless.
            #
            # Scaling both branches keeps strength=0.0 bit-identical to
            # weighting-off, at the cost that strength is a dial on the
            # Byzantine down-weighting too: at 0.5 a flagged client keeps
            # half a clean client's weight. See the warning logged above.
            verified_weights = {
                cid: (_pull(float(behavior_scores.get(cid, 0.0)))
                      if (soft and cid in outliers)
                      else max(_floor, _pull(float(behavior_scores.get(cid, 0.0))))) * num_examples.get(cid, 1)
                for cid in verified_updates.keys()
            }
        clip_stats: Dict[str, object] = {}
        cosine_stats: Dict[str, object] = {}
        # ROBUST-AGGREGATOR BASELINES (P5). When selected, Krum or
        # trimmed-mean replaces the whole trust-weighted path and sees
        # EVERY client's update -- verified and promoted alike -- because
        # that is what those algorithms are: they defend without knowing
        # who was checked. Scheduling still runs, so the verification cost
        # is still measured and the arms stay comparable on the cost axis.
        _agg_name = str(getattr(self.config, "robust_aggregator", "") or "")
        if _agg_name:
            from .robust_baselines import ROBUST_AGGREGATORS
            if _agg_name not in ROBUST_AGGREGATORS:
                raise ValueError(
                    f"robust_aggregator must be one of "
                    f"{sorted(ROBUST_AGGREGATORS)} or empty; got {_agg_name!r}")
            _all = dict(verified_updates)
            _all.update(promoted_updates)
            if _agg_name == "krum":
                _f = int(round(float(getattr(self.config,
                                             "byzantine_fraction_hint", 0.0))
                               * max(1, len(_all))))
                _res = ROBUST_AGGREGATORS[_agg_name](
                    _all, num_byzantine=_f,
                    multi_k=int(getattr(self.config, "krum_multi_k", 1)))
            else:
                _res = ROBUST_AGGREGATORS[_agg_name](
                    _all, trim_ratio=float(getattr(
                        self.config, "trimmed_mean_ratio", 0.2)))
            if _res is None:
                # The verifications for this round WERE paid for, and the
                # early return below skips round_analytics/scheduling_history,
                # so they would vanish from total_verified -- the cost-axis
                # numerator. That understates the baseline's cost exactly
                # where it failed. Record the cost before returning.
                self._unaccounted_verifications = getattr(
                    self, "_unaccounted_verifications", 0) + len(V_ids)
                logger.warning(
                    f"Round {server_round}: {_agg_name} could not run on "
                    f"{len(_all)} updates and returned nothing; this round "
                    f"is SKIPPED rather than silently averaged. "
                    f"{len(V_ids)} verification(s) were still paid for and "
                    f"are recorded in _unaccounted_verifications (running "
                    f"total {self._unaccounted_verifications}); add them "
                    f"to any cost figure for this arm.")
                return None, {}
            logger.info(f"Round {server_round}: aggregated with {_agg_name} "
                        f"over {len(_all)} updates (trust weighting bypassed)")
            aggregated_blocks = _res
            clip_stats, cosine_stats = {}, {}
        else:
            aggregated_blocks = UnifiedBayesianAggregator.aggregate(
                verified_updates, verified_weights,
                promoted_updates, promoted_weights,
                clip_promoted=getattr(self.config, "clip_promoted_updates", True),
                clip_factor=getattr(self.config, "promoted_clip_factor", 1.0),
                clip_stats_out=clip_stats,
                cosine_filter=getattr(self.config, "cosine_filter_promoted", True),
                cosine_min=getattr(self.config, "promoted_cosine_min", 0.0),
                previous_global=self._previous_global,
                cosine_stats_out=cosine_stats,
            )
        if cosine_stats.get("num_rejected"):
            logger.info(
                f"Round {server_round} Cosine gate: rejected "
                f"{cosine_stats['num_rejected']} promoted update(s) pointing against "
                f"the verified direction (min cosine {cosine_stats['min_cosine_seen']:.3f})"
            )
        if clip_stats.get("num_clipped"):
            logger.info(
                f"Round {server_round} Clipping: {clip_stats['num_clipped']} promoted "
                f"update(s) exceeded radius {clip_stats['clip_radius']:.4g} "
                f"(max deviation {clip_stats['max_deviation_ratio']:.1f}x the radius)"
            )
        elif clip_stats.get("skipped_reason"):
            logger.debug(f"Round {server_round} Clipping skipped: {clip_stats['skipped_reason']}")

        execution_time_ms = (time.time() - start_time) * 1000

        if not aggregated_blocks:
            return None, {}

        tiers = {cid: self.scheduler.get_tier(cid, server_round)
                 for cid in self.scheduler.trust_scores}
        analytics = LegacyAnalyticsBridge(server_round, outliers, self.scheduler.trust_scores,
                                          P_ids, execution_time_ms, tiers=tiers)
        self.round_analytics.append(analytics)

        # Actual per-round scheduling counts, measured rather than assumed.
        # The comparison experiment used to hardcode these as clients_per_round
        # for TAVS and num_clients for the baseline, which produced a fixed
        # "2.5x fewer verifications" regardless of what the scheduler really did
        # -- and what it really did was verify everyone, because promotion was
        # unreachable. Recording the true counts makes that visible.
        self.scheduling_history.append({
            "round": server_round,
            "cohort_size": len(V_ids) + len(P_ids),
            "num_verified": len(V_ids),
            "num_promoted": len(P_ids),
            "num_inliers": len(inliers),
            "num_outliers": len(outliers),
            "num_clipped": int(clip_stats.get("num_clipped") or 0),
            "num_cosine_rejected": int(cosine_stats.get("num_rejected") or 0),
            # Decoys: Tier 3 clients verified server-side while being told they
            # were promoted. This path sits inside the Tier 3 branch, and Tier 3
            # never fired until the trust split, so it has never executed in any
            # experiment. Recorded so "it ran" is a measurement, not a assumption.
            "num_decoys": len((scheduled or {}).get("decoy", ())),
            # Clients forced back to verification by the staleness cap.
            #
            # Captured in configure_fit, BEFORE update_trust resets the staleness
            # clocks. Evaluating it here always returned 0: by this point every
            # verified client has had appearances_since_verified zeroed and
            # last_verified_round set to the current round, so is_stale() is
            # false for all of them by construction.
            "num_forced_stale": self._forced_stale.get(server_round, 0),
            # Why streaks reset this round, and the streak level either side.
            **(getattr(self, "_streak_diag", None) or {}),
            # Detector diagnostics: the statistic the threshold acts on, and the
            # denominator that sets its scale. Empty when detection is disabled.
            **{f"det_{k}": v for k, v in
               (getattr(self.detector, "last_stats", None) or {}).items()},
            "clip_radius": clip_stats.get("clip_radius"),
            # Raw cosines, so a threshold can be calibrated post hoc from logged
            # runs rather than by re-running a sweep per candidate value. Sorted
            # lists rather than per-client dicts: client ids add no analysis value
            # here and would bloat the results file every round.
            "promoted_cosines": sorted(cosine_stats.get("promoted_cosines", {}).values()),
            "verified_cosines": sorted(cosine_stats.get("verified_cosines", {}).values()),
            # KeTS temporal signal, per client. Keyed by client id because
            # the head-to-head against BVD has to JOIN on the client, unlike
            # the sorted cosine lists above. Omitted entirely when the flag
            # is off, so existing runs keep their exact shape.
            # Gated on the FLAG, not on the row being non-empty: with
            # `if _kets_row` the key was absent on round 1 (every client is
            # a first sight), which an analysis cannot tell apart from the
            # flag being off. Present-and-possibly-empty when on, absent
            # when off.
            **({"kets_per_client": _kets_row} if _kets_on else {}),
        })

        aggregated_ndarrays = []
        for name in self.model_blocks.keys():
            # CORNER CASE 3 FIXED: Safely detach from GPU/MPS before NumPy conversion
            flat_agg = aggregated_blocks[name].detach().cpu().numpy()
            target_shape = self.block_shapes.get(name)
            
            if target_shape and np.prod(target_shape) == flat_agg.size:
                reshaped_array = flat_agg.reshape(target_shape)
                aggregated_ndarrays.append(reshaped_array)
            else:
                aggregated_ndarrays.append(flat_agg)

        # Oracle signal collection (opt-in; off by default). Records per-
        # client-per-round diagnostics for post-hoc noise-detection analysis.
        # Everything here is diagnostic only — no scheduling or aggregation
        # decisions depend on these fields.
        if bool(getattr(self.config, "log_oracle_signals", False)):
            try:
                if not hasattr(self, "_oracle_signal_history"):
                    self._oracle_signal_history = {}
                round_entry = {}
                # Flatten per-client update (sum of block L2^2 → vector norm).
                # Also compute cosine vs the weighted FedAvg mean and the simple
                # mean of client updates, as per reviewer: both are logged so a
                # post-hoc check can disentangle them. Weighted uses num_examples,
                # matching standard FedAvg (trust-weighted mean is more involved
                # and is deliberately not used here to keep the signal independent
                # of the trust EMA that would otherwise circularly consume it).
                flat_updates = {}
                for cid, blocks in all_updates.items():
                    try:
                        parts = [v.detach().cpu().reshape(-1).numpy() for v in blocks.values()]
                        if parts:
                            flat_updates[cid] = np.concatenate(parts)
                    except Exception:
                        continue
                if flat_updates:
                    weights = np.array([float(num_examples.get(cid, 1)) for cid in flat_updates])
                    weights = weights / max(weights.sum(), 1e-12)
                    stacked = np.stack([flat_updates[cid] for cid in flat_updates], axis=0)
                    weighted_mean = (weights[:, None] * stacked).sum(axis=0)
                    simple_mean = stacked.mean(axis=0)
                    def _cos(a, b):
                        na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
                        if na == 0.0 or nb == 0.0:
                            return float("nan")
                        return float(np.dot(a, b) / (na * nb))
                    # Clean-oracle cosine: median update of KNOWN-CLEAN
                    # clients, if the pipeline told us who they are. The BVD
                    # contamination hypothesis says BVD's LOO-median center
                    # drifts toward the noisy cluster at high noisy fractions;
                    # if that is right, each client's cosine against the
                    # clean-only median should separate clean/noisy more
                    # cleanly than cosine against the weighted mean does.
                    # Diagnostic only -- scheduling never touches this.
                    clean_cfg_ids = frozenset(
                        getattr(self.config, "oracle_clean_client_config_ids",
                                frozenset()) or frozenset()
                    )
                    cid_map = getattr(self, "cid_to_client_config_id", {}) or {}
                    clean_median = None
                    if clean_cfg_ids:
                        clean_rows = [flat_updates[cid] for cid in flat_updates
                                      if cid_map.get(cid, cid) in clean_cfg_ids]
                        if clean_rows:
                            clean_median = np.median(
                                np.stack(clean_rows, axis=0), axis=0)
                else:
                    stacked = None
                    clean_median = None
                # BVD readouts: `behavior_scores` is BVD's output used by the
                # trust EMA; `_last_per_client_stats` has the raw max_z and
                # the sigma_sq at the argmax block. Logged so a post-hoc
                # analysis can test "was BVD the wrong readout" against the
                # loss-family signals.
                bvd_stats = getattr(self.detector, "_last_per_client_stats", {}) or {}
                for proxy, res in results:
                    cid = proxy.cid
                    m = res.metrics or {}
                    entry = {
                        "num_examples": int(res.num_examples),
                        "is_verified": cid in V_ids,
                    }
                    if cid in bvd_behavior_scores_snapshot:
                        try:
                            # Log BVD's PRE-OVERRIDE score so pretrain_loss_var
                            # runs still carry the side-by-side BVD readout
                            # (see snapshot comment above).
                            entry["bvd_behavior_score"] = float(
                                bvd_behavior_scores_snapshot[cid])
                        except (TypeError, ValueError):
                            pass
                    if cid in bvd_stats:
                        s = bvd_stats[cid]
                        for k_src, k_dst in (("max_z", "bvd_max_z"),
                                             ("raw_dist_at_argmax", "bvd_raw_dist"),
                                             ("sigma_sq_at_argmax", "bvd_sigma_sq")):
                            if k_src in s:
                                try:
                                    entry[k_dst] = float(s[k_src])
                                except (TypeError, ValueError):
                                    pass
                    for key in ("memorization_gap", "loss_epoch_first",
                                "loss_epoch_last", "update_norm",
                                "first_batch_grad_norm", "pretrain_loss_mean",
                                "pretrain_loss_var", "small_loss_fraction"):
                        if key in m:
                            try:
                                entry[key] = float(m[key])
                            except (TypeError, ValueError):
                                pass
                    # Attack provenance. The attacker clients set these and
                    # nothing persisted them, so a run whose attackers were
                    # never armed looked exactly like a no-attack run. That
                    # is not hypothetical: results/atk_a10_twagg configured
                    # 20% null-space attackers and every one of them
                    # degraded to an honest client, because
                    # NullSpaceAttacker needs a static projection matrix via
                    # learn_static_projection() and the pipeline never calls
                    # it. The accuracy delta was -0.0021 and nothing in the
                    # output said why.
                    for key in ("attack_type", "attack_unarmed_reason"):
                        if key in m:
                            entry[key] = str(m[key])
                    for key in ("attack_executed", "is_attacker",
                                "evaded_this_round"):
                        if key in m:
                            entry[key] = bool(m[key])
                    for key in ("attack_intensity", "poison_norm",
                                "alie_perturbation_ratio",
                                "alie_pert_cv_mean", "alie_pert_cv_min",
                                "alie_dc_energy_fraction_mean"):
                        if key in m:
                            try:
                                entry[key] = float(m[key])
                            except (TypeError, ValueError):
                                pass
                    for key in ("per_class_pretrain_loss",
                                "per_class_pretrain_var",
                                "per_class_pretrain_count",
                                "per_sample_pretrain_loss"):
                        if key in m:
                            # Shipped as a JSON string over Flower's protobuf
                            # (list is not a Scalar type Flower accepts).
                            raw = m[key]
                            try:
                                if isinstance(raw, str):
                                    import json as _json
                                    entry[key] = list(_json.loads(raw))
                                else:
                                    entry[key] = list(raw)
                            except (TypeError, ValueError):
                                pass
                    if stacked is not None and cid in flat_updates:
                        v = flat_updates[cid]
                        entry["cosine_vs_weighted_mean"] = _cos(v, weighted_mean)
                        entry["cosine_vs_simple_mean"] = _cos(v, simple_mean)
                        if clean_median is not None:
                            entry["cosine_vs_clean_oracle_mean"] = _cos(
                                v, clean_median)
                    round_entry[cid] = entry
                self._oracle_signal_history[int(server_round)] = round_entry
            except Exception as _e:
                logger.warning(f"oracle signal collection failed round {server_round}: {_e}")

        return ndarrays_to_parameters(aggregated_ndarrays), {"inliers": len(inliers), "outliers": len(outliers)}

    def configure_evaluate(self, server_round, parameters, client_manager):
        return []

    def aggregate_evaluate(self, server_round, results, failures):
        return None, {}
    
    def evaluate(self, server_round, parameters):
        evaluate_fn = getattr(self.config, 'evaluate_fn', None)
        if evaluate_fn is None:
            return None

        result = evaluate_fn(server_round, parameters_to_ndarrays(parameters), {})
        if result is None:
            return None

        # Record before returning: the server drops these into a History that
        # run_simulation() never hands back to us (see __init__).
        loss, metrics = result
        self.evaluation_history.append({
            "round": server_round,
            "loss": float(loss),
            "accuracy": float(metrics.get("accuracy", 0.0)) if isinstance(metrics, dict) else 0.0,
            "metrics": metrics,
        })
        return result

    def synthetic_detect(self, v_ids, attacked_now, server_round):
        r"""Flag verified clients by a coin weighted on ground truth.

        Returns (inliers, outliers, behavior_scores), the same contract as
        BVD's detect_outliers, so the caller is unchanged.

        `attacked_now` is the set of client ids that EXECUTED an attack this
        round. Membership, not "is configured as an attacker": a client that
        stood down under adaptive evasion submitted an honest update, and a
        detector that flagged it would be scoring a hit on an attack that
        never happened.

        Draws are CSPRNG-derived from (master_key, round, cid), the same
        construction the scheduler's roll uses, so a run is reproducible and
        two clients in the same round are independent. A plain RNG would make
        the result depend on client iteration order.

        behavior_scores are 0.0 for flagged and 1.0 otherwise, which is the
        clean two-valued analogue of BVD's continuous score. It matters
        because the streak also resets on `behavior_score <= cutoff`
        (algo1_tavs_scheduler:489): with these values the two reset paths
        coincide, so the synthetic detector drives the schedule through
        exactly one mechanism and d means what the analysis says it means.
        """
        import hashlib
        if str(getattr(self.config, "detector_mode", "bvd")) == "oracle":
            # Oracle is synthetic pinned at perfect, whatever the knobs say,
            # so "--detector oracle --detector-recall 0.3" cannot quietly
            # produce something that is not an oracle.
            recall, fpr = 1.0, 0.0
        else:
            recall = float(getattr(self.config, "synthetic_detector_recall", 1.0))
            fpr = float(getattr(self.config, "synthetic_detector_fpr", 0.0))
        if not (0.0 <= recall <= 1.0 and 0.0 <= fpr <= 1.0):
            raise ValueError(
                f"synthetic detector recall/fpr must be in [0,1]; got "
                f"recall={recall}, fpr={fpr}")
        key = getattr(self.config, "master_key", b"default_key")
        if isinstance(key, str):
            key = key.encode()
        outliers = set()
        # THE SAME DEFECT AS THE VERIFICATION ROLL, third site.
        #
        # This hashed str(cid). Flower regenerates the cid from os.urandom
        # every simulation call, so the synthetic detector's verdicts were
        # a fresh random draw on each run even with the seed, the commit
        # and PYTHONHASHSEED fixed. Measured on the verification roll:
        # 25,000 of 25,000 client-rounds differed between two identical
        # runs (results/det_probe_c vs det_probe_d). 159 of the 1,095
        # result files in this tree carry a synthetic-detector recall, so
        # this site is not hypothetical.
        #
        # `_stable_id` resolves the cid to its partition-id, the namespace
        # _sample_cohort has always drawn from. Sorting is kept: it makes
        # the draws order-independent, which is a separate property.
        for cid in sorted(v_ids, key=lambda c: str(self._stable_id(c))):
            seed = hashlib.sha256(
                b"syndet|" + key + b"|" + str(server_round).encode()
                + b"|" + str(self._stable_id(cid)).encode()).digest()
            # 8 bytes -> uniform in [0,1)
            u = int.from_bytes(seed[:8], "big") / float(1 << 64)
            p = recall if cid in attacked_now else fpr
            if u < p:
                outliers.add(cid)
        inliers = set(v_ids) - outliers
        return inliers, outliers, {cid: (0.0 if cid in outliers else 1.0)
                                   for cid in v_ids}

    def detection_delay_summary(self):
        r"""Aggregate the per-client delay clocks, censoring made explicit.

        Returns per-client rows plus summary statistics over the clients that
        executed at least one attack. Two delay axes per client:

          delay_comm_rounds  -- first_flag_round - first_attack_round, the
              wall-clock exposure;
          delay_appearances  -- rounds in which the client was sampled over
              the same span, the unit docs/ANALYSIS.md's renewal formula is
              written in.

        A client that attacked and was never flagged is CENSORED: it has no
        delay and is excluded from the means, but counted in `censored` and
        `censoring_rate`. Means over detected-only are survivorship-biased --
        a detector that catches 14% of attackers quickly would otherwise
        score better than one that catches 100% slowly -- so
        `mean_*_detected_only` is named to make that impossible to misread,
        and consumers are expected to quote the censoring rate beside it.

        CENSORED EXPOSURE IS KEPT, not discarded. Every row carries
        `exposure_appearances` and `last_round_observed` whether or not it
        was flagged, so "first attacked in the final round" is
        distinguishable from "attacked unflagged for seven rounds". Without
        that the censoring rate is uninterpretable, and the only unbiased
        estimators at high censoring -- Kaplan-Meier, or an
        exposure-weighted hazard `detected / total_exposure` -- cannot be
        computed at all. Measured censoring on a real 10-round run was 78%,
        so this is the normal case, not an edge case.

        `median_*` is the LOWER median (delays {1, 9} give 1), matching the
        convention in algo3_bvd_aggregation.

        WHAT THE CLOCK IS NOT. It starts at the first EXECUTED attack, while
        the renewal analysis in docs/ANALYSIS.md starts at a streak level.
        With `adaptive_evasion=True` an attacker stands down whenever it is
        told "verified", so its verified appearances BEFORE its first
        poisoning -- exactly the ones where the detector had a chance -- sit
        outside this window. The measured delay is therefore systematically
        <= the analytical E_j, and the two must not be compared as if they
        were the same quantity.
        """
        rows, d_comm, d_app = {}, [], []
        attacked = censored = 0
        censored_exposure = 0
        total_exposure = 0
        for cid, s in self._detection_delay.items():
            if s["first_attack_round"] is None:
                continue                      # never attacked: not at risk
            attacked += 1
            row = {
                "first_attack_round": s["first_attack_round"],
                "first_flag_round": s["first_flag_round"],
                "attacked_rounds": s["attacked_rounds"],
                "flagged": bool(s["flagged"]),
                "delay_comm_rounds": None,
                "delay_appearances": None,
                # Always present, flagged or not: appearances observed since
                # the first attack, and the last round this client was seen.
                # These are what make a censored row usable.
                "exposure_appearances": s["appearances_since_first_attack"],
                "last_round_observed": s["last_round_observed"],
            }
            total_exposure += s["appearances_since_first_attack"]
            if s["flagged"]:
                row["delay_comm_rounds"] = (
                    s["first_flag_round"] - s["first_attack_round"])
                row["delay_appearances"] = s["appearances_since_first_attack"]
                d_comm.append(row["delay_comm_rounds"])
                d_app.append(row["delay_appearances"])
            else:
                censored += 1
                censored_exposure += s["appearances_since_first_attack"]
            rows[cid] = row

        def _mean(xs):
            return (sum(xs) / len(xs)) if xs else None

        return {
            "per_client": rows,
            "attackers_at_risk": attacked,
            "detected": attacked - censored,
            "censored": censored,
            "censoring_rate": (censored / attacked) if attacked else None,
            # Exposure kept so censored rows are usable: total appearance-
            # rounds at risk, and the share of them spent undetected. The
            # exposure-weighted hazard below is the unbiased alternative to
            # the survivorship-biased detected-only means.
            "total_exposure_appearances": total_exposure,
            "censored_exposure_appearances": censored_exposure,
            "hazard_per_appearance": (
                (attacked - censored) / total_exposure
                if total_exposure else None),
            "mean_delay_comm_rounds_detected_only": _mean(d_comm),
            "mean_delay_appearances_detected_only": _mean(d_app),
            # Horizon-free and robust to the censoring above in the usual
            # case where fewer than half are censored.
            "median_delay_appearances_detected_only": (
                sorted(d_app)[(len(d_app) - 1) // 2] if d_app else None),
        }

    def export_complete_state(self):
        # `cid_to_client_config_id` bridges Flower's opaque proxy.cid (used as
        # the trust-dict key) to the human-readable "honest_XX" from the client
        # configs. Without this, downstream analysis cannot tell which pool
        # entry a particular trust score belongs to -- the pilot's diagnostic
        # ("did TAVS put low trust on the actually-noisy clients?") is
        # answerable only via this map. Populated defensively (empty when the
        # strategy never saw a FitRes with the client_id metric).
        #
        # `round_assignments` is the ground-truth V/P/D split per round --
        # necessary for forensics because tier_evolution defaults absent
        # clients to Tier 1 (Verified), which makes RandomSkip and
        # FullVerification arms look like they never promoted anyone. This
        # is the fix: dump the strategy's own record.
        return {
            "trust_state": self.scheduler.trust_scores,
            "cid_to_client_config_id": dict(getattr(self, "cid_to_client_config_id", {})),
            "round_assignments": {
                r: {k: sorted(v) for k, v in assn.items()}
                for r, assn in getattr(self, "_round_assignments", {}).items()
            },
            "oracle_signal_history": dict(getattr(self, "_oracle_signal_history", {})),
        }

class FullVerificationStrategy(TavsEspStrategy):
    """
    Traditional Byzantine-robust baseline: verify EVERY client EVERY round.

    This is the control arm for the TAVS comparison. It runs the identical
    defence pipeline (ESP projection -> BVD outlier detection -> aggregation) but
    performs no trust-adaptive scheduling: no tiers, no promotion, no decoys, no
    budget constraint. Every sampled client is verified, always.

    Why this exists as a class rather than a TavsEspConfig preset
    -------------------------------------------------------------
    The comparison experiment previously built its baseline by disabling TAVS
    through configuration: theta_low=0.0, theta_high=1.0, gamma_budget=1.0.
    Tracing that through TavsScheduler.schedule_verifications shows it produces
    the exact opposite of the intent:

        t_eff < theta_low   -> `t < 0.0` is never true -> no client is verified
        t_eff >= theta_high -> `t >= 1.0` is never true -> no client is promoted
                                                          via the Tier 3 path
        everything else     -> falls to the Tier 2 branch -> tentatively promoted
        gamma_budget = 1.0  -> the demotion loop never triggers

    So the "verify everything" baseline verified nothing and trusted everyone,
    which is why it ran ~30x faster than TAVS and reported the efficiency
    comparison backwards. Encoding the baseline as an explicit override makes it
    impossible to misconfigure it into a different algorithm by accident.
    """

    def configure_fit(self, server_round: int, parameters: Parameters,
                      client_manager: fl.server.client_manager.ClientManager):
        self._current_round = server_round
        self._previous_global = self._parameters_to_blocks(parameters)
        sampled = list(self._sample_cohort(client_manager).values())
        if not sampled:
            return []

        # Record cohort composition so cross-arm diagnostics (cohort-fix era)
        # can audit who participated each round for the full-verify arm too.
        # V = everyone, P = empty, by construction.
        sampled_cids = {proxy.cid for proxy in sampled}
        self._round_assignments[server_round] = {
            "verified": set(sampled_cids), "promoted": set(), "decoy": set(),
            "sampled": set(sampled_cids),
        }

        # Every sampled client is verified. aggregate_fit splits verified from
        # promoted on the is_verified flag the client echoes back, so setting it
        # True here routes all of them down the verified path.
        config_dict = {
            "server_round": server_round,
            "is_verified": True,
            "log_oracle_signals": bool(getattr(self.config, "log_oracle_signals", False)),
            "log_per_sample_losses_at_rounds": ",".join(str(r) for r in getattr(self.config, "log_per_sample_losses_at_rounds", ()) or ()),
            "trust_signal": str(getattr(self.config, "trust_signal", "bvd")),
        }
        return [(proxy, FitIns(parameters, config_dict.copy())) for proxy in sampled]


class RandomSkipStrategy(TavsEspStrategy):
    """
    Fair baseline for TAVS: same skip rate, uniform-random selection.

    Runs the identical pipeline (ESP projection -> BVD on verified -> cosine
    gate + magnitude clip on promoted -> aggregate) but replaces the
    trust-adaptive scheduler with a coin flip. Each sampled client is placed in
    the verified set with probability (1 - skip_rate); the rest go to promoted.

    This isolates the value of the trust signal itself: TAVS and RandomSkip
    save the same BVD compute per round in expectation, so any accuracy gap
    between them is attributable to whom each policy chose to skip, not to how
    many. If the two are indistinguishable, the trust EMA is not doing work
    that a fair coin could not.

    Trust EMA still runs (so aggregate_fit's code path is unchanged), but its
    output is ignored for scheduling.
    """

    def __init__(self, config, model_structure=None, skip_rate: float = 0.4,
                 skip_seed: int = 0):
        super().__init__(config, model_structure=model_structure)
        # Guard the rate: 0.0 degenerates to full-verify; 1.0 verifies no one
        # and starves the cosine gate / clip of a reference cohort, so aggregate_fit
        # falls back to fabricating behaviour and this experiment stops measuring
        # anything meaningful. Reject the endpoints early.
        if not (0.0 <= skip_rate < 1.0):
            raise ValueError(f"skip_rate must be in [0, 1); got {skip_rate}")
        self.skip_rate = skip_rate
        # Own generator so seeds are reproducible across policy runs without
        # depending on Flower's or numpy's global state.
        self._skip_rng = random.Random(skip_seed)

    def configure_fit(self, server_round: int, parameters: Parameters,
                      client_manager: fl.server.client_manager.ClientManager):
        self._current_round = server_round
        self._previous_global = self._parameters_to_blocks(parameters)
        available_clients = self._sample_cohort(client_manager)
        # Sort by the STABLE identity, not the cid.
        #
        # This was `sorted(available_clients.keys())`, commented
        # "deterministic ordering". It is deterministic WITHIN a run and
        # not across runs: the draws come from a seeded sequence, but
        # which client receives the k-th draw is decided by lexicographic
        # order of the cids, and Flower regenerates those from os.urandom
        # on every run. So this baseline skipped a different set of
        # clients on each re-run of the same seed -- the same defect as
        # the TAVS verification roll, in the arm the thesis uses to
        # isolate the trust signal.
        #
        # FOURTH site of this bug, found by sweeping the class rather than
        # by reading (docs/SESSION_RULES.md rule 4). The register's first
        # draft wrongly recorded this one as safe "by-order".
        client_ids = sorted(available_clients.keys(),
                            key=lambda c: str(self._stable_id(c)))
        if not client_ids:
            return []

        # Draw a Bernoulli per client rather than fixing an exact skip count.
        # The exact-count alternative correlates the assignments (once we've
        # promoted the target number the rest must be verified), which biases
        # the trust EMA updates the pipeline still runs behind the scenes. A
        # per-client coin keeps the two policies' aggregation math identical in
        # expectation.
        V, P = set(), set()
        for cid in client_ids:
            if self._skip_rng.random() < self.skip_rate:
                P.add(cid)
            else:
                V.add(cid)

        # Safety: if the draws happen to promote everyone, force one client to
        # verified so the cohort has a reference for cosine gate + clipping.
        # Without this the gates skip with skipped_reason="no_verified_clients_*"
        # and every promoted update passes through unbounded, which is not what
        # a "same-pipeline, different selection" baseline should measure.
        if not V:
            demoted = self._skip_rng.choice(client_ids)
            P.discard(demoted); V.add(demoted)

        self._round_assignments[server_round] = {
            "verified": set(V), "promoted": set(P), "decoy": set(),
            "sampled": set(V) | set(P),
        }
        # Staleness accounting is meaningless without a trust-based promotion
        # policy; record zero so downstream summarisation does not choke.
        self._forced_stale[server_round] = 0
        logger.info(
            f"Round {server_round} RandomSkip: {len(V)} Verified, "
            f"{len(P)} Promoted (rate={self.skip_rate})"
        )

        fit_configurations = []
        for cid in client_ids:
            proxy = available_clients[cid]
            told_verified = cid in V
            config_dict = {
                "server_round": server_round,
                "is_verified": told_verified,
                "tavs_assignment": "verified" if told_verified else "promoted",
                # Present trust as 0.5 so honest clients trained end-to-end do
                # not read "trust=0.0" as a signal from the server. Random-skip
                # advertises no trust judgement.
                "trust_score": 0.5,
                "log_oracle_signals": bool(getattr(self.config, "log_oracle_signals", False)),
                "log_per_sample_losses_at_rounds": ",".join(str(r) for r in getattr(self.config, "log_per_sample_losses_at_rounds", ()) or ()),
                "trust_signal": str(getattr(self.config, "trust_signal", "bvd")),
            }
            fit_configurations.append((proxy, FitIns(parameters, config_dict)))
        return fit_configurations
