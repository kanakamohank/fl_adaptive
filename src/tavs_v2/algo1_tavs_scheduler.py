import math
import hashlib
import warnings
from typing import Callable, Dict, List, Optional, Set, Tuple
import numpy as np

class TavsScheduler:
    """
    Algorithm 1: Trust-Adaptive Verification Scheduling (TAVS)
    
    Implements Layer 1 of the TAVS-ESP system. Maps 1-to-1 with Section 4.2
    and Mechanism 1 & 3 from the manuscript.
    """
    
    def __init__(
        self, 
        # Max share of AGGREGATE WEIGHT unverified clients may hold in a round.
        # Not a headcount quota: gamma = sum(p_i) / (|V| + sum(p_i)). This is the
        # constraint that actually sets the verification saving.
        gamma_budget: float,
        # Below this trust a client is Tier 1 and is always verified.
        theta_low: float,
        # At or above this trust (plus a k_trust streak) a client is Tier 3 and
        # may skip verification. Between the two thresholds it is Tier 2.
        theta_high: float,
        # EMA momentum for trust. 0.9 means today's verification is 10% of the
        # score, so trust reflects roughly the last 10 verifications.
        alpha_trust: float,
        # Rate limit on how fast a NEWLY JOINED client may accrue trust:
        # T_max(r) = 1 - exp(-(r - r_0)/tau_ramp). Anti-Sybil -- a fresh identity
        # cannot buy influence quickly. Binds only for the first few rounds.
        tau_ramp: float,
        # Consecutive clean verifications required before Tier 3. Gates ENTRY to
        # promotion; it does nothing once a client is already promoted.
        k_trust: int,
        # Probability a Tier 3 client is verified anyway while being TOLD it was
        # promoted. Deterrence: a client cannot know it is unobserved, so it must
        # behave as if watched. Probabilistic, so it gives no coverage guarantee.
        p_decoy: float = 0.15,
        # Steepness of trust -> aggregation weight: p_i = sigmoid(c_lambda*(T-0.5)).
        # Higher makes the weighting near-binary around T=0.5. Feeds gamma_budget,
        # so it indirectly controls how much promotion the budget permits.
        c_lambda: float = 8.0,
        # Seed for the CSPRNG decoy roll. Must be secret: a client that could
        # predict the roll would know exactly when it is safe to misbehave.
        master_key: bytes = b'default_paper_key',
        # Max APPEARANCES a client may be promoted before forced re-verification.
        # Drives the trust-refresh cadence.
        s_max_appearances: int = 4,
        # Max WALL-CLOCK ROUNDS unverified before forced re-verification. Bounds
        # real exposure; a rarely-sampled client trips this long before it
        # accumulates appearances, which is why both caps exist.
        s_max_rounds: int = 10,
        # Restores the pre-split behaviour where promotion decayed trust. For
        # before/after comparison only -- it makes Tier 3 unreachable.
        decay_trust_on_promotion: bool = False,
        # Initial trust score for a newly-seen client, before any verification
        # has produced a behaviour score for it.
        #
        # Default 0.25 sits BELOW theta_low=0.3 by construction, so every
        # fresh client lands in Tier 1 (forced-verified) for its first few
        # rounds -- the anti-Sybil guarantee: an unverified identity cannot
        # opt out of a check. This is a load-bearing property of the
        # scheduler, not an incidental value.
        #
        # Exposed as a config knob solely to enable the Tier-1-floor
        # ablation described in the pilot's writeup. Setting initial_trust
        # ABOVE theta_low is NOT sufficient on its own to remove the floor:
        # the ramp cap (get_effective_trust returns min(raw, T_max(r))) also
        # gates fresh clients, AND the is_stale bootstrap branch forces V
        # for never-verified clients independent of trust. All three
        # (initial_trust, tau_ramp, disable_bootstrap_gate) must co-vary
        # for the floor ablation to actually disable the floor.
        initial_trust: float = 0.25,
        # Ablation switch: disable the "never verified => is_stale=True"
        # branch that force-Vs every client on its first appearance.
        #
        # Default True preserves the anti-Sybil bootstrap: no client can be
        # promoted before it has been looked at once. Set False for the
        # Tier-1-floor ablation, where we also raise initial_trust and
        # lower tau_ramp so a fresh client can actually land in Tier 2
        # on its first appearance rather than being trapped in V.
        #
        # Does NOT disable the s_max_appearances / s_max_rounds caps in
        # is_stale -- those are a separate hard-expiry mechanism, and
        # ablating them is a different experiment.
        bootstrap_verify_new_clients: bool = True,
        # Behaviour score at or below which a verification RESETS the clean
        # streak instead of extending it. Was hardcoded at 0.8.
        #
        # WHY IT MATTERS THAT THIS IS A KNOB. With a linear rescale this
        # value and the rescale window are REDUNDANT: together they define a
        # single effective threshold on the RAW signal,
        #
        #     t* = rescale_lo + (1 - streak_score_cutoff) * (hi - lo)
        #
        # At the shipped window (0.6, 1.5) and cutoff 0.8 that is t* = 0.780.
        # Measured over 2716 verifications, raw < 0.780 keeps 91.2% of clean
        # client-rounds and 62.8% of noisy ones: +28.4 points of separation.
        #
        # ORACLE-TUNING WARNING. Sweeping the same quantity gives a maximum
        # of +31.9 at t* = 0.60, but that optimum was located by maximising
        # separation against GROUND-TRUTH noisy-client labels -- information
        # the scheduler does not have and the thing the experiment is
        # evaluating. Setting t* = 0.60 on the strength of it is tuning on
        # the test signal, for 3.5 separation points, on one configuration
        # (alpha=1.0 Dirichlet, cifar10n-worst, 40% noisy). The shipped
        # t* = 0.780 was NOT chosen that way and lands within 3.5 points of
        # the label-optimal value, so it needs no change. If a sweep is run,
        # the chosen value must be reported as label-tuned.
        #
        # The reason to expose this parameter is therefore NOT that 0.8 is
        # wrong: it is that t* was previously un-settable at all, being split
        # across a config field and a literal in the source.
        streak_score_cutoff: float = 0.8,
        # Which scheduling policy to use.
        #
        # "tiered"  (default, unchanged): the three-tier scheme plus the
        #           Phase-2 weight budget. Every result on disk used this.
        #
        # "backoff": one rule replaces Tier 1/2/3, p_decoy AND the budget.
        #           A client at level k is verified with probability
        #               p_k = max(backoff_p_min, k ** -backoff_s)
        #           where k is its clean streak + 1. Level rises on a clean
        #           check and resets on a bad one, so a client that keeps
        #           behaving is checked geometrically less often -- TCP-style
        #           backoff -- while a client that misbehaves drops straight
        #           back to being checked every round.
        #
        # WHY backoff_s MUST NOT EXCEED 1. The total expected checks for one
        # client over T rounds is sum_k k**-s. For s <= 1 that diverges, so
        # every client is re-checked forever. For s > 1 it CONVERGES (at
        # s=2 it totals pi^2/6 ~ 1.64), meaning after a couple of checks a
        # client is never looked at again -- a permanent free pass, and the
        # exact hole the bootstrap gate exists to close. The constructor
        # rejects s > 1.
        verification_policy: str = "tiered",
        backoff_s: float = 1.0,
        backoff_p_min: float = 0.05,
        # What the backoff level is keyed on.
        #
        # "streak": k = clean_streak + 1. Simple, but coarse -- it is an
        #           integer that resets to 0 on one bad check, so it forgets
        #           a long good history instantly and treats "2 clean checks"
        #           identically whether the client is excellent or marginal.
        #
        # "trust":  k is derived from the trust EMA instead,
        #               k = 1 + k_scale * max(0, t_eff - theta_low)
        #                             / max(1e-9, 1 - theta_low)
        #           so the level rises smoothly with accumulated evidence.
        #           Trust is the better discriminator -- it integrates every
        #           past check rather than the current run of them.
        backoff_key: str = "streak",
        backoff_k_scale: float = 20.0,
        # DETECTOR-INDEPENDENT AUDIT FLOOR (thesis plan P4).
        #
        # p_min and k^-s are both functions of the clean streak, and the
        # streak moves only when the detector fires. So a client the
        # detector cannot see earns the same verification holiday as an
        # honest one -- measured at z=1, attacker skip 47.5% against honest
        # 47.4% over 316 and 3202 client-rounds. No value of s or p_min
        # removes that, because both act through the same streak.
        #
        # q is a floor the detector cannot influence: every client is
        # checked with probability at least q whatever its history. At
        # q=0.1 that bounds exposure at ~10 appearance-rounds by
        # construction.
        #
        # WHAT IT DOES NOT DO: it bounds exposure, it does not identify
        # anyone. A stealthy attacker is still not distinguishable from an
        # honest client; it simply cannot buy an unbounded holiday. Default
        # 0.0 keeps every existing run byte-identical.
        audit_floor_q: float = 0.0,
        # FIXED-RATE BASELINE (thesis plan P5).
        #
        # verification_policy="uniform" verifies each client with this
        # constant probability, ignoring trust and streak entirely. It is
        # the comparator EVERY prior FL scheme is -- OPFL p in
        # {0.01,0.05,0.10}, Nautilus 5%, VFL-TS 20%, Yang et al.'s static
        # alpha -- and without it the cost axis of the frontier has nothing
        # to beat.
        #
        # It exists as its own policy rather than as backoff_s=0 because
        # the constructor rejects s=0 (the exponent must be in (0,1]), so
        # the baseline the thesis prices against was previously unrunnable
        # in its own code.
        uniform_verify_p: float = 0.1,
        # Should the fixed-rate baseline also apply the theta_low trust
        # floor that backoff applies?
        #
        # Default False, because the published comparators (OPFL, Nautilus,
        # VFL-TS, Yang et al.) are PURE fixed-rate with no trust input, and
        # a baseline that quietly gains our trust machinery is not the
        # baseline the literature describes.
        #
        # But the asymmetry is real and it flatters us. Measured on this
        # scheduler, a client whose trust has collapsed to 0.0 with a
        # 50-round clean streak is verified in 1.000 of rounds under
        # backoff and 0.094 under uniform at p=0.10. A client the detector
        # has already punished escapes re-verification ~90% of the time
        # under the baseline and never under ours, which inflates our
        # detection-delay advantage by a mechanism that is NOT the decay
        # curve. Set this True for the paired comparison that isolates the
        # curve, and report both.
        uniform_apply_trust_floor: bool = False,
    ):
        # 1-to-1 Notation Mapping with Paper
        self.gamma_budget = gamma_budget  # \gamma_{budget}: Max unverified influence
        self.theta_low = theta_low        # \theta_{low}: Tier 1 threshold
        self.theta_high = theta_high      # \theta_{high}: Tier 3 threshold
        self.alpha_trust = alpha_trust    # \alpha: EMA momentum
        self.tau_ramp = tau_ramp          # \tau_{ramp}: Trust initialization rate limit
        self.k_trust = k_trust            # k_{trust}: Consecutive clean verifications
        self.p_decoy = p_decoy            # p_{decoy}: CSPRNG decoy probability
        self.c_lambda = c_lambda          # c_\lambda: Bayesian weight steepness
        self.master_key = master_key

        # Staleness caps. Trust answers "how well has this client behaved"; these
        # answer "how long since we last looked". Conflating the two -- decaying
        # trust because a client was promoted -- made the trust EMA converge to
        # the verification rate f rather than to the behaviour score, pinning
        # trust at ~0.3 and putting theta_high=0.7 permanently out of reach.
        #
        # Two caps because they measure different things. Appearances drive the
        # trust cadence; wall-clock rounds bound actual exposure. At 40%
        # participation 4 appearances is ~10 rounds, so neither implies the other.
        self.s_max_appearances = s_max_appearances
        self.s_max_rounds = s_max_rounds
        # Reproduces the pre-split behaviour for before/after comparison only.
        self.decay_trust_on_promotion = decay_trust_on_promotion
        self.initial_trust = initial_trust
        self.bootstrap_verify_new_clients = bootstrap_verify_new_clients
        # Reject a cutoff that silently disables Tier 3. Behaviour scores are
        # bounded in [0, 1], and the reset test is `score <= cutoff`, so any
        # cutoff >= 1.0 resets the streak on EVERY verification: a client
        # scoring a perfect 1.0 every time still never reaches Tier 3, for the
        # whole run, with nothing in the logs saying so. `--streak-score-cutoff
        # 8` as a typo for 0.8 is the realistic way in, and it even produces a
        # plausible-looking config tag (ssc800), so the mistake survives into
        # the results tree. Fail loudly instead.
        if not 0.0 <= streak_score_cutoff < 1.0:
            raise ValueError(
                f"streak_score_cutoff must be in [0.0, 1.0), got "
                f"{streak_score_cutoff!r}. Behaviour scores are bounded in "
                f"[0, 1] and the streak resets on `score <= cutoff`, so a "
                f"cutoff of 1.0 or above resets on every verification and "
                f"makes Tier 3 permanently unreachable. Did you mean "
                f"{streak_score_cutoff / 100:.2f}?"
                if streak_score_cutoff >= 1.0 else
                f"streak_score_cutoff must be in [0.0, 1.0), got "
                f"{streak_score_cutoff!r}."
            )
        self.streak_score_cutoff = streak_score_cutoff
        if verification_policy not in ("tiered", "backoff", "uniform"):
            raise ValueError(
                f"verification_policy must be 'tiered', 'backoff' or "
                f"'uniform', got "
                f"{verification_policy!r}"
            )
        self.verification_policy = verification_policy
        if not 0.0 < backoff_s <= 1.0:
            raise ValueError(
                f"backoff_s must be in (0.0, 1.0], got {backoff_s}. Above 1 "
                f"the total expected checks per client converges, so a "
                f"client stops being verified entirely after a finite number "
                f"of checks."
            )
        self.backoff_s = backoff_s
        if not 0.0 <= backoff_p_min <= 1.0:
            raise ValueError(
                f"backoff_p_min must be in [0.0, 1.0], got {backoff_p_min}"
            )
        self.backoff_p_min = backoff_p_min
        if backoff_key not in ("streak", "trust"):
            raise ValueError(
                f"backoff_key must be 'streak' or 'trust', got {backoff_key!r}"
            )
        self.backoff_key = backoff_key
        self.backoff_k_scale = float(backoff_k_scale)
        if not 0.0 <= audit_floor_q <= 1.0:
            raise ValueError(
                f"audit_floor_q must be in [0.0, 1.0], got {audit_floor_q}")
        self.audit_floor_q = float(audit_floor_q)
        if not 0.0 <= uniform_verify_p <= 1.0:
            raise ValueError(
                f"uniform_verify_p must be in [0.0, 1.0], got "
                f"{uniform_verify_p}")
        self.uniform_verify_p = float(uniform_verify_p)
        self.uniform_apply_trust_floor = bool(uniform_apply_trust_floor)
        if (verification_policy == "backoff"
                and (s_max_appearances != 4 or s_max_rounds != 10)):
            # The backoff path never calls is_stale, so these do nothing.
            # Silence here would be worse than noise: _config_tag still
            # writes sa/sr segments, so two behaviourally identical runs
            # would land in different directories and a later analysis could
            # read pure noise between them as a caps effect.
            import warnings
            warnings.warn(
                f"s_max_appearances={s_max_appearances} / "
                f"s_max_rounds={s_max_rounds} have NO EFFECT under "
                f"verification_policy='backoff': the backoff path does not "
                f"consult is_stale. backoff_p_min={backoff_p_min} is what "
                f"bounds the tail instead.",
                RuntimeWarning, stacklevel=2,
            )

        # State tracking
        self.trust_scores: Dict[str, float] = {}       # T_i(r)
        self.join_rounds: Dict[str, int] = {}          # r_0 (for Mechanism 3)
        self.clean_streaks: Dict[str, int] = {}        # Track k_trust
        self.appearances_since_verified: Dict[str, int] = {}
        self.last_verified_round: Dict[str, int] = {}

        # Stable-identity plumbing for the verification roll. The strategy
        # sets `identity_resolver` to the cid -> partition-id lookup once
        # its partition map is ready, and `require_stable_identity` to True
        # under deterministic sampling. Left unset here so the scheduler
        # stays usable standalone (unit tests, mock managers), where the
        # roll falls back to the cid with a one-time warning. See
        # _csprng_roll for why the fallback is not silent.
        self.identity_resolver: Optional[Callable[[str], object]] = None
        self.require_stable_identity: bool = False
        self._warned_unstable_identity: bool = False

    def _stable(self, client_id):
        """The run-invariant identity of a client, or None if unknown.

        One resolution point for every cid-keyed decision in this class.
        There are two: the verification roll and the Phase-2 tie-break.
        Having two call sites resolve separately is how the roll got fixed
        while the tie-break stayed broken.
        """
        resolver = getattr(self, "identity_resolver", None)
        return None if resolver is None else resolver(client_id)

    def _csprng_roll(self, client_id: str, round_num: int) -> float:
        """Cryptographically secure pseudorandomness under TSA (Assumption 1).

        Keyed on a STABLE identity, not on `client_id`.

        MEASURED DEFECT (2026-12-30). This hashed the Flower cid, which
        Flower draws from os.urandom for every simulation call
        (in_memory_linkstate.py:185 -> supercore/corestate/utils.py:47).
        Two runs of the same seed, same commit and the same
        PYTHONHASHSEED therefore handed every client a different roll:
        between results/det_probe_c and results/det_probe_d, 25,000 of
        25,000 client-rounds differed, the verified set agreed on 71 of
        500 rounds, and the scored-row populations were ~85% disjoint
        (Jaccard 0.1478).

        The cohort SAMPLER was already immune because it draws
        partition-ids (tavs_esp_strategy.py:928). The scheduler was not.
        `identity_resolver` closes that asymmetry: the strategy sets it to
        the cid -> partition-id map once _ensure_partition_map latches
        "ready".

        Under `require_stable_identity` an unresolvable cid RAISES rather
        than quietly falling back, mirroring _sample_cohort's "failed"
        latch. A silent per-client fallback is worse than a total failure:
        one non-reproducible client in fifty is far harder to notice.

        SECURITY NOTE, corrected 2026-12-30. An earlier version of this
        docstring claimed the client "knows its own partition-id either
        way, just as it knew its own cid". That is WRONG and the
        difference matters. A client is handed its partition-id directly
        (`end_to_end_pipeline.py:705`, `node_config["partition-id"]`), but
        nothing ever sends it the cid -- `configure_fit`'s config dict
        carries no cid field. So this change moves the roll's second input
        from something the client cannot see to something it can.

        What the roll's unpredictability now rests on, entirely:
        `master_key`. That is a fixed literal, `b'default_key'`
        (`tavs_esp_strategy.py:77`), never overridden anywhere in
        `experiments/` or the configs. So under TSA Assumption 1 the roll
        is, as of this change, computable by a client that knows the
        source. No attacker in this repo does that -- the attack code is
        ours -- so no measured result is affected. But the paper cannot
        claim the roll is unpredictable to the client until `master_key`
        is a real per-run secret. See TODO.md.

        Reproducibility was the blocking problem and this fixes it; the
        secrecy gap is recorded rather than traded away silently.
        """
        ident = self._stable(client_id)
        if ident is None:
            if getattr(self, "require_stable_identity", False):
                raise RuntimeError(
                    f"_csprng_roll: no stable identity for client "
                    f"{client_id!r}. Refusing to fall back to the cid, "
                    f"which Flower regenerates every run and which made "
                    f"the verification schedule non-reproducible. Either "
                    f"the partition map is incomplete or this proxy "
                    f"joined after it was built."
                )
            if not getattr(self, "_warned_unstable_identity", False):
                self._warned_unstable_identity = True
                warnings.warn(
                    "_csprng_roll has no identity_resolver, so the "
                    "verification roll is keyed on the Flower cid. The "
                    "cid is regenerated every run, so this schedule is "
                    "not reproducible across runs. Expected only for mock "
                    "client managers and unit tests.",
                    RuntimeWarning, stacklevel=2,
                )
            ident = client_id
        seed_data = f"{self.master_key.decode()}_{ident}_{round_num}".encode()
        return int(hashlib.sha256(seed_data).hexdigest()[:8], 16) / 0xFFFFFFFF

    def bayesian_posterior_weight(self, t_i: float) -> float:
        """Section 4.4: p_i(r) = \sigma(c_\lambda \cdot (T_i(r) - 0.5))"""
        # Using numerically stable sigmoid
        x = self.c_lambda * (t_i - 0.5)
        return 1.0 / (1.0 + math.exp(-x))

    def get_effective_trust(self, client_id: str, round_num: int) -> float:
        """Mechanism 3: T_i^{\max}(r) = 1 - \exp(-(r-r_0)/\tau_{\mathrm{ramp}})"""
        raw_trust = self.trust_scores.get(client_id, self.initial_trust)
        r_0 = self.join_rounds.get(client_id, round_num)

        t_max = 1.0 - math.exp(-(round_num - r_0) / self.tau_ramp)
        return min(raw_trust, t_max)

    def get_tier(self, client_id: str, round_num: int) -> int:
        """
        The client's actual tier, using the same conditions as Phase 1 below.

        Exists because tier was previously logged as `3 if promoted else 1`,
        a promoted/verified flag wearing tier numerals. That made real tier
        state unobservable: a run in which Tier 3 never fired was
        indistinguishable from one in which it fired constantly.
        """
        t_eff = self.get_effective_trust(client_id, round_num)
        if t_eff < self.theta_low:
            return 1
        if t_eff >= self.theta_high and self.clean_streaks.get(client_id, 0) >= self.k_trust:
            return 3
        return 2

    def is_stale(self, client_id: str, round_num: int) -> bool:
        """
        Has this client gone too long without verification?

        A hard expiry, deliberately independent of trust: without it, removing
        the promotion decay would let a client that once earned high trust stay
        promoted indefinitely and never be checked again. Trust says how well a
        client behaved when we last looked; this says the last look is too old
        to rely on.

        Either cap alone is insufficient. A rarely-sampled client trips the
        wall-clock cap long before it accumulates appearances, and a heavily
        sampled one trips the appearance cap first.
        """
        if client_id not in self.last_verified_round:
            # Never verified. Default policy: force V ("cannot be promoted
            # on no evidence") -- the anti-Sybil bootstrap. Ablation policy
            # (bootstrap_verify_new_clients=False): fall through to the
            # s_max checks and let tier logic in schedule_verifications
            # decide, so the Tier-1-floor ablation can actually remove the
            # floor. Never-verified clients trivially pass the s_max caps
            # (appearances=0, no last_verified_round to check), so this
            # returns False when the bootstrap is disabled.
            if self.bootstrap_verify_new_clients:
                return True
            return False
        appearances = self.appearances_since_verified.get(client_id, 0)
        if appearances >= self.s_max_appearances:
            return True
        return (round_num - self.last_verified_round[client_id]) >= self.s_max_rounds

    def schedule_verifications(
        self, available_clients: List[str], round_num: int
    ) -> Tuple[Set[str], Set[str], Set[str]]:
        
        # Initialize new clients
        for cid in available_clients:
            if cid not in self.trust_scores:
                self.trust_scores[cid] = self.initial_trust
                self.join_rounds[cid] = round_num
                self.clean_streaks[cid] = 0
                self.appearances_since_verified[cid] = 0
                # last_verified_round is deliberately left unset: is_stale()
                # treats "never verified" as stale, so a fresh client cannot be
                # promoted before it has been looked at even once.

        V, P, D = set(), set(), set()

        if self.verification_policy == "backoff":
            return self._schedule_backoff(available_clients, round_num)
        if self.verification_policy == "uniform":
            return self._schedule_uniform(available_clients, round_num)

        # --- PHASE 1: SEGMENTATION & DECOY INJECTION (Section 4.2) ---
        for cid in available_clients:
            t_eff = self.get_effective_trust(cid, round_num)

            # Hard expiry outranks tier. Placed before the tier branches AND
            # before the Phase 2 budget loop so it acts as a floor the budget
            # cannot trade away: the budget may only ever move clients INTO V.
            if self.is_stale(cid, round_num):
                V.add(cid)
                continue

            # Tier 1
            if t_eff < self.theta_low:
                V.add(cid)
            # Tier 3 (Requires BOTH threshold and k_trust streak)
            elif t_eff >= self.theta_high and self.clean_streaks[cid] >= self.k_trust:
                if self._csprng_roll(cid, round_num) < self.p_decoy:
                    # CSPRNG Decoy Verification: verified server-side, but the
                    # caller tells this client it was promoted. D was previously
                    # returned always-empty, so decoys were indistinguishable
                    # from ordinary verifications and the server had no way to
                    # withhold that fact from the client.
                    V.add(cid)
                    D.add(cid)
                else:
                    P.add(cid)  # Promotion
            # Tier 2
            else:
                # Alternating verify/promote logic handled by budget constraint below
                P.add(cid)  # Tentatively promote, Mechanism 1 will filter this down

        # --- PHASE 2: MECHANISM 1 (Aggregate Budget Constraint) ---
        # "If violated, the lowest-T_i promoted clients are demoted to verified status"
        
        # Sort tentatively promoted clients by trust score (ascending)
        # Tie-break on the client id, NOT on set iteration order.
        #
        # P is a set, so `sorted(list(P), key=trust)` left clients with equal
        # effective trust in hash order, which Python randomises per process.
        # Ties are common here: a cohort of clients that have all been
        # verified the same number of times with the same clipped score sit
        # at identical trust. The result was that the same seed and the same
        # config demoted DIFFERENT clients on different runs. Measured on the
        # replay harness across PYTHONHASHSEED 0/1/2, selectivity moved
        # +11.5 / +12.1 / +11.1 points and the skip rate 31.9 / 31.5 / 32.2%.
        # Small, but it means results were not reproducible.
        # The tie-break key goes through _stable, not str(c). It was
        # str(c) -- the cid -- which Flower regenerates every run, so ties
        # were broken on a per-run-random string and a different client
        # was demoted on each re-run. Same defect as the verification
        # roll; this is the site that was missed when the roll was fixed
        # (docs/SESSION_RULES.md rule 4). Reachable only under
        # verification_policy="tiered"; `backoff` and `uniform` return
        # before Phase 2, which is why no campaign arm was affected.
        sorted_promoted = sorted(
            P, key=lambda c: (self.get_effective_trust(c, round_num),
                              str(self._stable(c) if self._stable(c)
                                  is not None else c)))
        
        # Iteratively demote until the budget condition holds
        while True:
            # Calculate Z(r) = |L(r)| + \sum p_i(r). 
            # Note: We estimate |L(r)| as |V| assuming honest majority for scheduling purposes
            sum_p_i = sum(self.bayesian_posterior_weight(self.get_effective_trust(c, round_num)) for c in P)
            Z_r = len(V) + sum_p_i
            
            current_gamma = sum_p_i / Z_r if Z_r > 0 else 0
            
            if current_gamma <= self.gamma_budget or len(P) == 0:
                break
                
            # Demote the lowest trusted client from Promoted to Verified
            demoted_client = sorted_promoted.pop(0)
            P.remove(demoted_client)
            V.add(demoted_client)

        return V, P, D

    def backoff_probability(self, client_id: str, round_num: int = None) -> float:
        """Verification probability for one client under the backoff policy.

        k = clean_streak + 1, so a client with no clean history is k=1 and is
        verified with probability 1.0 -- it cannot skip until it has earned
        at least one clean check. p_min is the floor that stops the tail
        growing without bound; it is what replaces the staleness caps.
        """
        if self.backoff_key == "trust":
            if round_num is None:
                t = self.trust_scores.get(client_id, self.initial_trust)
            else:
                t = self.get_effective_trust(client_id, round_num)
            span = max(1e-9, 1.0 - self.theta_low)
            k = 1.0 + self.backoff_k_scale * max(0.0, t - self.theta_low) / span
        else:
            k = self.clean_streaks.get(client_id, 0) + 1
        return max(self.audit_floor_q, self.backoff_p_min,
                   float(k) ** (-self.backoff_s))

    def _schedule_uniform(self, available_clients, round_num):
        """Fixed-rate sampling: the comparator every prior FL scheme is.

        Each client is verified with the SAME probability every round,
        independent of trust, streak and history. The bootstrap gate is
        kept, so a never-seen client is still checked once -- without it
        this would not be a fair comparator but a strictly weaker policy,
        and the difference would be read as the schedule's doing.

        Verified clients are also returned as decoys, exactly as the
        backoff path does, so the two policies are identical in what the
        client is TOLD. Otherwise an evading adversary would face a
        different threat model per arm.

        THEY DO NOT DIFFER ONLY IN THE RATE, despite what an earlier
        version of this docstring claimed. Backoff applies a theta_low
        trust floor and this path does so only when
        uniform_apply_trust_floor is set -- see that argument for the
        measured size and direction of the bias.
        """
        V, P, D = set(), set(), set()
        for cid in available_clients:
            if self.bootstrap_verify_new_clients and cid not in self.last_verified_round:
                V.add(cid)
                continue
            if (self.uniform_apply_trust_floor
                    and self.get_effective_trust(cid, round_num) < self.theta_low):
                V.add(cid)
                continue
            # audit_floor_q applies here too. Without it a P4 x P5 cell
            # would write qNNN into the directory name for a run that
            # behaved as q=0.
            _p = max(self.audit_floor_q, self.uniform_verify_p)
            if self._csprng_roll(cid, round_num) < _p:
                V.add(cid)
                D.add(cid)
            else:
                P.add(cid)
        return V, P, D

    def _schedule_backoff(self, available_clients, round_num):
        """One rule instead of three tiers, a decoy roll and a weight budget.

        Every skipped client is covered: there is no tier that escapes the
        roll, which was true of the tiered policy (the decoy roll sat inside
        the Tier-3 branch, so Tier 2 -- 62.8% of client-rounds -- was never
        subject to a surprise check).

        The bootstrap gate is kept: a client that has never been verified is
        always verified, so a fresh identity cannot be promoted on no
        evidence. theta_low is kept as a hard floor for clients whose trust
        has actually collapsed, because the streak alone forgets a bad
        history after k_trust clean checks while trust does not.
        """
        V, P, D = set(), set(), set()
        for cid in available_clients:
            if self.bootstrap_verify_new_clients and cid not in self.last_verified_round:
                V.add(cid)
                continue
            if self.get_effective_trust(cid, round_num) < self.theta_low:
                V.add(cid)
                continue
            if self._csprng_roll(cid, round_num) < self.backoff_probability(
                    cid, round_num):
                # Verified, but told it was promoted -- every check under this
                # policy is a decoy in the old sense, which is the point.
                V.add(cid)
                D.add(cid)
            else:
                P.add(cid)
        return V, P, D

    def update_trust(self, client_id: str, behavior_score: float, was_verified: bool,
                     is_outlier: bool = False, round_num: int = None):
        """
        Section 4.2: T_i(r) = \alpha \cdot T_i(r-1) + (1-\alpha) \cdot \varphi_i(r)

        Trust moves ONLY on verification. Promotion advances the staleness
        counters instead of decaying trust: not being checked is not evidence of
        misbehaviour, and treating it as such made the EMA converge to the
        verification rate f (T* = f * phi) instead of to the behaviour score.
        That capped trust at ~0.3 and made theta_high=0.7 unreachable at any
        round count.

        round_num is optional so existing callers keep working, but without it
        the wall-clock staleness cap cannot be enforced.
        """
        old_trust = self.trust_scores.get(client_id, self.initial_trust)
        
        if was_verified:
            new_trust = (self.alpha_trust * old_trust) + ((1.0 - self.alpha_trust) * behavior_score)
            
            # Update k_trust streak.
            #
            # The detector's own verdict is authoritative, not a score cutoff.
            # Under the absolute behaviour score a client just past the anomaly
            # threshold (max_z = 1.1 * tau_z) scores 0.9, so a client the
            # detector FLAGGED as Byzantine would still have cleared a 0.8 cutoff
            # and kept accumulating its clean streak towards Tier 3 promotion.
            #
            # The cutoff is self.streak_score_cutoff (default 0.8, the value
            # this line carried as a literal). See its docstring in __init__:
            # it and the rescale window jointly set one effective threshold on
            # the raw signal, so sweeping it in isolation is only half the
            # knob.
            if is_outlier or behavior_score <= self.streak_score_cutoff:
                self.clean_streaks[client_id] = 0
            else:
                self.clean_streaks[client_id] = self.clean_streaks.get(client_id, 0) + 1

            # Fresh evidence: both staleness clocks reset. Decoys reach here too
            # (D is a subset of V), so a decoy counts as a real check.
            self.appearances_since_verified[client_id] = 0
            if round_num is not None:
                self.last_verified_round[client_id] = round_num
        elif self.decay_trust_on_promotion:
            new_trust = self.alpha_trust * old_trust        # pre-split behaviour
            self.appearances_since_verified[client_id] = \
                self.appearances_since_verified.get(client_id, 0) + 1
        else:
            new_trust = old_trust                            # unchanged, not decayed
            self.appearances_since_verified[client_id] = \
                self.appearances_since_verified.get(client_id, 0) + 1

        self.trust_scores[client_id] = new_trust

    def _min_round_to_reach(self, threshold: float, initial_trust: float) -> float:
        r"""
        Earliest round at which effective trust can reach `threshold`, under
        ideal behaviour (\varphi_i = 1.0, verified every round).

        Effective trust is min(raw, ramp cap), so BOTH must clear the threshold:

          Ramp (Mechanism 3): T^{max}(r) = 1 - e^{-(r-r_0)/\tau_{ramp}}
              r >= -\tau_{ramp} \cdot \ln(1 - threshold)
          EMA: best case is T_n = 1 - (1 - T_0)\alpha^n
              n >= \ln((1-threshold)/(1-T_0)) / \ln(\alpha)
        """
        if threshold >= 1.0:
            return math.inf  # The ramp asymptotes to 1.0 but never attains it.

        ramp_bound = -self.tau_ramp * math.log(1.0 - threshold)

        if initial_trust >= threshold:
            ema_bound = 0.0
        elif self.alpha_trust <= 0.0:
            ema_bound = 1.0  # No history term: one clean observation suffices.
        else:
            ema_bound = math.log(
                (1.0 - threshold) / (1.0 - initial_trust)
            ) / math.log(self.alpha_trust)

        return max(ramp_bound, ema_bound)

    def min_round_for_promotion(self, initial_trust: float = 0.25) -> int:
        r"""
        Earliest round at which ANY client can be promoted (skip verification).

        Note this is governed by \theta_{low}, not \theta_{high}: a client only
        has to escape Tier 1. Tier 2 clients -- anything in
        [\theta_{low}, \theta_{high}) -- are tentatively promoted by the `else`
        branch of schedule_verifications, with Mechanism 1's budget loop
        demoting the excess. Reaching \theta_{high} and a k_trust streak buys
        Tier 3 (promotion plus decoy sampling), not promotion itself.

        This is the number that decides whether TAVS can differ from full
        verification at all. With \tau_{ramp}=30 and \theta_{low}=0.3 the ramp
        alone needs 11 rounds, so a 10-round experiment leaves every client
        pinned in Tier 1 and TAVS silently degenerates into full verification
        while still reporting a plausible "1.0x efficiency" result.
        """
        return int(math.ceil(self._min_round_to_reach(self.theta_low, initial_trust)))

    def min_round_for_tier3(self, initial_trust: float = 0.25) -> int:
        r"""
        Earliest round for Tier 3 (\theta_{high} plus a k_trust clean streak).

        Tier 3 is the regime where decoy verification applies. Promotion is
        already possible earlier via Tier 2 -- see min_round_for_promotion.
        """
        return int(math.ceil(max(
            self._min_round_to_reach(self.theta_high, initial_trust),
            float(self.k_trust),
        )))

    def expected_trust_after_verifications(self, expected_raw: float,
                                           num_verifications: int,
                                           initial_trust: float = None) -> float:
        """Closed-form projection of trust after N VERIFICATIONS of a client
        under a constant raw behavior signal.

        T_n = alpha^n * T_0 + expected_raw * (1 - alpha^n)

        IMPORTANT: n is the number of times THIS CLIENT is verified, NOT
        the number of federation rounds. A client sampled with probability
        p per round is verified ~p * total_rounds times. In a 50-client /
        10-cpr / 20-round pilot each client is verified ~4 times, not 20.
        Use `expected_trust_from_participation` to project from rounds.
        """
        import math
        init = initial_trust if initial_trust is not None else self.initial_trust
        alpha = float(self.alpha_trust)
        n = int(num_verifications)
        if n <= 0 or alpha >= 1.0:
            return float(init)
        if alpha <= 0.0:
            return float(expected_raw)
        return float(init) * (alpha ** n) + float(expected_raw) * (1.0 - alpha ** n)

    def expected_trust_from_participation(self, expected_raw: float,
                                          total_rounds: int,
                                          clients_per_round: int,
                                          num_clients: int,
                                          initial_trust: float = None) -> float:
        """Convenience wrapper: project trust after `total_rounds` for a
        client sampled uniformly, so expected verifications = total_rounds *
        clients_per_round / num_clients. This is the correct n for a pilot
        preflight check: with 20 rounds, 10 cpr, 50 clients a client is
        verified ~4 times, so the raw signal has only 4 chances to pull
        trust away from init."""
        n_verif = max(0, int(round(total_rounds * clients_per_round / max(1, num_clients))))
        return self.expected_trust_after_verifications(expected_raw, n_verif, initial_trust)

    def describe_promotion_feasibility(self, num_rounds: int, initial_trust: float = 0.25) -> Dict:
        """
        Diagnostic for experiment configuration: can TAVS promote anyone within
        `num_rounds`, and if not, which parameter is the binding constraint?
        """
        if self.theta_low >= 1.0:
            ramp_bound = math.inf
            ema_bound = math.inf
        else:
            ramp_bound = -self.tau_ramp * math.log(1.0 - self.theta_low)
            if initial_trust >= self.theta_low:
                ema_bound = 0.0
            elif self.alpha_trust <= 0.0:
                ema_bound = 1.0
            else:
                ema_bound = math.log(
                    (1.0 - self.theta_low) / (1.0 - initial_trust)
                ) / math.log(self.alpha_trust)

        bounds = {
            "ramp_cap (tau_ramp)": ramp_bound,
            "ema_convergence (alpha_trust)": ema_bound,
        }
        min_round = self.min_round_for_promotion(initial_trust)
        return {
            "min_round_for_promotion": min_round,
            "min_round_for_tier3": self.min_round_for_tier3(initial_trust),
            "num_rounds": num_rounds,
            "feasible": min_round < num_rounds,
            "binding_constraint": max(bounds, key=bounds.get),
            "bounds": bounds,
        }
