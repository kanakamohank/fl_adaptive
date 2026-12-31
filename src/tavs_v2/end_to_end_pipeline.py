#!/usr/bin/env python3
import logging
import math
import os
import random
from typing import Dict, List, Tuple, Optional, Any, Callable
import numpy as np
import torch
from pathlib import Path
import json
import time
from dataclasses import dataclass, asdict, field

import flwr as fl
from flwr.server import ServerApp, ServerConfig, ServerAppComponents
from flwr.client import ClientApp
from flwr.common import Context  # <--- THE FIX: Required for modern Flower API
from flwr.simulation import run_simulation

from .tavs_esp_strategy import TavsEspStrategy, TavsEspConfig
from src.clients.tavs_flower_client import TAVSFlowerClient, TAVSClientConfig, create_tavs_flower_client
from src.core.models import ModelStructure, get_model
from src.utils.data_utils import (
    load_cifar10, create_dirichlet_splits, create_iid_splits, NoisyLabelSubset,
    load_cifar10n_labels,
)

logger = logging.getLogger(__name__)

def _provenance() -> Dict[str, Any]:
    """Host and library versions, captured when a results object is built.

    Best-effort: a missing library records the exception rather than raising,
    because losing a run to a provenance probe would be absurd.
    """
    import platform
    import socket
    out = {
        "hostname": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
    }
    for name in ("torch", "flwr", "ray", "numpy"):
        try:
            out[name] = __import__(name).__version__
        except Exception as exc:  # noqa: BLE001 - never fail a run over this
            out[name] = f"unavailable: {type(exc).__name__}"
    out.update(_code_version())
    # Whether this process could actually be reproducible. Recorded because
    # `deterministic: True` in the config says only that the flag was asked
    # for, not that it took effect.
    out["pythonhashseed"] = os.environ.get("PYTHONHASHSEED", "unset")
    return out


def _code_version() -> Dict[str, Any]:
    """Which code produced this run: commit, dirtiness, and the branch.

    WHY THIS EXISTS. Until 2026-12-30 a run recorded its host and library
    versions and nothing about the CODE. When the z = 1 repair arm split
    into two groups of seeds that disagreed, "which commit produced these
    cells?" could not be answered from the artefacts at all: the only way
    to date a cell was to look at which keys its scheduling_history rows
    happened to carry, and by that fingerprint the published arm turned
    out to be mixed across three code generations without anyone knowing.
    A forensic investigation that should have been one field lookup took
    a full review.

    `git_dirty` matters as much as the sha. A run launched from a working
    tree with uncommitted edits is NOT the commit it names, and that is
    the common case while developing -- so record it rather than implying
    a clean checkout.

    Best-effort like the rest of _provenance: every failure is recorded as
    a value, never raised. git may be absent, the run may be from a
    tarball with no repository, or the subprocess may hang on a network
    filesystem -- hence the timeout. Losing a 67-minute run to a
    provenance probe would be absurd.
    """
    import subprocess
    here = os.path.dirname(os.path.abspath(__file__))

    def _git(*args, timeout=5):
        return subprocess.run(("git",) + args, cwd=here, capture_output=True,
                              text=True, timeout=timeout)

    out: Dict[str, Any] = {}
    try:
        p = _git("rev-parse", "HEAD")
        out["git_sha"] = (p.stdout.strip() if p.returncode == 0
                          else f"unavailable: rc={p.returncode}")
        # --porcelain is empty exactly when the tree is clean. Untracked
        # files count: a new module that the run imported is a code
        # difference the sha does not capture.
        p = _git("status", "--porcelain", "-uall")
        out["git_dirty"] = (bool(p.stdout.strip()) if p.returncode == 0
                            else "unknown")
        # `git_dirty` above covers the WHOLE tree, results/ included, and
        # a run writes into results/ while it runs. So it is True by
        # construction for every run that reaches this point -- measured
        # on probe E (2026-12-30), whose only uncommitted content was its
        # own output. A field that is always True answers nothing, which
        # defeats the reason it was added this morning.
        #
        # `git_dirty_code` excludes results/ and is the one to read when
        # asking "is this run the commit it names?". docs/SESSION_RULES.md
        # rule 7 means THIS field.
        # `:!results` IS RELATIVE TO cwd, and cwd is src/tavs_v2/ (see
        # `here` above). So this excluded `src/tavs_v2/results`, which does
        # not exist, and the top-level results/ was still counted --
        # making git_dirty_code True for every run, the exact defect the
        # comment above claims to have fixed. Reproduced 2026-12-31: with
        # one stray file under results/, the same command returns 0 from
        # the repo root and 1 from src/tavs_v2.
        #
        # `:(top)` anchors the pathspec at the repository root regardless
        # of cwd. Caught by a reviewer; my own test only asserted that the
        # STRING ":!results" appeared in the source, so it passed while
        # production was wrong -- a copy of the rule instead of a call to
        # the code.
        p = _git("status", "--porcelain", "-uall", "--", ":(top,exclude)results")
        out["git_dirty_code"] = (bool(p.stdout.strip()) if p.returncode == 0
                                 else "unknown")
        p = _git("rev-parse", "--abbrev-ref", "HEAD")
        if p.returncode == 0:
            out["git_branch"] = p.stdout.strip()
    except Exception as exc:  # noqa: BLE001 - never fail a run over this
        out.setdefault("git_sha", f"unavailable: {type(exc).__name__}")
        out.setdefault("git_dirty", "unknown")
        out.setdefault("git_dirty_code", "unknown")
    return out


@dataclass
class PipelineConfig:
    num_rounds: int = 100
    num_clients: int = 20
    clients_per_round: int = 10
    byzantine_fraction: float = 0.25
    # WHEN the attackers poison. "always" (default) = every round, the
    # repo's historical behaviour, so every existing result reproduces
    # unchanged. The other schedules are ADAPT's on-off threat models
    # (arXiv 2612.34076v1, pp. 22-23); see src/attacks/attack_schedule.py.
    attack_schedule: str = "always"

    model_type: str = "cifar_cnn"
    dataset: str = "cifar10"
    data_alpha: float = 0.3
    # How to split the training set across clients.
    #
    # "dirichlet" (default, existing behaviour) uses `create_dirichlet_splits`,
    # which allocates each class to clients in proportion to a Dirichlet(alpha)
    # draw. Its formula divides class_size by num_clients, so at pool sizes
    # much larger than the split was originally designed for (num_clients=100
    # on CIFAR-10) clients get ~50 samples instead of ~500 and late-drawn
    # clients can fall to a 1-sample emergency fallback. That is fine for the
    # non-IID studies the split was built for but breaks label-noise pilots
    # where a 1-sample client has zero noisy samples (0.2 * 1 rounds to 0).
    #
    # "iid" uses `create_iid_splits`, which shards the training set evenly --
    # exactly len(dataset)/num_clients samples per client. It ignores
    # data_alpha. Choose this when the study needs a clean per-client budget
    # (label-noise pilots, most differentiation-signal studies).
    data_split: str = "dirichlet"

    # Label noise (honest-but-noisy clients).
    #
    # A subset of clients gets a fraction of their local labels flipped to a
    # wrong class. This is the only source of client-level DIFFERENTIATION we
    # inject on an otherwise-honest pool -- without it the trust EMA has
    # nothing but BVD's false-positive noise to converge on, which is exactly
    # what the first pilot measured. Two knobs, on purpose:
    #   * label_noise_client_fraction : how many clients are noisy
    #   * label_noise_rate           : how noisy each of them is
    # Zero on both = no noise (the previous behaviour).
    label_noise_client_fraction: float = 0.0
    label_noise_rate: float = 0.0
    # Which class-set to draw wrong labels from. Defaults to 10 (CIFAR-10).
    label_noise_num_classes: int = 10
    # Noise TYPE. "uniform" (default, historical) draws wrong labels
    # uniformly at random over the other classes. "pairflip" swaps each
    # noisy sample to its confusable partner via a fixed map (CIFAR-10
    # default: airplane<->bird, cat<->dog, deer<->horse, ...) -- structured
    # errors that FedAvg cannot dampen by averaging random directions.
    # "cifar10n" swaps the ground-truth label with the matching human-
    # annotator label from CIFAR-10N (Wei et al. ICLR 2022). Pair-flip is
    # COLLUSIVE (all noisy clients share one flip map, so their wrong-
    # gradients align and BVD's median center gets captured). CIFAR-10N
    # noise is NOT collusive because different annotators make different
    # mistakes, which is why we fall back to this when pair-flip at high
    # rates breaks the detector.
    label_noise_type: str = "uniform"
    # cifar10n-only: which annotator stream to use. One of "aggre"
    # (~9% effective noise, 3-worker majority), "random1"/"random2"/"random3"
    # (~17-18% each, single worker), "worst" (~40%, worst-case worker per
    # image). Ignored unless label_noise_type == "cifar10n".
    cifar10n_label_set: str = "random1"
    # Local path to CIFAR-10_human.pt (download from
    # github.com/UCSC-REAL/cifar-10-100n). Required when label_noise_type ==
    # "cifar10n"; the pipeline refuses to synthesize or auto-download.
    cifar10n_path: str = None

    tavs_config: TavsEspConfig = None

    # Server strategy class to run. Defaults to TAVS; set to
    # FullVerificationStrategy for the traditional verify-everyone baseline.
    # Selecting the baseline by class rather than by neutering TavsEspConfig
    # keeps the two arms from silently becoming the same algorithm.
    strategy_class: type = None

    client_epochs: int = 2
    client_batch_size: int = 32
    client_learning_rate: float = 0.01

    attack_types: List[str] = None
    attack_intensities: List[float] = None
    # Adaptive adversary: an attacker stands down whenever the server TELLS
    # it "verified". True is the threat model decoy verification exists for;
    # False is the naive adversary that poisons even under inspection. With
    # True the EFFECTIVE attack fraction is far below the nominal one -- at
    # 50 clients / 20% Byzantine / cohort 10 the expectation is 2.0
    # attackers per round, of which only the skipped ones attack.
    adaptive_evasion: bool = True

    simulation_backend: str = "ray"
    ray_init_args: Dict = None

    output_dir: str = "tavs_esp_results"
    save_client_data: bool = False

    # Master seed for this run. Controls model initialisation, DataLoader
    # shuffling, local SGD ordering and the Dirichlet client split.
    #
    # Note this does NOT control the ESP projection matrices: those are derived
    # deterministically from SHA-256(master_key || round || block), so they are
    # identical across runs sharing a master_key and contribute no run-to-run
    # variance. Vary master_key separately to test sensitivity to the projection
    # draw -- that is a different question from statistical significance.
    seed: int = 42

    # Pin the remaining sources of run-to-run variation: deterministic torch
    # kernels, hash seed, in-process data loading and seeded client sampling.
    # Costs some speed, and is what makes "same seed" actually mean "same run".
    deterministic: bool = True
    # Refuse non-deterministic kernels instead of warning about them.
    # Default False because a missing deterministic kernel then RAISES
    # mid-run, which would kill a 67-minute cell; set it when the point of
    # the run is reproducibility and you want to be told, loudly, which op
    # is responsible.
    deterministic_strict: bool = False

    # Refuse to run when TAVS cannot promote within num_rounds. Disable only for
    # tests that build deliberately tiny pipelines to exercise plumbing; a real
    # experiment with this off silently reports a 1.0x efficiency result.
    validate_promotion_feasibility: bool = True

    def __post_init__(self):
        if self.tavs_config is None:
            self.tavs_config = TavsEspConfig()
        if self.attack_types is None:
            self.attack_types = ["null_space", "layerwise"]
        if self.attack_intensities is None:
            self.attack_intensities = [1.0, 2.0]
        if self.ray_init_args is None:
            self.ray_init_args = {"ignore_reinit_error": True, "include_dashboard": False}

def build_trust_logs(round_analytics):
    """Build the four trust/tier log structures from a run's round analytics.

    Returns (trust_evolution, tier_evolution, trust_by_round, tier_by_round).

    A module-level function, not an inline loop, so the tests can exercise
    THIS code rather than a copy of it. An earlier version of the test
    re-implemented the loop, which meant deleting the round-keyed lines from
    the pipeline left every test passing.

    Rounds that produced no aggregate never reach round_analytics, so they
    are absent from the round-keyed dicts rather than present-and-empty.
    Consumers must therefore iterate the keys, or use .get(rk, {}) -- do not
    assume range(1, num_rounds + 1) is covered.
    """
    trust_evolution, tier_evolution = {}, {}
    trust_by_round, tier_by_round = {}, {}
    for analytics in round_analytics:
        decision = getattr(analytics, "scheduling_decision", None)
        if not decision:
            continue
        # str() because JSON keys are strings anyway, so this round-trips
        # through json.dump/load unchanged rather than silently becoming
        # strings later.
        rk = str(analytics.round_number)
        tiers = decision.tier_assignments or {}
        trust_by_round[rk] = dict(decision.trust_scores)
        tier_by_round[rk] = {c: tiers.get(c, 1) for c in decision.trust_scores}
        for client_id, trust_score in decision.trust_scores.items():
            # Legacy ragged form. Preserved so older analyses keep running;
            # see the PipelineResults field docstring for why it must not be
            # used for anything new.
            if client_id not in trust_evolution:
                trust_evolution[client_id] = []
                tier_evolution[client_id] = []
            trust_evolution[client_id].append(trust_score)
            tier_evolution[client_id].append(tiers.get(client_id, 1))
    return trust_evolution, tier_evolution, trust_by_round, tier_by_round


@dataclass
class PipelineResults:
    config: PipelineConfig
    server_metrics: List[Dict[str, Any]]
    server_losses: List[float]
    server_accuracies: List[float]
    final_trust_state: Dict[str, Any]
    trust_evolution: Dict[str, List[float]]
    tier_evolution: Dict[str, List[int]]
    byzantine_detection_history: List[Dict[str, Any]]
    attack_success_rates: Dict[str, float]
    total_time_seconds: float
    round_times: List[float]
    convergence_metrics: Dict[str, float]
    security_metrics: Dict[str, float]
    # Measured per-round verified/promoted counts from the scheduler. Defaulted
    # because it was added after every existing construction site.
    scheduling_history: List[Dict[str, int]] = field(default_factory=list)

    # Noise-diagnostic block (populated by TAVSESPPipeline when label-noise
    # injection is enabled; empty otherwise). Together these three fields let
    # a downstream analysis answer "did TAVS assign lower trust to the actually
    # -noisy clients?" without re-running the pipeline.
    #   noisy_pool_indices     : int indices into the client pool that had
    #                            their labels flipped
    #   noisy_client_config_ids: the corresponding "honest_XX" strings
    #   cid_to_client_config_id: Flower proxy.cid -> "honest_XX" bridge, needed
    #                            because trust dict keys are Flower cids
    noisy_pool_indices: List[int] = field(default_factory=list)
    noisy_client_config_ids: List[str] = field(default_factory=list)
    cid_to_client_config_id: Dict[str, str] = field(default_factory=dict)

    # Byzantine ground truth, the adversarial counterpart of the noise block
    # above. Without it an attacked run cannot be analysed at all: the
    # detector logs WHICH cids it flagged, but nothing recorded which cids
    # were actually attackers, so true positives were not computable.
    # Checked over the full population of pipeline_results.json files
    # under results/ (811 at the time of writing): 6 have
    # byzantine_fraction > 0, and in every one of them
    # cid_to_client_config_id is empty, so the detection rate under attack has
    # never been measurable from anything on disk.
    #   byzantine_pool_indices    : indices into client_configs that are
    #                               attackers
    #   byzantine_client_config_ids: the corresponding "byzantine_XX" strings
    #   byzantine_attack_types    : "byzantine_XX" -> the attack it runs,
    #                               because attack_types cycles so different
    #                               attackers in one run may differ
    byzantine_pool_indices: List[int] = field(default_factory=list)
    byzantine_client_config_ids: List[str] = field(default_factory=list)
    byzantine_attack_types: Dict[str, str] = field(default_factory=dict)
    # Did the configured attack actually RUN? Counts of attacker
    # client-rounds that executed versus degraded to honest behaviour, with
    # reasons. Always populated, never gated behind log_oracle_signals.
    # Without it, results/atk_a10_twagg looked like a defended run when in
    # fact no attack was ever attempted.
    attack_execution: Dict[str, Any] = field(default_factory=dict)
    # Which machine and library versions produced this cell. Recorded because
    # this project now runs on more than one machine and nothing in the
    # results said which: a campaign silently moved between a host with
    # torch 2.2.2 / flwr 1.23 and one with flwr 1.46, and the only way to
    # tell was the shell prompt in a pasted terminal. Mixing machines inside
    # one comparison is a confound, so it has to be visible in the data.
    provenance: Dict[str, Any] = field(default_factory=_provenance)
    # Rounds from a client's first executed attack to its first flag.
    # Carries its own censoring rate; see
    # TavsEspStrategy.detection_delay_summary.
    detection_delay: Dict[str, Any] = field(default_factory=dict)
    # Ground-truth per-round V/P/D split, keyed by round number, keyed by
    # role ("verified" | "promoted" | "decoy"), value = sorted client-cid
    # list. Necessary for forensics: tier_evolution defaults absent clients
    # to Tier 1, so RandomSkip and FullVerification arms show every client
    # as verified in that field even though the strategy's own record has
    # them promoted. This field is the ground truth and every arm populates
    # it via its configure_fit override. Empty for older cached runs that
    # predate this field.
    round_assignments: Dict[str, Dict[str, List[str]]] = field(default_factory=dict)

    # Per-round trust and tier, keyed BY ROUND -- the usable form.
    #
    #   trust_by_round[str(round)][cid] -> trust score at that round
    #   tier_by_round[str(round)][cid]  -> tier at that round
    #
    # `trust_evolution` / `tier_evolution` above are kept for backward
    # compatibility but are NOT usable for per-round analysis, and nothing new
    # should read them. They are built by appending one value per round from
    # the round a client is first seen, so each client's list has a different
    # length (21-40 in a 40-round run) with no record of where it starts. The
    # round a given index refers to is therefore unrecoverable, and an attempt
    # to recover it by offset was wrong for 86 of 123 promoted client-rounds.
    #
    # A second, independent defect: a promoted client's logged tier is often
    # not 3, because schedule_verifications tentatively promotes Tier-2
    # clients and only then demotes by the weight budget. So `tier_evolution`
    # cannot be read as "promotable" either, at any index.
    #
    # Both fields were reconstructible after the fact -- trust replays exactly
    # from the logged pretrain_loss_var via the EMA (verified to 0.0 error on
    # 1500 client values) -- but only when the oracle signals happen to be
    # logged, which is opt-in. These fields make it unconditional.
    # A round that produced no aggregate never reaches round_analytics, so it
    # is ABSENT here rather than present-and-empty. Iterate the keys or use
    # .get(rk, {}); do not assume range(1, num_rounds + 1) is covered.
    trust_by_round: Dict[str, Dict[str, float]] = field(default_factory=dict)
    tier_by_round: Dict[str, Dict[str, int]] = field(default_factory=dict)

class TAVSESPPipeline:
    def __init__(self, config: PipelineConfig):
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.client_datasets = None
        self.test_dataset = None
        self.model_structure = None
        self.client_configs = None

    def setup_data_and_model(self):
        # Seed before anything stochastic. torch covers model init, DataLoader
        # shuffling and local SGD; numpy covers client sampling.
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)
        random.seed(self.config.seed)

        # Seeding alone did NOT make runs reproducible: re-running seeds 1-3
        # moved late accuracy by up to 0.092 and changed verification counts
        # (107 -> 112), because Flower's client sampling, DataLoader worker
        # ordering and non-deterministic kernels sit outside the seeds above.
        # That inflates variance and breaks the pairing the seeded comparison
        # relies on, so those sources are pinned too when requested.
        if self.config.deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

            # PYTHONHASHSEED CANNOT BE SET FROM INSIDE THE PROCESS.
            #
            # This line used to be `os.environ["PYTHONHASHSEED"] = ...`,
            # which is a no-op: CPython reads the variable once, at
            # interpreter start-up, to decide its string-hash salt.
            # Assigning it afterwards changes the environment that CHILD
            # processes inherit and nothing about this one, so string hash
            # ordering stayed randomised for the whole run while the config
            # recorded `deterministic: True`.
            #
            # The launcher re-executes with it set (see
            # experiments/pilot_skip_comparison.py). Here we only VERIFY,
            # and record the answer, because a run that believes it is
            # reproducible and is not is the failure that cost this project
            # a week of forensics.
            self._hashseed = os.environ.get("PYTHONHASHSEED")
            if self._hashseed is None:
                logger.warning(
                    "PYTHONHASHSEED is not set in the environment, so string "
                    "hash ordering is randomised and this run is NOT "
                    "reproducible. Launch via experiments/pilot_skip_"
                    "comparison.py, or set PYTHONHASHSEED before python "
                    "starts.")

            # warn_only=True PERMITS non-deterministic kernels: it downgrades
            # the error and lets the op run. Strict mode raises instead, which
            # names the culprit op rather than leaving it to a re-run.
            _strict = bool(getattr(self.config, "deterministic_strict", False))
            self._det_mode = "strict" if _strict else "warn_only"
            try:
                torch.use_deterministic_algorithms(True, warn_only=not _strict)
            except Exception as exc:  # older torch, or an op with no det. kernel
                logger.warning(f"Could not enable deterministic algorithms: {exc}")
                self._det_mode = f"unavailable: {type(exc).__name__}"
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

        if self.config.dataset == "cifar10":
            train_dataset, self.test_dataset = load_cifar10()
        elif self.config.dataset == "cifar100":
            from src.utils.data_utils import load_cifar100
            train_dataset, self.test_dataset = load_cifar100()
        else:
            raise ValueError(f"Unsupported dataset: {self.config.dataset}")

        # Both split helpers reset the global numpy seed internally, so the
        # run seed must be passed explicitly or every run gets the same split.
        if self.config.data_split == "iid":
            self.client_datasets = create_iid_splits(
                train_dataset, num_clients=self.config.num_clients,
                seed=self.config.seed,
            )
        elif self.config.data_split == "dirichlet":
            self.client_datasets = create_dirichlet_splits(
                train_dataset, num_clients=self.config.num_clients,
                alpha=self.config.data_alpha, seed=self.config.seed,
            )
        else:
            raise ValueError(f"unknown data_split: {self.config.data_split}; "
                             f"expected 'dirichlet' or 'iid'")
        # Restore the run seed: the split helper left the global RNG at its own
        # state, which would otherwise be identical for every seed value.
        np.random.seed(self.config.seed)

        # Inject label noise on a FIXED subset of clients, deterministic in
        # `seed`. Two rules keep this comparable across arms:
        #
        #   1. Which clients are noisy is drawn per-run from `seed`, so all
        #      three arms of one seed see the same noisy client set. Arms
        #      cannot beat each other by getting different noisy pools.
        #   2. The noise wrapper is seeded by (seed, client_id), so a client
        #      that was noisy at seed=1 has the SAME noisy sample set every
        #      time the pilot re-runs at seed=1. Rerunning does not shuffle
        #      the noise around.
        if (self.config.label_noise_client_fraction > 0.0
                and self.config.label_noise_rate > 0.0):
            num_noisy = int(round(self.config.label_noise_client_fraction
                                  * self.config.num_clients))
            if num_noisy > 0:
                # Draw the noisy client index set from a run-seeded generator,
                # not the global RNG, so a later helper's reseeding cannot
                # move the noisy set silently.
                pick_rng = np.random.default_rng(self.config.seed)
                # Draw ONLY from the honest clients. setup_clients lays out
                # honest at [0, num_honest) and Byzantine after them, and
                # this used to sample the whole pool -- so in an attacked run
                # some attackers also had their labels flipped. At the
                # planned arm (50 clients, 40% noisy, 20% Byzantine) that is
                # a mean of 4.0 of the 10 attackers, with at least one
                # overlap in 99.7% of seeds. Such a client lands in BOTH
                # noisy_client_config_ids and byzantine_client_config_ids, so
                # a detector flag on it cannot be attributed to the attack or
                # to the noise, and neither population has a clean
                # denominator.
                #
                # Honest-only runs are BIT-IDENTICAL: byzantine_fraction is
                # 0.0 there, so _honest_pool == num_clients and the draw is
                # the same call on the same seeded generator.
                _n_byz = int(self.config.num_clients
                             * getattr(self.config, "byzantine_fraction", 0.0))
                _honest_pool = self.config.num_clients - _n_byz
                if num_noisy > _honest_pool:
                    raise ValueError(
                        f"cannot make {num_noisy} clients noisy: only "
                        f"{_honest_pool} honest clients exist "
                        f"({self.config.num_clients} total minus {_n_byz} "
                        f"Byzantine). Lower label_noise_client_fraction or "
                        f"byzantine_fraction."
                    )
                self.noisy_client_ids = sorted(pick_rng.choice(
                    _honest_pool, size=num_noisy, replace=False).tolist())

                # For CIFAR-10N: load the human-annotator label stream ONCE
                # (not per-client) and pass the array into every noisy
                # client's wrapper. The wrapper indexes it by the global
                # CIFAR-10 image id via its own base.indices.
                cifar10n_labels = None
                if self.config.label_noise_type == "cifar10n":
                    if not self.config.cifar10n_path:
                        raise ValueError(
                            "label_noise_type='cifar10n' requires "
                            "cifar10n_path to point at CIFAR-10_human.pt"
                        )
                    cifar10n_labels = load_cifar10n_labels(
                        self.config.cifar10n_path,
                        self.config.cifar10n_label_set,
                    )

                # Build a pair-flip map for CIFAR-100 when needed. Without
                # one, NoisyLabelSubset defaults to the CIFAR-10 10-class
                # pattern, which fails validation on 100 classes. The
                # within-superclass next-neighbor map (Patrini-style) is the
                # defensible literature choice; the alternative `i -> (i+1)
                # % 100` crosses semantic boundaries.
                pair_map = None
                if (self.config.label_noise_type == "pairflip"
                        and self.config.label_noise_num_classes == 100):
                    from src.utils.data_utils import build_cifar100_superclass_pair_map
                    pair_map = build_cifar100_superclass_pair_map()
                for cid in self.noisy_client_ids:
                    self.client_datasets[cid] = NoisyLabelSubset(
                        base=self.client_datasets[cid],
                        noise_fraction=self.config.label_noise_rate,
                        num_classes=self.config.label_noise_num_classes,
                        seed=self.config.seed * 10_000 + cid,
                        noise_type=self.config.label_noise_type,
                        cifar10n_labels=cifar10n_labels,
                        pair_map=pair_map,
                    )
                extra = (f" ({self.config.cifar10n_label_set})"
                         if self.config.label_noise_type == "cifar10n" else "")
                logger.info(
                    f"Label noise injected: {num_noisy}/{self.config.num_clients} "
                    f"clients at rate {self.config.label_noise_rate:.2f} "
                    f"[type={self.config.label_noise_type}{extra}] "
                    f"(client ids: {self.noisy_client_ids[:8]}"
                    f"{'...' if num_noisy > 8 else ''})"
                )
            else:
                self.noisy_client_ids = []
        else:
            self.noisy_client_ids = []

        # Split each client's dataset into train / held-out val when the
        # trust signal needs it. The 10% held-out subset stays on the client
        # and is used only to compute each round's small_loss_fraction (how
        # well the INCOMING global model fits the client's own labels).
        # Noise, if any, has ALREADY been applied above, so the val labels
        # are from the SAME distribution as the client's training labels --
        # the client does not know which are mislabelled.
        #
        # When trust_signal != "small_loss_fraction" we skip the split so
        # existing BVD runs are byte-identical to their pre-change
        # trajectories.
        trust_signal = getattr(self.config.tavs_config, "trust_signal", "bvd")
        # Also honour the oracle flag: the diagnostic experiment logs
        # small_loss_fraction as one readout to compare against pretrain-loss
        # and cosine, so the 90/10 split must be created even when
        # trust_signal is 'bvd'.
        log_oracle = bool(getattr(self.config.tavs_config, "log_oracle_signals", False))
        self.client_val_datasets: List = [None] * self.config.num_clients
        if trust_signal == "small_loss_fraction" or log_oracle:
            split_rng = np.random.default_rng(self.config.seed * 10 + 7)
            val_frac = 0.10
            for cid in range(self.config.num_clients):
                ds = self.client_datasets[cid]
                n = len(ds)
                val_size = max(1, int(round(val_frac * n)))
                perm = split_rng.permutation(n)
                val_idx = perm[:val_size].tolist()
                train_idx = perm[val_size:].tolist()
                # Subset the client's existing (possibly NoisyLabelSubset-
                # wrapped) dataset by LOCAL indices. The outer Subset
                # forwards __getitem__ through, so noisy labels (if any)
                # are preserved on the val split too.
                from torch.utils.data import Subset as _Subset
                self.client_val_datasets[cid] = _Subset(ds, val_idx)
                self.client_datasets[cid] = _Subset(ds, train_idx)
            # Name the reason that actually fired. The old message always
            # said trust_signal='small_loss_fraction', which is wrong (and
            # alarming) on an oracle run driven by a different signal: the
            # split is made because log_oracle_signals needs the val set to
            # log small_loss_fraction as a comparison readout, not because
            # that signal is in charge.
            reason = ("trust_signal='small_loss_fraction'"
                      if trust_signal == "small_loss_fraction"
                      else f"log_oracle_signals=True (trust_signal='{trust_signal}')")
            logger.info(
                f"{reason}: split each client's dataset "
                f"{int((1 - val_frac) * 100)}/{int(val_frac * 100)} "
                f"train/val for local noise-detection signal"
            )

        _nc = int(getattr(self.config, "label_noise_num_classes", 10))
        model = get_model(self.config.model_type, num_classes=_nc)
        if hasattr(model, 'structure'):
            self.model_structure = model.structure
        else:
            self.model_structure = ModelStructure()
            total_params = sum(p.numel() for p in model.parameters())
            self.model_structure.add_block('full_model', (total_params,), total_params)

    def setup_clients(self):
        self.client_configs = []
        num_byzantine = int(self.config.num_clients * self.config.byzantine_fraction)
        num_honest = self.config.num_clients - num_byzantine

        # An attack-activity schedule names a PEAK fraction of the population
        # that must be poisoning at once. If byzantine_fraction does not fund
        # that peak, the schedule is silently clipped and the run is not the
        # threat model that was asked for. Refuse here, before any training,
        # and say what to set -- a clipped run that completes is the worse
        # outcome, because its numbers look like the schedule's.
        _sched = str(getattr(self.config, "attack_schedule", "always")
                     or "always")
        if _sched != "always":
            from ..attacks.attack_schedule import schedule_shortfall
            _rep = schedule_shortfall(
                _sched, int(self.config.num_rounds),
                int(self.config.num_clients), num_byzantine)
            if _rep["is_clipped"]:
                raise ValueError(
                    f"attack_schedule={_sched!r} needs up to "
                    f"{_rep['peak_requested_attackers']} attackers active at "
                    f"once, but byzantine_fraction="
                    f"{self.config.byzantine_fraction} gives a pool of only "
                    f"{num_byzantine} out of {self.config.num_clients} "
                    f"clients, so {len(_rep['clipped_rounds'])} of "
                    f"{self.config.num_rounds} rounds would be clipped "
                    f"(first clipped round: {_rep['clipped_rounds'][0]}). "
                    f"Set byzantine_fraction >= "
                    f"{_rep['required_byzantine_fraction']} to run this "
                    f"schedule as specified."
                )

        _nc = int(getattr(self.config, "label_noise_num_classes", 10))
        for i in range(num_honest):
            self.client_configs.append(TAVSClientConfig(
                client_id=f"honest_{i:02d}", client_type="honest", model_type=self.config.model_type,
                model_kwargs={"num_classes": _nc},
                epochs=self.config.client_epochs, batch_size=self.config.client_batch_size, learning_rate=self.config.client_learning_rate
            ))

        for i in range(num_byzantine):
            attack_type = self.config.attack_types[i % len(self.config.attack_types)]
            attack_intensity = self.config.attack_intensities[i % len(self.config.attack_intensities)]
            self.client_configs.append(TAVSClientConfig(
                client_id=f"byzantine_{i:02d}", client_type=attack_type, model_type=self.config.model_type,
                model_kwargs={"num_classes": _nc},
                attack_intensity=attack_intensity, target_fraction=0.001 if attack_type == "layerwise" else 1.0,
                # Previously never passed, so every attacker silently used
                # the dataclass default of True and the adaptive/naive
                # threat models could not be separated.
                adaptive_evasion=bool(getattr(self.config,
                                              "adaptive_evasion", True)),
                # Attack-activity schedule. `i` is this attacker's position
                # in the pool; the active set each round is the prefix
                # [0, count), so each client decides locally.
                attack_schedule=str(getattr(self.config, "attack_schedule",
                                            "always") or "always"),
                attack_schedule_total_rounds=int(self.config.num_rounds),
                attacker_index=i,
                attacker_pool_size=num_byzantine,
                schedule_num_clients=int(self.config.num_clients),
                epochs=self.config.client_epochs, batch_size=self.config.client_batch_size, learning_rate=self.config.client_learning_rate
            ))

    def create_client_fn(self) -> Callable[[Context], fl.client.Client]:
        # Uses the modern 'Context' API to prevent Flower's buggy NumpyClient serialization
        def client_fn(context: Context) -> fl.client.Client:
            # Import DataLoader
            from torch.utils.data import DataLoader
            
            try:
                partition_id = context.node_config.get("partition-id", 0)
                if partition_id >= len(self.client_configs):
                    partition_id = partition_id % len(self.client_configs)
                    
                client_config = self.client_configs[partition_id]
                
                # ---> THE FIX: Wrap the PyTorch Subset in a DataLoader <---
                train_dataset = self.client_datasets[partition_id]
                # Per-client generator derived from the run seed, so shuffling
                # order is fixed per (seed, client) rather than drawn from the
                # ambient torch RNG whose state depends on execution order.
                # num_workers=0 keeps loading in-process: worker subprocesses
                # reorder batches non-deterministically.
                loader_gen = torch.Generator()
                loader_gen.manual_seed(self.config.seed * 100003 + partition_id)
                train_loader = DataLoader(
                    train_dataset,
                    batch_size=client_config.batch_size,
                    shuffle=True,
                    drop_last=False,  # Ensure no data is left behind
                    generator=loader_gen,
                    num_workers=0,
                )

                # Build the held-out val loader when a val split exists for
                # this client (populated by setup_data_and_model when
                # trust_signal == 'small_loss_fraction'). Shuffle off: the
                # whole val set is swept each round, order does not matter,
                # and no-shuffle avoids one more RNG consumer.
                val_dataset = (self.client_val_datasets[partition_id]
                               if hasattr(self, "client_val_datasets")
                               else None)
                val_loader = None
                if val_dataset is not None and len(val_dataset) > 0:
                    val_loader = DataLoader(
                        val_dataset,
                        batch_size=client_config.batch_size,
                        shuffle=False,
                        drop_last=False,
                        num_workers=0,
                    )

                # .to_client() forces modern serialization
                return create_tavs_flower_client(
                    config=client_config,
                    train_loader=train_loader,
                    test_loader=None,
                    partition_id=partition_id,
                    val_loader=val_loader,
                    # Reproducibility: the client seeds its own torch/numpy/
                    # random streams from (run seed, partition, round),
                    # because under Ray it runs in a worker process that
                    # never inherits the driver's torch.manual_seed.
                    run_seed=self.config.seed,
                ).to_client()

            except Exception as e:
                logger.error(f"Failed to create client with context {context}: {e}")
                raise
        return client_fn

    def create_server_strategy(self) -> TavsEspStrategy:
        strategy_config = self.config.tavs_config
        strategy_config.min_fit_clients = min(self.config.clients_per_round, self.config.num_clients)
        strategy_config.min_available_clients = self.config.clients_per_round
        strategy_config.evaluate_fn = self._create_evaluate_function()
        # Push dataset num_classes into the strategy so initialize_parameters
        # builds the right-sized model (10 for CIFAR-10, 100 for CIFAR-100).
        # Previously hardcoded to 10 on the strategy, which forced the server
        # to ship 10-class weights even on CIFAR-100 runs.
        strategy_config.num_classes = int(getattr(self.config, "label_noise_num_classes", 10))
        # Push model_type for exactly the same reason, and it is exactly the
        # same latent bug one field over. initialize_parameters reads
        # `getattr(self.config, "model_type", "cifar_cnn")`, but the strategy's
        # self.config is the TavsEspConfig, which has no model_type field -- so
        # it silently fell back to the default. That was invisible while every
        # run used cifar_cnn, and broke the moment one did not: the server
        # shipped a 10-tensor CIFARCNN as initial parameters while its own
        # model_blocks held the real model's 62, every client's fit() threw on
        # the mismatch and hit `except: return parameters`, handing those 10
        # arrays straight back, and aggregate_fit died on the first block the
        # CNN does not have (KeyError: 'layer1_1_gn1_weight').
        strategy_config.model_type = str(getattr(self.config, "model_type",
                                                 "cifar_cnn"))
        # Cohort sampling must vary with the run seed but stay fixed for a given
        # (seed, round), which is what makes the two arms genuinely paired.
        strategy_config.sampling_seed = self.config.seed
        strategy_config.deterministic_sampling = self.config.deterministic
        strategy_config.min_evaluate_clients = 0
        strategy_config.fraction_evaluate = 0.0

        # Clean-oracle cosine: push the config-ids of KNOWN-CLEAN clients
        # (anyone not in the noisy set) into the strategy, so its aggregate_fit
        # oracle block can log per-client cosine against the clean-only median
        # update. Diagnostic only -- NEVER consulted for scheduling. The
        # cid<->config_id bridge inside the strategy resolves cids to these
        # ids at log time. Empty set means no noise was injected and the block
        # becomes a no-op by design.
        if self.client_configs is not None:
            noisy_pool = set(getattr(self, "noisy_client_ids", []) or [])
            clean_ids = frozenset(
                cfg.client_id for i, cfg in enumerate(self.client_configs)
                if i not in noisy_pool
            )
            strategy_config.oracle_clean_client_config_ids = clean_ids

        strategy_class = self.config.strategy_class or TavsEspStrategy
        logger.info(f"Server strategy: {strategy_class.__name__}")
        strategy = strategy_class(config=strategy_config, model_structure=self.model_structure)

        # Refuse to run a TAVS experiment whose parameters make promotion
        # mathematically impossible. Without this the run completes normally,
        # every client stays Tier 1, and the experiment reports "1.0x efficiency
        # improvement" -- a real number produced by two identical algorithms.
        # FullVerificationStrategy never promotes by design, so it is exempt.
        if strategy_class is TavsEspStrategy and self.config.validate_promotion_feasibility:
            feasibility = strategy.scheduler.describe_promotion_feasibility(self.config.num_rounds)
            if not feasibility["feasible"]:
                raise ValueError(
                    f"TAVS cannot promote any client within {self.config.num_rounds} rounds: "
                    f"promotion first becomes possible at round "
                    f"{feasibility['min_round_for_promotion']}, limited by "
                    f"{feasibility['binding_constraint']}. Bounds: "
                    f"{ {k: round(v, 1) for k, v in feasibility['bounds'].items()} }. "
                    f"TAVS would degenerate into full verification and the comparison "
                    f"would be meaningless. Increase num_rounds, or lower tau_ramp / "
                    f"theta_high / alpha_trust / k_trust."
                )
            logger.info(
                f"Promotion feasible from round {feasibility['min_round_for_promotion']} "
                f"of {self.config.num_rounds}"
            )
        return strategy

    def _create_evaluate_function(self):
        def evaluate_fn(server_round: int, parameters_ndarrays, config_dict):

            try:
                import torch
                from src.core.models import get_model
                model = get_model(self.config.model_type,
                                  num_classes=int(getattr(self.config, "label_noise_num_classes", 10)))
                params_dict = zip(model.parameters(), parameters_ndarrays)
                for param, new_param in params_dict:
                    new_param = np.array(new_param)
                    if np.any(np.isnan(new_param)) or np.any(np.isinf(new_param)):
                        logger.warning(f"Server eval round {server_round}: NaN/Inf detected in parameters, replacing with zeros")
                        new_param = np.nan_to_num(new_param, nan=0.0, posinf=1e6, neginf=-1e6)
                    param.data = torch.tensor(new_param, dtype=param.dtype)

                # BUG FIX: previously hardcoded load_cifar10() here regardless of
                # config.dataset, so a CIFAR-100 run reported 100-class model
                # accuracy against CIFAR-10 labels -- meaningless. The CIFAR-100
                # oracle run on main (commit 7c55d07) shows this: reported server
                # accuracy stayed at 1.3% while pretrain_loss on actual CIFAR-100
                # train data dropped 4.15 -> 2.48. Training worked; eval was wrong.
                if self.config.dataset == "cifar10":
                    from src.utils.data_utils import load_cifar10 as _load_test
                elif self.config.dataset == "cifar100":
                    from src.utils.data_utils import load_cifar100 as _load_test
                else:
                    raise ValueError(f"evaluate_fn: unsupported dataset {self.config.dataset}")
                _, test_data = _load_test()
                test_subset = torch.utils.data.Subset(test_data, range(min(10000, len(test_data))))
                test_loader = torch.utils.data.DataLoader(test_subset, batch_size=64, shuffle=False)

                model.eval()
                criterion = torch.nn.CrossEntropyLoss()
                total_loss = 0.0
                correct = 0
                total = 0

                with torch.no_grad():
                    for data, target in test_loader:
                        output = model(data)
                        loss = criterion(output, target)
                        batch_loss = loss.item()
                        if not (np.isnan(batch_loss) or np.isinf(batch_loss)):
                            total_loss += batch_loss
                        _, predicted = torch.max(output.data, 1)
                        total += target.size(0)
                        correct += (predicted == target).sum().item()

                accuracy = correct / total if total > 0 else 0.0
                avg_loss = total_loss / len(test_loader) if len(test_loader) > 0 else 0.0

                if np.isnan(avg_loss) or np.isinf(avg_loss):
                    avg_loss = 2.3

                return avg_loss, {"accuracy": accuracy, "correct": correct, "total": total}
            except Exception as e:
                logger.warning(f"Evaluation failed in round {server_round}: {e}")
                return 2.3, {"accuracy": 0.1, "correct": 0, "total": 100}
        return evaluate_fn

    def run_simulation(self) -> PipelineResults:
        start_time = time.time()
        self.setup_data_and_model()
        self.setup_clients()

        strategy = self.create_server_strategy()
        client_fn = self.create_client_fn()
        server_config = ServerConfig(num_rounds=self.config.num_rounds)
        client_resources = {"num_cpus": 1, "num_gpus": 0} if self.config.simulation_backend == "ray" else None

        try:
            # THE FIX: Modern server_fn bypasses the legacy ServerApp bugs
            def server_fn(context: Context) -> ServerAppComponents:
                return ServerAppComponents(
                    strategy=strategy,
                    config=server_config
                )

            history = run_simulation(
                server_app=ServerApp(server_fn=server_fn),
                client_app=ClientApp(client_fn=client_fn),
                num_supernodes=self.config.num_clients,
                backend_config={
                    "client_resources": client_resources,
                    "init_args": self.config.ray_init_args if self.config.simulation_backend == "ray" else {}
                }
            )
        except Exception as e:
            logger.error(f"Simulation failed: {e}")
            raise

        total_time = time.time() - start_time
        results = self._extract_results(history, strategy, total_time)
        self._save_results(results)
        return results

    def _extract_results(self, history, strategy: TavsEspStrategy, total_time: float) -> PipelineResults:
        server_losses, server_accuracies = [], []
        loss_sources = ['losses_centralized', 'losses_distributed', 'losses']
        metrics_sources = ['metrics_centralized', 'metrics_distributed', 'metrics']

        # Primary source: metrics the strategy recorded during evaluate().
        #
        # flwr.simulation.run_simulation() returns None, so `history` is None on
        # the modern API and the History-scraping below finds nothing. That is
        # what silently triggered the synthetic-curve fallback for every run.
        # The strategy accumulates the same values as it observes them.
        strategy_evals = getattr(strategy, 'evaluation_history', None)
        if strategy_evals:
            ordered = sorted(strategy_evals, key=lambda e: e["round"])
            server_losses = [e["loss"] for e in ordered]
            server_accuracies = [e["accuracy"] for e in ordered]

        # Legacy fallback: scrape a History object if one was actually returned
        # (start_simulation-style APIs). Only runs when the strategy recorded
        # nothing, so it can never overwrite real measurements.
        for source in (loss_sources if not server_losses else []):
            if hasattr(history, source) and getattr(history, source):
                source_data = getattr(history, source)
                if isinstance(source_data, list):
                    server_losses = [item[1] if isinstance(item, tuple) else item for item in source_data]
                elif isinstance(source_data, dict):
                    server_losses = list(source_data.values())
                if server_losses: break

        for source in (metrics_sources if not server_accuracies else []):
            if hasattr(history, source) and getattr(history, source):
                source_data = getattr(history, source)
                if isinstance(source_data, dict):
                    for acc_key in ['accuracy', 'acc', 'test_accuracy']:
                        if acc_key in source_data:
                            acc_data = source_data[acc_key]
                            if isinstance(acc_data, list):
                                server_accuracies = []
                                for item in acc_data:
                                    if isinstance(item, tuple) and len(item) >= 2:
                                        metrics_dict = item[1]
                                        server_accuracies.append(metrics_dict.get("accuracy", 0.0) if isinstance(metrics_dict, dict) else float(metrics_dict))
                                    elif isinstance(item, (int, float)):
                                        server_accuracies.append(float(item))
                            if server_accuracies: break
                    if server_accuracies: break

        # Metric extraction must never be papered over. This branch previously
        # synthesised a plausible-looking exponential learning curve
        # (0.1 + 0.75*(1-exp(-0.25*r)) plus Gaussian noise) and returned it as if
        # it had been measured, which makes a silent extraction failure
        # indistinguishable from a successful run in every downstream plot,
        # report and paper table. Fail loudly instead: an empty history means the
        # centralised evaluate_fn never ran, and that is a bug to fix at the
        # source, not a gap to fill with fabricated numbers.
        if not server_losses and not server_accuracies:
            raise RuntimeError(
                "No server metrics could be extracted from the Flower History. "
                f"Searched losses in {loss_sources} and metrics in {metrics_sources}. "
                "This usually means the centralised evaluate_fn was not invoked "
                "(check TavsEspConfig.evaluate_fn and fraction_evaluate). "
                "Refusing to synthesise substitute metrics."
            )

        trust_state = strategy.export_complete_state()
        cid_map = trust_state.get("cid_to_client_config_id", {}) if isinstance(trust_state, dict) else {}
        # Ground-truth per-round V/P/D from the strategy's own record.
        round_assn_raw = trust_state.get("round_assignments", {}) if isinstance(trust_state, dict) else {}
        # JSON keys are strings; keep round numbers as strings on the way out
        # so json.dump / json.load round-trip cleanly.
        round_assignments = {str(r): assn for r, assn in round_assn_raw.items()}
        (trust_evolution, tier_evolution,
         trust_by_round, tier_by_round) = build_trust_logs(strategy.round_analytics)

        byzantine_detection_history = []
        for analytics in strategy.round_analytics:
            byzantine_detection_history.append({
                "round": analytics.round_number,
                "detected": analytics.byzantine_detected,
                "consensus": analytics.consensus_achieved
            })

        convergence_metrics = {
            "final_loss": server_losses[-1] if server_losses else 0.0,
            "final_accuracy": server_accuracies[-1] if server_accuracies else 0.0,
            "loss_improvement": (server_losses[0] - server_losses[-1]) if len(server_losses) >= 2 else 0.0,
            "accuracy_improvement": (server_accuracies[-1] - server_accuracies[0]) if len(server_accuracies) >= 2 else 0.0
        }

        total_detections = sum(len(d["detected"]) for d in byzantine_detection_history)
        security_metrics = {
            "total_byzantine_detections": total_detections,
            "consensus_rate": sum(1 for d in byzantine_detection_history if d["consensus"]) / len(byzantine_detection_history) if byzantine_detection_history else 0.0,
            "avg_detections_per_round": total_detections / len(byzantine_detection_history) if byzantine_detection_history else 0.0
        }

        round_times = [analytics.projection_time_ms + analytics.detection_time_ms + analytics.aggregation_time_ms for analytics in strategy.round_analytics]

        # Reconstruct which "honest_XX" ids were noisy from the pool-index
        # list the setup phase recorded. Empty when no noise was injected --
        # noisy_pool_indices then stays [] and downstream analysis knows no
        # differentiation signal was applied.
        pool_indices = list(getattr(self, "noisy_client_ids", []))
        noisy_config_ids = []
        for i in pool_indices:
            if 0 <= i < len(self.client_configs):
                noisy_config_ids.append(self.client_configs[i].client_id)

        # Byzantine ground truth, read from the client configs the setup
        # phase built rather than recomputed from byzantine_fraction: the
        # two could drift (num_byzantine is an int() truncation of
        # num_clients * byzantine_fraction), and the configs are what the
        # run actually used. client_type is "honest" for honest clients and
        # the attack name otherwise, which is the only reliable marker.
        byz_indices, byz_config_ids, byz_attacks = [], [], {}
        for i, cfg in enumerate(self.client_configs or []):
            if getattr(cfg, "client_type", "honest") == "honest":
                continue
            byz_indices.append(i)
            byz_config_ids.append(cfg.client_id)
            byz_attacks[cfg.client_id] = cfg.client_type

        return PipelineResults(
            config=self.config, server_metrics=[], server_losses=server_losses, server_accuracies=server_accuracies,
            final_trust_state=trust_state, trust_evolution=trust_evolution, tier_evolution=tier_evolution,
            trust_by_round=trust_by_round, tier_by_round=tier_by_round,
            byzantine_detection_history=byzantine_detection_history,
            scheduling_history=list(getattr(strategy, 'scheduling_history', [])),
            attack_success_rates={},
            total_time_seconds=total_time, round_times=round_times,
            convergence_metrics=convergence_metrics, security_metrics=security_metrics,
            noisy_pool_indices=pool_indices,
            noisy_client_config_ids=noisy_config_ids,
            byzantine_pool_indices=byz_indices,
            byzantine_client_config_ids=byz_config_ids,
            byzantine_attack_types=byz_attacks,
            attack_execution=dict(
                getattr(strategy, "_attack_execution", {}) or {}),
            detection_delay=(
                strategy.detection_delay_summary()
                if hasattr(strategy, "detection_delay_summary") else {}),
            cid_to_client_config_id=dict(cid_map),
            round_assignments=round_assignments,
        )

    def _save_results(self, results: PipelineResults):
        results_file = self.output_dir / "pipeline_results.json"
        with open(results_file, 'w') as f:
            json.dump(asdict(results), f, indent=2, default=str)

        # Distill noise-vs-trust into a small diagnostic block. Kept as its
        # own top-level key so a downstream analysis (pilot script, plotter)
        # never has to re-derive the noisy set or the cid->config_id join
        # from the sprawling pipeline_results.json.
        final_trust_by_cid = {
            cid: scores[-1] if scores else 0.0
            for cid, scores in results.trust_evolution.items()
        }
        noise_diag = self._noise_diagnostic(results, final_trust_by_cid)

        summary = {
            "experiment_config": asdict(results.config),
            "final_metrics": {
                "loss": results.server_losses[-1] if results.server_losses else None,
                "accuracy": results.server_accuracies[-1] if results.server_accuracies else None,
                "total_time": results.total_time_seconds,
                "avg_round_time": np.mean(results.round_times) if results.round_times else None
            },
            "trust_summary": {
                "final_trust_distribution": final_trust_by_cid,
                "trust_convergence": "analyzed" if results.trust_evolution else "no_data"
            },
            "security_summary": results.security_metrics,
            "noise_diagnostic": noise_diag,
        }
        with open(self.output_dir / "experiment_summary.json", 'w') as f:
            json.dump(summary, f, indent=2, default=str)

    @staticmethod
    def _noise_diagnostic(results: "PipelineResults",
                          final_trust_by_cid: Dict[str, float]) -> Dict[str, Any]:
        """
        Distill "did TAVS put lower trust on the noisy clients?" into a few
        numbers. Populated only when label noise was actually injected;
        otherwise the block records that fact so a null diagnostic never
        looks like a hidden failure.
        """
        noisy_ids = set(results.noisy_client_config_ids)
        # Arm marker: without it a downstream reader can read the block from
        # random_skip's / full_verify's summary and mistake BVD's raw signal
        # for scheduler behaviour. tavs_skip is the only arm that USES trust
        # for policy; the other arms still compute trust but ignore it.
        strategy_name = getattr(results.config.strategy_class, "__name__",
                                "TavsEspStrategy") if results.config.strategy_class \
                        else "TavsEspStrategy"
        # Anything whose name starts with a known non-trust-driven arm is
        # marked non-meaningful. New subclasses fall through to "meaningful"
        # unless explicitly flagged.
        non_trust_arms = ("FullVerificationStrategy", "RandomSkipStrategy")
        meaningful = not any(strategy_name.startswith(a) for a in non_trust_arms)

        if not noisy_ids:
            return {"noise_injected": False, "n_noisy": 0,
                    "strategy_class": strategy_name,
                    "diagnostic_meaningful": meaningful}

        # Rebuild config-id -> trust by walking every observed proxy.cid
        # through the bridge. Clients that were never sampled do not appear
        # in trust_evolution, so their config-id is legitimately absent.
        cid_map = results.cid_to_client_config_id or {}
        trust_by_config_id: Dict[str, float] = {}
        for cid, cfg in cid_map.items():
            if cid in final_trust_by_cid:
                trust_by_config_id[cfg] = final_trust_by_cid[cid]

        noisy_trusts = [trust_by_config_id[c] for c in noisy_ids if c in trust_by_config_id]
        clean_trusts = [t for cfg, t in trust_by_config_id.items() if cfg not in noisy_ids]

        # np.mean over an empty list returns NaN with a warning; NaN also
        # slips through when a client's trust score is NaN for any reason
        # (rare, but possible during degenerate rounds). json.dumps then
        # emits literal "NaN", which is invalid JSON and breaks strict
        # readers. Guard both cases -- return None instead of NaN.
        def _mean(xs):
            # Skip non-finite entries rather than propagating them; a single
            # NaN trust score would otherwise poison the whole group's mean
            # and emit invalid JSON. If every entry is non-finite return None,
            # which is a valid JSON null.
            if not xs:
                return None
            finite = [float(x) for x in xs if math.isfinite(x)]
            if not finite:
                return None
            return float(np.mean(finite))
        def _sorted(xs):
            return sorted(float(x) for x in xs if math.isfinite(x))

        # Rank-based overlap. If TAVS's trust ranking is informative, the
        # noisy clients cluster at the bottom of the ranking; we count how
        # many of the k lowest-trust clients (k = |noisy|) were actually noisy.
        # This is monotone-invariant to the exact trust scale, so it is not
        # perturbed by threshold changes.
        ranked = sorted(trust_by_config_id.items(), key=lambda kv: kv[1])
        k = len(noisy_ids)
        bottom_k = {cfg for cfg, _t in ranked[:k]}
        overlap = len(bottom_k & noisy_ids)

        # Guarded overlap: restrict the ranking to clients that were verified
        # AT LEAST `min_verifications` times, so single-look noise doesn't
        # dominate the bottom. n_verifications is the length of the trust
        # trajectory in trust_evolution, which appends once per round the
        # client was seen. Threshold set to 2 -- exactly the minimum needed
        # for the EMA to have moved off its initial value; a client sampled
        # exactly once is measured on ONE BVD outcome, which is noise not
        # signal at tau_z=5. At 20-round pilots with 20/round on 100 clients
        # this typically keeps ~60-80 clients; smaller pools stay unchanged.
        traj_len = {
            cfg: len(results.trust_evolution.get(cid, []))
            for cid, cfg in cid_map.items()
        }
        min_verifs = 2
        eligible = {cfg for cfg, t in trust_by_config_id.items()
                    if traj_len.get(cfg, 0) >= min_verifs}
        # k_g = number of noisy clients that are also eligible; overlap
        # measured only among those. This is the cleaner mechanism metric
        # for undertrained runs and is reported alongside the raw one.
        eligible_noisy = eligible & noisy_ids
        k_g = len(eligible_noisy)
        ranked_g = sorted(
            [(c, t) for c, t in trust_by_config_id.items() if c in eligible],
            key=lambda kv: kv[1],
        )
        bottom_kg = {cfg for cfg, _t in ranked_g[:k_g]}
        overlap_g = len(bottom_kg & eligible_noisy)

        return {
            "noise_injected": True,
            "n_noisy": len(noisy_ids),
            "n_observed_noisy_with_trust": len(noisy_trusts),
            "n_observed_clean_with_trust": len(clean_trusts),
            "strategy_class": strategy_name,
            "diagnostic_meaningful": meaningful,
            "mean_trust_noisy": _mean(noisy_trusts),
            "mean_trust_clean": _mean(clean_trusts),
            # Positive = noisy clients have LOWER trust than clean (mechanism working).
            "trust_gap_clean_minus_noisy": (
                _mean(clean_trusts) - _mean(noisy_trusts)
                if (noisy_trusts and clean_trusts and
                    _mean(noisy_trusts) is not None and
                    _mean(clean_trusts) is not None) else None
            ),
            "bottom_k_overlap_with_noisy": overlap,
            "bottom_k_overlap_pct": (100.0 * overlap / k) if k else None,
            # Appearance-guarded variant. min_verifications caps single-look
            # noise, which at pool=100 & 20 rounds otherwise dominates the
            # raw bottom-k. Keep both so the raw one stays comparable to
            # any downstream analyses that already used it.
            "bottom_k_min_verifications": min_verifs,
            "n_eligible_noisy_for_guarded_overlap": k_g,
            "bottom_k_guarded_overlap_with_noisy": overlap_g,
            "bottom_k_guarded_overlap_pct": (100.0 * overlap_g / k_g) if k_g else None,
            # Full sorted trust score lists per group, so the plotter and
            # any future re-analysis do not need pipeline_results.json.
            "sorted_trust_noisy": _sorted(noisy_trusts),
            "sorted_trust_clean": _sorted(clean_trusts),
        }


def run_tavs_esp_experiment(config: PipelineConfig) -> PipelineResults:
    return TAVSESPPipeline(config).run_simulation()

def create_example_configs() -> Dict[str, PipelineConfig]:
    return {
        "dev": PipelineConfig(num_rounds=3, num_clients=6, clients_per_round=4, byzantine_fraction=0.33, output_dir="results/dev_test"),
        "security": PipelineConfig(num_rounds=10, num_clients=20, clients_per_round=8, byzantine_fraction=0.25, attack_types=["null_space", "layerwise"], attack_intensities=[1.5, 2.0], output_dir="results/security_validation"),
        "performance": PipelineConfig(num_rounds=20, num_clients=50, clients_per_round=15, byzantine_fraction=0.2, tavs_config=TavsEspConfig(target_k=150, projection_type="structured", detection_threshold=2.0), output_dir="results/performance_eval")
    }