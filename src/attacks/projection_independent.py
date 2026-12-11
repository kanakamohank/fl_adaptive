r"""Attacks that need nothing from the server and work against any aggregator.

WHY THIS FILE EXISTS
The two existing attacks cannot evaluate TAVS-ESP:

  * NullSpaceAttacker needs a STATIC projection matrix to compute a null
    space to hide in. ESP regenerates R every round, so under TAVS-ESP the
    attack can never be armed -- by design. `learn_static_projection()` is
    called nowhere in the pipeline, so in results/atk_a10_twagg all 10
    attackers across all 10 seeds degraded to honest clients and the
    accuracy delta was -0.0021. "Defended" and "never attempted" produce
    identical results, which makes it useless as evidence.
  * LayerwiseBackdoorAttacker adds a random pattern to one layer. There is
    no trigger and no target label anywhere in src/, and
    `attack_success_rates` is hardcoded empty (end_to_end_pipeline.py:881),
    so it is not a backdoor -- it is additive noise on fc1, and no targeted
    success rate is measurable.

Everything here transforms the attacker's own honest update. No collusion,
no server cooperation, no knowledge of the projection. The correct metric
is degradation of clean accuracy, which the pipeline already records.

THE ATTACKS, AND WHAT EACH ONE PROBES
`attack_intensity` means something different per attack and is named below.

  sign_flip (eta)   u = -eta * delta
      Reverses the honest direction. At eta=1 this is classic sign-flipping
      (the Krum / trimmed-mean baseline). At eta<1 it is Xie et al.'s inner
      product manipulation ("Fall of Empires"): small in norm, so it clears
      a magnitude check, while still pulling against the honest mean. At
      eta>1 it is a boosted reversal.
      This is the attack clipping CANNOT cap, because clipping projects onto
      the sphere surface and PRESERVES DIRECTION
      (algo3_bvd_aggregation.py:403-407).

  scaling (lambda)  u = lambda * delta
      Inflates the honest direction. ABLATION ONLY, not a robustness
      result: clipping caps the norm at clip_factor * median_dev and keeps
      the direction, so every lambda above that radius yields a
      BIT-IDENTICAL post-clip update -- lambda=5 and lambda=20 cannot be
      distinguished. Its legitimate use is to show clipping is
      load-bearing: run it with and without clip_promoted_updates.

  gaussian (frac)   u = delta + N(0, (frac * ||delta|| / sqrt(d))^2)
      Untargeted noise at a controlled fraction of the update norm. The
      weakest baseline; included because it separates "the defence detects
      structure" from "the defence detects magnitude".

  alie (z)          u = delta - z * sigma_hat        (see the caveat)
      ALIE-STYLE, NON-COLLUDING VARIANT of Baruch et al. 2019, "A Little Is
      Enough". The idea: perturb WITHIN the honest variance envelope, so any
      variance- or distance-thresholded detector sees nothing. BVD's
      statistic is dist / sigma_sq, so this is the attack it is weakest
      against by construction.
      sigma_hat is PER COORDINATE, from the variation of the attacker's own
      mini-batch gradients during local training, scaled to update units by
      HonestClient.update_sigma_per_coordinate(). An earlier version used a
      per-tensor SCALAR, which was a uniform shift of the whole tensor and
      measurably easier to detect, not harder; see ALIEAttacker's docstring
      for the numbers.
      THE DEVIATION, stated plainly: the paper's attacker knows the benign
      per-coordinate mean and standard deviation across clients. In a Flower
      simulation each client sees only its own update, and Ray runs clients
      in separate processes so attackers cannot share state. The spread used
      here is within-client (across its own mini-batches), not across
      clients, and the momentum term is not modelled, so sigma_hat
      under-states the true scale. That makes this strictly weaker than the
      paper's attack. A faithful colluding ALIE needs a server-side hook that
      hands attackers the cohort statistics; until that exists, read this arm
      as a lower bound.

ADAPTIVE EVASION
These all inherit the `behave_honestly` path, so `adaptive_evasion=True`
(the default) makes them stand down whenever the server TELLS the client
"verified". That is the threat model decoy verification exists for. It also
means the effective attack fraction is far below the nominal one: at 50
clients / 10 attackers / cohort 10 the expected attackers per round is 2.0,
and at the measured 44.8% skip rate only ~0.9 of them attack. Report the
effective figure, never the nominal one, when evasion is on.
"""
import logging
from typing import Dict, List, Tuple

import numpy as np
import torch

from ..clients.honest_client import HonestClient

logger = logging.getLogger(__name__)


class _UpdateTransformAttacker(HonestClient):
    """Train honestly, then transform the resulting update.

    Subclasses implement `_transform(delta)` on the flattened update
    `delta = trained - received`, per parameter tensor. Everything else --
    the honest training, the metrics contract, the unarmed reporting -- is
    shared.

    ATTACK PROVENANCE is mandatory, not optional. Every return sets
    `attack_executed`, because a configured attack that silently does not
    run is the exact failure that invalidated results/atk_a10_twagg. The
    strategy tallies these into `PipelineResults.attack_execution` and warns
    when a run has attackers but zero executions.
    """

    #: Subclasses set this; it names what `attack_intensity` means.
    attack_name = "update_transform"
    intensity_means = "unitless"
    #: Subclasses that need HonestClient's per-coordinate gradient spread set
    #: this True. It is False here so no other attack changes cost.
    needs_grad_stats = False

    def __init__(self, client_id: str, model_type: str, model_kwargs: Dict,
                 train_loader, test_loader, attack_intensity: float = 1.0,
                 device: str = "cpu", local_epochs: int = 5, lr: float = 0.01,
                 seed: int = 0):
        # needs_grad_stats is a class attribute, so only the attacks that use
        # the per-coordinate gradient spread pay for collecting it.
        super().__init__(client_id, model_type, model_kwargs, train_loader,
                         test_loader, device, local_epochs, lr,
                         collect_grad_stats=self.needs_grad_stats)
        self.attack_intensity = float(attack_intensity)
        # Per-client seeded generator, NOT the global torch stream.
        #
        # The existing attacks call torch.randn() with no generator
        # (layerwise_attacks.py:66, null_space_attack.py:218), which makes
        # them non-reproducible AND perturbs the shared stream, so drawing
        # attack noise shifts what every honest client subsequently samples.
        # Deriving the seed from the client id keeps attackers independent of
        # each other and of training.
        self._gen = torch.Generator(device="cpu")
        self._gen.manual_seed((hash(str(client_id)) ^ int(seed)) & 0x7FFFFFFF)
        self._rounds_attacked = 0
        logger.info(
            f"{self.attack_name} attacker {client_id} initialised with "
            f"attack_intensity={self.attack_intensity} "
            f"({self.intensity_means})")

    # ---- subclass hook -------------------------------------------------
    def _transform(self, delta: List[torch.Tensor]) -> List[torch.Tensor]:
        raise NotImplementedError

    def _extra_metrics(self, delta, poisoned) -> Dict:
        return {}

    # ---- shared machinery ----------------------------------------------
    def fit(self, parameters: List[np.ndarray],
            config: Dict) -> Tuple[List[np.ndarray], int, Dict]:
        # Cleared per round so a later round cannot report a stale reason or
        # a stale sigma from an earlier one.
        self._unarmed_reason = None
        honest_params, num_examples, metrics = super().fit(parameters, config)

        received = [torch.as_tensor(np.asarray(p), dtype=torch.float32)
                    for p in parameters]
        trained = [torch.as_tensor(np.asarray(p), dtype=torch.float32)
                   for p in honest_params]
        if len(received) != len(trained):
            # Cannot form a delta, so there is nothing to transform. Report
            # it rather than returning the honest update silently.
            logger.warning(
                f"Attacker {self.client_id} is UNARMED: received "
                f"{len(received)} tensors but trained {len(trained)}, so no "
                f"update delta could be formed. Behaving honestly.")
            out = metrics.copy()
            out.update({"attack_type": self.attack_name, "is_attacker": True,
                        "attack_executed": False,
                        "attack_intensity": self.attack_intensity,
                        "attack_unarmed_reason": "tensor_count_mismatch"})
            return honest_params, num_examples, out

        delta = [t - r for t, r in zip(trained, received)]
        poisoned_delta = self._transform(delta)
        if poisoned_delta is None:
            # _transform declined to arm. Report it instead of silently
            # shipping the honest update, which is the failure that made
            # results/atk_a10_twagg unreadable.
            reason = getattr(self, "_unarmed_reason", None) or "transform_declined"
            logger.warning(
                f"Attacker {self.client_id} is UNARMED ({self.attack_name}): "
                f"{reason}. Behaving honestly this round.")
            out = metrics.copy()
            out.update({"attack_type": self.attack_name, "is_attacker": True,
                        "attack_executed": False,
                        "attack_intensity": self.attack_intensity,
                        "attack_unarmed_reason": str(reason)})
            return honest_params, num_examples, out
        poisoned = [r + d for r, d in zip(received, poisoned_delta)]

        def _norm(xs):
            return float(torch.sqrt(sum((x * x).sum() for x in xs)))

        self._rounds_attacked += 1
        out = metrics.copy()
        out.update({
            "attack_type": self.attack_name,
            "is_attacker": True,
            "attack_executed": True,
            "attack_intensity": self.attack_intensity,
            # Deviation of the poisoned update from the honest one. Zero
            # means the "attack" was the identity -- which is what
            # attack_intensity=1.0 does to the scaling attack, and is the
            # silent-no-attack trap in a new costume.
            "poison_norm": _norm([p - h for p, h in zip(poisoned, trained)]),
            "honest_delta_norm": _norm(delta),
            "poisoned_delta_norm": _norm(poisoned_delta),
        })
        out.update(self._extra_metrics(delta, poisoned_delta))
        return [p.numpy() for p in poisoned], num_examples, out


class SignFlipAttacker(_UpdateTransformAttacker):
    r"""u = -eta * delta. eta=1 classic sign-flip; eta<1 is IPM."""
    attack_name = "sign_flip"
    intensity_means = "eta, the reversal magnitude"

    def _transform(self, delta):
        return [-self.attack_intensity * d for d in delta]


class ScalingAttacker(_UpdateTransformAttacker):
    r"""u = lambda * delta. ABLATION ONLY -- clipping caps it."""
    attack_name = "scaling"
    intensity_means = "lambda, the inflation factor"

    def _transform(self, delta):
        if abs(self.attack_intensity - 1.0) < 1e-12:
            # lambda=1 is the identity. The default attack_intensities list
            # is [1.0, 2.0] and CYCLES across attackers
            # (end_to_end_pipeline.py:512), so without this warning half the
            # attackers in a scaling arm would be honest and nothing would
            # say so.
            logger.warning(
                f"Attacker {self.client_id}: scaling with lambda=1.0 is the "
                f"IDENTITY transform -- this client is behaving honestly. "
                f"Set --attack-intensities to something other than 1.0.")
        return [self.attack_intensity * d for d in delta]


class GaussianAttacker(_UpdateTransformAttacker):
    r"""u = delta + noise, noise scaled to `frac` of ||delta||."""
    attack_name = "gaussian"
    intensity_means = "frac, noise norm as a fraction of ||delta||"

    def _transform(self, delta):
        total = int(sum(d.numel() for d in delta))
        dn = float(torch.sqrt(sum((d * d).sum() for d in delta)))
        if total == 0 or dn == 0.0:
            return delta
        # Per-coordinate sd chosen so E||noise|| == frac * ||delta||.
        sd = self.attack_intensity * dn / (total ** 0.5)
        return [d + torch.normal(0.0, sd, size=d.shape, generator=self._gen)
                for d in delta]


class ALIEAttacker(_UpdateTransformAttacker):
    r"""ALIE-style perturbation inside the update's own variance envelope.

    u = delta - z * sigma_hat, with sigma_hat the PER-COORDINATE standard
    deviation of the attacker's own mini-batch gradients during local
    training, scaled to update units by
    HonestClient.update_sigma_per_coordinate().

    NOT the paper's attack. Baruch et al. 2019 use the benign
    per-coordinate mean and sd ACROSS clients; here each client sees only
    itself (Ray isolates the processes), so sigma_hat is self-estimated and
    this is strictly weaker. Read the arm as a lower bound, and see the
    module docstring for what a faithful version would need.

    HISTORY -- what was wrong before, and why it mattered
    The first version computed `sd = float(d.std())`, a SCALAR per tensor,
    and subtracted it from every coordinate. That is a uniform DC shift: it
    moves the whole tensor's centre by the same amount, which is a
    coordinated displacement of the update, not a perturbation hidden inside
    the per-coordinate spread. A distance-based detector sees a centre shift
    very well, and the measured arm showed exactly that -- BVD recall on
    `alie` came out HIGHER than on `sign_flip` (45.7% vs 43.2% under
    tavs_skip) despite `alie` carrying less than half the poison magnitude
    (mean poison_norm 0.719 vs 1.535 over 798 attacker-rounds each). So that
    arm measured a small coordinated offset and told us nothing about
    stealth.

    A single client's own update cannot supply a per-coordinate spread: it
    holds one value per coordinate. The spread used here is therefore the
    one a non-colluding client really can measure -- the variation of its
    own mini-batch gradients during local training, scaled to update units
    by HonestClient.update_sigma_per_coordinate(). Coordinates whose
    gradient was erratic get a large perturbation, coordinates whose
    gradient was steady get a small one, which is the shape ALIE needs.
    """
    attack_name = "alie"
    intensity_means = "z, standard deviations of the update's own noise"
    needs_grad_stats = True

    def _transform(self, delta):
        sigma = self.update_sigma_per_coordinate()
        if sigma is None:
            # Fewer than two mini-batches, so there is no spread to hide in.
            # Declining is the honest outcome; falling back to a scalar would
            # reintroduce the uniform-shift bug this version exists to remove.
            self._unarmed_reason = "no_per_coordinate_gradient_spread_available"
            return None
        if len(sigma) != len(delta):
            self._unarmed_reason = (
                f"gradient_spread_tensor_count_mismatch_{len(sigma)}_vs_{len(delta)}")
            return None
        out = []
        for d, s in zip(delta, sigma):
            if s.shape != d.shape:
                self._unarmed_reason = (
                    f"gradient_spread_shape_mismatch_{tuple(s.shape)}_vs_{tuple(d.shape)}")
                return None
            # device AND dtype. sigma is allocated on the client's device
            # (HonestClient keeps its accumulators there) while delta is
            # always CPU, because it is rebuilt from the numpy parameters
            # Flower hands over. `.to(dtype)` alone preserves the device, so
            # on a cuda/mps client this subtraction raised "Expected all
            # tensors to be on the same device" and killed the attacker's
            # round. config_manager can auto-select mps or cuda, so that path
            # is reachable; the shape guard above does not catch it.
            out.append(d - self.attack_intensity * s.to(device=d.device,
                                                        dtype=d.dtype))
        # Deliberately NOT retained. Holding sigma between rounds kept a
        # third model-sized buffer alive per attacker (44.7 MB per buffer on
        # resnet18, so ~134 MB retained instead of ~89 MB) for no reason now
        # that the guard metrics are computed from the perturbation itself.
        return out

    def _extra_metrics(self, delta, poisoned):
        # Report whether the perturbation really stayed inside the envelope.
        # If this ratio is large the attack is no longer "a little", and a
        # variance-thresholded detector should see it -- so the claim
        # "BVD is weakest against this" would not hold.
        dn = float(torch.sqrt(sum((d * d).sum() for d in delta)))
        pn = float(torch.sqrt(sum(((p - d) ** 2).sum()
                                  for p, d in zip(poisoned, delta))))
        m = {}
        # NaN must not reach the results JSON: json.dump writes the
        # non-standard bare token NaN, which strict parsers reject, and a
        # NaN in a metrics column silently poisons any mean taken over it.
        # Omitting the key is honest -- "not measurable" rather than a
        # number that is not one.
        if dn:
            m["alie_perturbation_ratio"] = pn / dn

        # GUARD METRICS, measured on the PERTURBATION ACTUALLY APPLIED,
        # not on sigma.
        #
        # An earlier version took the CV of sigma. Review showed that does
        # not detect the regression it claims to: collapsing sigma to its
        # per-tensor mean at the point of use, while leaving the stored
        # sigma intact, left cv_mean at 0.764 and the alarm never fired.
        # `poisoned` here is the poisoned delta, so poisoned - delta IS the
        # perturbation, and a per-tensor-constant perturbation -- the
        # uniform-shift bug in any of its shapes -- gives CV exactly 0.
        #
        # Computed unconditionally on the armed path, so ABSENCE of these
        # keys in a run's output is itself the alarm: every armed alie round
        # must carry them.
        cvs = []
        for d, p in zip(delta, poisoned):
            pert = p - d
            if pert.numel() < 2:
                continue
            mu = float(pert.abs().mean())
            if mu > 0.0:
                cvs.append(float(pert.std(unbiased=False)) / mu)
        if cvs:
            m["alie_pert_cv_mean"] = sum(cvs) / len(cvs)
            m["alie_pert_cv_min"] = min(cvs)
        # Share of the perturbation's energy along the uniform (DC)
        # direction, per tensor. sigma is non-negative, so -z*sigma stays
        # one-sided and this does NOT go to zero; recording it keeps the
        # residual offset visible instead of implied away.
        dc = []
        for d, p in zip(delta, poisoned):
            pert = p - d
            if pert.numel() < 2:
                continue
            e = float((pert * pert).sum())
            if e > 0.0:
                dc.append(float(pert.mean()) ** 2 * pert.numel() / e)
        if dc:
            m["alie_dc_energy_fraction_mean"] = sum(dc) / len(dc)
        return m


#: client_type -> class. The pipeline's client_type strings come straight
#: from --attack-types, so this dict is the list of valid values.
PROJECTION_INDEPENDENT_ATTACKS = {
    "sign_flip": SignFlipAttacker,
    "scaling": ScalingAttacker,
    "gaussian": GaussianAttacker,
    "alie": ALIEAttacker,
}
