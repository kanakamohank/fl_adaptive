r"""Krum and trimmed-mean: the standard Byzantine-robust aggregators.

WHY THIS FILE EXISTS (thesis plan P5)
The thesis argues for scheduling *verification*. The obvious question is
whether you need verification at all, or whether a robust aggregator would
do. These are the two comparators the field reaches for, and the two Yang
et al. 2026 themselves benchmark against, so using them makes our numbers
directly comparable to a current paper.

They answer a DIFFERENT question from our scheduler and that must be said
plainly in the write-up: a robust aggregator reduces an attacker's
influence on this round's average, and never learns anything about who the
attacker is. Our scheduler spends verification to find out. Neither
subsumes the other, and the honest comparison is cost against damage, not
"ours beats Krum".

Both operate on the full update dictionaries the strategy already holds,
keyed by client id with one tensor per parameter block.
"""
import logging
from typing import Dict, List, Optional

import torch

logger = logging.getLogger(__name__)


def _flatten(update: Dict[str, torch.Tensor], order: List[str]) -> torch.Tensor:
    return torch.cat([update[name].reshape(-1).to(torch.float32)
                      for name in order])


def krum(updates: Dict[str, Dict[str, torch.Tensor]],
         num_byzantine: int,
         multi_k: int = 1) -> Optional[Dict[str, torch.Tensor]]:
    r"""Blanchard et al. 2017. Select the update closest to its neighbours.

    For each candidate i, sum the squared distances to its `n - f - 2`
    NEAREST other updates and pick the smallest such score. The exclusion
    of the farthest neighbours is what gives Byzantine tolerance: an
    attacker far from the honest cluster scores badly even if a few
    colluders sit next to it.

    `num_byzantine` (f) is the assumed number of attackers. Krum REQUIRES
    `n - f - 2 >= 1`, i.e. `n >= f + 3`; with fewer clients the rule is
    undefined and we return None rather than silently falling back to a
    mean, which would look like a working baseline while being FedAvg.

    f is a hyperparameter the defender must guess. The strategy passes the
    EXPECTED cohort count, byzantine_fraction * cohort_size -- NOT the true
    per-round count. Measured at population 50, byzantine fraction 0.2,
    cohort 10 over 10,000 draws: f is always 2 while the realised attacker
    count ranges 0-7 (mean 2.01) and EXCEEDS f in 31.6% of rounds. So this
    is the standard "defender knows the rate" assumption, not an oracle,
    and in about a third of rounds Krum is under-provisioned. Do not
    describe it as a generous or oracle-f baseline.

    multi_k > 1 averages the k best-scoring updates ("multi-Krum").
    """
    cids = sorted(updates)
    n = len(cids)
    if n == 0:
        return None
    order = sorted(updates[cids[0]])
    if n - num_byzantine - 2 < 1:
        logger.warning(
            f"Krum needs n >= f + 3 (n={n}, f={num_byzantine}); the score is "
            f"undefined, returning None rather than a silent mean.")
        return None
    if n < 2 * num_byzantine + 3:
        # The score is defined (n >= f+3) but Blanchard et al.'s robustness
        # guarantee needs n >= 2f+3. Running outside it is legitimate as an
        # empirical baseline, but it must not be reported as "Krum" without
        # the caveat -- Krum will lose in exactly the high-attack cells the
        # frontier cares about, for a reason that is not its fault.
        logger.warning(
            f"Krum is OUTSIDE its guarantee regime: n={n}, f={num_byzantine}, "
            f"needs n >= 2f+3 = {2 * num_byzantine + 3}. The score is still "
            f"defined so the run proceeds, but report this as un-guaranteed.")
    flat = torch.stack([_flatten(updates[c], order) for c in cids])
    # compute_mode matters. torch.cdist switches to the |a|^2+|b|^2-2ab
    # form above 25 rows, which cancels catastrophically in float32 when
    # clients hold near-identical full-model weights. Measured at dim 200k
    # with 30 near-identical clients: max relative error in d^2 was 8.0e-2
    # and Krum's argmin moved from the exact-fp64 answer 19 to 6 -- i.e. the
    # baseline silently picks a different honest client at cohort > 25,
    # which is exactly the weakened-baseline failure this module is meant
    # to avoid. At 10 clients the error was 5.8e-5 and the argmin agreed.
    d2 = torch.cdist(flat, flat,
                     compute_mode="donot_use_mm_for_euclid_dist") ** 2
    keep = n - num_byzantine - 2
    scores = []
    for i in range(n):
        others = torch.cat([d2[i, :i], d2[i, i + 1:]])
        scores.append(float(torch.sort(others).values[:keep].sum()))
    best = sorted(range(n), key=lambda i: (scores[i], cids[i]))[:max(1, multi_k)]
    chosen = [cids[i] for i in best]
    out = {}
    for name in order:
        out[name] = torch.stack([updates[c][name].to(torch.float32)
                                 for c in chosen]).mean(dim=0)
    return out


def trimmed_mean(updates: Dict[str, Dict[str, torch.Tensor]],
                 trim_ratio: float = 0.2
                 ) -> Optional[Dict[str, torch.Tensor]]:
    r"""Yin et al. 2018. Per coordinate, drop the extremes and average.

    Removes `floor(trim_ratio * n)` values from EACH tail of every
    coordinate independently, then means the rest. Coordinate-wise, so it
    tolerates attackers that are extreme in some coordinates and normal in
    others -- which is also why it is weak against an attack that stays
    inside the honest range everywhere, exactly the ALIE case.

    Returns None when trimming would leave nothing, rather than silently
    reducing to a mean.
    """
    # Validate BEFORE the empty check, so a bad ratio raises rather than
    # being masked by an empty cohort.
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError(f"trim_ratio must be in [0.0, 0.5), got {trim_ratio}")
    cids = sorted(updates)
    n = len(cids)
    if n == 0:
        return None
    k = int(trim_ratio * n)
    if n - 2 * k < 1:
        # UNREACHABLE for trim_ratio < 0.5: enumerated over n=1..199 and
        # every ratio in [0, 0.5), no (n, k) satisfies it. Kept as a
        # structural guard in case the bound is ever relaxed, but it must
        # NOT be cited as an active safeguard the way the n>=f+3 check is.
        logger.warning(
            f"trimmed_mean would discard every update (n={n}, trimming {k} "
            f"per tail); returning None rather than a silent mean.")
        return None
    order = sorted(updates[cids[0]])
    out = {}
    for name in order:
        stacked = torch.stack([updates[c][name].to(torch.float32).reshape(-1)
                               for c in cids])
        s, _ = torch.sort(stacked, dim=0)
        kept = s[k:n - k] if k > 0 else s
        out[name] = kept.mean(dim=0).reshape(updates[cids[0]][name].shape)
    return out


#: name -> callable, so the strategy and the CLI share one source of truth.
ROBUST_AGGREGATORS = {"krum": krum, "trimmed_mean": trimmed_mean}
