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

    f is a hyperparameter the defender must guess. We pass the true count
    where the simulation knows it, which makes this a GENEROUS baseline --
    stronger than a deployment could be. Say so when reporting: losing to
    an oracle-f Krum is a real loss; beating it is a stronger result.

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
    flat = torch.stack([_flatten(updates[c], order) for c in cids])
    d2 = torch.cdist(flat, flat) ** 2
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
    cids = sorted(updates)
    n = len(cids)
    if n == 0:
        return None
    if not 0.0 <= trim_ratio < 0.5:
        raise ValueError(f"trim_ratio must be in [0.0, 0.5), got {trim_ratio}")
    k = int(trim_ratio * n)
    if n - 2 * k < 1:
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
