"""KeTS's temporal self-consistency signal, as a measurement instrument.

WHAT THIS IS, IN ONE PARAGRAPH
------------------------------
Our detector (BVD) is *spatial*: it asks "is this client far from the other
clients this round?". KeTS (Gangwal, Conti & Pauselli, arXiv 2501.06729v1)
asks a *temporal* question instead: "is this client far from ITS OWN last
update?". A client that trains honestly round after round should move in a
fairly consistent direction; one that suddenly starts poisoning should not.
The signal is two numbers per client per round:

    cosine  = cos( update_now , update_last_time_we_saw_this_client )
    l2      = || update_now - update_last_time_we_saw_this_client ||

WHY IT EXISTS HERE
------------------
`docs/FINAL_POSITION.md` argues the ceiling on a verification schedule is
the detector it schedules, and we have exactly ONE detector measurement to
stand on: BVD's AUC 0.5151, whose attacker-vs-honest flag gap is not even
significant (z = 1.475, p = 0.1401; see the withdrawal note in
`docs/RELATED_WORK.md`). A claim about detectors resting on one detector is
thin. This module logs a SECOND, orthogonal signal on the SAME runs, so the
two can be scored head to head on identical clients, identical attacks and
identical rounds.

It is an INSTRUMENT, not a defence. Nothing here changes aggregation,
verification, trust or selection. It only observes and records.

WHY THE SIGNAL CANNOT BE RECOVERED FROM EXISTING RUNS
-----------------------------------------------------
Checked directly against a stored `pipeline_results.json`: the only
per-client fields kept each round are `argmax_block`, `cohort_size_at_argmax`,
`max_z`, `rank_raw_at_argmax`, `raw_dist_at_argmax` and
`sigma_sq_at_argmax`, and the `verified_cosines` / `promoted_cosines` lists
come back empty. No raw updates are stored, so a client-vs-its-own-past
distance cannot be formed after the fact. That is why this has to be logged
during the run.

WHY NOT REUSE THE ESP PROJECTION (the cheap idea that does not work)
--------------------------------------------------------------------
The obvious way to save memory would be to keep each client's ESP-projected
update instead of the raw one -- it is far smaller and already computed. It
is WRONG here. `EphemeralStructuredProjection._get_or_create_r_m` reseeds
the projection matrix every round via `_get_secondary_seed(block, round)`,
so round t and round t+1 project into DIFFERENT random subspaces. A cosine
between them measures the angle between two unrelated random projections,
not the client's behaviour. Hence the raw update, or a projection whose
matrix is FIXED across rounds (`sketch_dim` below).

COVERAGE, AND WHY IT IS BETTER THAN BVD'S
-----------------------------------------
BVD scores a client only where it was VERIFIED, because it needs a cohort
of other verified clients to compare against. KeTS's signal needs no cohort
-- only the client's own past -- so it can be computed for every client
whose update the server received. On a server-side-detection run that is
every returned client. This is a genuine difference in coverage and it is
worth measuring, not just asserting.

COST, STATED NOT HIDDEN
-----------------------
Storing one previous update per client is O(N * d) floats. At the campaign's
N = 50 and the CIFAR-10 CNN's **d = 1,147,466** parameters that is
**218.9 MiB** in float32 -- measured, not estimated:
`sum(p.numel() for p in get_model("cifar_cnn", num_classes=10).parameters())`,
and independently `memory_report()["vector_dim"]`. Affordable on a laptop,
but it does NOT scale: at N = 1000 it is about 4.3 GiB.

*(An earlier version of this note said d = 1,115,836 / 223 MB. That figure
was lifted from `docs/ANALYSIS.md`, where it is the count of coordinates
with between-client variance tau > 0 in an attack analysis -- NOT a
parameter count. The right number is 1,147,466.)*
`memory_report()` prints what is actually being held, so the cost is
measured rather than estimated.

**A random-sketch option was implemented here and then REMOVED, because it
made memory WORSE.** The idea was to store a K-dimensional projection of
each update instead of the full vector. But a dense projection needs a
K x d matrix, and that matrix is bigger than the vectors it saves unless
K < N. Measured at d = 8192, K = 128, N = 20: exact stored 655,360 B,
sketch stored 10,240 B **plus a 4,194,304 B matrix** = 4,204,544 B, i.e.
**6.4x worse** -- while `memory_report()` hid the matrix and a test
certified a "64x saving". At the real d, K = 1024 would cost about 4.4 GB
against a 219 MiB exact path. If this is ever wanted, it must use the
matrix-free count-sketch `algo2_esp_projection.py` already implements for
exactly this reason, not a dense matrix.

WHAT IS DELIBERATELY NOT HERE
-----------------------------
KeTS's trust score, `Trust^t = max(0, Trust^(t-1) - beta * d)` with
beta = 0.1, and its KDE segmentation, are NOT computed during the run. They
are a deterministic function of the logged signal, so they can be derived
offline afterwards -- which means beta and the cut rule can be swept without
re-running a 500-round campaign. Logging the raw signal is strictly more
useful than logging a score derived from it with one fixed parameter.
"""

from __future__ import annotations

from typing import Dict, Iterable, Optional

try:  # torch is present in the real pipeline; keep the import soft so the
      # pure-arithmetic paths stay testable without it.
    import torch
except Exception:  # pragma: no cover
    torch = None

__all__ = ["KeTSTemporalSignal", "cosine_and_l2"]


def _flatten(update_blocks, block_order=None):
    """Flatten a {block_name: tensor} update into one 1-D float list/tensor.

    Block order is made EXPLICIT and stable rather than relying on dict
    insertion order, because two clients whose dicts were built in a
    different order would otherwise be compared coordinate-against-the-
    wrong-coordinate and the cosine would be silently meaningless.
    """
    names = list(block_order) if block_order is not None else sorted(update_blocks)
    parts = []
    for name in names:
        if name not in update_blocks:
            raise KeyError(
                f"block {name!r} missing from this update; the block set must "
                f"be identical across rounds or the cosine compares "
                f"different coordinates. Present: {sorted(update_blocks)}"
            )
        v = update_blocks[name]
        if torch is not None and isinstance(v, torch.Tensor):
            parts.append(v.detach().reshape(-1).to(torch.float32))
        else:
            parts.append(v)
    if torch is not None and parts and isinstance(parts[0], torch.Tensor):
        return torch.cat(parts), names
    flat = []
    for p in parts:
        try:
            flat.extend(float(x) for x in p)
        except TypeError:
            flat.append(float(p))
    return flat, names


def cosine_and_l2(a, b):
    """Cosine similarity and L2 distance between two flat vectors.

    Returns (cosine, l2). Cosine is None when either vector has zero norm:
    the angle is undefined there, and returning 0.0 would be a silent lie
    that reads as "perfectly orthogonal". The L2 distance is still defined
    and is returned.
    """
    import math
    if torch is not None and isinstance(a, torch.Tensor):
        if a.shape != b.shape:
            raise ValueError(f"shape mismatch: {tuple(a.shape)} vs {tuple(b.shape)}")
        na = float(torch.linalg.vector_norm(a))
        nb = float(torch.linalg.vector_norm(b))
        l2 = float(torch.linalg.vector_norm(a - b))
        if na == 0.0 or nb == 0.0:
            return None, l2
        return float(torch.dot(a, b)) / (na * nb), l2
    if len(a) != len(b):
        raise ValueError(f"length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    l2 = math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
    if na == 0.0 or nb == 0.0:
        return None, l2
    return dot / (na * nb), l2


class KeTSTemporalSignal:
    """Records each client's previous update and scores the next one.

    Off unless `enabled=True`. When off, `observe()` returns None
    immediately and nothing is stored, so a run with this feature absent is
    bit-identical to a run before it existed.
    """

    def __init__(self, enabled: bool = False,
                 max_clients: Optional[int] = None):
        self.enabled = bool(enabled)
        # `if max_clients` would map 0 to None and swallow the error: 0 is
        # falsy. The same falsy-zero trap already cost this project a
        # latent seed-0 bug (`cfg.get("seed") or ...` discarded seed 0), so
        # test against None explicitly, never for truthiness.
        self.max_clients = int(max_clients) if max_clients is not None else None
        if self.max_clients is not None and self.max_clients < 1:
            raise ValueError(f"max_clients must be >= 1; got {self.max_clients}")
        # client_id -> (flattened previous update, round it came from)
        self._prev: Dict[str, tuple] = {}
        self._block_order: Optional[list] = None
        self._refused = 0

    # ------------------------------------------------------------- observe
    def observe(self, client_id: str, update_blocks, round_num: int,
                block_order: Optional[Iterable[str]] = None):
        """Score this update against this client's own previous one.

        Returns a dict of metrics, or None when disabled or when this is the
        first time the client has been seen -- there is nothing to compare
        to. The caller records that case explicitly as a first-sight row;
        an absent entry must never be confused with "the flag was off".
        """
        if not self.enabled:
            return None
        if round_num < 0:
            raise ValueError(f"round_num must be >= 0; got {round_num}")

        order = block_order if block_order is not None else self._block_order
        flat, names = _flatten(update_blocks, order)
        if self._block_order is None:
            self._block_order = names

        out = None
        prev = self._prev.get(str(client_id))
        if prev is not None:
            prev_vec, prev_round = prev
            cos, l2 = cosine_and_l2(flat, prev_vec)
            out = {
                "kets_cosine": cos,
                "kets_l2": l2,
                "kets_prev_round": int(prev_round),
                # Rounds since this client was last seen. Under a
                # verification schedule this is NOT always 1, and KeTS's
                # own analysis assumes consecutive observations. A large
                # gap means the two updates are further apart in training
                # time, which inflates l2 for reasons that have nothing to
                # do with attacking -- so the gap must be recorded and
                # controlled for, not averaged over.
                "kets_gap": int(round_num) - int(prev_round),
            }

        # The cap REFUSES a new client rather than evicting an old one.
        # An earlier comment here said "evict", which it never did. Refusal
        # is the right choice -- evicting would destroy a client's history
        # and silently restart its signal -- but it means a cohort that
        # grows past the cap loses the NEW clients, which is why the count
        # is reported rather than swallowed.
        if (self.max_clients is not None
                and str(client_id) not in self._prev
                and len(self._prev) >= self.max_clients):
            self._refused += 1
        else:
            self._prev[str(client_id)] = (flat, int(round_num))
        return out

    # --------------------------------------------------------- diagnostics
    @property
    def tracked_clients(self) -> int:
        return len(self._prev)

    @property
    def refused_over_cap(self) -> int:
        """How many NEW clients were refused admission by max_clients.

        Non-zero means the signal is silently missing for some clients, so
        it must be reported rather than discovered later as a coverage hole.
        """
        return self._refused

    def memory_report(self) -> Dict[str, object]:
        """What is ACTUALLY being held, measured rather than estimated."""
        n = len(self._prev)
        dim = 0
        for vec, _r in self._prev.values():
            dim = int(vec.shape[0]) if hasattr(vec, "shape") else len(vec)
            break
        return {
            "tracked_clients": n,
            "vector_dim": dim,
            "bytes_float32": n * dim * 4,
            "megabytes_float32": round(n * dim * 4 / (1024 * 1024), 3),
            "refused_over_cap": self._refused,
        }

    def reset(self) -> None:
        self._prev.clear()
        self._refused = 0
