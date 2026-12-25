"""Attack-activity schedules: WHEN an attacker poisons, not HOW.

Every attack in this repo has so far been active from round 1 to the last
round. That makes the whole campaign a study of ALWAYS-ON adversaries, and
it is the gap TODO item 3 names: a backoff schedule that rewards a clean
streak is, on its face, most exposed to an adversary that BUILDS a clean
streak and then turns on.

This module adds the missing knob. It answers one question, per round:

    how many of the attacker pool are poisoning in round r?

It does NOT change any attack's payload. An attacker that the schedule
leaves inactive calls ``behave_honestly()`` -- the same path an adaptive
adversary already takes when it believes it is being verified -- so an
inactive round is honest training, not a skipped round.

Schedules
---------
The three named schedules are ADAPT's (Deressa & Hasan, "ADAPT: Adaptive
Trust-Aware Client Sampling for Robust Federated Learning", arXiv
2612.34076v1, 21 Dec 2026, Sec. "Attack schedules", pp. 22-23). They are
reproduced here so our on-off result is comparable to a published
threat-timing model rather than one we invented:

``always``
    Every attacker in the pool poisons every round. This is the repo's
    historical behaviour and the DEFAULT, so every existing result and
    every stored run reproduces byte-for-byte.

``clean_surge``
    Fraction of the client population that is actively poisoning goes
    0.0 -> 0.4 -> 0.0, with boundaries at T/3 and 2T/3. The adversary
    banks a clean streak, strikes, then goes quiet.

``gradual_infiltration``
    Fraction rises linearly from 0.1 to 0.5 across the run. No step for a
    change-point detector to latch onto.

``multi_regime``
    Four equal blocks of T/4 rounds at fractions 0.10, 0.30, 0.50, 0.20.
    ADAPT states these as counts (10/30/50/20) out of N=100 clients; they
    are fractions here so the schedule is population-size independent.

Units and rounding (stated, not inherited from a library default)
-----------------------------------------------------------------
* ``round_number`` is 1-based, matching ``server_round`` as Flower passes
  it and as ``_process_tavs_config`` stores it.
* Schedule fractions are of ``num_clients`` (the WHOLE population), not of
  the attacker pool. ADAPT states them that way.
* Fraction -> count uses explicit HALF-UP rounding
  (``int(x + 0.5)``), never Python's ``round()``: ``round()`` is
  banker's rounding and would send 0.5 attackers to 0 and 1.5 to 2. The
  repo has already been bitten once by banker's rounding in a directory
  tag.
* The count is capped at ``pool_size``. If a schedule asks for more
  active attackers than the pool holds, the schedule is CLIPPED, and
  ``schedule_shortfall`` reports it. A clipped run is not the schedule
  that was asked for, so callers must check.

Which attackers are active
--------------------------
The active set is the deterministic PREFIX of the pool:
``attacker_index < active_attacker_count(...)``. Each attacker evaluates
this itself from its own index and the round number -- no server message,
no shared state, no RNG draw. That is O(1) time and O(0) memory per
client per round, so turning a schedule on costs nothing at any cohort
size, and two runs with the same seed and schedule activate exactly the
same clients in exactly the same rounds.

A prefix, not a random subset, is deliberate: a random active set would
add a second RNG consumer and make the activity pattern depend on draw
order, which is exactly the class of non-determinism this repo has spent
corrections on.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Dict, List

__all__ = [
    "SCHEDULES",
    "DEFAULT_SCHEDULE",
    "active_fraction",
    "active_attacker_count",
    "is_attacker_active",
    "schedule_shortfall",
    "required_pool_fraction",
    "minimum_byzantine_fraction",
    "schedule_profile",
]

DEFAULT_SCHEDULE = "always"

#: Every schedule name this module understands. ``always`` is the
#: historical behaviour; the other three are ADAPT's.
SCHEDULES = (
    "always",
    "clean_surge",
    "gradual_infiltration",
    "multi_regime",
)

# ADAPT's parameters, named rather than inlined so a reader can see what is
# the paper's number and what is ours.
# Held as exact rationals, not floats: the fraction is multiplied by
# num_clients and then rounded half-up, and in float arithmetic a true tie
# can land just below .5 and round DOWN. Measured: gradual_infiltration at
# T=100, N=99, r=10 is exactly 27/2 = 13.5, but 0.1 + 0.4*(9/99) times 99 in
# floats is 13.499999999999998, which int(x + 0.5) sends to 13.
_CLEAN_SURGE_PEAK = Fraction(2, 5)       # 0.4,  pp. 22-23
_GRADUAL_START = Fraction(1, 10)         # 0.1,  pp. 22-23
_GRADUAL_END = Fraction(1, 2)            # 0.5,  pp. 22-23
_MULTI_REGIME_BLOCKS = (Fraction(1, 10), Fraction(3, 10),
                        Fraction(1, 2), Fraction(1, 5))  # 10/30/50/20 of N=100


def _check(schedule: str, round_number: int, total_rounds: int) -> None:
    if schedule not in SCHEDULES:
        raise ValueError(
            f"Unknown attack schedule {schedule!r}. Known schedules: "
            f"{', '.join(SCHEDULES)}."
        )
    if round_number < 1:
        raise ValueError(
            f"round_number is 1-based (server_round starts at 1); got "
            f"{round_number}."
        )
    if schedule != "always" and total_rounds < 1:
        raise ValueError(
            f"Schedule {schedule!r} is defined relative to the run length, "
            f"so total_rounds must be >= 1; got {total_rounds}."
        )


def _active_fraction_exact(schedule: str, round_number: int,
                           total_rounds: int) -> Fraction:
    """Fraction of the CLIENT POPULATION actively poisoning in this round.

    ``round_number`` is 1-based. Rounds past ``total_rounds`` are clamped
    to the last round rather than raising: a run extended beyond its
    configured length keeps the final regime instead of crashing.
    """
    _check(schedule, round_number, total_rounds)

    if schedule == "always":
        # Signalled as 1 = "the whole pool", handled by
        # active_attacker_count without touching num_clients at all, so
        # the historical path is unchanged.
        return Fraction(1)

    # Clamp so an over-long run keeps the last regime.
    r = min(int(round_number), int(total_rounds))
    T = int(total_rounds)

    if schedule == "clean_surge":
        # Boundaries at T/3 and 2T/3, floored. The remainder lands in the
        # LAST (quiet) block, not the middle one: T = 10 gives 3 quiet /
        # 3 active / 4 quiet, and T = 100 gives 33 / 33 / 34.
        lo = T // 3
        hi = (2 * T) // 3
        if r <= lo or r > hi:
            return Fraction(0)
        return _CLEAN_SURGE_PEAK

    if schedule == "gradual_infiltration":
        if T == 1:
            return _GRADUAL_END
        # Linear in round index: round 1 -> start, round T -> end.
        step = Fraction(_GRADUAL_END - _GRADUAL_START, T - 1)
        return _GRADUAL_START + step * (r - 1)

    if schedule == "multi_regime":
        n_blocks = len(_MULTI_REGIME_BLOCKS)
        # Blocks as equal as T allows, by scaling the round index rather
        # than fixing a block length. A fixed ceil(T / 4) length makes the
        # LAST block the short one, and for T < 4 * ceil(T / 4) it can
        # vanish: at T = 9, ceil(9/4) = 3 gives blocks 1-3, 4-6, 7-9 and
        # the fourth regime (0.20) NEVER RUNS. This form gives 3/2/2/2 at
        # T = 9 -- every regime present -- and still reproduces ADAPT's
        # exact 25/25/25/25 split at their T = 100.
        idx = min(((r - 1) * n_blocks) // T, n_blocks - 1)
        return _MULTI_REGIME_BLOCKS[idx]

    raise AssertionError(f"unreachable schedule {schedule!r}")  # pragma: no cover


def active_fraction(schedule: str, round_number: int,
                    total_rounds: int) -> float:
    """``_active_fraction_exact`` as a float, for printing and plotting.

    Never use this to compute a count: go through
    ``active_attacker_count``, which rounds the exact rational.
    """
    return float(_active_fraction_exact(schedule, round_number, total_rounds))


def _half_up(x: Fraction) -> int:
    """Half-up rounding of an EXACT rational.

    Explicit because Python's round() is banker's rounding (round(0.5) == 0)
    and because int(x + 0.5) on a float silently rounds a true tie DOWN
    whenever the float sits just under .5 -- see the note on
    _CLEAN_SURGE_PEAK.
    """
    x = Fraction(x)
    return (2 * x.numerator + x.denominator) // (2 * x.denominator)


def active_attacker_count(schedule: str, round_number: int,
                          total_rounds: int, num_clients: int,
                          pool_size: int) -> int:
    """How many of the attacker pool poison in this round.

    Capped at ``pool_size``: see ``schedule_shortfall`` to find out
    whether that cap bound.
    """
    _check(schedule, round_number, total_rounds)
    if pool_size < 0:
        raise ValueError(f"pool_size must be >= 0; got {pool_size}.")
    if num_clients < 0:
        raise ValueError(f"num_clients must be >= 0; got {num_clients}.")

    if schedule == "always":
        return int(pool_size)

    frac = _active_fraction_exact(schedule, round_number, total_rounds)
    want = _half_up(frac * num_clients)
    return max(0, min(want, int(pool_size)))


def is_attacker_active(attacker_index: int, schedule: str,
                       round_number: int, total_rounds: int,
                       num_clients: int, pool_size: int) -> bool:
    """Whether THIS attacker poisons this round.

    The active set is the prefix ``[0, count)`` of the pool, so this is a
    pure comparison -- no shared state, no RNG, O(1).
    """
    if attacker_index < 0:
        raise ValueError(
            f"attacker_index must be >= 0; got {attacker_index}.")
    if attacker_index >= pool_size:
        # Not in the pool at all: never active. Covers an index that has
        # drifted out of range rather than silently treating it as active.
        return False
    count = active_attacker_count(schedule, round_number, total_rounds,
                                 num_clients, pool_size)
    return attacker_index < count


def minimum_byzantine_fraction(schedule: str, num_clients: int) -> float:
    """Smallest ``byzantine_fraction`` whose pool actually funds the peak.

    Not simply ``required_pool_fraction``. The pool is built with
    TRUNCATION (``int(num_clients * byzantine_fraction)``) while the
    schedule's demand is rounded HALF-UP, so when ``num_clients * peak`` is
    not an integer the two disagree and the peak fraction itself is still
    refused: at ``num_clients = 25`` a 0.5 peak demands 13 attackers but
    ``int(25 * 0.5) = 12``, so advising 0.5 sends the user round a loop that
    re-prints the same refusal.

    This returns a fraction VERIFIED against the same truncation the pool
    uses, so following the advice works.
    """
    if num_clients <= 0:
        return required_pool_fraction(schedule)
    peak = _half_up(_required_pool_fraction_exact(schedule) * num_clients)
    if peak <= 0:
        return 0.0
    # Walk up in 1/(4N) steps and CHECK the ROUNDED value against the real
    # pool formula. Checking before rounding is not enough: at
    # num_clients = 45 the exact 23/45 = 0.5111... rounds to 0.511111, and
    # int(45 * 0.511111) = 22, one short of the 23 the schedule needs.
    step = 1.0 / (4 * num_clients)
    frac = peak / num_clients
    for _ in range(12):
        cand = round(frac, 6)
        if int(num_clients * cand) >= peak:
            return cand
        frac += step
    raise AssertionError(  # pragma: no cover
        f"could not fund peak {peak} at num_clients={num_clients}")


def _required_pool_fraction_exact(schedule: str) -> Fraction:
    """``required_pool_fraction`` as an exact rational."""
    if schedule not in SCHEDULES:
        raise ValueError(
            f"Unknown attack schedule {schedule!r}. Known schedules: "
            f"{', '.join(SCHEDULES)}."
        )
    if schedule == "always":
        return Fraction(0)  # uses the pool as configured; asks for nothing extra
    if schedule == "clean_surge":
        return _CLEAN_SURGE_PEAK
    if schedule == "gradual_infiltration":
        return max(_GRADUAL_START, _GRADUAL_END)
    if schedule == "multi_regime":
        return max(_MULTI_REGIME_BLOCKS)
    raise AssertionError(f"unreachable schedule {schedule!r}")  # pragma: no cover


def required_pool_fraction(schedule: str) -> float:
    """Largest population fraction the schedule ever asks to be active.

    ``byzantine_fraction`` must be at least this, or the schedule is
    clipped at its peak.
    """
    return float(_required_pool_fraction_exact(schedule))


def schedule_shortfall(schedule: str, total_rounds: int, num_clients: int,
                       pool_size: int) -> Dict[str, object]:
    """Report whether the attacker pool can serve the schedule.

    Returns the peak the schedule asks for, the pool it has, and the
    rounds (1-based) where the cap binds. A caller that ignores a
    non-empty ``clipped_rounds`` is reporting a schedule it did not run.
    """
    _check(schedule, 1, total_rounds)
    clipped: List[int] = []
    if schedule != "always":
        for r in range(1, int(total_rounds) + 1):
            want = _half_up(
                _active_fraction_exact(schedule, r, total_rounds) * num_clients)
            if want > pool_size:
                clipped.append(r)
    peak_want = _half_up(
        _required_pool_fraction_exact(schedule) * num_clients)
    return {
        "schedule": schedule,
        "peak_requested_attackers": int(peak_want),
        "pool_size": int(pool_size),
        "clipped_rounds": clipped,
        "is_clipped": bool(clipped),
        # The fraction to ACT on: verified against the pool's own truncation,
        # so following it clears the refusal.
        "required_byzantine_fraction": minimum_byzantine_fraction(
            schedule, num_clients),
        # The schedule's peak as a share of the population, for reference.
        "peak_population_fraction": required_pool_fraction(schedule),
    }


def schedule_profile(schedule: str, total_rounds: int, num_clients: int,
                     pool_size: int) -> List[int]:
    """The full per-round active count, rounds 1..total_rounds.

    Used by tests and by the runner's preflight so the activity curve can
    be printed and checked rather than eyeballed from the formula.
    """
    _check(schedule, 1, total_rounds)
    return [
        active_attacker_count(schedule, r, total_rounds, num_clients,
                              pool_size)
        for r in range(1, int(total_rounds) + 1)
    ]
