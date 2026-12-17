#!/usr/bin/env python3
"""Predict where a config's verification decisions go, WITHOUT training.

Why this exists: two overnight campaigns were spent discovering, after the
fact, that the backoff rule was deciding only 41% of client-rounds (the
theta_low floor took the rest) and that its streak was being reset on ~88%
of checks (the trust signal's rescale window sits far below the signal's
real range). Both are properties of the schedule and the signal
distribution alone. Neither needs a neural network, and both are visible in
seconds.

The unit tests did not catch either, and could not have: they check that
each gate behaves correctly given an input. The question that mattered is a
systems question -- given REALISTIC signal values, what fraction of
decisions does each gate end up making? That is what this answers.

How it works. It drives the real TavsScheduler -- the same object the
pipeline uses, so the probabilities and the streak/trust updates are not
reimplemented -- over a simulated cohort schedule, drawing each verified
client's trust signal from an EMPIRICAL distribution taken from runs
already on disk. No model, no data, no gradients.

What it cannot tell you: anything about detection or accuracy. It models
who gets verified, not what verification finds. The outlier rate is an
input, not a prediction.

Usage:
  python3 -I experiments/schedule_dryrun.py --backoff-s 1.0
  python3 -I experiments/schedule_dryrun.py --backoff-s 1.0 --theta-low 0.0 --clean
  python3 -I experiments/schedule_dryrun.py --backoff-s 1.0 --theta-low 0.0 --clean \
      --rescale 0.5,11.0
  python3 -I experiments/schedule_dryrun.py --validate
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402

SIGNAL_GLOB = "results/long500/**/pipeline_results.json"


def empirical_signal(clean: bool):
    """Observed pretrain_loss_var values PER CLIENT, split by noise presence.

    Taken from real runs rather than assumed, because the whole point of the
    exercise is that the assumed range was wrong by a factor of three.

    Per client, not pooled. A first version drew i.i.d. from the pooled
    values and failed validation: it over-predicted the roll-conditional
    rate by 11-19 points, because drawing independently destroys the fact
    that a quiet client stays quiet. Streaks live or die on exactly that
    correlation. Measured between-client spread of per-client means is
    sd 1.13 (clean) against a within-client sd of 1.34, so neither term is
    negligible and both are kept.
    """
    vals = []
    by_client: dict = {}
    for path in sorted(glob.glob(SIGNAL_GLOB, recursive=True)):
        doc = json.load(open(path))
        cfg = doc["config"]
        if cfg["tavs_config"]["verification_policy"] != "backoff":
            continue
        noisy = (cfg.get("label_noise_client_fraction") or 0.0) > 0
        if noisy == clean:
            continue
        hist = (doc.get("final_trust_state") or {}).get("oracle_signal_history")
        if not hist:
            continue
        for _rnd, per in hist.items():
            for cid, sig in per.items():
                if sig.get("is_verified") and sig.get("pretrain_loss_var") is not None:
                    by_client.setdefault((path, cid), []).append(
                        float(sig["pretrain_loss_var"]))
    vals = [v for seq in by_client.values() for v in seq]
    return vals, [seq for seq in by_client.values() if len(seq) > 5]


def behaviour_score(raw, lo, hi):
    """tavs_esp_strategy.py:1376-1380, verbatim in effect."""
    scaled = max(0.0, min(1.0, (raw - lo) / (hi - lo)))
    return 1.0 - scaled


def dryrun(s, theta_low, p_min, cutoff, lo, hi, signal, outlier_rate,
           clients=50, per_round=10, rounds=500, seed=0, verbose=True):
    rng = random.Random(seed)
    sch = TavsScheduler(
        gamma_budget=0.35, theta_low=theta_low, theta_high=0.7,
        alpha_trust=0.7, tau_ramp=5.0, k_trust=3,
        verification_policy="backoff", backoff_s=s, backoff_p_min=p_min,
        backoff_key="streak", streak_score_cutoff=cutoff)
    ids = [f"c{i}" for i in range(clients)]
    # Each simulated client is assigned one real client's observed signal
    # history and draws only from it, preserving the between-client spread
    # that makes streaks possible.
    pools = {cid: rng.choice(signal) for cid in ids}
    gate = {"bootstrap": 0, "floor": 0, "roll_verify": 0, "roll_skip": 0}
    resets = checks = 0
    for rnd in range(1, rounds + 1):
        cohort = rng.sample(ids, per_round)
        V, P, D = sch.schedule_verifications(cohort, rnd)
        for cid in cohort:
            if cid in V:
                if cid in D:
                    gate["roll_verify"] += 1
                elif cid not in sch.last_verified_round:
                    gate["bootstrap"] += 1
                else:
                    gate["floor"] += 1
            else:
                gate["roll_skip"] += 1
        for cid in cohort:
            if cid in V:
                score = behaviour_score(rng.choice(pools[cid]), lo, hi)
                is_out = rng.random() < outlier_rate
                before = sch.clean_streaks.get(cid, 0)
                sch.update_trust(cid, score, True, is_out, rnd)
                checks += 1
                if sch.clean_streaks.get(cid, 0) <= before:
                    resets += 1
            else:
                sch.update_trust(cid, 0.0, False, False, rnd)
    tot = sum(gate.values())
    roll = gate["roll_verify"] + gate["roll_skip"]
    out = {
        "gate_share": {k: v / tot for k, v in gate.items()},
        "decided_by_backoff": roll / tot,
        "roll_conditional_rate": gate["roll_verify"] / roll if roll else float("nan"),
        "arm_wide_rate": (tot - gate["roll_skip"]) / tot,
        "reset_rate": resets / checks if checks else float("nan"),
        "mean_streak": statistics.mean(sch.clean_streaks.values())
                       if sch.clean_streaks else 0.0,
    }
    if verbose:
        print(f"  gates:  bootstrap {gate['bootstrap'] / tot:6.1%}"
              f"   floor(theta_low) {gate['floor'] / tot:6.1%}"
              f"   roll->verify {gate['roll_verify'] / tot:6.1%}"
              f"   roll->skip {gate['roll_skip'] / tot:6.1%}")
        print(f"  backoff decides {out['decided_by_backoff']:.1%} of client-rounds")
        print(f"  streak reset on {out['reset_rate']:.1%} of checks;"
              f" mean final streak {out['mean_streak']:.2f}")
        print(f"  roll-conditional rate {out['roll_conditional_rate']:.4f}"
              f"   arm-wide cost {out['arm_wide_rate']:.4f}")
    return out


def validate():
    """Reproduce two configurations already measured, before trusting any new one."""
    print("VALIDATION -- does the dry run reproduce what the real runs measured?")
    print("Signal values and the outlier rate come from those same runs; the")
    print("schedule comes from the production TavsScheduler.\n")
    cases = [
        ("rung 4: floor on, 40% noise", dict(s=1.0, theta_low=0.3, clean=False),
         dict(decided=0.410, roll=0.4121, cost=0.7591)),
        ("rung 1: floor off, clean", dict(s=1.0, theta_low=0.0, clean=True),
         dict(decided=0.987, roll=0.7795, cost=0.7817)),
    ]
    ok = True
    for name, kw, measured in cases:
        flat, pools = empirical_signal(kw["clean"])
        print(f"{name}  ({len(flat)} observed values from {len(pools)} clients,"
              f" median {statistics.median(flat):.3f})")
        got = dryrun(kw["s"], kw["theta_low"], 0.05, 0.8, 0.6, 1.5, pools, 0.015)
        print(f"  MEASURED in the real runs: backoff decides {measured['decided']:.1%},"
              f" roll-conditional {measured['roll']:.4f}, cost {measured['cost']:.4f}")
        for key, mine, real, tol in (
                ("decided", got["decided_by_backoff"], measured["decided"], 0.05),
                ("roll", got["roll_conditional_rate"], measured["roll"], 0.08),
                ("cost", got["arm_wide_rate"], measured["cost"], 0.08)):
            d = abs(mine - real)
            flag = "ok" if d <= tol else "MISMATCH"
            if d > tol:
                ok = False
            print(f"    {key:<8} dry-run {mine:.4f} vs measured {real:.4f}"
                  f"  diff {d:.4f}  {flag}")
        print()
    print("VALIDATION PASSED" if ok else
          "VALIDATION FAILED -- do not trust predictions from this tool")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backoff-s", type=float, default=1.0)
    ap.add_argument("--theta-low", type=float, default=0.3)
    ap.add_argument("--backoff-p-min", type=float, default=0.05)
    ap.add_argument("--streak-score-cutoff", type=float, default=0.8)
    ap.add_argument("--rescale", default="0.6,1.5",
                    help="pretrain_loss_var rescale window 'lo,hi'")
    ap.add_argument("--clean", action="store_true",
                    help="draw signal values from the clean runs, not the noisy ones")
    ap.add_argument("--outlier-rate", type=float, default=0.015,
                    help="detector false-flag rate; measured 1.5% in the clean runs")
    ap.add_argument("--rounds", type=int, default=500)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    if a.validate:
        return validate()
    lo, hi = (float(x) for x in a.rescale.split(","))
    flat, pools = empirical_signal(a.clean)
    if not pools:
        print("No signal values found; run with --clean off, or run some cells first.")
        return 2
    thr = lo + (1 - a.streak_score_cutoff) * (hi - lo)
    print(f"signal: {len(flat)} observed values from {len(pools)} clients,"
          f" median {statistics.median(flat):.3f},"
          f" p90 {sorted(flat)[int(len(flat) * 0.9)]:.3f}")
    print(f"streak resets when raw >= {thr:.3f}"
          f"  -> {sum(1 for v in flat if v >= thr) / len(flat):.1%} of checks\n")
    dryrun(a.backoff_s, a.theta_low, a.backoff_p_min, a.streak_score_cutoff,
           lo, hi, pools, a.outlier_rate, rounds=a.rounds)
    return 0


if __name__ == "__main__":
    sys.exit(main())
