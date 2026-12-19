#!/usr/bin/env python3
"""Predict a synthetic-detector cell before running it -- two client classes.

WHY A NEW PREDICTOR. The Result 5 prediction was wrong by 6x on the hazard
ratio and 2x on cost. The cause was not the chain but the POPULATION: the
single-client model assumed honest clients reset at the false-positive rate
of 0.05, while backoff's realised reset rate was 55.5%, because backoff
concentrates its checks on attackers (58.8% of its budget against their 20%
of the population) and attackers are flagged at the recall, not the fpr.

A model that cannot see that composition feedback cannot predict these
cells. This one simulates both classes together, so the budget share is an
OUTPUT rather than an assumption.

It drives the production TavsScheduler, so no probability is reimplemented.
The attack and the detector are abstracted: a verified attacker is flagged
with probability `recall`, a verified honest client with probability `fpr`,
which is exactly what synthetic_detect does (tavs_esp_strategy.py:2002).

It models who gets verified and who gets flagged. It does NOT model
training, accuracy, or the aggregation feedback from trust weights.

  python3 -I experiments/detector_sweep_predict.py --validate
  python3 -I experiments/detector_sweep_predict.py --recall 0.3 --fpr 0.05
"""
from __future__ import annotations

import argparse
import os
import random
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402


def run(policy, recall, fpr, s=1.0, p_min=0.05, uniform_p=0.3,
        clients=50, attackers=10, per_round=10, rounds=500, seed=0):
    rng = random.Random(seed)
    sch = TavsScheduler(
        gamma_budget=0.35, theta_low=0.0, theta_high=0.7, alpha_trust=0.7,
        tau_ramp=5.0, k_trust=3,
        verification_policy=policy, backoff_s=s, backoff_p_min=p_min,
        backoff_key="streak", streak_score_cutoff=0.8,
        uniform_verify_p=uniform_p, uniform_apply_trust_floor=False)
    ids = [f"c{i}" for i in range(clients)]
    is_atk = {c: (i < attackers) for i, c in enumerate(ids)}
    first_flag = {c: None for c in ids if is_atk[c]}
    exposure = {c: 0 for c in ids if is_atk[c]}
    v_atk = v_hon = checks = resets = 0
    decided = 0
    for rnd in range(1, rounds + 1):
        cohort = rng.sample(ids, per_round)
        V, P, _D = sch.schedule_verifications(cohort, rnd)
        decided += len(V) + len(P)
        for cid in cohort:
            if is_atk[cid] and first_flag[cid] is None:
                exposure[cid] += 1
            if cid not in V:
                sch.update_trust(cid, 0.0, False, False, rnd)
                continue
            if is_atk[cid]:
                v_atk += 1
            else:
                v_hon += 1
            flagged = rng.random() < (recall if is_atk[cid] else fpr)
            checks += 1
            if flagged:
                resets += 1
                if is_atk[cid] and first_flag[cid] is None:
                    first_flag[cid] = rnd
            # synthetic_detect scores 0.0 for flagged, 1.0 otherwise
            sch.update_trust(cid, 0.0 if flagged else 1.0, True, flagged, rnd)
    caught = sum(1 for c in first_flag if first_flag[c] is not None)
    e = sum(exposure.values())
    return {
        "cost": (v_atk + v_hon) / decided,
        "attacker_budget_share": v_atk / (v_atk + v_hon),
        "reset_rate": resets / checks if checks else float("nan"),
        "caught": caught,
        "attackers": len(first_flag),
        "hazard": caught / e if e else float("nan"),
    }


def pair(recall, fpr, seeds=3, **kw):
    """Backoff, then a fixed rate matched to its realised cost."""
    bs = [run("backoff", recall, fpr, seed=i, **kw) for i in range(seeds)]
    bc = statistics.mean(b["cost"] for b in bs)
    us = [run("uniform", recall, fpr, uniform_p=bc, seed=i, **kw)
          for i in range(seeds)]
    bh = statistics.mean(b["hazard"] for b in bs)
    uh = statistics.mean(u["hazard"] for u in us)
    return {
        "backoff_cost": bc,
        "uniform_cost": statistics.mean(u["cost"] for u in us),
        "backoff_share": statistics.mean(b["attacker_budget_share"] for b in bs),
        "uniform_share": statistics.mean(u["attacker_budget_share"] for u in us),
        "backoff_reset": statistics.mean(b["reset_rate"] for b in bs),
        "backoff_caught": sum(b["caught"] for b in bs),
        "uniform_caught": sum(u["caught"] for u in us),
        "n": sum(b["attackers"] for b in bs),
        "hazard_ratio": bh / uh if uh else float("nan"),
    }


def validate():
    """Reproduce the two cells we have before predicting one we do not."""
    print("VALIDATION -- both known synthetic/BVD operating points.\n")
    cases = [
        ("d=0.9 fpr=0.05 (Result 5, synthetic)", 0.9, 0.05,
         dict(cost=0.3155, share=0.588, reset=0.555, ratio=0.89, caught=30)),
        ("d=0.163 fpr=0.144 (rung 1b, BVD)", 0.163, 0.144,
         dict(cost=0.2130, share=0.200, reset=0.148, ratio=0.65, caught=56)),
    ]
    ok = True
    for name, r, f, m in cases:
        got = pair(r, f)
        print(name)
        rows = [("cost", got["backoff_cost"], m["cost"], 0.06),
                ("attacker budget share", got["backoff_share"], m["share"], 0.08),
                ("reset rate", got["backoff_reset"], m["reset"], 0.10),
                ("hazard ratio", got["hazard_ratio"], m["ratio"], 0.25)]
        for label, mine, real, tol in rows:
            d = abs(mine - real)
            flag = "ok" if d <= tol else "MISS"
            if d > tol:
                ok = False
            print(f"    {label:<24} predicted {mine:7.4f}   measured {real:7.4f}"
                  f"   {flag}")
        print(f"    caught                   predicted "
              f"{got['backoff_caught']}/{got['n']}   measured {m['caught']}/"
              f"{'30' if r > 0.5 else '70'}")
        print()
    print("VALIDATION PASSED -- predictions below are worth something."
          if ok else
          "VALIDATION FAILED -- do NOT size an experiment on this tool.")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recall", type=float, default=0.3)
    ap.add_argument("--fpr", type=float, default=0.05)
    ap.add_argument("--validate", action="store_true")
    a = ap.parse_args()
    if a.validate:
        return validate()
    got = pair(a.recall, a.fpr)
    print(f"recall={a.recall} fpr={a.fpr}")
    for k, v in got.items():
        print(f"  {k:<22} {v:.4f}" if isinstance(v, float) else f"  {k:<22} {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
