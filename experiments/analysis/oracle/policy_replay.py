#!/usr/bin/env python3
"""Compare verification policies by replaying the REAL scheduler on logged data.

WHY THIS IS A FAITHFUL REPLAY AND NOT A SIMULATION
Two properties make it possible to ask "what would a different scheduler
have done?" without re-running training:

  1. `pretrain_loss_var` -- the signal the trust EMA is driven by -- is
     logged for EVERY sampled client-round, not only the verified ones.
     Checked over the full population: 4000 of 4000, 0 missing. So when a
     counterfactual policy verifies a client the real run skipped, the
     behaviour score it would have seen is on disk. No imputation.

  2. The cohort for each round is logged (`round_assignments[r]["sampled"]`),
     and cohort sampling does not depend on the verification decision. So
     both policies see exactly the same clients in exactly the same rounds.

This drives `TavsScheduler.schedule_verifications` and
`TavsScheduler.update_trust` directly -- the same code the pipeline runs,
not a reimplementation. Switching policy is a constructor argument.

WHAT IT CANNOT TELL YOU
The model weights are frozen at whatever the original run produced. A
policy that verifies different clients would have aggregated differently,
so later rounds' updates -- and therefore the signal values -- would have
drifted. This replay holds the signal fixed. It is therefore sound for
SCHEDULING questions (who gets checked, how many, is the selection
informative) and says NOTHING about accuracy. For accuracy, run the arm.

Usage:
    python3 experiments/analysis/oracle/policy_replay.py
    python3 experiments/analysis/oracle/policy_replay.py --self-test
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402

DEFAULT_FAMILY = "results/stale_a10_sa40_sr40"


def load_runs(family: Path):
    """One dict per seed: cohorts, signals, ground truth, scheduler config."""
    runs = []
    for f in sorted(family.glob("**/tavs_skip_seed*/pipeline_results.json")):
        d = json.loads(f.read_text())
        tc = d["config"]["tavs_config"]
        noisy = {str(x) for x in d["noisy_client_config_ids"]}
        c2c = {k: str(v) for k, v in d["cid_to_client_config_id"].items()}
        osh = (d["final_trust_state"].get("oracle_signal_history") or {})
        ra = d["round_assignments"]
        rounds = []
        for rk in sorted(ra, key=int):
            cohort = list(ra[rk].get("sampled") or [])
            sig = {}
            for c in cohort:
                e = (osh.get(rk) or {}).get(c) or {}
                v = e.get("pretrain_loss_var")
                if v is not None:
                    sig[c] = float(v)
            rounds.append((int(rk), cohort, sig))
        runs.append({"tc": tc, "rounds": rounds,
                     "is_noisy": {c: (c2c.get(c) in noisy) for c in c2c}})
    return runs


def behaviour_score(raw, lo, hi):
    """The production rescale: linear into [0,1], inverted, clipped."""
    return 1.0 - max(0.0, min(1.0, (raw - lo) / (hi - lo)))


def replay(run, policy, **overrides):
    """Drive the real scheduler over one seed's logged cohorts.

    Returns counts of skipped/verified client-rounds split by ground truth,
    plus how many client-rounds had no signal (so could not be scored).
    """
    tc = run["tc"]
    kw = dict(
        gamma_budget=tc["gamma_budget"], theta_low=tc["theta_low"],
        theta_high=tc["theta_high"], alpha_trust=tc["alpha_trust"],
        tau_ramp=tc.get("tau_ramp", 5.0), k_trust=tc["k_trust"],
        p_decoy=tc["p_decoy"], c_lambda=tc.get("c_lambda", 8.0),
        s_max_appearances=tc["s_max_appearances"],
        s_max_rounds=tc["s_max_rounds"],
        initial_trust=tc.get("initial_trust", 0.25),
        bootstrap_verify_new_clients=tc.get("bootstrap_verify_new_clients",
                                            True),
        streak_score_cutoff=tc.get("streak_score_cutoff", 0.8),
        verification_policy=policy,
    )
    kw.update(overrides)
    sched = TavsScheduler(**kw)

    lo = tc["pretrain_loss_var_rescale_lo"]
    hi = tc["pretrain_loss_var_rescale_hi"]
    out = {"skipped": [0, 0], "verified": [0, 0], "no_signal": 0}
    for rnd, cohort, sig in run["rounds"]:
        V, P, _D = sched.schedule_verifications(cohort, rnd)
        for c in cohort:
            noisy = 1 if run["is_noisy"].get(c) else 0
            out["verified" if c in V else "skipped"][noisy] += 1
        # Feed the real trust update with the real logged signal.
        for c in V:
            if c not in sig:
                out["no_signal"] += 1
                continue
            sched.update_trust(c, behaviour_score(sig[c], lo, hi),
                               was_verified=True, round_num=rnd)
        for c in P:
            sched.update_trust(c, 0.0, was_verified=False, round_num=rnd)
    return out


def summarise(results):
    sk = [sum(r["skipped"][i] for r in results) for i in (0, 1)]
    ve = [sum(r["verified"][i] for r in results) for i in (0, 1)]
    tot = sum(sk) + sum(ve)
    return {
        "total": tot,
        "skipped": sum(sk),
        "skip_rate": sum(sk) / tot if tot else float("nan"),
        "skipped_noisy": sk[1] / sum(sk) if sum(sk) else float("nan"),
        "verified_noisy": ve[1] / sum(ve) if sum(ve) else float("nan"),
        "base_rate": (sk[1] + ve[1]) / tot if tot else float("nan"),
        "no_signal": sum(r["no_signal"] for r in results),
    }


def row(label, s):
    # gap is a difference of two FRACTIONS; report it in percentage points.
    # Printed as f"{gap:+.1f}" it silently showed 0.121 as "+0.1", which
    # read as "no selectivity" when the real figure is +12.1 points.
    gap_pts = (s["verified_noisy"] - s["skipped_noisy"]) * 100.0
    return (f"  {label:<30} {s['skip_rate']:>8.1%} "
            f"{s['skipped_noisy']:>14.1%} {s['verified_noisy']:>14.1%} "
            f"{gap_pts:>+8.1f} pts")


def self_test():
    """The replay must reproduce the live scheduler's own behaviour."""
    # A backoff scheduler with p_min=1.0 must verify everything.
    base = dict(gamma_budget=0.35, theta_low=0.3, theta_high=0.7,
                alpha_trust=0.7, tau_ramp=5.0, k_trust=3)
    s = TavsScheduler(**base, verification_policy="backoff",
                      backoff_p_min=1.0)
    for c in "abcde":
        s.trust_scores[c] = 0.9
        s.join_rounds[c] = 1
        s.clean_streaks[c] = 20
        s.last_verified_round[c] = 19
    V, P, _ = s.schedule_verifications(list("abcde"), 20)
    assert len(V) == 5 and not P, (len(V), len(P))
    # And p_min=0 with a long streak must skip nearly everything.
    s2 = TavsScheduler(**base, verification_policy="backoff",
                       backoff_p_min=0.0, backoff_s=1.0)
    for c in "abcdefghij":
        s2.trust_scores[c] = 0.9
        s2.join_rounds[c] = 1
        s2.clean_streaks[c] = 999
        s2.last_verified_round[c] = 19
    V2, P2, _ = s2.schedule_verifications(list("abcdefghij"), 20)
    assert len(P2) >= 9, (len(V2), len(P2))
    # Backoff must still honour the bootstrap gate.
    s3 = TavsScheduler(**base, verification_policy="backoff",
                       backoff_p_min=0.0)
    s3.trust_scores["new"] = 0.9
    s3.join_rounds["new"] = 1
    s3.clean_streaks["new"] = 999          # never verified: no last_verified
    V3, P3, _ = s3.schedule_verifications(["new"], 20)
    assert V3 == {"new"} and not P3, (V3, P3)
    print("✓ self-test passed: p_min bounds, backoff skipping, bootstrap gate")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--family", type=Path, default=ROOT / DEFAULT_FAMILY)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return 0 if self_test() else 1

    runs = load_runs(args.family)
    if not runs:
        print(f"no runs under {args.family}")
        return 1

    print(f"Replaying {len(runs)} seeds from {args.family.name} through the "
          f"REAL scheduler.\nSignal is the logged pretrain_loss_var for every "
          f"sampled client-round.\n")
    print(f"  {'policy':<30} {'skip rate':>8} {'skipped noisy':>14} "
          f"{'verified noisy':>14} {'selectivity':>13}")
    print("  " + "-" * 86)

    configs = [
        ("tiered (today)", "tiered", {}),
        ("tiered, budget off (g=1.0)", "tiered", {"gamma_budget": 1.0}),
        ("backoff s=1.0 p_min=0.05", "backoff", {}),
        ("backoff s=1.0 p_min=0.15", "backoff", {"backoff_p_min": 0.15}),
        ("backoff s=0.75 p_min=0.05", "backoff", {"backoff_s": 0.75}),
        ("backoff s=0.5 p_min=0.05", "backoff", {"backoff_s": 0.5}),
        ("backoff TRUST-keyed s=1.0", "backoff", {"backoff_key": "trust"}),
        ("backoff TRUST-keyed s=0.75", "backoff",
         {"backoff_key": "trust", "backoff_s": 0.75}),
        ("backoff TRUST-keyed k_scale=50", "backoff",
         {"backoff_key": "trust", "backoff_k_scale": 50.0}),
    ]
    base = None
    for label, policy, ov in configs:
        s = summarise([replay(r, policy, **ov) for r in runs])
        if base is None:
            base = s
        print(row(label, s))
        if s["no_signal"]:
            print(f"      (!) {s['no_signal']} verified client-rounds had no "
                  f"logged signal and could not be scored")

    print(f"\n  base rate of noisy client-rounds: {base['base_rate']:.1%} "
          f"of {base['total']}")
    print("\n  selectivity = (noisy share among VERIFIED) - (among SKIPPED).")
    print("  0 means checking is uncorrelated with who is actually noisy;")
    print("  higher means checks land on the clients that need them.")
    print("\n  CAVEAT: weights are frozen at the original run's trajectory, so")
    print("  this is sound for scheduling questions and says NOTHING about")
    print("  accuracy. For accuracy, run the arm.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
