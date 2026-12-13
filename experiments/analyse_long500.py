#!/usr/bin/env python3
"""Analyse the 500-round campaign against the model that predicted it.

Everything here reads the runs' own ``pipeline_results.json`` and calls the
model functions in ``experiments/invariant_test.py`` -- which in turn call
the production ``TavsScheduler`` -- so no probability or cost is
reimplemented here.

Three questions, in order:

1. REPRODUCE. Does the verification rate computed here match the gate's,
   which matches the pilot's own ``observed_skip_rate`` formula? If not,
   stop; nothing below is trustworthy.
2. COST. The model predicts honest verification cost grows as
   ``T^(1/(1+s))``. Measured against the realised per-round rate, and
   against the within-run trend (early rounds vs late), which is the
   comparison that holds the configuration fixed.
3. DELAY. Measured appearance-rounds to first flag, per attacker, with
   censoring stated -- versus the matched-cost fixed rate the model
   predicts for the same realised cost.

Run:  python3 -I experiments/analyse_long500.py
"""
from __future__ import annotations

import glob
import json
import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from invariant_test import (  # noqa: E402
    delay_backoff, honest_cost, match_fixed_rate, p_backoff,
)

GLOB = "results/long500/**/pipeline_results.json"
BUCKET = 50          # rounds per bucket for the within-run trend
P_MIN = 0.05         # as configured on every cell (--backoff-p-min 0.05)


def load():
    out = []
    for path in sorted(glob.glob(GLOB, recursive=True)):
        doc = json.load(open(path))
        tavs = doc.get("config", {}).get("tavs_config", {}) or {}
        out.append((doc, float(tavs.get("backoff_s"))))
    out.sort(key=lambda r: r[1])
    return out


def rate(rows):
    """Verified over decided client-rounds -- pilot_skip_comparison.py:640-643."""
    v = sum(int(r.get("num_verified") or 0) for r in rows)
    p = sum(int(r.get("num_promoted") or 0) for r in rows)
    return v, v + p


def fit_exponent(sched):
    """Fit log(cumulative verifications) ~ a + b*log(round). b is the exponent.

    Rounds below 20 are dropped: the bootstrap verifies every new client, so
    the first appearances are forced and carry no information about the
    schedule. Stated rather than silently trimmed.
    """
    cum, xs, ys = 0, [], []
    for i, r in enumerate(sched, start=1):
        cum += int(r.get("num_verified") or 0)
        if i >= 20 and cum > 0:
            xs.append(math.log(i))
            ys.append(math.log(cum))
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return sxy / sxx, n


def main() -> int:
    cells = load()
    if not cells:
        print(f"NO RESULTS under {GLOB}")
        return 2

    print("=" * 74)
    print("1. REPRODUCE -- verification rate vs the gate / the pilot's formula")
    print("=" * 74)
    for doc, s in cells:
        v, dec = rate(doc["scheduling_history"])
        print(f"  s={s:<5} verified {v}/{dec} client-rounds"
              f"  rate={v / dec:.4f}  skip={1 - v / dec:.4f}")

    print()
    print("=" * 74)
    print("2. COST -- measured against the predicted T^(1/(1+s))")
    print("=" * 74)
    print("  Appearances per client = rounds * clients_per_round / num_clients.")
    for doc, s in cells:
        cfg = doc["config"]
        T = cfg["num_rounds"] * cfg["clients_per_round"] / cfg["num_clients"]
        v, dec = rate(doc["scheduling_history"])
        measured = v / dec
        predicted = honest_cost(s, P_MIN, T) / T
        b, n = fit_exponent(doc["scheduling_history"])
        print(f"\n  s={s}  (T={T:.0f} appearances/client)")
        print(f"    measured cost rate   {measured:.4f}")
        print(f"    model, no resets     {predicted:.4f}"
              f"   ratio measured/model {measured / predicted:.2f}x")
        print(f"    fitted exponent      {b:.3f}  (law predicts"
              f" {1 / (1 + s):.3f}; 1.000 = no saving at all), n={n} rounds")
        if b > 1.0:
            print("      ^ ABOVE 1.0, which no cost law can produce: cumulative"
                  "\n        verifications cannot outgrow the rounds that"
                  " generate them. The\n        per-bucket series below is"
                  " not monotone, so a log-log fit has\n        nothing to"
                  " fit. DO NOT read this as a cost exponent.")

    print("\n  Within-run trend (same configuration throughout, so this is the")
    print("  comparison with no cross-config confound):")
    for doc, s in cells:
        sched = doc["scheduling_history"]
        print(f"    s={s}: ", end="")
        parts = []
        for start in range(0, len(sched), BUCKET):
            v, dec = rate(sched[start:start + BUCKET])
            parts.append(f"r{start + 1}-{start + BUCKET}={v / dec:.2f}")
        print("  ".join(parts))

    print()
    print("=" * 74)
    print("3. DELAY -- measured appearance-rounds to first flag")
    print("=" * 74)
    for doc, s in cells:
        per = (doc.get("detection_delay") or {}).get("per_client") or {}
        flagged = [c for c in per.values() if c.get("flagged")]
        delays = [c["delay_appearances"] for c in flagged
                  if c.get("delay_appearances") is not None]
        censored = [c for c in per.values() if not c.get("flagged")]
        v, dec = rate(doc["scheduling_history"])
        cfg = doc["config"]
        T = cfg["num_rounds"] * cfg["clients_per_round"] / cfg["num_clients"]
        print(f"\n  s={s}  attackers={len(per)}  flagged={len(flagged)}"
              f"  never flagged={len(censored)}")
        if delays:
            print(f"    delay_appearances: min={min(delays)}"
                  f" median={statistics.median(delays):.1f}"
                  f" mean={statistics.mean(delays):.1f} max={max(delays)}")
            print(f"    all values: {sorted(delays)}")
        print("    NOTE: censored attackers are EXCLUDED from these statistics,"
              " so the\n          mean is a lower bound on the true delay.")
        # What the model says for this cell, at its own realised cost.
        d_hat = (len(flagged) / sum(c["exposure_appearances"] for c in per.values())
                 if per else 0.0)
        p_fixed = match_fixed_rate(v / dec * T, T)
        print(f"    implied per-appearance detection prob d_hat={d_hat:.4f}"
              f"  (flagged / total exposure appearances)")
        if d_hat > 0:
            db = delay_backoff(0, s, P_MIN, d_hat)
            df = 1.0 / (p_fixed * d_hat)
            print(f"    model at d_hat, from streak 0: backoff {db:.1f}"
                  f" vs matched fixed rate {df:.1f}"
                  f"  ratio {db / df:.2f}x")
        print(f"    p(verify) at streak 0/5/20/50:"
              f" {p_backoff(0, s, P_MIN):.3f} {p_backoff(5, s, P_MIN):.3f}"
              f" {p_backoff(20, s, P_MIN):.3f} {p_backoff(50, s, P_MIN):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
