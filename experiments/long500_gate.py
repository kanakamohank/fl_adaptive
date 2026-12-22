#!/usr/bin/env python3
"""Gate for the 500-round campaign, and the matched-cost baseline rate.

Two jobs:

1. Decide whether the campaign is worth continuing. A 500-round cell costs
   roughly an hour, so before spending that on the remaining cells we check
   the first one actually exercised the mechanism:
     * attacks were executed at all (``attack_execution.executed > 0``),
     * at least one attacker was ever at risk of detection, and
     * detection delays are not almost entirely censored.
   A censored delay is one where the run ended before the attacker was
   caught, so it carries no information about *how long* detection took.
   If nearly every delay is censored the delay comparison is unmeasurable
   at this horizon and more cells will not fix it.

2. Print the realised verification rate. The fixed-rate baseline is only a
   fair comparison at *matched cost*, so its ``--uniform-verify-p`` must be
   the rate the backoff cells actually spent, not a round number. The rate
   is computed from the scheduler's own per-round log
   (``scheduling_history``: ``num_verified`` over ``cohort_size``), the
   same field the strategy writes during the run.

Exit status: 0 gate passed, 1 gate failed, 2 nothing to read.
Reads only; writes nothing.
"""
from __future__ import annotations

import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cell_identity import attack_tag  # noqa: E402

RESULTS_GLOB = os.environ.get(
    "LONG500_GLOB", "results/long500/**/pipeline_results.json")
MAX_CENSORED_FRACTION = 0.9


def _rescale_eq(stored: str, wanted: str) -> bool:
    """Compare rescale windows NUMERICALLY, not as strings.

    "0.5,20" and "0.5,20.0" are the same experiment, but a string compare
    calls them different and the caller then reports "no results to match
    against" -- a silent skip that looks like missing data rather than a
    typo. Anything unparseable falls back to the string compare rather than
    matching everything.
    """
    try:
        a = [float(x) for x in str(stored).split(",")]
        b = [float(x) for x in str(wanted).split(",")]
    except (TypeError, ValueError):
        return str(stored) == str(wanted)
    return len(a) == len(b) and all(abs(x - y) < 1e-9 for x, y in zip(a, b))


def verification_rate(doc: dict) -> tuple[int, int, int]:
    """Verified client-rounds over decided client-rounds, from the round log.

    The denominator is ``num_verified + num_promoted``, which is exactly what
    ``pilot_skip_comparison.run_one`` uses for ``observed_skip_rate``
    (experiments/pilot_skip_comparison.py:640-643). Deliberately NOT
    ``cohort_size``: a cohort entry can be neither verified nor promoted,
    so the two denominators differ and mixing them would make this rate
    disagree with the skip rate the pilot reports for the same run.
    ``cohort_size`` is returned as well so the gap is visible rather than
    silently assumed to be zero.
    """
    verified = promoted = cohort = 0
    for row in doc.get("scheduling_history") or []:
        verified += int(row.get("num_verified") or 0)
        promoted += int(row.get("num_promoted") or 0)
        cohort += int(row.get("cohort_size") or 0)
    return verified, verified + promoted, cohort


def describe(path: str) -> dict:
    doc = json.load(open(path))
    ae = doc.get("attack_execution") or {}
    dd = doc.get("detection_delay") or {}
    # Key paths verified against a real pipeline_results.json: the schedule
    # settings live under config.tavs_config, and the horizon is
    # config.num_rounds (not config.rounds, which is the CLI flag's name).
    cfg = doc.get("config") or {}
    tavs = cfg.get("tavs_config") or {}
    verified, client_rounds, cohort_rounds = verification_rate(doc)
    at_risk = int(dd.get("attackers_at_risk") or 0)
    censored = int(dd.get("censored") or 0)
    return {
        "path": path,
        "verification_policy": tavs.get("verification_policy"),
        "backoff_s": tavs.get("backoff_s"),
        "backoff_p_min": tavs.get("backoff_p_min"),
        "num_rounds": cfg.get("num_rounds"),
        "theta_low": float(tavs.get("theta_low", 0.3)),
        "noise_fraction": float(cfg.get("label_noise_client_fraction") or 0.0),
        "detector": str(tavs.get("detector_mode") or "bvd"),
        # Two synthetic cells at different recalls are different
        # experiments. Keying on detector_mode alone would let a recall-0.3
        # cell set the matched rate for a recall-0.5 arm, which is the
        # arm-forking failure that cost 3 cells earlier in this campaign.
        "det_recall": float(tavs.get("synthetic_detector_recall", 1.0)),
        "det_fpr": float(tavs.get("synthetic_detector_fpr", 0.0)),
        # A no-attack control shares every other setting with its
        # attacked arm, so without this its cost is averaged into the
        # matched rate and the uniform arm forks on the next run.
        "byz": float(cfg.get("byzantine_fraction") or 0.0),
        # Whether BVD's reference centre came from all sampled clients or only
        # the verified ones. This CHANGES THE DETECTOR, so a repaired cell's
        # cost must not be averaged into an unrepaired arm's matched rate --
        # that would move the uniform arm's p and fork it, the same failure as
        # floor / tlow+noise / rescale / detector+recall / byz.
        "refall": bool(tavs.get("bvd_reference_all_sampled", False)),
        # WHICH ATTACK. A sign_flip cell's cost must not be averaged into an
        # ALIE arm's matched rate -- that moves the uniform arm's p and forks
        # it, the same failure as every field above. Shared definition in
        # cell_identity.py so this script, analyse_long500.py and
        # verify_claims.py cannot disagree.
        "atk": attack_tag(cfg),
        "rescale": (f'{float(tavs.get("pretrain_loss_var_rescale_lo", 0.5))},'
                    f'{float(tavs.get("pretrain_loss_var_rescale_hi", 3.0))}'),
        "attacks_attempted": ae.get("attempted"),
        "attacks_executed": ae.get("executed"),
        "attackers_at_risk": at_risk,
        "delays_censored": censored,
        "censored_fraction": (censored / at_risk) if at_risk else None,
        "mean_delay_appearances": dd.get("mean_delay_appearances"),
        "verified_client_rounds": verified,
        "decided_client_rounds": client_rounds,
        "cohort_client_rounds": cohort_rounds,
        "verification_rate": (verified / client_rounds) if client_rounds else None,
        "observed_skip_rate": (
            (client_rounds - verified) / client_rounds) if client_rounds else None,
    }


def main() -> int:
    paths = sorted(glob.glob(RESULTS_GLOB, recursive=True))
    if not paths:
        print(f"NO RESULTS under {RESULTS_GLOB} -- nothing to gate.")
        return 2

    cells = [describe(p) for p in paths]

    # Machine-readable mode for run_long500_uniform.sh: one "<s> <rate>" line
    # per BACKOFF cell, so the fixed-rate arm can be matched to the cost each
    # cell really spent. Averaging across cells with different s would match
    # no cell correctly, so the rates are kept separate and printed per s.
    if "--floor-rates" in sys.argv:
        # The roll probability a FLOOR-ENABLED fixed-rate arm needs so its
        # TOTAL cost matches backoff's. The floor fires before the roll and
        # `continue`s (algo1_tavs_scheduler.py:511-514), so forced checks add
        # ON TOP of the roll: total = f + (1-f)*p, where f is the share of
        # client-rounds forced. Copying backoff's total rate into
        # --uniform-verify-p would therefore OVERSHOOT the cost it is meant
        # to match. Estimated from the backoff cells' own f; the floor
        # population can differ between arms, so the realised cost must be
        # checked afterwards and the cell re-run if it misses.
        want_tl = os.environ.get("LONG500_THETA_LOW")
        want_nz = os.environ.get("LONG500_NOISE")
        want_rs = os.environ.get("LONG500_RESCALE")
        by_s: dict[float, list[tuple[float, float]]] = {}
        for c in cells:
            if c["verification_policy"] != "backoff" or c["backoff_s"] is None:
                continue
            if want_tl is not None and abs(c["theta_low"] - float(want_tl)) > 1e-9:
                continue
            if want_nz is not None and abs(c["noise_fraction"] - float(want_nz)) > 1e-9:
                continue
            if want_rs is not None and not _rescale_eq(c["rescale"], want_rs):
                continue
            doc = json.load(open(c["path"]))
            dec = sum(int(r.get("num_decoys") or 0)
                      for r in doc["scheduling_history"])
            total = c["decided_client_rounds"]
            forced = (c["verified_client_rounds"] - dec) / total
            by_s.setdefault(c["backoff_s"], []).append(
                (c["verification_rate"], forced))
        for s in sorted(by_s):
            tgt = sum(x for x, _ in by_s[s]) / len(by_s[s])
            f = sum(y for _, y in by_s[s]) / len(by_s[s])
            if f >= tgt:
                print(f"# s={s}: forced share {f:.4f} already meets or exceeds"
                      f" the target {tgt:.4f}; a floor-enabled fixed rate"
                      f" cannot match this cost downward.", file=sys.stderr)
                continue
            print(f"{s} {(tgt - f) / (1 - f):.4f}")
            print(f"# s={s}: target total {tgt:.4f}, forced {f:.4f}"
                  f" -> roll p {(tgt - f) / (1 - f):.4f}", file=sys.stderr)
        return 0 if by_s else 2

    if "--rates" in sys.argv:
        # One rate per s, averaged over that s's seeds. Averaging ACROSS
        # seeds of the same s is right -- they are replicates of one
        # configuration. Averaging across different s would not be, so the
        # values stay separate by s. The spread over seeds goes to stderr so
        # a wide one is visible rather than hidden behind the mean.
        # Filter to one configuration. Cells that differ in the trust floor
        # or the noise fraction are DIFFERENT EXPERIMENTS and their costs
        # must not be averaged together: a floorless cell and a floored one
        # at the same s have very different rates, and matching a fixed rate
        # to their mean would match neither.
        want_tl = os.environ.get("LONG500_THETA_LOW")
        want_nz = os.environ.get("LONG500_NOISE")
        want_rs = os.environ.get("LONG500_RESCALE")
        # A cell run against a different detector is a different
        # experiment; its cost must not be averaged into the match.
        want_dt = os.environ.get("LONG500_DETECTOR")
        want_dr = os.environ.get("LONG500_DET_RECALL")
        want_df = os.environ.get("LONG500_DET_FPR")
        # Default to attacked cells only. A control (byz=0) must never
        # contribute to a matched verification rate.
        want_bz = os.environ.get("LONG500_BYZ", "0.2")
        # Default to unrepaired cells, matching every cell on disk today.
        want_ra = os.environ.get("LONG500_REFALL", "0")
        # Default to ALIE, the attack every attacked cell on disk uses. Set
        # LONG500_ATK=sign_flip when matching a rate for that arm, or "" to
        # disable the filter.
        want_atk = os.environ.get("LONG500_ATK", "alie")
        by_s: dict[float, list[float]] = {}
        for c in cells:
            if c["verification_policy"] != "backoff":
                continue
            s, r = c["backoff_s"], c["verification_rate"]
            if s is None or r is None:
                continue
            if want_tl is not None and abs(c["theta_low"] - float(want_tl)) > 1e-9:
                continue
            if want_nz is not None and abs(c["noise_fraction"] - float(want_nz)) > 1e-9:
                continue
            if want_rs is not None and not _rescale_eq(c["rescale"], want_rs):
                continue
            if want_dt is not None and c["detector"] != want_dt:
                continue
            if want_dr is not None and abs(c["det_recall"] - float(want_dr)) > 1e-9:
                continue
            if want_df is not None and abs(c["det_fpr"] - float(want_df)) > 1e-9:
                continue
            if want_bz is not None and abs(c["byz"] - float(want_bz)) > 1e-9:
                continue
            if want_ra is not None and c["refall"] != (want_ra not in ("0", "", "false")):
                continue
            if want_atk and c["atk"] != want_atk:
                continue
            by_s.setdefault(s, []).append(r)
        if (want_tl, want_nz) != (None, None):
            print(f"# filtered to theta_low={want_tl} noise={want_nz}",
                  file=sys.stderr)
        for s in sorted(by_s):
            rs = by_s[s]
            print(f"{s} {sum(rs) / len(rs):.4f}")
            print(f"# s={s}: {len(rs)} seed(s), rates"
                  f" {', '.join(f'{r:.4f}' for r in sorted(rs))}"
                  f"  spread {max(rs) - min(rs):.4f}", file=sys.stderr)
        return 0 if by_s else 2

    for c in cells:
        print(json.dumps(c, indent=2, default=str))

    # Gate on the most recently written cell, which is the one just finished.
    newest = max(cells, key=lambda c: os.path.getmtime(c["path"]))
    executed = int(newest["attacks_executed"] or 0)
    at_risk = int(newest["attackers_at_risk"] or 0)
    frac = newest["censored_fraction"]

    checks = {
        "attacks executed > 0": executed > 0,
        "attackers at risk > 0": at_risk > 0,
        f"censored fraction < {MAX_CENSORED_FRACTION}": (
            frac is not None and frac < MAX_CENSORED_FRACTION),
    }
    print("\nGATE on", newest["path"])
    for name, ok in checks.items():
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")

    rate = newest["verification_rate"]
    if newest["verification_policy"] != "backoff":
        # A uniform cell's own rate is not a target to match -- it IS the
        # matched arm. Printing it here would invite matching a fixed rate
        # to a fixed rate.
        print(f"\n(newest cell is policy '{newest['verification_policy']}',"
              " so no matched-cost rate is printed; run with --rates for the"
              " backoff cells' rates.)")
    elif rate is not None:
        print(f"\nMatched-cost baseline: --uniform-verify-p {rate:.4f}"
              f"  ({newest['verified_client_rounds']}"
              f"/{newest['decided_client_rounds']} client-rounds verified)")
        print("Use the rate from the backoff cell you are comparing against,"
              " not an average over cells with different s.")

    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
