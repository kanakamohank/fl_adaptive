#!/usr/bin/env python3
"""Analyse the 500-round campaign: backoff vs a cost-matched fixed rate.

Everything reads the runs' own ``pipeline_results.json``. Any schedule
probability comes from ``experiments/invariant_test.py``, which calls the
production ``TavsScheduler``; none is reimplemented here.

A cell is identified by its POLICY first. ``backoff_s`` is present in every
config whatever the policy -- a uniform cell carries the default 1.0, which
means nothing -- so grouping on it alone silently merges uniform cells into
the backoff arm and mislabels a uniform cell matched to s=0.5 as s=1.0.
Cells are therefore keyed on (policy, s) for backoff and (policy, p) for
uniform, and each uniform cell is matched back to the backoff s whose
realised cost it was set from.

Censoring is handled explicitly. An attacker never flagged within the run
has no delay, so a mean over flagged attackers only is biased downward and
is NOT the comparison statistic. The headline comparison is the flag rate
per attacker-appearance-at-risk, which uses every attacker including the
censored ones.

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

from invariant_test import honest_cost  # noqa: E402
from cell_identity import attack_tag  # noqa: E402

GLOB = "results/long500/**/pipeline_results.json"
BUCKET = 100
P_MIN = 0.05


def cost(rows):
    """Verified over decided client-rounds -- pilot_skip_comparison.py:640-643."""
    v = sum(int(r.get("num_verified") or 0) for r in rows)
    p = sum(int(r.get("num_promoted") or 0) for r in rows)
    return v, v + p


def load():
    cells = []
    for path in sorted(glob.glob(GLOB, recursive=True)):
        doc = json.load(open(path))
        cfg, tavs = doc["config"], doc["config"]["tavs_config"]
        pol = tavs["verification_policy"]
        v, dec = cost(doc["scheduling_history"])
        per = (doc.get("detection_delay") or {}).get("per_client") or {}
        flagged = [c for c in per.values() if c.get("flagged")]
        cells.append({
            "policy": pol,
            # Only meaningful for backoff; a uniform cell carries the default.
            "s": tavs["backoff_s"] if pol == "backoff" else None,
            "p": tavs.get("uniform_verify_p") if pol == "uniform" else None,
            "floor": bool(tavs.get("uniform_apply_trust_floor"))
                     if pol == "uniform" else True,
            # theta_low and the noise fraction define WHICH EXPERIMENT a cell
            # belongs to. Two backoff cells at the same s but different
            # theta_low are different rungs of the ladder; grouping without
            # them would average a floorless clean cell together with a
            # floored noisy one and report the mean as if it were one arm.
            "tlow": float(tavs.get("theta_low", 0.3)),
            "noise": float(cfg.get("label_noise_client_fraction") or 0.0),
            # The rescale window decides where the streak-reset threshold
            # sits, so two cells identical in s, theta_low and noise are
            # still different experiments if it differs. Leaving it out of
            # the key merged rung 1 and rung 1b into one arm reporting
            # seeds [1,1,2,2,3,3] and a cost range of [0.209, 0.790].
            "rs": (f'{float(tavs.get("pretrain_loss_var_rescale_lo", 0.5)):g},'
                   f'{float(tavs.get("pretrain_loss_var_rescale_hi", 3.0)):g}'),
            # THE DETECTOR IS PART OF THE EXPERIMENT'S IDENTITY. A cell run
            # against detector_mode="synthetic" (a coin weighted on ground
            # truth) is not the same arm as one run against real BVD, however
            # identical its scheduler settings. Leaving these out pooled the
            # synthetic recall-0.3/0.5/0.9 backoff cells into the BVD backoff
            # arm: the rung-1b comparison then reported 150 attackers instead
            # of 70, never-caught 16 instead of 14, cost 0.2354 instead of
            # 0.2130, and a log-rank p of 0.134 on a contaminated arm.
            # verify_claims.py has carried these two fields for this reason;
            # this file did not, and the two disagreed.
            "det": str(tavs.get("detector_mode") or "bvd"),
            "recall": float(tavs.get("synthetic_detector_recall", 1.0)),
            # WHETHER ATTACKERS EXIST. A no-attack control run (BYZ=0) is
            # identical to its attacked arm in every other setting -- that is
            # the point of a control -- so without this field its key is
            # BYTE-IDENTICAL to the attacked arm's and it is silently pooled
            # into it. The accuracy delta the control exists to enable would
            # then be computed from an arm that is 30% control. Fifth field
            # added to this key for this class of bug, after floor,
            # tlow+noise, rescale, and detector+recall.
            "byz": float(cfg.get("byzantine_fraction") or 0.0),
            # A repaired detector is a different experiment. Sixth field
            # added to this key for this class of bug, after floor,
            # tlow+noise, rescale, detector+recall, and byz.
            "refall": bool(tavs.get("bvd_reference_all_sampled", False)),
            # WHICH ATTACK. ALIE is too weak for exposure to cost measurable
            # accuracy (verify_damage_before_detection.py), so a stronger
            # attack arm is the next experiment -- and without this field a
            # sign_flip cell would be pooled into the ALIE arm, because it
            # differs in no other key. Seventh field added to this key for
            # this class of bug, after floor, tlow+noise, rescale,
            # detector+recall, byz and refall. The canonical definition is in
            # cell_identity.py so this is the LAST place it has to be added
            # by hand.
            "atk": attack_tag(cfg),
            "seed": int(path.split("seed")[-1].split("/")[0]),
            "rate": v / dec,
            "T": cfg["num_rounds"] * cfg["clients_per_round"] / cfg["num_clients"],
            "attackers": len(per),
            "flagged": len(flagged),
            "exposure": sum(c["exposure_appearances"] for c in per.values()),
            "delays": sorted(c["delay_appearances"] for c in flagged
                             if c.get("delay_appearances") is not None),
            # decoy == verified via the roll (algo1_tavs_scheduler.py:553-558
            # for backoff, 516-521 for uniform); bootstrap and the theta_low
            # floor add to V and `continue` BEFORE the roll, so
            # verified-minus-decoy is exactly the forced count.
            "roll_rate": (sum(int(r.get("num_decoys") or 0)
                              for r in doc["scheduling_history"])
                          / max(1, sum(int(r.get("num_decoys") or 0)
                                       + int(r.get("num_promoted") or 0)
                                       for r in doc["scheduling_history"]))),
            "roll_share": (sum(int(r.get("num_decoys") or 0)
                               for r in doc["scheduling_history"]) / max(1, v)),
            "prov": doc.get("provenance") or {},
            "acc": doc["server_accuracies"][-20:],
            "sched": doc["scheduling_history"],
            "per": per,
        })
    return cells


def group(cells):
    g: dict[tuple, list] = {}
    for c in cells:
        key = (("backoff", c["s"], True, c["tlow"], c["noise"], c["rs"],
                c["det"], c["recall"], c["byz"], c["refall"], c["atk"])
               if c["policy"] == "backoff"
               else ("uniform", c["p"], c["floor"], c["tlow"], c["noise"],
                     c["rs"], c["det"], c["recall"], c["byz"], c["refall"],
                     c["atk"]))
        g.setdefault(key, []).append(c)
    return g


def agg(rows, k):
    vals = [r[k] for r in rows]
    return sum(vals) / len(vals), min(vals), max(vals)


def logrank(a, b):
    """Two-sample log-rank on (time, event) pairs; returns (z, p).

    Written out rather than quoted from a review: a p-value with no code
    behind it is not reproducible. Censored attackers contribute time at
    risk and no event, which is the point -- an arm that leaves more
    attackers uncaught must not be rewarded for it.
    """
    times = sorted({t for t, e in a + b if e == 1})
    O = E = V = 0.0
    for tm in times:
        n1 = sum(1 for t, _ in a if t >= tm)
        n2 = sum(1 for t, _ in b if t >= tm)
        n = n1 + n2
        d1 = sum(1 for t, e in a if t == tm and e == 1)
        d = d1 + sum(1 for t, e in b if t == tm and e == 1)
        if n < 2 or d == 0:
            continue
        O += d1
        E += d * n1 / n
        V += d * (n1 / n) * (n2 / n) * (n - d) / (n - 1)
    if V <= 0:
        return float("nan"), float("nan")
    z = (O - E) / math.sqrt(V)
    return z, 2 * (1 - 0.5 * (1 + math.erf(abs(z) / math.sqrt(2))))


def survival(rows):
    """(time, event) per attacker: delay if caught, else exposure, censored."""
    out = []
    for r in rows:
        for c in r["per"].values():
            if c.get("flagged") and c.get("delay_appearances") is not None:
                out.append((c["delay_appearances"], 1))
            else:
                out.append((c["exposure_appearances"], 0))
    return out


def main() -> int:
    cells = load()
    if not cells:
        print(f"NO RESULTS under {GLOB}")
        return 2
    g = group(cells)

    # Match each uniform cell back to the backoff s whose cost it was set from.
    # Keyed by (detector, recall, s): a cross-detector fallback would pair a
    # BVD uniform cell with a synthetic-detector backoff cell, which is the
    # contamination this file's grouping bug used to produce silently.
    back_rate = {(d, rc, _bz, _ra, _atk, s):
                 sum(r["rate"] for r in rows) / len(rows)
                 for (pol, s, _f, _t, _n, _r, d, rc, _bz, _ra, _atk), rows
                 in g.items()
                 if pol == "backoff"}
    # Match on REALISED cost, not on the nominal p. A floor-enabled arm's p is
    # a roll probability, not its total cost, so matching on p would attach it
    # to the wrong backoff cell.
    matched = {}
    for (pol, p, f, tl, nz, rs, det, rc, byz, refall, atk), rows in g.items():
        if pol != "uniform":
            continue
        realised = sum(r["rate"] for r in rows) / len(rows)
        # Match within the same rung: a clean floorless arm must not be
        # matched to a noisy floored backoff cell.
        # Match within the same rung AND the same detector. A uniform cell
        # run against synthetic recall 0.5 must never be matched to a
        # backoff cell run against real BVD.
        same = {s: r for (pol2, s, _f2, t2, n2, r2, d2, rc2, bz2, ra2, at2),
                rows2 in g.items()
                for r in [sum(x["rate"] for x in rows2) / len(rows2)]
                if pol2 == "backoff" and abs(n2 - nz) < 1e-9 and r2 == rs
                and d2 == det and abs(rc2 - rc) < 1e-9
                and abs(bz2 - byz) < 1e-9 and ra2 == refall
                # ... and the SAME ATTACK. A uniform cell run against
                # sign_flip must never be matched to an ALIE backoff cell:
                # that pairs two different experiments at matched cost and
                # reports the difference as a scheduling effect.
                and at2 == atk}
        # Fallback stays inside the same detector. If there is no backoff
        # cell at this detector, there is no honest match -- skip the cell
        # rather than pair it across detectors.
        pool = same or {s: v
                        for (d2, rc2, bz2, ra2, at2, s), v in back_rate.items()
                        if d2 == det and abs(rc2 - rc) < 1e-9
                        and abs(bz2 - byz) < 1e-9 and ra2 == refall
                        and at2 == atk}
        if not pool:
            continue
        matched[(p, f, tl, nz, rs, det, rc, byz, refall, atk)] = min(
            pool, key=lambda s: abs(pool[s] - realised))

    print("=" * 78)
    print("CELLS  (policy keyed first: backoff_s on a uniform cell is a default,")
    print("        not a setting, so it is shown as '-')")
    print("=" * 78)
    for (pol, key, f, tl, nz, rs, det, rc, byz, refall, atk), rows in sorted(
            g.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][6],
                                       kv[0][7], kv[0][5], kv[0][4])):
        seeds = sorted(r["seed"] for r in rows)
        m, lo, hi = agg(rows, "rate")
        dtag = det if det == "bvd" else f"{det}-r{rc:g}"
        if byz <= 0:
            dtag += " NO-ATTACK CONTROL"
        if refall:
            dtag += " REPAIRED-DETECTOR"
        # WHICH ATTACK. Without this two arms print IDENTICAL labels and
        # are told apart only by cost -- the key separates them correctly
        # but the report does not, which is its own kind of silent pooling.
        if atk not in ("alie", "none"):
            dtag += f" ATK-{atk}"
        rung = f"tlow={tl} noise={nz} rs={rs} det={dtag}"
        label = (f"backoff s={key} [{rung}]" if pol == "backoff" else
                 f"uniform p={key}{'+floor' if f else ''} [{rung}]")
        print(f"  {label:<46} seeds={seeds}"
              f"  cost={m:.4f} [{lo:.4f},{hi:.4f}]")

    # A comparison that spans machines or library versions is confounded.
    # Cells written before provenance was recorded show as "unknown"; that is
    # a gap to state, not one to paper over.
    hosts = {}
    for c in cells:
        pr = c["prov"]
        tag = (f"{pr.get('hostname', '?')} torch{pr.get('torch', '?')}"
               f" flwr{pr.get('flwr', '?')}") if pr else "unknown (pre-provenance)"
        hosts.setdefault(tag, 0)
        hosts[tag] += 1
    print("\n  PROVENANCE:")
    for tag, n in sorted(hosts.items()):
        print(f"    {n:>3} cells  {tag}")
    if len(hosts) > 1:
        print("    WARNING: cells come from more than one machine or library")
        print("    version. Any comparison spanning them carries that as a")
        print("    confound; check it with a repeated cell before trusting it.")

    print()
    print("=" * 78)
    print("1. COST -- measured vs the predicted T^(1/(1+s))")
    print("=" * 78)
    print("  The ARM-WIDE rate is mechanism-independent: applied to the")
    print("  fixed-rate arm, which contains no backoff, it returns the same")
    print("  ratio. The roll-conditional rate -- P(verify | reached the roll)")
    print("  -- is the only rate the backoff rule governs, so it is the")
    print("  comparison. Both are printed; only the second is a finding.\n")
    for (pol, s, _f, tl, nz, rs, det, rc, byz, refall, atk), rows in sorted(
            g.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if pol != "backoff":
            continue
        T = rows[0]["T"]
        m, lo, hi = agg(rows, "rate")
        # NOT `rc`: that name holds the detector recall unpacked above, and
        # shadowing it made the arm label below unprintable.
        rolls = [r["roll_rate"] for r in rows]
        rcm = sum(rolls) / len(rolls)
        pred = honest_cost(s, P_MIN, T) / T
        dtag = det if det == "bvd" else f"{det}-r{rc:g} GROUND-TRUTH"
        print(f"  s={s:<5} [tlow={tl} noise={nz} rs={rs} det={dtag}]"
              f" arm-wide rate {m:.4f}"
              f" ({m / pred:.2f}x model -- NOT a finding)")
        print(f"        roll-conditional {rcm:.4f}"
              f" [{min(rolls):.4f},{max(rolls):.4f}]"
              f"  vs model {pred:.4f}  = {rcm / pred:.2f}x the law,"
              f" n={len(rows)} seeds")
        fr = [1 - r["roll_share"] for r in rows]
        print(f"        checks forced before the roll (bootstrap + theta_low):"
              f" {sum(fr) / len(fr):.1%}")
    print("\n  Within-run cost trend, backoff (per 100 rounds, seed-averaged):")
    for (pol, s, _f, tl, nz, rs, det, rc, byz, refall, atk), rows in sorted(
            g.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        if pol != "backoff":
            continue
        parts = []
        for st in range(0, len(rows[0]["sched"]), BUCKET):
            vs = [cost(r["sched"][st:st + BUCKET]) for r in rows]
            parts.append(f"{sum(v / d for v, d in vs) / len(vs):.2f}")
        dtag = det if det == "bvd" else f"{det}-r{rc:g} GROUND-TRUTH"
        print(f"    s={s:<5} [n{nz} r{rs} {dtag}] " + " -> ".join(parts))

    print()
    print("=" * 78)
    print("2. DETECTION -- backoff vs its cost-matched fixed rate")
    print("=" * 78)
    print("  flag rate = attackers ever flagged / attacker-appearances at risk.")
    print("  This uses EVERY attacker, censored ones included, so it is the")
    print("  comparison statistic. Median delay is over flagged attackers only")
    print("  and is therefore optimistic for whichever arm censors more.\n")
    rowfmt = "  {:<40} {:>8} {:>9} {:>11} {:>9}"
    print(rowfmt.format("cell", "cost", "flagged", "flag rate", "med delay"))
    for (pol, key, fl, tl, nz, rs, det, rc, byz, refall, atk), rows in sorted(
            g.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), kv[0][6],
                                       kv[0][7], kv[0][5], kv[0][4])):
        f = sum(r["flagged"] for r in rows)
        a = sum(r["attackers"] for r in rows)
        e = sum(r["exposure"] for r in rows)
        d = sorted(x for r in rows for x in r["delays"])
        m, _, _ = agg(rows, "rate")
        dtag = det if det == "bvd" else f"{det[:4]}-r{rc:g}"
        if byz <= 0:
            dtag += " CONTROL"
        if refall:
            dtag += " REFALL"
        if atk not in ("alie", "none"):
            dtag += f" {atk}"
        label = (f"backoff s={key} [t{tl} n{nz} r{rs} {dtag}]"
                 if pol == "backoff" else
                 f"uniform p={key}{'+fl' if fl else ''} [t{tl} n{nz} r{rs} {dtag}]")
        # A no-attack control has zero attacker exposure, so f/e divides by
        # zero. This crashed the whole script the moment the control stopped
        # being pooled into an attacked arm -- a reviewer predicted exactly
        # that ("it survives only because the group is contaminated") and the
        # warning was not acted on until the crash appeared.
        print(rowfmt.format(
            label, f"{m:.4f}", f"{f}/{a}",
            f"{f / e:.4f}" if e else "n/a",
            f"{statistics.median(d):.1f}" if d else "-"))

    print("\n  PAIRED COMPARISONS at matched cost (same seeds, same budget):")
    for (p, fl, tl, nz, rs, det, rc, byz, refall, atk), s in sorted(
            matched.items(), key=lambda kv: (kv[0][5], kv[0][6], kv[0][4],
                                             str(kv[1]))):
        # The match deliberately CROSSES theta_low: every uniform cell runs
        # at 0.3 and the rung-1b backoff cells at 0.0, and the label below
        # declares that confound. (It is inert here -- backoff's floor cannot
        # fire at theta_low 0.0, and uniform's is gated behind
        # uniform_apply_trust_floor, default False and set by no config.)
        #
        # But `next(...)` picked an ARBITRARY candidate once more than one
        # backoff cell shared an s. When a second s=1.0 cell appeared at
        # theta_low 0.3 with 2 seeds, the 10-seed rung-1b pair silently
        # disappeared from this table and was replaced by that 2-seed one.
        # EVERY mandated key is matched except theta_low, which this comment
        # declares the one deliberate exception. Previously theta_low was simply
        # absent, which is not the same thing: with two s=1.0 cells present
        # `next(...)` picked an arbitrary one and the 10-seed pair silently
        # vanished. A seed-count tie-break alone only reorders that unguarded
        # list -- it would break again at one more seed on the wrong cell.
        #
        # theta_low is crossed on purpose: every uniform cell runs at 0.3 and
        # the rung-1b backoff cells at 0.0. That is sound here, verified in
        # the scheduler source rather than from the field name --
        # algo1_tavs_scheduler.py:548 forces verification only when
        # t_eff < theta_low, never true at 0.0, and uniform's floor is gated
        # behind uniform_apply_trust_floor, default False and set by no
        # config. But theta_low also enters backoff_probability directly
        # (:482-483, span = 1 - theta_low), so it is NOT inert in general --
        # the printed [pairing] line names the crossing on every row where
        # it happens, and the header shows both arms' theta_low.
        _cands = [k for k in g if k[0] == "backoff" and k[1] == s
                  and abs(k[4] - nz) < 1e-9 and k[5] == rs
                  and k[6] == det and abs(k[7] - rc) < 1e-9
                  and abs(k[8] - byz) < 1e-9 and k[9] == refall
                  and k[10] == atk]
        # Disambiguate on REALISED COST, because that is what defines the
        # pair: this whole table is "backoff vs its cost-matched fixed rate".
        # Seeds break a cost tie.
        #
        # Two rules were tried and both were wrong. Picking the most seeds
        # ignores which arm it is. Preferring an exact theta_low match is
        # worse: every uniform cell runs at 0.3 and the rung-1b backoff cells
        # at 0.0, so arm-matching discards the 10-seed rung-1b arm in favour
        # of a 2-seed cell -- the very pair this table exists to show.
        # Read the uniform cell HERE, not from `rows` -- `rows` belongs to an
        # enclosing loop and held an unrelated cell (it printed "uniform
        # 0.9108" for a 0.2194 arm). The selection happened to come out right
        # by a 0.003 margin, which is exactly the kind of accident that looks
        # like a working check.
        _urows = g.get(("uniform", p, fl, tl, nz, rs, det, rc, byz, refall,
                        atk))
        if not _urows:
            continue
        _ucost = sum(r["rate"] for r in _urows) / len(_urows)
        _bcost = lambda k: sum(r["rate"] for r in g[k]) / len(g[k])
        bkey = min(_cands, key=lambda k: (round(abs(_bcost(k) - _ucost), 6),
                                          -len(g[k])), default=None)
        if len(_cands) > 1:
            print("    [pairing] %d backoff cells at s=%s; chose the one "
                  "closest in cost (%.4f vs uniform %.4f, %d seeds) from %s"
                  % (len(_cands), s, _bcost(bkey), _ucost, len(g[bkey]),
                     [("%.4f/%ds" % (_bcost(k), len(g[k]))) for k in _cands]))
        if bkey is None:
            continue
        b = g[bkey]
        u = g[("uniform", p, fl, tl, nz, rs, det, rc, byz, refall, atk)]
        shared = sorted({r["seed"] for r in b} & {r["seed"] for r in u})
        if not shared:
            print(f"    s={s} vs p={p}: no shared seeds yet -- not comparable.")
            continue
        bb = [r for r in b if r["seed"] in shared]
        uu = [r for r in u if r["seed"] in shared]
        bf = sum(r["flagged"] for r in bb) / sum(r["exposure"] for r in bb)
        uf = sum(r["flagged"] for r in uu) / sum(r["exposure"] for r in uu)
        bc, _, _ = agg(bb, "rate")
        uc, _, _ = agg(uu, "rate")
        bd = sorted(x for r in bb for x in r["delays"])
        ud = sorted(x for r in uu for x in r["delays"])
        bcen = sum(r["attackers"] - r["flagged"] for r in bb)
        ucen = sum(r["attackers"] - r["flagged"] for r in uu)
        tag = "uniform+FLOOR (de-confounded: same floor as backoff)" if fl \
              else "uniform, NO floor (confounded: backoff has a floor, this does not)"
        # The detector belongs in the header. A synthetic-detector pair reads
        # identically to a BVD pair without it, and the synthetic detector
        # flags by a coin weighted on GROUND TRUTH -- it is a scheduler
        # measurement, not a defence result.
        dtag = det if det == "bvd" else f"{det}-recall{rc:g} (READS GROUND TRUTH)"
        _tltag = (f"tlow={bkey[3]}" if abs(bkey[3] - tl) < 1e-9
                  else f"tlow={bkey[3]}(backoff) vs {tl}(uniform)")
        print(f"\n    [{_tltag} noise={nz} rs={rs} det={dtag}] backoff s={s}"
              f"  vs  {tag}, p={p}   seeds={shared}")
        print(f"      cost        backoff {bc:.4f}  uniform {uc:.4f}"
              f"   (gap {abs(bc - uc):.4f} -- matched to {abs(bc - uc) / bc:.1%})")
        # A zero uniform flag count used to blank this line out entirely,
        # silently dropping the headline statistic for that pair.
        ratio = f"{bf / uf:.2f}x" if uf else "n/a (uniform never flagged)"
        print(f"      flag rate   backoff {bf:.4f}  uniform {uf:.4f}"
              f"   backoff/uniform {ratio}")
        print(f"      never caught backoff {bcen}  uniform {ucen}"
              f"   (of {sum(r['attackers'] for r in bb)} attackers each)")
        if bd and ud:
            print(f"      med delay   backoff {statistics.median(bd):.1f}"
                  f"  uniform {statistics.median(ud):.1f}  (flagged only)")
            print(f"      delays      backoff {bd}")
            print(f"                  uniform {ud}")
        z, pv = logrank(survival(bb), survival(uu))
        print(f"      log-rank   z={z:+.3f}  p={pv:.3f}"
              f"   (censoring-aware; censored attackers contribute"
              f" time at risk)")
        ba = statistics.mean(x for r in bb for x in r["acc"])
        ua = statistics.mean(x for r in uu for x in r["acc"])
        print(f"      late acc    backoff {ba:.4f}  uniform {ua:.4f}"
              f"   delta {ba - ua:+.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
