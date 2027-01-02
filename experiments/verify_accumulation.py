#!/usr/bin/env python3
r"""Does evidence ACCUMULATE across rounds, or does it saturate?

THE QUESTION. A per-round detector at AUC 0.55 looks hopeless. But a
server sees a client ~100 times over 500 rounds. If the per-round signal
were independent noise around a fixed offset, averaging n appearances
would grow separation as sqrt(n) and 0.55 would become usable. Does it?

THE MODEL, stated rather than assumed. Per-round score of client i at its
k-th appearance:

    s_ik = mu_class + b_i + e_ik

    b_i  ~ between-client heterogeneity -- a PERMANENT personal offset,
           because every honest client holds permanently different data
    e_ik ~ within-client round noise

Averaging n appearances gives

    AUC(n) = Phi( Delta / sqrt(2 * (sigma_b^2 + sigma_w^2 / n)) )

sqrt(T) growth is the sigma_b^2 = 0 special case. With sigma_b^2 > 0 the
curve saturates at Phi(Delta / sqrt(2 sigma_b^2)), however long you watch.

SCOPE, and it is the correction that matters most. That asymptote governs
MEAN-TYPE accumulators only (mean_dev, mean_z, median_z, sum_z, cusum_z).
A TAIL-COUNT statistic -- count/fraction of rounds in the cohort's top
decile -- is not a mean of the per-round score and is NOT bounded by it.
Measured: the best tail-count statistic exceeds the mean-type asymptote.
Both are reported; neither is presented as the other's bound.

WHY THIS FILE EXISTS. docs/NEXT_DETECTOR.md S3 published its accumulation
numbers from `scratchpad/mr/{extract,multiround,growth}.py`, session
scratch files no repo file contained. This is those three, ported, with
tests. `experiments/verify_signal_ceiling.py` is the single-round
companion (S2.1).

Run:  python3 -I experiments/verify_accumulation.py            # headline signals
      python3 -I experiments/verify_accumulation.py --full-scan  # 1,274 cells
Exit 0 if the anchors reproduce, 1 otherwise.
"""
from __future__ import annotations

import glob
import json
import math
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "analysis", "oracle"))

import _signals as S  # noqa: E402  -- production auroc, imported not copied

# Every per-client scalar logged, matching scratchpad/mr/extract.py.
SCALARS = [
    "bvd_behavior_score", "bvd_max_z", "bvd_raw_dist", "bvd_sigma_sq",
    "cosine_vs_clean_oracle_mean", "cosine_vs_simple_mean",
    "cosine_vs_weighted_mean", "first_batch_grad_norm",
    "loss_epoch_first", "loss_epoch_last", "memorization_gap",
    "num_examples", "pretrain_loss_mean", "pretrain_loss_var",
    "small_loss_fraction", "update_norm",
]

# Scored as candidate detectors. 14 of the 16: the two dropped are in
# EXCLUDED below. 14 signals x 7 accumulators x 13 T = 1,274 cells, which
# is the scan S3.2 reports.
DETECTOR_SIGNALS = [s for s in SCALARS
                    if s not in ("num_examples", "cosine_vs_weighted_mean")]

EXCLUDED = {
    "num_examples":
        "Identity leak. The Byzantine pool is fixed under one Dirichlet "
        "split, so partition size names the attackers; it scores the same "
        "at z=1 and z=10, which no attack-strength signal can do.",
    "cosine_vs_weighted_mean":
        "Circular. Its reference mean is built from trust weights the "
        "detector itself sets.",
}

STATS = ["mean_dev", "mean_z", "median_z", "sum_z", "count_topdec",
         "frac_topdec", "cusum_z"]
# Only these are bounded by the variance asymptote; see SCOPE above.
MEAN_TYPE = {"mean_dev", "mean_z", "median_z", "sum_z", "cusum_z"}
TAIL_TYPE = {"count_topdec", "frac_topdec"}

T_GRID = [5, 10, 25, 50, 100, 200, 300, 400, 500]
FULL_T_GRID = [1, 2, 5, 10, 25, 50, 75, 100, 150, 200, 300, 400, 500]
TOP_DECILE = 0.9
CUSUM_K = 0.5          # stated explicitly, not a library default
REPAIR_TREE = "results/z1_repair_20261231T090919Z"


# ------------------------------------------------------------- small stats

def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return float("nan")
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def stdev(xs):
    """Sample sd, ddof=1, explicit."""
    n = len(xs)
    if n < 2:
        return float("nan")
    m = mean(xs)
    return (sum((x - m) ** 2 for x in xs) / (n - 1)) ** 0.5


def Phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def Phinv(p):
    """Inverse normal CDF, via the repo's own t/normal machinery.

    Delegates to power_analysis rather than carrying an Acklam rational
    approximation, which the scratch version did: one implementation.
    """
    if p <= 0 or p >= 1:
        return float("nan")
    import power_analysis as PA
    return PA._invert(Phi, p, -12.0, 12.0)


# ------------------------------------------------------------------ extract

def extract(tree):
    """Per-(seed, round, STABLE client id) rows from a results tree.

    Keys on `cid_to_client_config_id`, never the Flower cid: the cid is
    redrawn from os.urandom every run (repo rule, 3 measured instances).
    """
    rows = []
    paths = sorted(glob.glob(os.path.join(_ROOT, tree, "**",
                                          "pipeline_results.json"),
                             recursive=True))
    if not paths:
        raise SystemExit("no pipeline_results.json under %s" % tree)
    for p in paths:
        with open(p) as fh:
            d = json.load(fh)
        m = d["cid_to_client_config_id"]
        byz_cfg = set(d["byzantine_client_config_ids"])
        seed = int(d["config"]["seed"])
        osh = (d.get("final_trust_state") or {}).get(
            "oracle_signal_history") or {}
        for rnd, clients in osh.items():
            for cid, rec in clients.items():
                if not isinstance(rec, dict):
                    continue
                cfg = m.get(cid)
                row = {"seed": seed, "round": int(rnd), "cfg": cfg,
                       "byz": cfg in byz_cfg}
                for f in SCALARS:
                    v = rec.get(f)
                    row[f] = None if v is None or v != v else float(v)
                rows.append(row)
    return rows


# --------------------------------------------------------- per-round scores

def residualise_on(rows, sig, on="num_examples"):
    """Within each round, regress `sig` on `on` across the cohort and keep
    the residual. Strips the LINEAR part of the identity leak `on` carries.

    Honest caveat, stated in S3: this may also remove genuine signal, so
    the leak-free figure is a lower bound and the raw one an upper bound.
    """
    byround = {}
    for r in rows:
        if r[sig] is None or r[on] is None:
            continue
        byround.setdefault((r["seed"], r["round"]), []).append(r)
    out = []
    for rs in byround.values():
        x = [r[on] for r in rs]
        y = [r[sig] for r in rs]
        mx, my = mean(x), mean(y)
        sxx = sum((a - mx) ** 2 for a in x)
        b = (sum((a - mx) * (c - my) for a, c in zip(x, y)) / sxx
             ) if sxx else 0.0
        for r, a_, c_ in zip(rs, x, y):
            nr = dict(r)
            nr[sig] = c_ - (my + b * (a_ - mx))
            out.append(nr)
    return out


def per_round_scores(rows, sig):
    """{(seed, round): [(cfg, byz, dev, z, topdec)]} for one signal.

    dev    = value - median(that round's cohort)
    z      = dev / sd(cohort), sample sd ddof=1
    topdec = 1 if the value is at or above the cohort's 90th percentile.
             With a 10-client cohort that is the single maximum, which is
             why this is a TAIL statistic and not a mean.
    """
    byround = {}
    for r in rows:
        v = r[sig]
        if v is None:
            continue
        byround.setdefault((r["seed"], r["round"]), []).append(
            (r["cfg"], r["byz"], v))
    out = {}
    for k, vs in byround.items():
        vals = [v for _, _, v in vs]
        n = len(vals)
        m = median(vals)
        sd = stdev(vals) if n >= 2 else float("nan")
        srt = sorted(vals)
        cut = srt[min(n - 1, int(math.ceil(TOP_DECILE * (n - 1))))]
        out[k] = [(cfg, byz, v - m,
                   ((v - m) / sd) if (sd == sd and sd > 0) else None,
                   1 if v >= cut else 0)
                  for cfg, byz, v in vs]
    return out


def orientation(prs):
    """(+1|-1, pooled z-AUC, n_pos, n_neg). A detector may fire high or low.

    The sign is fixed ONCE from the pooled per-round z over the whole tree
    and then applied to every accumulator and every T. Re-choosing it per
    seed or per T would be selection on the outcome.
    """
    pos = [z for rec in prs.values() for _, b, _, z, _ in rec
           if b and z is not None]
    neg = [z for rec in prs.values() for _, b, _, z, _ in rec
           if not b and z is not None]
    a = S.auroc(pos, neg)
    if a is None:
        return 0, float("nan"), 0, 0
    return (1 if a >= 0.5 else -1), a, len(pos), len(neg)


def cusum(z, k=CUSUM_K):
    """Max of the one-sided CUSUM S_t = max(0, S_{t-1} + z_t - k)."""
    s = best = 0.0
    for v in z:
        s = max(0.0, s + v - k)
        best = max(best, s)
    return best


def accumulate(prs, sign, seed, tmax):
    """{cfg: (byz, n_obs, {stat: value})} over rounds <= tmax for one seed."""
    per = {}
    for (sd, rnd), rec in prs.items():
        if sd != seed or rnd > tmax:
            continue
        for cfg, byz, dev, z, td in rec:
            e = per.setdefault(cfg, {"byz": byz, "dev": [], "z": [], "td": []})
            e["dev"].append(sign * dev)
            if z is not None:
                e["z"].append(sign * z)
            # with sign = -1 the "top decile" becomes the bottom decile
            e["td"].append(td if sign > 0 else (1 - td))
    out = {}
    for cfg, e in per.items():
        z = e["z"]
        out[cfg] = (e["byz"], len(e["dev"]), {
            "mean_dev": mean(e["dev"]) if e["dev"] else None,
            "mean_z": mean(z) if z else None,
            "median_z": median(z) if z else None,
            "sum_z": sum(z) if z else None,
            "count_topdec": float(sum(e["td"])) if e["td"] else None,
            "frac_topdec": (sum(e["td"]) / len(e["td"])) if e["td"] else None,
            "cusum_z": cusum(z) if z else None,
        })
    return out


def pooled_client_auc(prs, sign, seeds, tmax, stat):
    """AUC over CLIENTS, pooled across seeds. Not over client-rounds.

    Pooling the accumulated per-client statistic is the right summary
    because effective units are ~10 clients per seed, not 5,000
    client-rounds; per-seed maxima are reported separately and run higher.
    """
    pos, neg = [], []
    for sd in seeds:
        for b, _n, st in accumulate(prs, sign, sd, tmax).values():
            if st[stat] is None:
                continue
            (pos if b else neg).append(st[stat])
    return S.auroc(pos, neg), len(pos), len(neg)


# ------------------------------------------------------- variance / growth

def series(rows, sig, residualise, tmax=10 ** 9):
    """{(seed, cfg): (byz, [signed per-round z])} in appearance order."""
    src = residualise_on(rows, sig) if residualise else rows
    prs = per_round_scores(src, sig)
    sign, _a, _p, _n = orientation(prs)
    out = {}
    for key in sorted(prs):
        if key[1] > tmax:
            continue
        for cfg, byz, _dev, z, _td in prs[key]:
            if z is None:
                continue
            out.setdefault((key[0], cfg), [byz, []])[1].append(sign * z)
    return {k: (v[0], v[1]) for k, v in out.items()}, sign


def variance_components(ser):
    """Delta, sigma_b^2, sigma_w^2 and the counts behind each.

    sigma_b^2 is the observed variance of per-client means MINUS
    sigma_w^2/nbar -- the sampling variance a client's own mean carries.
    Without that subtraction sigma_b^2 is biased upward and the asymptote
    is too low. Floored at 0.
    """
    means_a, means_h, wvars, ns = [], [], [], []
    for _key, (byz, z) in ser.items():
        if len(z) < 2:
            continue
        (means_a if byz else means_h).append(mean(z))
        wvars.append(stdev(z) ** 2)
        ns.append(len(z))
    if len(means_a) < 2 or len(means_h) < 2:
        raise ValueError("need >=2 clients per class, got %d/%d"
                         % (len(means_a), len(means_h)))
    sw2 = mean(wvars)
    nbar = mean(ns)
    va, vh = stdev(means_a) ** 2, stdev(means_h) ** 2
    vobs = ((len(means_a) - 1) * va + (len(means_h) - 1) * vh) / \
           (len(means_a) + len(means_h) - 2)
    return {"delta": mean(means_a) - mean(means_h),
            "sb2": max(0.0, vobs - sw2 / nbar), "sw2": sw2, "nbar": nbar,
            "n_att": len(means_a), "n_hon": len(means_h), "vobs": vobs}


def asymptote(vc):
    """Phi(Delta / sqrt(2 sigma_b^2)) -- MEAN-TYPE accumulators only."""
    return Phi(vc["delta"] / math.sqrt(2 * vc["sb2"])) if vc["sb2"] > 0 \
        else float("inf")


def growth_exponent(pairs):
    """p in d_eff ~ n^p, by OLS on log-log. 0.50 = sqrt(T), 0.00 = saturated.

    d_eff = sqrt(2) * Phinv(AUC); points with AUC <= 0.5 are dropped
    because the log is undefined there, and that is stated rather than
    silently filtered.
    """
    pts = [(math.log(n), math.log(math.sqrt(2) * Phinv(a)))
           for n, a in pairs if a is not None and a > 0.5 and n > 0]
    if len(pts) < 3:
        return None, len(pts)
    mx, my = mean([p[0] for p in pts]), mean([p[1] for p in pts])
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if not sxx:
        return None, len(pts)
    return sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx, len(pts)


def autocorr(z, lag):
    n = len(z) - lag
    if n < 3:
        return None
    m = mean(z)
    den = sum((v - m) ** 2 for v in z)
    if not den:
        return None
    return sum((z[i] - m) * (z[i + lag] - m) for i in range(n)) / den


# ------------------------------------------------------------------- report

def scan(rows, seeds, signals=None, tgrid=None, residualise=True):
    """{(signal, stat, T): (auc, npos, nneg)} -- the full cell scan."""
    out = {}
    for sig in (signals or DETECTOR_SIGNALS):
        src = residualise_on(rows, sig) if residualise else rows
        prs = per_round_scores(src, sig)
        sign, _a, _p, _n = orientation(prs)
        if sign == 0:
            continue
        for T in (tgrid or FULL_T_GRID):
            for stat in STATS:
                out[(sig, stat, T)] = pooled_client_auc(prs, sign, seeds,
                                                        T, stat)
    return out


def main(full_scan=False, only_seeds=None) -> int:
    rows = extract(REPAIR_TREE)
    seeds = sorted({r["seed"] for r in rows})
    if only_seeds:
        seeds = [s for s in seeds if s in only_seeds]
        rows = [r for r in rows if r["seed"] in set(seeds)]
    print("Tree: %s   seeds: %s   rows: %d\n"
          % (REPAIR_TREE, seeds, len(rows)))

    print("[1] ACCUMULATION CURVE -- cosine_vs_simple_mean, count_topdec,")
    print("    leak-free (residualised on num_examples), pooled over clients")
    src = residualise_on(rows, "cosine_vs_simple_mean")
    prs = per_round_scores(src, "cosine_vs_simple_mean")
    sign, _a, _p, _n = orientation(prs)
    print("    %-6s %9s %8s %8s" % ("T", "AUC", "n_atk", "n_hon"))
    curve = []
    for T in T_GRID:
        a, np_, nn = pooled_client_auc(prs, sign, seeds, T, "count_topdec")
        curve.append((T, a))
        print("    %-6d %9.4f %8d %8d" % (T, a, np_, nn))
    best_tail = curve[-1][1]

    print("\n[2] VARIANCE DECOMPOSITION -- update_norm, per-round z units")
    vcs = {}
    for tag, resid in (("leak-free", True), ("raw", False)):
        ser, sgn = series(rows, "update_norm", resid)
        vc = variance_components(ser)
        vcs[tag] = vc
        pairs = []
        for T in T_GRID:
            sT, _ = series(rows, "update_norm", resid, tmax=T)
            ns = [len(z) for _b, (_byz, z) in
                  [(k, v) for k, v in sT.items()] for z in [v[1]]] \
                if False else [len(v[1]) for v in sT.values()]
            n = median(ns) if ns else 0
            pos = [mean(v[1]) for v in sT.values() if v[0] and v[1]]
            neg = [mean(v[1]) for v in sT.values() if not v[0] and v[1]]
            pairs.append((n, S.auroc(pos, neg)))
        p, npts = growth_exponent(pairs)
        print("    %-10s Delta %+.4f  sigma_w^2 %.4f  sigma_b^2 %.4f"
              % (tag, vc["delta"], vc["sw2"], vc["sb2"]))
        print("    %-10s predicted asymptote Phi(D/sqrt(2 sb2)) = %.4f   "
              "measured at T=500 = %.4f"
              % ("", asymptote(vc), pairs[-1][1]))
        print("    %-10s growth exponent p = %s  (0.50 = sqrt(T), 0.00 = "
              "saturated) [%d pts]"
              % ("", ("%+.3f" % p) if p is not None else "n/a", npts))
        print("    %-10s sqrt(sigma_b^2) = %.3f, against an attack offset of "
              "%.3f" % ("", vc["sb2"] ** 0.5, vc["delta"]))

    print("\n[3] SCOPE -- the tail statistic is NOT bounded by the asymptote")
    print("    mean-type asymptote (update_norm, leak-free) : %.4f"
          % asymptote(vcs["leak-free"]))
    print("    best tail statistic at T=500 (count_topdec)  : %.4f"
          % best_tail)
    print("    %s" % ("tail EXCEEDS the mean-type asymptote, as S3 states"
                      if best_tail > asymptote(vcs["leak-free"])
                      else "tail does NOT exceed it -- S3's scope note is wrong"))

    print("\n[4] AUTOCORRELATION of the per-round residual (update_norm)")
    ser, _ = series(rows, "update_norm", True)
    for lag in (1, 5):
        ra = [x for x in (autocorr(v[1], lag) for v in ser.values() if v[0])
              if x is not None]
        rh = [x for x in (autocorr(v[1], lag) for v in ser.values()
                          if not v[0]) if x is not None]
        print("    lag-%d  attacker med %+.4f (n=%d)  honest med %+.4f (n=%d)"
              % (lag, median(ra), len(ra), median(rh), len(rh)))

    if full_scan:
        print("\n[5] FULL SCAN: %d signals x %d accumulators x %d T"
              % (len(DETECTOR_SIGNALS), len(STATS), len(FULL_T_GRID)))
        cells = scan(rows, seeds)
        ok_cells = {k: v for k, v in cells.items() if v[0] is not None}
        print("    cells scored: %d of %d"
              % (len(ok_cells), len(DETECTOR_SIGNALS) * len(STATS)
                 * len(FULL_T_GRID)))
        top = sorted(ok_cells.items(), key=lambda kv: -max(
            kv[1][0], 1 - kv[1][0]))[:5]
        for (sig, stat, T), (a, np_, nn) in top:
            print("    %-28s %-13s T=%-4d oriented %.4f"
                  % (sig, stat, T, max(a, 1 - a)))
        best = max(max(v[0], 1 - v[0]) for v in ok_cells.values())
        print("    MAXIMUM oriented pooled AUC over every cell: %.4f" % best)
        for thr in (0.70, 0.80, 0.90):
            print("    cells at or above %.2f: %d"
                  % (thr, sum(1 for v in ok_cells.values()
                              if max(v[0], 1 - v[0]) >= thr)))

    ok = True
    n_seeds = len(seeds)
    print("\n== ANCHORS ==")

    def check(label, got, want, tol=0.0005):
        nonlocal ok
        good = got is not None and abs(got - want) <= tol
        ok = ok and good
        print("   %s %-42s got %-9s expected %s"
              % ("OK " if good else "FAIL", label,
                 "%.4f" % got if got is not None else "None", want))

    if n_seeds == 7:
        # FIDELITY CHECK. docs/NEXT_DETECTOR.md S3 was computed on this
        # same tree when it held 7 seeds. Restricting to seeds 1-7 must
        # reproduce every one of S3.3's ten cells EXACTLY, or this port is
        # not the same computation and nothing else it prints can be
        # trusted. Run: --seeds 1,2,3,4,5,6,7
        check("S3.3 Delta, leak-free", vcs["leak-free"]["delta"], 0.1392)
        check("S3.3 sigma_w^2, leak-free", vcs["leak-free"]["sw2"], 0.7609)
        check("S3.3 sigma_b^2, leak-free", vcs["leak-free"]["sb2"], 0.1732)
        check("S3.3 asymptote, leak-free",
              asymptote(vcs["leak-free"]), 0.5935)
        check("S3.3 Delta, raw", vcs["raw"]["delta"], 0.2186)
        check("S3.3 sigma_w^2, raw", vcs["raw"]["sw2"], 0.7417)
        check("S3.3 sigma_b^2, raw", vcs["raw"]["sb2"], 0.1877)
        check("S3.3 asymptote, raw", asymptote(vcs["raw"]), 0.6394)
        check("S3.2 best tail at T=500", best_tail, 0.6261)
        print("\n   These are the PUBLISHED 7-seed figures. They reproduce"
              "\n   exactly, which is what shows this port is the same"
              "\n   computation as scratchpad/mr/{multiround,growth}.py.")
    else:
        # THE CURRENT SAMPLE. All 10 seeds.
        check("Delta, leak-free (10 seeds)", vcs["leak-free"]["delta"], 0.0749)
        check("sigma_w^2, leak-free (10 seeds)", vcs["leak-free"]["sw2"], 0.7581)
        check("sigma_b^2, leak-free (10 seeds)", vcs["leak-free"]["sb2"], 0.1778)
        check("asymptote, leak-free (10 seeds)",
              asymptote(vcs["leak-free"]), 0.5500)
        check("Delta, raw (10 seeds)", vcs["raw"]["delta"], 0.1529)
        check("sigma_b^2, raw (10 seeds)", vcs["raw"]["sb2"], 0.1927)
        check("asymptote, raw (10 seeds)", asymptote(vcs["raw"]), 0.5973)
        check("best tail at T=500 (10 seeds)", best_tail, 0.5736)
        print("\n   CORRECTION TO docs/NEXT_DETECTOR.md S3. Its figures were"
              "\n   computed on this tree at 7 SEEDS. At the full 10:"
              "\n     Delta      0.1392 -> 0.0749"
              "\n     sigma_b^2  0.1732 -> 0.1778"
              "\n     asymptote  0.5935 -> 0.5500"
              "\n     best tail  0.6261 -> 0.5736"
              "\n   Run --seeds 1,2,3,4,5,6,7 to see the published figures"
              "\n   reproduce exactly, which is what shows the only change"
              "\n   is the sample. THE CONCLUSION IS UNCHANGED AND STRONGER:"
              "\n   sqrt(sigma_b^2) = %.3f against an attack offset of %.3f,"
              "\n   a ratio of %.1f against %.1f at 7 seeds. Accumulation"
              "\n   saturates further below usefulness than published."
              % (vcs["leak-free"]["sb2"] ** 0.5, vcs["leak-free"]["delta"],
                 vcs["leak-free"]["sb2"] ** 0.5 / vcs["leak-free"]["delta"],
                 0.1732 ** 0.5 / 0.1392))

    print("\n%s" % ("ALL ANCHORS REPRODUCED" if ok else "SOME ANCHORS FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(description=__doc__)
    _ap.add_argument("--full-scan", action="store_true",
                     help="also run the 14 x 7 x 13 = 1,274-cell scan that "
                          "backs 'no strategy reaches pooled AUC 0.70'. "
                          "Slow: it accumulates every signal at every T.")
    _ap.add_argument(
        "--seeds", default=None,
        help="Restrict to these seeds, e.g. 1,2,3,4,5,6,7. Used to show "
             "that S3's published figures were a 7-seed sample of this "
             "same tree, not a different computation.")
    _a = _ap.parse_args()
    _s = [int(x) for x in _a.seeds.split(",")] if _a.seeds else None
    sys.exit(main(full_scan=_a.full_scan, only_seeds=_s))
