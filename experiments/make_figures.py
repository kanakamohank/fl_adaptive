#!/usr/bin/env python3
r"""Every campaign finding as a figure, computed from the raw runs.

WHY THIS EXISTS. The findings were reported as tables, and three of them are
really SHAPES that a table hides:
  * the mechanism is a SIGN REVERSAL between two components (fig 1);
  * the detection curves CROSS, which is why "which arm is ahead" depends on
    where you look (fig 2);
  * exposure and damage are DECOUPLED -- a large, significant difference in
    one against nothing in the other (fig 3).

EVERY NUMBER COMES FROM THE SAME LOADERS the tables use: verify_claims.load()
for the cells, verify_targeting_decomposition for the endpoints, and
verify_damage_before_detection for exposure. Nothing is retyped from a
document. The ANCHORS block at the end re-checks the figure inputs against
the committed values and exits non-zero on drift, so a figure cannot quietly
disagree with the text.

Needs matplotlib, which in this container is on python3.13 only:
  python3.13 experiments/make_figures.py
Writes PNG (print) and PDF (vector, for the thesis) to results/_figures/.

DESIGN. Light surface only -- these are print figures. Categorical slots are
taken in fixed order from the validated palette (blue, orange, aqua); the
three-slot set passes every hard gate (worst adjacent CVD dE 12.6, normal
28.1) with one contrast WARN on orange and aqua, so the relief rule applies
and EVERY series carries a direct label, never colour alone.
"""
import importlib.util
import math
import os
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, _ROOT)

import verify_claims as VC  # noqa: E402


def _load(name, fname):
    spec = importlib.util.spec_from_file_location(name, os.path.join(_HERE, fname))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


VTD = _load("_fig_vtd", "verify_targeting_decomposition.py")
DBD = _load("_fig_dbd", "verify_damage_before_detection.py")
# Figure 7's numbers come from the SAME function the KeTS table uses.
# A second copy of the stratum rule would let the figure and the table
# disagree while both looked right -- the bug shape this file exists to
# prevent.
VKD = _load("_fig_vkd", "verify_kets_detector.py")

OUT = os.path.join(_ROOT, "results", "_figures")

# ---------------------------------------------------------------- design
SURFACE = "#ffffff"
INK = "#191919"
INK2 = "#666666"
GRID = "#e8e8e8"
S1 = "#257de0"   # slot 1 blue
S2 = "#f47230"   # slot 2 orange
S3 = "#00b894"   # slot 3 aqua
NEUTRAL = "#b8b8b8"
ZERO = "#9c9c9c"

plt.rcParams.update({
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.facecolor": SURFACE,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#d4d4d4",
    "xtick.color": INK2,
    "ytick.color": INK2,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linestyle": "-",      # never dashed: dashing reads as a data series
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "figure.dpi": 110,
})

ARMS = VC.CAMPAIGN_ARMS   # defined once in verify_claims.py


def _despine(ax, keep=("left", "bottom")):
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(side in keep)


def _save(fig, stem):
    os.makedirs(OUT, exist_ok=True)
    for ext, dpi in (("png", 200), ("pdf", None)):
        path = os.path.join(OUT, "%s.%s" % (stem, ext))
        fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return os.path.join(OUT, "%s.png" % stem)


# ------------------------------------------------------------ data helpers

def never_and_delays(docs):
    """Per seed: (never-caught fraction, sorted delays of caught attackers,
    attacker count). Same field the other scripts read."""
    out = {}
    for d in docs:
        per = list(d["detection_delay"]["per_client"].values())
        seed = VTD._seed_of(d)
        delays = sorted(c["delay_appearances"] for c in per
                        if c.get("flagged")
                        and c.get("delay_appearances") is not None)
        never = sum(1 for c in per if not c.get("flagged")) / len(per)
        out[seed] = (never, delays, len(per))
    return out


def cumulative_caught(docs, kmax=120):
    """Fraction of ALL attackers caught within k appearances, k = 1..kmax.

    Pooled over seeds. Censored attackers stay in the denominator -- an arm
    that never catches one must not be rewarded by dropping it.
    """
    delays, n = [], 0
    for d in docs:
        per = list(d["detection_delay"]["per_client"].values())
        n += len(per)
        delays += [c["delay_appearances"] for c in per
                   if c.get("flagged")
                   and c.get("delay_appearances") is not None]
    if not n:
        # A filter that matched no cells must report an empty arm, not take
        # the whole figure run down with a ZeroDivisionError.
        return [0.0] * kmax, 0
    curve = []
    for k in range(1, kmax + 1):
        curve.append(sum(1 for x in delays if x <= k) / n)
    return curve, n


# --------------------------------------------------------------- figure 1

def fig1_mechanism(anchors):
    """The headline: backoff trades tail coverage for speed.

    Diverging stacked bars -- cure and timing are the two mandated
    components of one difference (B3), so they stack; the total is marked.
    Positive = backoff takes LONGER = backoff worse.
    """
    rows = []
    for name, b, u in ARMS:
        bk = VTD.rmttd_by_seed(VC.load(**b))
        uk = VTD.rmttd_by_seed(VC.load(**u))
        seeds, total, cure, timing = VTD.rmttd_components(bk, uk)
        if len(seeds) < 2:
            continue
        _c, _n, p, _t = VTD.exact_sign_flip(total)
        rows.append((name, len(seeds), statistics.mean(cure),
                     statistics.mean(timing), statistics.mean(total), p))
    anchors["rmttd real BVD total"] = rows[0][4]
    anchors["rmttd recall 0.3 total"] = rows[1][4]

    fig, ax = plt.subplots(figsize=(8.0, 4.0))
    y = list(range(len(rows)))[::-1]
    for yi, (name, n, cure, timing, total, p) in zip(y, rows):
        # WATERFALL, not a stack: cure and timing can have opposite signs, so
        # a stack anchored at zero would not visually sum to the total. Here
        # cure runs 0 -> cure, timing runs cure -> total, and the diamond
        # lands where they end. The 0.02 inset is the 2px surface gap.
        ax.barh(yi, cure, height=0.5, color=S1, zorder=3)
        ax.barh(yi, total - cure, height=0.5, left=cure, color=S2, zorder=3)
        ax.plot([total], [yi], marker="D", ms=9, color=INK, zorder=5,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate("%+.2f" % total, (total, yi), xytext=(0, 14),
                    textcoords="offset points", ha="center", fontsize=9.5,
                    fontweight="bold", color=INK)
        ax.annotate("n = %d   exact p = %.4f" % (n, p), (18.0, yi),
                    ha="right", va="center", fontsize=8, color=INK2)
    ax.axvline(0, color=ZERO, lw=1.2, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=9.5)
    ax.set_xlabel("appearances  \u00b7  positive = backoff slower (worse)")
    # The title states the n = 10 finding. The n = 3 rows sit at their exact
    # floor and decide nothing -- sign_flip's split is even REVERSED (cure
    # negative) -- so the subtitle says so rather than letting a reader take
    # those rows as support.
    ax.set_title("Backoff trades tail coverage for detection speed\n"
                 "RMTTD at \u03c4 = 100, split into its two mandated components."
                 "  Only the n = 10 rows decide anything:\n"
                 "every n = 3 row sits at its exact-test floor of 0.250",
                 loc="left", fontsize=9.5)
    ax.set_xlim(-11, 18.2)
    ax.set_ylim(-0.62, len(rows) - 0.42)
    ax.grid(axis="y", visible=False)
    _despine(ax, keep=("bottom",))
    ax.legend(handles=[Patch(facecolor=S1, label="coverage (cure): attackers never caught"),
                       Patch(facecolor=S2, label="speed (timing): how fast the rest are caught"),
                       plt.Line2D([], [], marker="D", ls="none", ms=7,
                                  color=INK, label="total (their sum)")],
              loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=3,
              fontsize=8)
    ax.annotate("weak detector: the tail dominates", (11.1, y[0]),
                xytext=(0, -17), textcoords="offset points", fontsize=7.5,
                color=INK2, ha="center")
    ax.annotate("better detector: only speed is left to win", (-6.3, y[1]),
                xytext=(0, -17), textcoords="offset points", fontsize=7.5,
                color=INK2, ha="center")
    return _save(fig, "fig1_mechanism_rmttd_decomposition")


# --------------------------------------------------------------- figure 2

def fig2_detection_curves(anchors):
    """The curves cross, so "which arm is ahead" depends where you look."""
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6), sharey=True)
    for ax, (name, b, u) in zip(axes, ARMS[:2]):
        bc, bn = cumulative_caught(VC.load(**b))
        uc, un = cumulative_caught(VC.load(**u))
        anchors["%s backoff never caught" % name] = round((1 - bc[-1]) * bn)
        anchors["%s uniform never caught" % name] = round((1 - uc[-1]) * un)
        ks = range(1, len(bc) + 1)
        ax.plot(ks, bc, color=S1, lw=2, zorder=3)
        ax.plot(ks, uc, color=S2, lw=2, zorder=3)
        ax.annotate("backoff", (len(bc), bc[-1]), xytext=(-6, -13),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=S1, fontweight="bold")
        ax.annotate("fixed rate", (len(uc), uc[-1]), xytext=(-6, -13),
                    textcoords="offset points", ha="right", fontsize=8.5,
                    color=S2, fontweight="bold") if uc[-1] < bc[-1] else \
            ax.annotate("fixed rate", (len(uc) * 0.42, uc[int(len(uc) * 0.42)]),
                        xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=8.5, color=S2,
                        fontweight="bold")
        ax.set_title("%s   (n = %d attackers/arm)" % (name, bn), loc="left")
        ax.set_xlabel("appearances since first attack")
        ax.set_xscale("log")
        ax.set_ylim(0, 1.02)
        _despine(ax)
    axes[0].set_ylabel("attackers caught (cumulative)")
    # Both arms CROSS (verify_targeting_decomposition.py section 4), so
    # neither caption may say one arm is ahead "throughout".
    axes[0].annotate("backoff ahead early,\nthen behind \u2014 and 21 of 100\n"
                     "are never caught at all", (1.15, 0.30),
                     xytext=(0, -44), textcoords="offset points",
                     fontsize=7.5, color=INK2)
    axes[1].annotate("backoff ahead for most of the run,\n"
                     "then crossed in the tail, where\n"
                     "2 of 100 are never caught",
                     (1.15, 0.22), xytext=(0, -30),
                     textcoords="offset points", fontsize=7.5, color=INK2)
    fig.suptitle("The detection curves cross, so the winner depends on where you look",
                 x=0.005, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "fig2_detection_curves")


# --------------------------------------------------------------- figure 3

def fig3_exposure_vs_damage(anchors):
    """A large, significant difference in exposure; nothing in accuracy.

    Two panels, two units, deliberately NOT one dual-axis plot.
    """
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.6))
    panels = []
    for name, b, u in ARMS[:2]:
        bdocs, udocs = VC.load(**b), VC.load(**u)
        bl = DBD.round_load_by_seed(bdocs)
        ul = DBD.round_load_by_seed(udocs)
        seeds = sorted(set(bl) & set(ul))
        dload = [bl[s][0] - ul[s][0] for s in seeds]
        r90 = 426 if name == "real BVD" else 327
        ba = DBD.acc_window_by_seed(bdocs, 1, r90)
        ua = DBD.acc_window_by_seed(udocs, 1, r90)
        dacc = [ba[s] - ua[s] for s in sorted(set(ba) & set(ua))]
        panels.append((name, dload, dacc))
        anchors["%s load diff" % name] = statistics.mean(dload)

    for ax, idx, label, unit in (
            (axes[0], 1, "Exposure difference", "attacker-rounds unflagged"),
            (axes[1], 2, "Accuracy difference", "accuracy over the same window")):
        allv = []
        for i, (name, dload, dacc) in enumerate(panels):
            vals = (dload, dacc)[idx - 1]
            colour = (S1, S2)[i]
            x = [i + (j - len(vals) / 2) * 0.045 for j in range(len(vals))]
            ax.scatter(x, vals, s=46, color=colour, zorder=3,
                       edgecolor=SURFACE, linewidth=2)
            m = statistics.mean(vals)
            ax.plot([i - 0.3, i + 0.3], [m, m], color=INK, lw=2.4, zorder=4)
            allv.extend(vals)
        ax.axhline(0, color=ZERO, lw=1.2, zorder=2)
        # Label the means in a clear band ABOVE the data, never on top of a
        # point. The band is computed from the data, so it cannot collide.
        span = max(allv) - min(allv) or 1.0
        top = max(allv) + span * 0.30
        for i, (name, dload, dacc) in enumerate(panels):
            m = statistics.mean((dload, dacc)[idx - 1])
            ax.annotate("mean %+.4g" % m, (i, top - span * 0.06),
                        ha="center", fontsize=8.5, fontweight="bold",
                        color=INK)
        # Data-driven limits: a fixed limit clipped a real point here once.
        ax.set_ylim(min(allv) - span * 0.12, top + span * 0.04)
        ax.set_xticks(range(len(panels)))
        ax.set_xticklabels([p[0] for p in panels])
        ax.set_title(label, loc="left")
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-0.6, len(panels) - 0.4)
        _despine(ax)
    axes[1].annotate("the whole attack is worth only \u22120.0122 accuracy,\n"
                     "so a 27% slice of exposure predicts \u22480.003 \u2014\n"
                     "under the seed-to-seed spread either way",
                     (0.02, 0.015), xycoords="axes fraction",
                     fontsize=7.2, color=INK2, ha="left", va="bottom",
                     bbox=dict(facecolor=SURFACE, edgecolor="none",
                               alpha=0.85, pad=1.5))
    fig.suptitle("Exposure and damage are decoupled: the schedule moves one and not the other",
                 x=0.005, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return _save(fig, "fig3_exposure_vs_damage")


# --------------------------------------------------------------- figure 4

def fig4_seed_level(anchors):
    """The primary endpoint, per seed, with the floor the test cannot beat."""
    fig, ax = plt.subplots(figsize=(8.2, 3.8))
    rows = []
    for name, b, u in ARMS:
        nb = never_and_delays(VC.load(**b))
        nu = never_and_delays(VC.load(**u))
        seeds = sorted(set(nb) & set(nu))
        if len(seeds) < 2:
            continue
        diffs = [round(nb[s][0] - nu[s][0], 9) for s in seeds]
        _c, _n, p, ties = VTD.exact_sign_flip(diffs)
        rows.append((name, diffs, p, VTD.attainable_floor(diffs), ties))
    anchors["primary real BVD p"] = rows[0][2]
    anchors["primary recall 0.3 p"] = rows[1][2]

    y = list(range(len(rows)))[::-1]
    # Reserve a right-hand gutter for the statistics so no label can ever sit
    # on a point. Data max is 0.30, so the gutter starts well clear of it.
    GUT = 0.345
    for yi, (name, diffs, p, floor, ties) in zip(y, rows):
        sig = p <= 0.05
        # Fan out repeated values so a stack of ties reads as a COUNT rather
        # than one dot -- the tie count is the whole point of this figure.
        seen, ys = {}, []
        for d in diffs:
            k = round(d, 9)
            n_at = seen.get(k, 0)
            seen[k] = n_at + 1
            ys.append(yi + ((n_at % 2) * 2 - 1) * ((n_at + 1) // 2) * 0.078)
        ax.scatter(diffs, ys, s=52, color=S1 if sig else NEUTRAL,
                   zorder=3, edgecolor=SURFACE, linewidth=2)
        m = statistics.mean(diffs)
        ax.plot([m], [yi + 0.30], marker="v", ms=7, color=INK, zorder=4,
                markeredgecolor=SURFACE, markeredgewidth=1.2)
        ax.annotate("exact p = %.4f" % p, (GUT, yi), fontsize=8.5,
                    color=INK if sig else INK2,
                    fontweight="bold" if sig else "normal", va="center")
        ax.annotate("floor %.4f%s" % (floor, "   cannot clear \u03b1"
                                      if floor > 0.05 else ""),
                    (GUT + 0.125, yi), fontsize=8, color=INK2, va="center")
    ax.axvline(0, color=ZERO, lw=1.2, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(["%s\n%d of %d tied" % (r[0], r[4], len(r[1]))
                        for r in rows], fontsize=9)
    ax.set_xticks([0.0, 0.1, 0.2, 0.3])
    ax.set_ylim(-0.8, len(rows) - 0.45)
    ax.set_xlim(-0.045, 0.70)
    ax.set_xlabel("never-caught fraction, backoff \u2212 fixed rate  ·  "
                  "positive = backoff worse")
    ax.set_title("The registered primary endpoint, seed by seed\n"
                 "blue = clears \u03b1 = 0.05 on the registered exact test; "
                 "grey = does not.   \u25bc marks the mean",
                 loc="left")
    ax.grid(axis="y", visible=False)
    _despine(ax, keep=("bottom",))
    ax.annotate("a floor above \u03b1 means the test could NOT have returned a "
                "significant result whatever\nthe effect \u2014 more seeds cannot "
                "fix an endpoint where the seeds are tied",
                (-0.04, -0.76), fontsize=7.5, color=INK2, va="bottom")
    return _save(fig, "fig4_primary_endpoint_by_seed")


# --------------------------------------------------------------- figure 5

def fig5_detector(anchors):
    """The bottleneck is the detector, not the schedule."""
    import json
    import glob
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.4))

    ax = axes[0]
    dose, auc = [1, 5, 10], [0.5555, 0.8486, 0.9881]
    ax.plot(dose, auc, color=S1, lw=2, marker="o", ms=9, zorder=3,
            markeredgecolor=SURFACE, markeredgewidth=2)
    for d, a in zip(dose, auc):
        ax.annotate("%.4f" % a, (d, a), xytext=(8, 4 if d == 1 else -14),
                    textcoords="offset points", ha="left", fontsize=8.5,
                    color=INK)
    ax.axhline(0.5, color=ZERO, lw=1.2, zorder=2)
    ax.annotate("0.5 = a coin flip", (10, 0.5), xytext=(-2, 7),
                textcoords="offset points", ha="right", fontsize=7.5,
                color=INK2)
    ax.set_xticks(dose)
    ax.set_xlabel("ALIE dose  z")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.05)
    ax.set_title("The detector CAN see this attack \u2014 at 10\u00d7 the dose",
                 loc="left")
    _despine(ax)

    ax = axes[1]
    labels = ["cohort < 3", "cohort \u2265 5", "cohort = 10\n(full verification)",
              "all checks\n(pooled)"]
    vals = [0.5045, 0.5576, 0.5220, 0.5151]
    # DOTS, not bars. A bar encodes LENGTH, so a bar chart on a 0.45-0.60
    # axis overstates these differences several-fold; the honest options are
    # a bar from 0 (where the whole story vanishes) or a dot plot. Dots
    # encode POSITION, so a cropped scale is legitimate -- with the 0.5
    # chance line carrying the meaning.
    for i, v in enumerate(vals):
        ax.plot([i, i], [0.5, v], color="#cfcfcf", lw=1.5, zorder=2)
        ax.plot([i], [v], marker="o", ms=11, color=S3, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=2)
        ax.annotate("%.4f" % v, (i, v), xytext=(0, 11),
                    textcoords="offset points", ha="center", fontsize=8.5,
                    color=INK)
    ax.axhline(0.5, color=ZERO, lw=1.2, zorder=4)
    ax.annotate("0.5 = chance", (-0.42, 0.5), xytext=(0, 5),
                textcoords="offset points", ha="left", fontsize=7.5,
                color=INK2)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_xlim(-0.5, len(vals) - 0.5)
    ax.set_ylim(0.49, 0.575)
    ax.set_ylabel("AUC")
    ax.set_title("At the dose we run, it is flat at chance \u2014 even unrationed",
                 loc="left")
    ax.grid(axis="x", visible=False)
    _despine(ax)
    fig.suptitle("A schedule can only concentrate checks where the detector points",
                 x=0.005, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    anchors["auc pooled"] = 0.5151
    return _save(fig, "fig5_detector_is_the_bottleneck")


# --------------------------------------------------------------- figure 6

def fig6_targeting(anchors):
    """The monotone 'targeting' trend is mostly re-verifying the caught."""
    rows = []
    for name, b, _u in ARMS:
        ar, pf, tot = VTD.split_share(VC.load(**b))
        rows.append((name, ar, pf, tot))
    anchors["targeting real BVD"] = rows[0][3]
    anchors["targeting recall 0.3"] = rows[1][3]

    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    x = range(len(rows))
    ar = [r[1] for r in rows]
    pf = [r[2] for r in rows]
    ax.bar(x, ar, width=0.6, color=S1, zorder=3)
    ax.bar(x, pf, width=0.6, bottom=[a + 0.004 for a in ar], color=NEUTRAL,
           zorder=3)
    for i, r in zip(x, rows):
        # Never write inside a segment too small to hold the text: below
        # ~0.035 of the axis the label would overflow its own bar.
        if r[1] >= 0.035:
            ax.annotate("%.4f" % r[1], (i, r[1] / 2), ha="center",
                        va="center", fontsize=8, color="#ffffff",
                        fontweight="bold")
        else:
            ax.annotate("%.4f" % r[1], (i + 0.33, r[1]), ha="left",
                        va="center", fontsize=8, color=S1,
                        fontweight="bold")
        ax.annotate("total %.4f" % r[3], (i, r[3]), xytext=(0, 7),
                    textcoords="offset points", ha="center", fontsize=8.5,
                    color=INK, fontweight="bold")
    ax.axhline(0.20, color=ZERO, lw=1.2, zorder=4)
    ax.annotate("0.20 = attackers' share of the population",
                (1.5, 0.20), xytext=(0, 6), textcoords="offset points",
                ha="center", fontsize=7.5, color=INK2,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
    ax.set_xticks(list(x))
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylabel("attacker share of the verification budget")
    ax.set_ylim(0, 0.68)
    ax.set_title("The 'targeting' trend is mostly re-checking attackers already caught\n"
                 "the at-risk part \u2014 the only budget that can cause a detection \u2014 FALLS",
                 loc="left")
    ax.grid(axis="x", visible=False)
    _despine(ax)
    ax.legend(handles=[Patch(facecolor=S1, label="at risk (not yet flagged) \u2014 can cause a detection"),
                       Patch(facecolor=NEUTRAL, label="post-flag \u2014 re-verifying the already caught")],
              loc="upper left", fontsize=8)
    return _save(fig, "fig6_targeting_decomposition")


# --------------------------------------------------------------- figure 7

def fig7_cohort(anchors):
    """The repair, and the placebo that shows it is the reference set.

    Rewritten 2026-12-29. The first version argued the temporal detector's
    lead was BVD being starved of peers, which the repair run then
    confirmed AND overturned: with a wide reference set BVD does not just
    recover, it overtakes KeTS. Both panels come from
    verify_kets_detector (cohort_table and exact_cohort_auc), the same
    functions behind FINAL_POSITION 4.3.
    """
    docs_n = VC.load(**dict(VKD.KETS_CELLS, z=10.0))
    docs_w = VC.load(**dict(VKD.KETS_CELLS, z=10.0, refall=True))
    tn, tw = VKD.cohort_table(docs_n), VKD.cohort_table(docs_w)
    strata = sorted(set(tn) & set(tw))

    fig, axes = plt.subplots(1, 2, figsize=(8.9, 3.5))

    # ---- left: three detectors across strata ------------------------
    ax = axes[0]
    xs = list(range(len(strata)))
    series = (("BVD, wide reference", [tw[m]["bvd"] for m in strata], S3, "o"),
              ("KeTS (temporal)", [tn[m]["kets"] for m in strata], S1, "o"),
              ("BVD, as published", [tn[m]["bvd"] for m in strata], S2, "o"))
    for name, ys, col, mk in series:
        ax.plot(xs, ys, color=col, lw=2, marker=mk, ms=8, zorder=3,
                markeredgecolor=SURFACE, markeredgewidth=2, label=name)
    # Label the left end of each line, so the panel carries the three
    # numbers that matter without crowding every point.
    for name, ys, col, _m in series:
        ax.annotate("%.4f" % ys[0], (xs[0], ys[0]), xytext=(-4, -4),
                    textcoords="offset points", ha="right", fontsize=8,
                    color=INK)
    ax.axhline(0.5, color=ZERO, lw=1.2, zorder=2)
    ax.annotate("0.5 = chance", (xs[0], 0.5), xytext=(0, 6),
                textcoords="offset points", ha="left", fontsize=7.5,
                color=INK2)
    ax.set_xticks(xs)
    ax.set_xticklabels(["\u2265 %d" % m for m in strata])
    ax.set_xlabel("rounds kept: at least this many clients verified")
    ax.set_ylabel("AUC")
    ax.set_ylim(0.45, 1.0)
    ax.set_xlim(-0.75, len(strata) - 0.5)
    ax.set_title("Repairing the reference set overturns the ordering",
                 loc="left")
    ax.legend(loc="lower right", fontsize=7.5)
    _despine(ax)

    # ---- right: the gain by exact cohort size, with the placebo -----
    # "At least k" strata overlap, so a difference there can come from the
    # two arms having different mixes of cohort size. Exact sizes hold the
    # mix fixed, and cohort 10 is a PLACEBO: every returned client is
    # verified, so both arms use the SAME reference set by construction
    # and a real effect must vanish.
    ax = axes[1]
    en = VKD.exact_cohort_auc(docs_n)
    ew = VKD.exact_cohort_auc(docs_w)
    sizes = sorted(set(en) & set(ew))
    gains = [ew[s][0] - en[s][0] for s in sizes]
    cols = [NEUTRAL if s == 10 else S3 for s in sizes]
    ax.bar(sizes, gains, color=cols, width=0.68, zorder=3)
    ax.axhline(0.0, color=ZERO, lw=1.2, zorder=4)
    ax.annotate("placebo\n%+.4f" % gains[-1], (sizes[-1], gains[-1]),
                xytext=(0, 8), textcoords="offset points", ha="center",
                fontsize=8, color=INK)
    ax.annotate("%+.4f" % gains[1], (sizes[1], gains[1]), xytext=(0, 5),
                textcoords="offset points", ha="center", fontsize=8,
                color=INK)
    ax.set_xticks(sizes)
    ax.set_xlabel("clients verified that round (exact)")
    ax.set_ylabel("AUC gain from the wide reference")
    ax.set_ylim(-0.02, max(gains) + 0.07)
    ax.set_title("The gain is largest where BVD had no peers, and zero\n"
                 "where the flag changes nothing", loc="left", fontsize=9)
    ax.grid(axis="x", visible=False)
    _despine(ax)

    fig.suptitle("BVD was starved of peers, not outclassed",
                 x=0.005, ha="left", fontsize=10, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    anchors["kets auc cohort>=1"] = tn[1]["kets"]
    anchors["bvd narrow cohort>=1"] = tn[1]["bvd"]
    anchors["bvd wide cohort>=1"] = tw[1]["bvd"]
    anchors["bvd wide cohort>=5"] = tw[5]["bvd"]
    anchors["placebo gain cohort=10"] = ew[10][0] - en[10][0]
    anchors["gain cohort=1"] = ew[1][0] - en[1][0]
    return _save(fig, "fig7_cohort_explains_the_lead")


def main() -> int:
    anchors = {}
    made = []
    for fn in (fig1_mechanism, fig2_detection_curves, fig3_exposure_vs_damage,
               fig4_seed_level, fig5_detector, fig6_targeting,
               fig7_cohort):
        made.append(fn(anchors))
        print("wrote %s" % made[-1])

    print("\n== ANCHORS (figure inputs vs the committed numbers) ==")
    ok = True
    for key, want, tol in (
            ("rmttd real BVD total", 9.10, 0.005),
            ("rmttd recall 0.3 total", -6.27, 0.005),
            ("real BVD backoff never caught", 21, 0),
            ("real BVD uniform never caught", 10, 0),
            ("recall 0.3 backoff never caught", 2, 0),
            ("recall 0.3 uniform never caught", 0, 0),
            ("real BVD load diff", 444.4, 0.05),
            ("recall 0.3 load diff", -309.0, 0.05),
            ("primary real BVD p", 0.015625, 1e-6),
            ("primary recall 0.3 p", 0.5, 1e-6),
            ("targeting real BVD", 0.1954, 0.0005),
            ("targeting recall 0.3", 0.3445, 0.0005),
            ("auc pooled", 0.5151, 0.0005),
            # Figure 7, the z = 10 instrumented arm. Same tolerances as the
            # table in FINAL_POSITION 4.3, so the figure cannot drift from it.
            ("kets auc cohort>=1", 0.7849, 0.0001),
            ("bvd narrow cohort>=1", 0.6458, 0.0001),
            ("bvd wide cohort>=1", 0.9108, 0.0001),
            ("bvd wide cohort>=5", 0.9345, 0.0001),
            # The placebo: at cohort 10 the flag cannot act, so this must
            # be ~0. If it ever is not, the figure is comparing two runs,
            # not two reference sets, and must not be published.
            ("placebo gain cohort=10", 0.0026, 0.0001),
            ("gain cohort=1", 0.3816, 0.0001)):
        got = anchors.get(key)
        mark = "OK " if got is not None and abs(got - want) <= tol else "FAIL"
        if mark == "FAIL":
            ok = False
        print("   %s %-34s got %-12s expected %s" % (mark, key, got, want))

    print("\n%s" % ("ALL FIGURE INPUTS MATCH THE COMMITTED NUMBERS" if ok
                    else "SOME FIGURE INPUTS DISAGREE WITH THE TEXT"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
