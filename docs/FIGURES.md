# Figures

Six figures, one per finding, now covering **five arms** (real BVD, the
three synthetic recalls, and sign_flip). **Regenerate with:**

```bash
python3.13 experiments/make_figures.py      # needs matplotlib
```

It writes PNG (200 dpi, for screen) and PDF (vector, for the thesis) to
`results/_figures/`, and ends with an **ANCHORS** block that re-derives 13
committed numbers from the raw runs and exits non-zero if any has moved. A
figure here therefore cannot quietly disagree with the tables — if the text
and a figure differ, the script is the arbiter and one of them is stale.

The arm list itself is `verify_claims.CAMPAIGN_ARMS`, shared with the
analysis scripts — when three scripts each kept their own copy, a new arm
was silently dropped from the figures while every anchor still passed.

**Every number is computed from the same loaders the tables use**
(`verify_claims.load`, `verify_targeting_decomposition`,
`verify_damage_before_detection`, and for figure 7
`verify_kets_detector.cohort_table` — the same function behind the table in
`FINAL_POSITION.md` §4.3). Nothing is retyped from a document.

**Figure 7 is on a different arm from figures 1–6.** Those are the z = 1
campaign arms; figure 7 is the z = 10, 10-seed instrumented arm. Do not read
an AUC across the two.

---

| # | File | What it shows | Source |
|---|---|---|---|
| 1 | `fig1_mechanism_rmttd_decomposition` | **The headline.** RMTTD at τ = 100 as a waterfall: coverage (cure) + speed (timing) = total, per detector quality. The sign reverses between real BVD (+9.10) and recall 0.3 (−6.27), and the reversal is carried by *timing*. | `DETECTOR_LIMITS.md` §2a |
| 2 | `fig2_detection_curves` | **Why "which arm is ahead" is a bad question.** Cumulative attackers caught vs appearances, both arms, log x. The curves **cross** in both panels, which is what makes the log-rank test the wrong test. | §2, §9 item 14 |
| 3 | `fig3_exposure_vs_damage` | **Exposure and damage are decoupled.** Per-seed exposure difference (large, significant) beside per-seed accuracy difference (nil, wrong sign). Two panels, two units — deliberately not one dual-axis plot. | §2b |
| 4 | `fig4_primary_endpoint_by_seed` | **The registered primary endpoint, and its floor.** Per-seed never-caught differences, with the tie count and the smallest p the exact test could have returned. Shows why recall 0.3 is *untestable*, not merely non-significant. | `PREREGISTRATION.md` B8a |
| 5 | `fig5_detector_is_the_bottleneck` | **The schedule is not the bottleneck.** Left: the detector reaches AUC 0.9881 at 10× the dose, so it is not blind to the attack's shape. Right: at the dose we run it is not distinguishable from chance, *even at full verification*. **The right panel plots the published arm only** — `make_figures.py:433` hardcodes `[0.5045, 0.5576, 0.5220, 0.5151]`; the repaired arm's 0.5080, CI [0.4766, 0.5395] at 10 seeds is **not** drawn. Redrawing it with the repaired point is open work. | §3, §4 |
| 6 | `fig6_targeting_decomposition` | **The "targeting" trend is an artefact.** The rising attacker budget share splits into at-risk (falling) and post-flag (rising); only the at-risk part can cause a detection. | §5 |
| 7 | `fig7_cohort_explains_the_lead` | **BVD was starved of peers, not outclassed.** Left: three lines across verified-cohort strata — repaired BVD (0.9108) above KeTS (0.7849) above BVD as published (0.6458), i.e. the repair reverses the ordering. Right: the repair's gain by *exact* cohort size, which holds the mix fixed, decaying from **+0.3816** at cohort 1 to **+0.0026** at cohort 10 — the **placebo**, where both arms use the same reference set by construction and a real effect must vanish. | `FINAL_POSITION.md` §4.4 |

---

## Design notes, so a future figure matches

- **Palette:** the first three slots of the validated categorical set —
  `#257de0` blue, `#f47230` orange, `#00b894` aqua. Validated as a set:
  worst adjacent CVD ΔE **12.6**, normal-vision ΔE **28.1**, no check fails.
  Two slots sit below 3:1 contrast on white, so the **relief rule** applies
  and every series carries a direct label; colour never carries identity
  alone. `src/tests/test_make_figures.py` pins the hexes, so changing one
  without re-running the validator fails the suite.
- **No dual axes, ever.** Two measures of different scale get two panels
  (fig 3), never two y-scales on one plot.
- **Dots, not bars, on a cropped scale.** Fig 5's right panel is a dot plot
  because a bar encodes *length*: a bar chart on a 0.45–0.60 axis would
  overstate those AUC differences several-fold. Dots encode position, so a
  cropped scale is honest with the 0.5 chance line carrying the meaning.
- **A waterfall, not a stack, for signed components.** Fig 1's cure and
  timing can have opposite signs, so a stack anchored at zero would not
  visually sum to the total.
- **Solid gridlines only.** A dashed rule reads as a data series.
- **No labels inside segments too small to hold them** (fig 6 moves them
  outside below ~0.035 of the axis).
- **Limits are computed from the data**, not fixed — a hard-coded limit
  clipped a real data point in fig 3 on the first pass.

## What the figures deliberately do not do

- **No figure asserts significance that the tests do not support.** Fig 4
  prints the attainable floor beside every p precisely so a null cannot be
  read as evidence of no effect.
- **No figure claims one arm is ahead "throughout."** Both measured arms
  cross (fig 2); an earlier draft caption said "ahead throughout" and was
  corrected because it contradicted §4 of the decomposition script.
- **Nothing is simulated.** Every point is a measured seed or cell.
