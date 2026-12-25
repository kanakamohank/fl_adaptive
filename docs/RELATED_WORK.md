# Related work: three papers, and what each does to our position

**Read 2026-12-25.** None of these has been reproduced locally. Every figure
below is a *claim from the paper*, not a measurement — the standard this
project applies to its own numbers applies doubly to someone else's.

| | what it is | relation to us |
|---|---|---|
| **ADAPT** (arXiv 2612.34076v1, Deressa & Hasan, Waterloo, 21 Dec 2026) | reputation-based client selection under regime-switching adversaries | **proves our empirical result as a theorem, and runs our missing experiment** |
| **KeTS** (arXiv 2501.06729v1, Gangwal, Conti, Pauselli, 12 Jan 2025) | kernel trust segmentation, temporal self-consistency | complement: temporal signal vs our spatial one |
| **"Where to check an AI alarm"** (arXiv 2612.24059v1, Xu, Cheng & Yu, 15 Dec 2026, math.ST) | where to place gold-standard labels when auditing a change-point alarm | **not federated learning**; the formal version of a bias we found empirically |

> **Note on the links given.** The uploaded PDF is ADAPT, arXiv
> **2612.34076v1**. The URL supplied alongside it, arXiv **2612.24059v1**, is
> a different paper — a statistics paper with no clients, rounds or
> adversaries. Both are covered here because both bear on the work, but they
> are not the same paper and should not be cited as one.

---

## 1. ADAPT — the important one

**It states our central finding as a theorem.** From the abstract:

> "Reputation-based client selection can delay detection of changes in
> clients that a federated learning server rarely queries… detection
> probability is at most the false-alarm probability plus the probability of
> querying at least one affected client."

That is precisely what this campaign measured. Backoff rarely queries
clients with long clean streaks; against the real detector it leaves
**21 vs 10 of 100** attackers never caught (exact p = 0.0156), and the RMTTD
decomposition attributes **+11.00 of the +9.10** total to the coverage
(cure) term rather than to speed. ADAPT derives the bound; we measured the
consequence, independently and concurrently.

**This is the strongest external support the thesis has**, and it should be
cited as such rather than treated as competition. Two groups, different
methods — one analytical, one a 500-round empirical campaign — reached the
same conclusion about the same mechanism.

**Their fix is our baseline.** ADAPT-M "draws a fresh uniform sample each
round" for monitoring, and the paper's own analysis says fresh coverage is
*necessary* for detection power above the false-alarm rate. Uniform random
verification is exactly the arm backoff lost to. Their theory says why.

**They ran our missing experiment.** `TODO.md` item 3 — on-off adversaries,
which `THREAT_MODEL.md` names as decisive and which I flagged yesterday as
the real remaining gap — is ADAPT's entire subject. Three schedules, which
we could adopt directly rather than invent:

- **Clean Surge (S1):** attacker fraction 0 → 0.4 → 0, boundaries at T/3, 2T/3
- **Gradual Infiltration (S2):** 0.1 → 0.5 rising linearly over 100 rounds
- **Multi-Regime (S3):** 10 / 30 / 50 / 20 active clients across four blocks

**Mechanism, for the comparison table.** Alignment score
`s_i,t = (1 + cos(g_i, g_0))/2 ∈ [0,1]` against a server reference gradient
(FLTrust-style, so it *needs a server reference dataset*); reputation
`R_i,t = (1−γ)R_i,t−1 + γ·s_i,t`, an EWMA that **can recover**; a CUSUM
detector on the **cross-client variance of those scores** over a window,
alarming when `G_t > h·V̄_hist`, with selective weight resets on alarm.

So the detector is cross-client *and* temporal — second-order, a change in
the dispersion of a cross-client statistic. Ours is first-order cross-client;
KeTS is first-order temporal.

**Their results:** CIFAR-10, N = 100, m = 10 per round, T = 100 rounds,
Dirichlet α = 0.5, sign-flip, **3 seeds**. ADAPT 71.28 ± 0.74 / 65.36 ± 1.14
/ 67.84 ± 0.96 against FLTrust 68.52 ± 0.73 / 60.14 ± 1.31 / 62.83 ± 1.08 —
gaps of **+2.76 / +5.22 / +5.01 pp** across S1 / S2 / S3.

**Where our methodology applies, and it is a respectful critique rather than
a gotcha.** The paper is unusually candid: it says the accuracy differences
"are descriptive", the reference-size study uses **one seed**, the character
recognition results are point estimates, and — remarkably — that "the
original per-seed configurations associated with the reported results have
not been fully recovered; therefore, exact reproduction of these results
remains unverified."

At **3 seeds** the exact paired sign-flip floor is **0.250**, so none of
those gaps can reach significance on an assumption-free test *whatever the
effect size*. The ± figures are standard deviations across three runs, not
intervals on the difference. That is exactly the trap this campaign spent
twenty-three corrections learning to avoid, and `attainable_floor()` is six
lines. **Re-running ADAPT's three schedules at 10 seeds with exact tests is
a contribution in itself** — and it is the same instrument we already built.

Note also: like KeTS, ADAPT's *evaluation* reports no TPR, FPR or AUC. The
detection guarantees are theoretical; the table is accuracy.

---

## 2. KeTS — unchanged assessment

Covered in `KETS_EXTENSION.md`. Briefly: temporal self-consistency (cosine +
L2 against a client's own previous update), monotone-decreasing trust with
**permanent** exclusion, no detection metrics reported anywhere, and a
possible data-removal confound. The extension that matters is still E1 —
*measure its detector*.

**What ADAPT adds to the KeTS reading:** ADAPT's reputation recovers, KeTS's
cannot. Under ADAPT's own threat model — an adversary that builds reputation
and then switches — a monotone trust rule is strictly worse than an EWMA,
because it has no mechanism to re-admit a client whose score recovers and no
mechanism to re-examine one whose history is stale. KeTS's permanent
exclusion also hands a *slow* attacker an advantage, which is the same
exposure we recorded as E2/E3.

---

## 3. "Where to check an AI alarm" — a different field, one sharp idea

Not federated learning: no clients, rounds, aggregation or adversary. It
asks where to buy expert labels when auditing an automated change-point
alarm.

**The idea that transfers.** Labels drawn from inside the window that raised
the alarm are *biased toward confirming it* (their Theorem 1), because the
alarm and the audit read the same noise. Valid, powerful checks come from
*outside* the detector's footprint. Reported effect: a nominally 5% test
confirms **24%** of false alarms when a quarter of the window is labelled
and **85%** when all of it is, at error correlation 0.8.

**We found the empirical shadow of this and did not have the name for it.**
Two instances in our own ledger:

- The **targeting metric**: **91.5%** of the recall-0.3 figure is *post-flag*
  re-verification of attackers already caught. We were measuring verification
  effort concentrated where the detector had already fired and reading it as
  evidence about detection. That is their bias, in our data.
- The **"caught within k appearances" endpoint**, which `PREREGISTRATION.md`
  B2 declined as primary because it rewards a schedule for front-loading its
  own checks — a selection-induced bias of the same family. It is the one
  endpoint where backoff "wins" (p = 0.0059), and the win is an artefact.

**What it does not give us:** any scheduling or budget algorithm. Its only
budget notion is labels per side. The authors list budgeted choice of which
alarms to verify as open work — which is, in a different vocabulary, our
problem.

---

## 4. What this does to our position

**Strengthened.** ADAPT independently derives the mechanism behind our
headline result. `FINAL_POSITION.md` §1's corollary — *the ceiling on a
verification schedule is the detector it schedules* — now has a companion
result bounding detection by query probability. Cite it.

**Narrowed.** ADAPT occupies the "fix it with change-point detection and
restarts" position. We should not re-derive that. Our distinct ground is
what neither ADAPT nor KeTS does: **measure the detector**, run **exact
tests at adequate seeds with attainable floors**, and separate *measurable*
from *untestable*.

**Three concrete things this suggests, in priority order:**

1. **Adopt ADAPT's three attack schedules for TODO item 3.** They are
   specified precisely enough to implement, and using a published schedule
   makes the on-off result comparable instead of bespoke.
2. **Re-run ADAPT's comparison at 10 seeds with exact tests and floors.**
   Their own text says reproduction is unverified and the differences are
   descriptive. Settling whether +2.76 to +5.22 pp survives an
   assumption-free test is a clean, self-contained contribution.
3. **Measure the detector in all three systems** — ours (done: AUC 0.5151),
   KeTS (E1), ADAPT (alignment-score variance). None of the three papers
   reports an AUC. That is the gap our instrument already fills.
