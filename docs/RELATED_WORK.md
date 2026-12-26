# Related work: four papers, and what each does to our position

**Read 2026-12-25.** None of these has been reproduced locally. Every figure
below is a *claim from the paper*, not a measurement — the standard this
project applies to its own numbers applies doubly to someone else's.

| | what it is | relation to us |
|---|---|---|
| **ADAPT** (arXiv 2612.34076v1, Deressa & Hasan, Waterloo, 21 Dec 2026) | reputation-based client selection under regime-switching adversaries | **proves our empirical result as a theorem, and runs our missing experiment** |
| **KeTS** (arXiv 2501.06729v1, Gangwal, Conti, Pauselli, 12 Jan 2025) | kernel trust segmentation, temporal self-consistency | complement: temporal signal vs our spatial one |
| **"Where to check an AI alarm"** (arXiv 2612.24059v1, Xu, Cheng & Yu, 15 Dec 2026, math.ST) | where to place gold-standard labels when auditing a change-point alarm | **not federated learning**; the formal version of a bias we found empirically |
| **LiBRA** (arXiv 2610.27357v1, Tijani, Jiang & Liu, Deakin, 19 Oct 2026) | Byzantine-robust selection from output logits instead of parameters | in scope but **not** a free detector: cost moves to the client, i.i.d. only |

> **Note on the links given.** The first uploaded PDF is ADAPT, arXiv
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
(cure) term rather than to speed.

**Correction (2026-12-26): "ADAPT derives the bound; we measured the
consequence" understated what we have.** An earlier draft of this section
said that. It is wrong — `docs/ANALYSIS.md` derives the same relationship,
and in two respects ours is sharper:

* **P0.1 is exact, not a bound.** `E_j = SUM_i (1-d)^i / p_(j+i)` gives the
  expected appearance-rounds to first detection from clean streak `j`, as a
  function of the verification probability `p` and the detector's recall
  `d`. ADAPT bounds a detection probability; this is a closed form for the
  same mechanism, and it is **validated against simulation driving the real
  `backoff_probability`** — closed form **17.00** vs simulated **16.78** at
  s=0.5, d=0.142, and **49.59** vs **49.86** at s=1.0 (0.0% censored;
  `experiments/analysis_validate.py`, horizon 4000). The simulated column is
  Monte Carlo and moves slightly between runs; the closed form does not.
* **P0.5 names an asymmetry ADAPT does not.** The *honest* reset rate sets
  the arm's cost, the *attacker's* sets the delay — and before its first
  flag an attacker's measured score-based reset rate is **0.000**, so it
  slides down the backoff curve unimpeded. Using one rate on both sides
  predicts backoff *wins*; the asymmetric pair predicts it loses, which is
  what the runs show.

**And `verify_information_bound.py` block 2 goes further than ADAPT.** It
puts a **Pinsker bound on what ANY decision rule can do**, not just on a
sampling schedule: KL(attacker || honest) per check = **0.000642 nats**, so
the largest total-variation separation reachable is **TV <= 0.083** at this
schedule's **21.3** checks per client, and **TV <= 0.179** even if *every*
appearance were checked (~100). Operating point **d = 0.1548, f = 0.1422**
over **2,086 attacker checks and 8,588 honest checks**, both reproduce-first
anchors matching to +/-0.002, exit 0. ADAPT's bound says a schedule that
rarely queries cannot detect; ours says that at this detector's information
content **no rule can**, however it queries.

**Where ADAPT is ahead, stated plainly.** `ANALYSIS.md` P0.6 lists what we
have *not* established: **no variance or tail bound** on the hitting time
(everything is an expectation), the cost law `T^(1/(1+s))` is an integral
approximation rather than a theorem with error bounds, and `r` is treated as
constant though it drifts as the model trains. ADAPT also has the on-off
regime-switching analysis and a published fix; we have neither.

So the honest framing is **two independent derivations of the same
mechanism, ours exact and empirically validated, theirs more general and
with tail behaviour we lack** — not "they derived it, we measured it".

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

## 4. LiBRA — a cheaper place to look, not a better one

**What it is.** Krum, Multi-Krum and Bulyan decide who to trust by comparing
clients' *parameter vectors* — tens of thousands to millions of numbers each.
LiBRA replaces that with a **logit fingerprint**: the server sends each client
a small fixed probe batch, the client returns its model's class-score matrix
(C x C, so 10 x 10 on CIFAR-10), and the same selection rules run on those
instead. Nothing about Krum changes except what it measures.

**Why the thesis should care.** Our headline result is that the ceiling on a
verification schedule is the detector it schedules, and our detector sits at
**AUC 0.5151** (`verify_detector_cohort.py`, pooled over all cohort sizes,
re-run this session). The obvious next question is whether a *better* signal
exists. LiBRA is a candidate: it claims **AUC 0.988-1.000** against parameter
distance's **0.993-1.000** (p. 8, Table 5).

**Three reasons that comparison is not the rescue it looks like.**

1. **The settings are not comparable.** LiBRA is evaluated **i.i.d.** on
   Fashion-MNIST and CIFAR-10, with 100 clients, exactly f = 2 adversaries in
   every cohort of 10, 100 rounds, 3 repeats. Ours is **Dirichlet alpha = 1.0**,
   50 clients, cohort 10, ALIE at z = 1, 500 rounds, 10 seeds. The paper's own
   limitations say heterogeneous data is **untested** and adaptive adversaries
   are **future work** (Remark 4). ALIE is an adaptive adversary on
   non-i.i.d. data: the two settings barely overlap. 0.988 vs 0.5151 is not a
   like-for-like gap, and quoting it as one would be the exact mistake this
   project keeps correcting.
2. **It is not an improvement over what it replaces.** Per-cell medians differ
   from parameter distance by **at most 0.006, and by 0.000 at the median**;
   precision@m differs by **0.000** (Table 5). LiBRA's claim is *parity at
   lower server cost*, not better detection. A tie at 0.99 in an i.i.d.
   setting says nothing about a coin-flip at alpha = 1.0.
3. **The cost is moved, not removed.** Server-side comparison is
   **291x / 5,524x / 49,090x** cheaper (parameter dimensions d = 29,130 /
   552,362 / 4,909,002), but the client must run the probe batch: **78% to
   217% of a local training round**. The paper says so itself — *"a shift in
   where the work is done ... rather than a reduction in total work."*
   **This is the finding that matters for us.** TODO item 5's hybrid design
   assumed a cheap always-on score that a verification schedule could consult
   for free. LiBRA is not that. Budgeting it means budgeting roughly one extra
   local epoch per client per probe, which is the same currency our cost-matched
   arms already spend on verification. **Measured from the paper: there is no
   free score here.** Whether a probe beats a verification at equal cost is an
   open question, not a given.

**The gap it does expose.** LiBRA's selection reads **no client parameters at
all**, so it composes with secure aggregation. Our BVD reads projected
parameter blocks, so it does not. That is a real limitation of our design that
we have not stated anywhere, and it belongs in the limitations section whether
or not we ever use logits.

**Verdict: in scope, low priority, one honest sentence.** Not out of place —
it is the same problem, one layer up. But it does not raise our detector, and
adopting it would mean re-running the campaign on i.i.d. data to match a
setting we deliberately left behind. The defensible use is a citation: *a
contemporaneous line of work improves the cost and privacy profile of
distance-based selection without improving its accuracy, and reports no
results under heterogeneity.*

**Provenance:** every number above is read from the supplied PDF (Table 5,
p. 8; cost discussion p. 9; Remark 4). **Nothing was reproduced locally and
no LiBRA code was run.** Our 0.5151 is ours, from `verify_detector_cohort.py`.

---

## 5. What this does to our position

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
4. **Re-scope TODO item 5 (hybrid architecture).** It assumed a cheap
   always-on score. LiBRA is the closest published candidate and it is
   **not cheap on the client** (78%-217% of a local training round, p. 9).
   Item 5 should either name a score whose cost is actually known, or be
   restated as a cost-accounting question rather than an architecture.

**Also add to limitations:** BVD reads projected client parameters, so it is
**not secure-aggregation compatible**. LiBRA's logit route is. We have never
said this; it is a genuine limitation of our design, independent of whether we
adopt logits.
