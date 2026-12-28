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

**WITHDRAWN (2026-12-26): the Pinsker comparison.** An earlier version of
this section claimed `verify_information_bound.py` block 2 "goes further than
ADAPT" by bounding what ANY decision rule can do, and quoted TV <= 0.083 and
TV <= 0.179. **That claim is withdrawn, and it should never have been made
here**, because `DETECTOR_LIMITS.md` corrections 6 and 7 had already withdrawn
the same argument for the same reasons. Writing it again in a new file is the
repo's recurring failure mode: a claim retired in one document reappearing in
another. Four independent defects, each verified this session:

* **The gap it rests on is not significant.** d = 323/2086 = 0.154842,
  f = 1221/8588 = 0.142175, difference **0.012667**, pooled se 0.008586,
  **z = 1.475, p = 0.1401** (two-proportion test on the raw counts).
* **The plug-in KL is badly biased up at these counts.** Simulating 20,000
  draws under the null d = f gives a mean plug-in KL of **2.992e-04 — 47% of
  the 6.421841e-04 reported**. Nearly half the "information" is estimation
  noise.
* **The interval is useless as a ceiling.** Bootstrap 95% CI on KL is
  **[2.249e-06, 3.540e-03]**, so TV at j = 100 lies in **[0.011, 0.421]**, not
  at 0.179. An upper bound must be fed an upper confidence limit.
* **It does not bound "any rule" anyway.** It bounds rules that see only the
  binary flag. The server's transcript also carries `bvd_max_z`, and by the
  data-processing inequality flag-KL <= score-KL, so the flag bound is not a
  ceiling for score-based rules. Block 3 of the same script computes the score
  separation and the two were never reconciled.

Nothing in this file now compares our information figures to ADAPT's
Proposition 6.8. The two quantities are different: Prop 6.8 needs
`D_KL(P_rho' || P_rho)`, a pre-change-vs-post-change **mixture** divergence,
while ours is **class-conditional** KL(attacker || honest). On our own flag
rates the ADAPT-shaped quantity is `KL(Bern(0.14472) || Bern(0.14220))`,
roughly **4%** of the number we had been quoting.

**Where ADAPT is ahead, stated plainly.** `ANALYSIS.md` P0.6 lists what we
have *not* established: **no variance or tail bound** on the hitting time
(everything is an expectation), the cost law `T^(1/(1+s))` is an integral
approximation rather than a theorem with error bounds, and `r` is treated as
constant though it drifts as the model trains. ADAPT also has the on-off
regime-switching analysis and a published fix; we have neither.

**The strongest statement the mathematics actually supports** (checked by a
reviewer that recomputed every number and rejected three of four draft
claims):

> Theorem 6.2 bounds detection by the probability that the queried set meets
> the changed set, `P_1(H_U <= tau + d)`, and leaves that probability
> unspecified for any particular schedule. For `|U| = 1` under our backoff
> schedule we can evaluate it in closed form. Because the clean streak
> advances only on a verification, `p_j` is constant on the event that the
> client is not queried, so — provided cohort membership is uniform and
> independent of scheduler state, and no forced-verification gate is active —
> the calendar hitting time is exactly **Geometric(q*p_j)** with
> **q = m/N = 0.2**, giving `P(H_U <= tau + Delta) = 1 - (1 - q*p_j)^Delta`
> and mean `1/(q*p_j)`. Requiring a flag as well as a query multiplies the
> per-check success by the recall `d`, giving our `E_j`.

This is an **instantiation of one term of their bound for a single client** —
not an independent derivation, and not a generalisation of the theorem.

**Three draft claims were rejected outright**, recorded so they are not
retried:

1. *"Our E_j and their H_U are the same object."* **No.** `E_j` counts
   **appearance-rounds**, `H_U` counts **calendar rounds**; the factor is
   `q = 0.2`, i.e. **5x**. And `E_j` is a **mean** where Theorem 6.2 needs a
   **tail probability**. For `|U| = 1` the law is exactly geometric, so quote
   the tail, not the mean.
2. *"Their alpha term and our d play the same role."* **No — a category
   error.** `alpha` bounds a **false-alarm** probability under the no-change
   world (Type I); `d` is **recall** under the change world (Type II). They
   are not interchangeable, and Theorem 6.2's `alpha` is untouched by recall.
3. *"We can plug our KL into their Proposition 6.8."* **No, and it is
   self-refuting.** `ln T / (m * KL)` with T = 100, m = 10, KL = 6.42e-04
   gives **725 rounds**, while our own P0.1 gives a first flag at 49.59
   appearance-rounds = **248 calendar rounds** at q = 0.2 — a "lower bound"
   our own measurement beats by 2.9x, which proves the quantities differ.
   Their `m_mon` is draws per round; our runs deliver **2.13 checks/round**,
   not 10. Lorden delay also presumes a mean-time-to-false-alarm constraint,
   and P0.1 has none.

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

## 4b. The three detectors, side by side

Read from the papers this session. The point of the table is that **the three
systems do not even score the same object**, which is why only one row has an
AUC and why a three-way head-to-head is not possible as stated.

| | what the score is | what it scores | needs | AUC reported |
|---|---|---|---|---|
| **BVD** (ours) | *spatial*: distance to a leave-one-out median of other verified clients, on ESP blocks, max over blocks | **a client, per round** | nothing extra | **0.5151** (measured by us) |

> **0.5151 is the campaign dose (ALIE z = 1), and it is not the whole
> story** (added 2026-12-28). We since ran KeTS's own temporal signal on the
> same cells and a 10-seed arm at z = 10. There BVD scores **0.6672** pooled
> and KeTS **0.7745**, a lead of **+0.1390** (10/10 seeds, p = 0.0020). But
> stratified by how many clients were verified, the lead is **+0.1391** at
> cohort ≥ 1 and **+0.0047** (p = 0.8027) at cohort ≥ 5 — KeTS is flat
> across strata while BVD climbs, so the gap is BVD being starved of peers,
> not the temporal signal separating better. The comparison a reader should
> take from this table is therefore *dose- and cohort-dependent*, not a
> single number. See `FINAL_POSITION.md` §4.3 and figure 7.
| **KeTS** | *temporal*: cosine + L2 between a client's update and **its own previous** update | **a client** | each client's previous update retained | none |
| **ADAPT** | CUSUM on `V_t`, the sample **variance across clients** of alignment scores `s_i,t = (1 + cos(g_i, g_0))/2` (Eq. 3, p. 5) | **a round** — it flags *a change in the population*, not a client | a **server reference dataset** `D_0` for the reference gradient `g_0` | none, **and none is possible for the CUSUM** |

**ADAPT's detector, as actually configured (Sec. 7.1, p. 22).** CUSUM window
**W = 50** against horizon **T = 100**, so `t - tau_hat > W + 1` makes
**round 52 the first eligible detection round**, and **at most one alarm can
occur in the whole 100-round experiment**. For Clean Surge the attack runs
rounds 34-66, so the detector cannot fire for the first 18 rounds of the
surge. Measured consequence from their own ablation (Table 5, p. 24):
removing change detection costs **-1.96 pp** in S1 and **-3.90 pp** in S3 —
which is **71% and 78%** of ADAPT's **+2.76 / +5.01 pp** margin over FLTrust.
So the change detector *is* the main driver of their headline gain, late
start notwithstanding. *(Measured: their table. Not an inference.)*

**No AUC for the CUSUM is not an omission — it is a category difference.** A
change-point alarm on a round has no per-client label to score. Their
per-client **alignment score** could be scored by AUC; they do not report it.

**What this costs us.** Neither rival detector is computable from our stored
runs, for different reasons, both verified this session:

* **KeTS:** no raw updates are stored and the cosine lists come back empty,
  so a client-vs-its-own-past distance cannot be formed at all.
* **ADAPT:** we have **no server reference dataset and no reference
  gradient** anywhere in the pipeline (grep found only a comment in
  `algo3_bvd_aggregation.py:541`), so the alignment score cannot be formed
  either.

**One limitation they share with us, which weakens the LiBRA contrast in
section 4.** ADAPT states it plainly (Sec. 8.2, p. 26): *"Secure aggregation
protocols that reveal only the sum of client updates preclude this scoring
rule."* So ADAPT is **also** secure-aggregation incompatible. Our note in
section 4 implied this was a gap specific to BVD; it is a gap shared by BVD,
KeTS and ADAPT alike, and LiBRA's logit route is the odd one out.

**Two further caveats on ADAPT's experiments, stated by the paper itself.**
Reference data `D_0` is drawn from the **evaluation split** `E`, so accuracy
is reported under a disclosed *reference-overlap protocol* (Eq. 52, p. 21);
and *"exact reproduction of these results remains unverified"* (p. 21), with
differences called *"descriptive"* over **3 seeds** (p. 23). Separately, the
Krum baseline runs outside its own assumption: the probability of exceeding
Krum's assumed attacker count is **62.6%** at 40 active clients and **84.1%**
at 50 (Eq. 53, p. 22).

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
