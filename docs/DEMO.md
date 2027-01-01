# TAVS-ESP — Demonstration Script

**Trust-adaptive verification scheduling under Byzantine attack: what we
claimed, what we measured, and the defect we found in our own detector.**

---

### How to use this document

| Section | Use it for |
|---|---|
| **Part 0** | The 60-second version. Read this if nothing else. |
| **Part 1–2** | Setting and method, with the equations. |
| **Part 3** | How every number in this talk is computed. |
| **Part 4** | The seven figures, in presentation order. One per claim. |
| **Part 5** | Caveats to volunteer before you are asked. |
| **Part 6** | Live commands. All finish in under 30 seconds. |
| **Part 7** | Questions you will get, with answers. |
| **Appendix** | Every formula in one place. |

*Every number is reproduced by a script named beside it. Nothing is
retyped from a document.*

---

## Part 0 — The 60-second version

We asked whether **scheduling verification cleverly** beats **checking at
a fixed rate**. It does not — and the reason is the **detector**, not the
schedule. A schedule can only concentrate checks where a detector points.

Testing that claim with a *second, independent* detector, we found our own
spatial detector was **starved**: it compared each client only against
others *verified that round*, and under rationing there are often none, so
its score was **zero by arithmetic**. Widening the comparison to every
client who reported took it from **0.6458 to 0.9108** and reversed our
earlier conclusion.

A **placebo** confirms the mechanism: in rounds where the change cannot
act, the effect is **+0.0026**.

---

## Part 1 — The setting

### 1.1 Federated learning in one equation

Clients never share data. Each trains locally and sends an update; the
server averages them:

$$w_{t+1} \;=\; w_t \;+\; \sum_{i \in S_t} \frac{n_i}{\sum_j n_j}\, \Delta_i$$

- $w_t$ — the shared model at round $t$
- $S_t$ — the clients sampled this round (**10 of 50** here)
- $\Delta_i$ — client $i$'s update
- $n_i$ — how much data client $i$ has

**In words:** everyone sends their suggested change, the server averages
them weighted by data size. *Nobody's raw data leaves their machine — and
nobody checks that the suggestion is honest.*

### 1.2 The attack: ALIE ("A Little Is Enough")

An attacker sends a poisoned update sized to its **own** normal variation:

$$u_i \;=\; \Delta_i \;-\; z \cdot \hat{\sigma}_i$$

- $\hat{\sigma}_i$ — client $i$'s **own** per-coordinate standard
  deviation across mini-batches
- $z$ — the **dose**. This is the single most important parameter in the
  talk.

**Why this is clever, and say this out loud:** the poison is measured in
units of *your own normal wobble*. At $z = 1$ the attack is exactly one
unit of "normal for me" — so it hides inside honest variation **by
construction**. Our campaign runs at $z = 1$; a second arm runs at
$z = 10$.

| | $z = 1$ | $z = 10$ |
|---|---|---|
| poison size | 1× your own noise | 10× your own noise |
| detectable? | barely | easily |

**20%** of clients are attackers (`byzantine_fraction = 0.2`), attacking
from round 0, for **500 rounds**, over **10 random seeds**.

### 1.3 The cost that makes this interesting

Verifying a client is **expensive** (a proof, a re-computation, an
audit). The server cannot verify everyone every round. So it must
**ration** — and the research question is whether rationing *cleverly*
beats rationing *uniformly*.

---

## Part 2 — The method

### 2.1 Backoff: the schedule

Each client is verified with probability

$$p_i \;=\; \max\!\big(q,\; p_{\min},\; k_i^{-s}\big), \qquad k_i \;=\; \text{clean streak}_i + 1$$

with $s = 1.0$, $p_{\min} = 0.05$, $q = 0$ *(set explicitly, not left to
defaults)*.

**In words: pass a check, earn a longer leash.**

| clean streak | $k$ | $p$ = chance of being checked |
|---|---|---|
| 0 | 1 | **1.00** — every round |
| 1 | 2 | 0.50 |
| 3 | 4 | 0.25 |
| 9 | 10 | 0.10 |
| 19 | 20 | 0.05 (floor) |

### 2.2 What resets the streak — this is the hinge of the whole thesis

From `algo1_tavs_scheduler.py:594`:

$$\text{streak}_i \;\leftarrow\; \begin{cases} 0 & \text{if } \texttt{is\_outlier}_i \text{ or } b_i \le 0.8 \\[2pt] \text{streak}_i + 1 & \text{otherwise} \end{cases}$$

`is_outlier` **is the detector's verdict**. So the causal chain is:

> **detector score → outlier verdict → clean streak → verification rate**

**Backoff is entirely downstream of the detector.** It is a policy that
reads the detector's marks. That is why a broken detector breaks the
schedule — and it is the sentence that sets up the whole result.

### 2.3 BVD: the spatial detector

Project each update into blocks, then measure how far client $i$ sits from
the **median of the other verified clients**:

$$d_{i,m} \;=\; \big\lVert\, P_m(g_i) \;-\; \operatorname{median}_{j \in R,\, j \neq i} P_m(g_j) \,\big\rVert_2^2$$

Normalise by a slow running scale, and take the worst block:

$$\sigma^2_m \leftarrow \alpha\,\sigma^2_m + (1-\alpha)\,\operatorname{median}_i d_{i,m}, \qquad \alpha = 0.9$$

$$Z_i \;=\; \max_m \frac{d_{i,m}}{\sigma^2_m + \epsilon}, \qquad \texttt{is\_outlier}_i \;=\; \mathbb{1}\!\left[Z_i > \tau_z\right]$$

**In words:** *"How much more unusual is this client than the typical
client, in the block where it looks worst?"*

🔴 **The defect lives in one symbol: $j \in R$.** $R$ was **the verified
clients only**. When only one client is verified, $\{j \in R, j \neq i\}$
is **empty** — there is no median, so $d_{i,m} = 0$ and $Z_i = 0$. The
client cannot be flagged whatever it sent. **Remember this for Part 4.7.**

### 2.4 KeTS: the temporal detector (our independent check)

Compare a client to **its own previous update** — needs no peers at all:

$$d^{\text{KeTS}}_i \;=\; \big(1 - \cos(u^t_i, u^{t-1}_i)\big) \;+\; \lVert u^t_i - u^{t-1}_i \rVert_2$$

$$T^t_i \;=\; \max\!\big(0,\; T^{t-1}_i - \beta \, d^{\text{KeTS}}_i\big), \qquad \beta = 0.1$$

**In words:** *"Did you suddenly stop behaving like yourself?"*

---

## Part 3 — How every number here is computed

### 3.1 AUC — the detector quality measure

$$\text{AUC} \;=\; \Pr\big(S_{\text{attacker}} > S_{\text{honest}}\big) \;+\; \tfrac{1}{2}\Pr\big(S_{\text{attacker}} = S_{\text{honest}}\big)$$

**In words:** pick one attacker and one honest client at random. **AUC is
the chance the detector ranks the attacker as more suspicious.** Ties
count as half. **0.5 = a coin flip. 1.0 = perfect.**

Computed by ranking, not by comparing every pair
(`verify_detector_cohort.py:46`):

$$\text{AUC} \;=\; \frac{R_1 - \tfrac{1}{2} n_1 (n_1 + 1)}{n_1 n_2}$$

where $R_1$ is the sum of the attackers' ranks, with **tied scores sharing
the average rank**. That is $O(n \log n)$ instead of $O(n \cdot m)$ — the
pooled comparison is $9{,}941 \times 39{,}559 = 393$ million pairs, which
the naive form cannot do in reasonable time.

> **Why tie handling is load-bearing here:** 1,363 of 10,895 rows in the
> published arm score *exactly* 0.0 — the starved rounds from §2.3.
> Without average ranks those would silently bias the result.

### 3.2 The significance test, and its floor

We never test across client-rounds (500 rounds of one run are not 500
independent facts). We test **per seed**, with an **exact paired
sign-flip** test over all $2^n$ sign assignments:

$$p \;=\; \frac{1}{2^{n}} \Big|\Big\{\, \varepsilon \in \{-1,+1\}^{n} \;:\; \big|\textstyle\sum_i \varepsilon_i d_i\big| \;\ge\; \big|\sum_i d_i\big| \Big\}\Big|$$

**The floor — this is the concept to emphasise:**

$$p_{\min} \;=\; \frac{2}{2^{\,m}}, \qquad m = \#\{\text{non-tied seeds}\}$$

| seeds | smallest $p$ obtainable | can you claim significance? |
|---|---|---|
| 3 | 0.2500 | **never** |
| 5 | 0.0625 | **never** at 0.05 |
| 10 | **0.0020** | yes |

**Say this:** *"At 3 seeds the test cannot return anything below 0.25,
whatever the data. So a non-significant result there is not evidence of no
effect — it is no evidence at all."* This distinction appears four times in
the talk.

---

## Part 4 — The seven figures

### 4.1 Figure 1 — The headline mechanism

![Figure 1](../results/_figures/fig1_mechanism_rmttd_decomposition.png)

**What it shows.** Restricted mean time-to-detection at $\tau = 100$,
split into two parts:

$$\text{RMTTD}_{\text{total}} \;=\; \underbrace{\tau \cdot \Delta(\text{never-caught rate})}_{\text{coverage}} \;+\; \underbrace{\text{RMTTD}_{\text{total}} - \text{coverage}}_{\text{timing}}$$

**The result.** With the real detector, backoff is **+9.10** rounds
*worse*. With a better detector (recall 0.3), it is **−6.27** rounds
*better*. **The sign reverses**, and the reversal is carried by the
*timing* part, not coverage.

**Why it matters.** Same schedule, same clients, same attack — **only the
detector changed, and the conclusion flipped**. This is the single
strongest piece of evidence that the detector, not the schedule, is the
deciding variable.

---

### 4.2 Figure 2 — Why "which arm is ahead" is the wrong question

![Figure 2](../results/_figures/fig2_detection_curves.png)

**What it shows.** Cumulative attackers caught against how many times they
appeared, for both arms, on a log x-axis.

**The result.** **The curves cross** — in both panels. Backoff leads
early, uniform leads later (or vice versa).

**Why it matters.** When survival curves cross, the **proportional-hazards
assumption fails**, so a log-rank test or a single hazard ratio is
*mathematically the wrong instrument* — it would report an average of two
opposite effects. This figure is why the thesis reports RMTTD and a
per-seed exact test instead.

**Say:** *"We didn't choose this test for convenience. The curves cross,
so the standard test is invalid here."* Examiners respect this.

---

### 4.3 Figure 3 — Exposure and damage are decoupled

![Figure 3](../results/_figures/fig3_exposure_vs_damage.png)

**What it shows.** Two panels, deliberately **not** one dual-axis plot:
per-seed *exposure* difference (how many unverified attacker-rounds) and
per-seed *accuracy* difference.

**The result.** Exposure differs **a lot** and significantly
(**444.4** more attacker client-rounds for backoff). Accuracy differs
**not at all**, and what difference there is has the *wrong sign*.

**Why it matters.** The intuitive story — "more exposure must mean more
damage" — **is not supported**. You cannot infer harm from exposure. This
is a negative result that the thesis reports rather than hides.

*(Two panels, not two axes, on purpose: a dual-axis plot invites the eye
to read a correlation that the data does not contain.)*

---

### 4.4 Figure 4 — The registered endpoint, and its floor

![Figure 4](../results/_figures/fig4_primary_endpoint_by_seed.png)

**What it shows.** Per-seed differences in the pre-registered primary
endpoint (never-caught attackers), with the **tie count** and the
**attainable floor** drawn on.

**The result.** Real detector: **21 vs 10** never caught,
$p = 0.015625$ — significant. Recall 0.3: **2 vs 0**, $p = 0.5$ against a
floor of $0.5$ — **untestable, not negative**.

**Why it matters.** This figure *visualises* §3.2. Most papers would write
"not significant" and move on. The honest statement is **"this test could
not have detected anything"** — and the figure shows why.

---

### 4.5 Figure 5 — The detector is the bottleneck

![Figure 5](../results/_figures/fig5_detector_is_the_bottleneck.png)

**What it shows.** *Left:* AUC against attack dose $z$. *Right:* AUC by
how many clients were verified.

**The result.**

| left panel — dose | AUC | | right panel — cohort | AUC |
|---|---|---|---|---|
| $z = 1$ | 0.5555 | | cohort < 3 | 0.5045 |
| $z = 5$ | 0.8486 | | cohort ≥ 5 | 0.5576 |
| $z = 10$ | **0.9881** | | **cohort = 10 (full verification)** | **0.5220** |
| | | | all (pooled) | **0.5151** |

**Why it matters.** Two separate facts:

1. The detector is **not blind** to this attack — turn the dose up and it
   reaches 0.9881.
2. At the dose we run, it is **not distinguishable from chance even when
   every client is verified** — **0.5220** at cohort 10, which is the
   full-verification figure. So that weakness is **not** about rationing.
   *(Updated 2027-01-01: separately, with the reference-set defect
   repaired and both arms re-run at 10 seeds, the repaired detector's
   whole-pool AUC is 0.5080, 95% CI [0.4766, 0.5395] — all cohort sizes,
   not just 10 — and the budget-matched paired contrast is −0.0013, 5/10,
   p = 0.9238 against a floor of 0.0020. Three different populations; do
   not subtract them from each other. The interval contains 0.5 but also
   reaches 0.5395, so say "cannot tell it from chance", not "it is at
   chance".)*

⚠️ **Expect this question: "cohort 10 is still 0.5220?"** Yes — and it is
correct. With all 10 verified there is nothing to starve. The attack is
simply invisible at $z = 1$. *Same detector, same cohort 10, at $z = 10$
scores **0.9484**.* **It is the dose, not the cohort.**

*(Note the panel is non-monotonic — cohort ≥5 is 0.5576, above cohort 10's
0.5220. That is small-n: cohort 10 has only **190 rows, 35 attacker**.
Read it as "flat near chance", not as a trend.)*

---

### 4.6 Figure 6 — The "targeting" trend is an artefact

![Figure 6](../results/_figures/fig6_targeting_decomposition.png)

**What it shows.** The attacker share of the verification budget rises
over time, which looks like the schedule learning to target attackers.
Split it into **at-risk** (before being flagged) and **post-flag**:

$$\text{share}_{\text{total}} \;=\; \underbrace{\text{share}_{\text{at-risk}}}_{\text{falling}} \;+\; \underbrace{\text{share}_{\text{post-flag}}}_{\text{rising}}$$

**The result.** Measured targeting **0.1954** (real detector) vs
**0.3445** (recall 0.3). The rise is entirely the **post-flag** part.

**Why it matters.** **Only at-risk checks can cause a detection.** Checks
spent on attackers *already caught* achieve nothing. So the apparent
"targeting" is the schedule wasting budget on known-bad clients — the
opposite of the flattering reading. **This is us refuting our own
favourable-looking result.**

---

### 4.7 Figure 7 — The defect, the repair, and the placebo

![Figure 7](../results/_figures/fig7_cohort_explains_the_lead.png)

**The story in three beats.**

**Beat 1 — the twist.** We added KeTS to test the "it's the detector"
claim with a *second, independent* detector. At $z = 10$ both work, and
the temporal one looked **better**: **0.7849** vs **0.6458**, 10/10 seeds,
$p = 0.0020$. We were one step from writing *"temporal beats spatial"*.

**Beat 2 — the real cause.** Recall §2.3: $R$ was the **verified** clients
only. We widened it to **every client who reported in** — updates the
server already holds. Only verified clients are still scored and flagged;
the only change is *who the comparison is against*.

**Left panel.** Three lines across cohort strata:

| | AUC at cohort ≥ 1 | at ≥ 5 |
|---|---|---|
| 🟢 BVD, repaired | **0.9108** | 0.9345 |
| 🔵 KeTS (temporal) | 0.7849 | 0.8063 |
| 🟠 BVD, as published | 0.6458 | 0.8016 |

**The ordering reverses: 0 of 10 seeds favour KeTS** ($p = 0.0020$).
Per-seed the gain runs **+0.194 to +0.321**, and the two distributions do
not overlap (published max 0.6944 < repaired min 0.8688). **KeTS barely
moved** (0.7849 → 0.7893), so the reversal is entirely BVD's.

**Beat 3 — the placebo, and this is your strongest point.** The two arms
are *separate 500-round simulations*; plenty differs. So we found a case
where the **scoring rule** is identical: rounds where **all 10 clients were
verified**. There, "verified clients" and "everyone who reported" are the
same ten people, so the flag changes nothing about how a score is computed.

> **State the limit precisely, because an examiner will.** The *rows* are
> not identical — the two runs diverged, so the updates being scored
> differ (measured: 0 of 140 shared cohort-10 client-rounds have the same
> score). What the control isolates is the **rule**: when the rule is the
> same and the runs still differ, the AUC difference is ~0. That is the
> right test for "is this just run-to-run divergence?", and it is not a
> claim that the two arms are identical there.

**Right panel** — the gain by exact cohort size:

| clients verified | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | **10** |
|---|---|---|---|---|---|---|---|---|---|---|
| AUC gain | **+0.3816** | +0.2727 | +0.2814 | +0.2177 | +0.2018 | +0.1425 | +0.1307 | +0.0838 | +0.0305 | **+0.0026** |

**Largest where BVD had no peers. Zero where it had all of them.** That is
the shape a starved-comparison explanation *predicts*; a lucky difference
between two runs has no reason to produce it.

**Why it matters.** This is the result that makes the thesis credible
rather than merely favourable: **we found and fixed a defect in our own
detector, and it reversed our previous conclusion.**

---

## Part 5 — Caveats to volunteer before you are asked

Saying these yourself is worth more than any extra experiment.

1. **The headline number overstates the practical gain.** +0.2650 is the
   pooled AUC change, but **97.9%** of scored attacker rows are checks on
   attackers *already flagged*. On the checks that can actually *cause* a
   catch, the gain is **+0.1244** (10/10 seeds, $p = 0.0020$).

2. **The repair is established at $z = 10$, not at our campaign dose.** At
   $z = 1$ the arm now has all 10 seeds and the answer is **ambiguous**:
   pooled AUC **0.5311** vs 0.5151, seed-paired **+0.0142, 6/10,
   $p = 0.4336$** — but on the **2,492** client-rounds both arms actually
   scored, **+0.0333, 7/10, $p = 0.0293$**. The two contrasts disagree.

   > **SUPERSEDED 2027-01-01.** Those cells predate the determinism fixes
   > and must not be quoted. Both arms were re-run from scratch at 10 seeds
   > under fixed code. The confound-free contrast — restricted to rounds
   > where both arms verified an equal cohort — is **−0.0013, 5/10,
   > $p = 0.9238$**, against an attainable floor of 0.0020. The other three
   > readings: matched rows −0.0042 (3/10, 0.7051), pooled +0.0092 (4/10,
   > 0.5195), dead ties dropped +0.0025 (6/10, 0.8105). **The repair
   > changes nothing at this dose**, and the contrasts no longer disagree
   > in a way that matters. Reproduce:
   > `python3 -I experiments/verify_detector_cohort.py --arm-contrast results/z1_repair_20261231T090919Z results/z1_published_20261231T090919Z` (both arms' intervals and all four contrast metrics; pinned by `src/tests/test_arm_contrast_anchors.py`).

3. **And the effect tracks the run batch.** Seeds 1–3 (run 21 Dec):
   **+0.0670**. Seeds 4–10 (run 29 Dec): **−0.0085**. Permutation
   $p = 0.025$, post-hoc. Nothing in the configs or the commits between
   them explains it. Until that is resolved, *"our detector operates at
   chance"* is **supported, not established** — `TODO.md` item 6 asks for
   seeds 11–20 in one batch.

4. **The flag changes three things, not one:** the width of the comparison
   group, *and* it enables leave-one-out (disabled below cohort 3), *and*
   it rebases $\sigma^2$ from 1–4 clients to 10.

5. **Attackers now help define "normal"**, since unverified clients shape
   the centre. At 20% Byzantine the median absorbs them; **above 20% it is
   untested.**

6. **We chose the cohort stratification after seeing the data.** The
   pre-registration (`PREREGISTRATION.md` B12) registers a different split.
   **The placebo is what rescues this** — it could have failed, and did
   not.

---

## Part 6 — Live demonstration

Run from the repository root. Timings measured.

```bash
# 1. Every published number recomputed from the raw runs          (19 s)
python3.13 -I experiments/verify_claims.py
# -> all 26 claims reproduce from the raw runs.

# 2. The detector comparison, the repair, and the placebo         (16 s)
python3.13 -I experiments/verify_kets_detector.py --dose 10 --refall
# -> PLACEBO PASSES: +0.0026 ... ALL CHECKS PASSED

# 3. Every figure rebuilt from the raw runs, 19 anchors checked   (25 s)
python3.13 experiments/make_figures.py
# -> ALL FIGURE INPUTS MATCH THE COMMITTED NUMBERS
```

**Say:** *"Every figure regenerates from the raw runs with 19 anchor
checks. If a number on my slides disagreed with the data, the build would
fail."*

---

## Part 7 — Questions you will be asked

| Question | Answer |
|---|---|
| *"Isn't +0.2650 just two different runs?"* | The cohort-10 placebo: **+0.0026** where the change cannot act. And holding the cohort mix fixed, the gain is still **+0.2386**, 10/10 seeds. |
| *"How much does it help in practice?"* | **+0.1244**, not +0.2650 — most checks land on attackers already caught. |
| *"Is your headline still true?"* | First half yes, measured directly. Second half: **supported, not established** — the z = 1 repair arm disagrees with itself (pooled p = 0.4336, matched rows p = 0.0293) and the effect tracks the run batch. |
| *"Why not a log-rank test?"* | The curves cross (figure 2), so proportional hazards fails. |
| *"Why AUC, not accuracy?"* | AUC needs no threshold; the cut-off is a separate design choice. |
| *"Can attackers exploit the wider centre?"* | In principle yes — they are in it. Sound at 20%, untested above. |
| *"Does it help the model, not just detection?"* | Yes: whole-run accuracy **+0.0225**, 10/10 seeds, $p = 0.0020$. |
| *"What is the contribution, in one sentence?"* | *"We showed the ceiling on a verification schedule is the detector it schedules — then found and fixed a defect in our own detector that reversed our earlier conclusion."* |

---

## Appendix — Formula reference

| Quantity | Formula | Settings used |
|---|---|---|
| Aggregation | $w_{t+1} = w_t + \sum_i \frac{n_i}{\sum_j n_j}\Delta_i$ | 50 clients, 10 per round |
| ALIE attack | $u_i = \Delta_i - z\,\hat{\sigma}_i$ | $z \in \{1, 10\}$, 20% attackers |
| Backoff rate | $p_i = \max(q, p_{\min}, k_i^{-s})$ | $s{=}1.0$, $p_{\min}{=}0.05$, $q{=}0$ |
| Streak reset | $\text{streak} \leftarrow 0$ if $\texttt{is\_outlier}$ or $b \le 0.8$ | $\theta_{\text{low}} = 0.0$ |
| BVD distance | $d_{i,m} = \lVert P_m(g_i) - \operatorname{med}_{j \in R, j \ne i} P_m(g_j) \rVert_2^2$ | $R$ = verified (published) / all returned (repaired) |
| BVD score | $Z_i = \max_m d_{i,m} / (\sigma^2_m + \epsilon)$ | $\alpha_\sigma = 0.9$ |
| KeTS distance | $d_i = (1 - \cos) + \lVert u^t_i - u^{t-1}_i \rVert_2$ | $\beta = 0.1$ |
| AUC | $\Pr(S_a > S_h) + \tfrac12\Pr(S_a = S_h)$ | ties = average rank |
| Exact test | $p = 2^{-n}\,\#\{\varepsilon : |\sum \varepsilon_i d_i| \ge |\sum d_i|\}$ | $n = 10$ seeds |
| Attainable floor | $p_{\min} = 2 / 2^{m}$ | $m$ = non-tied seeds |

---

*Sources: `experiments/verify_claims.py`, `verify_detector_cohort.py`,
`verify_kets_detector.py --dose 10 --refall`, `make_figures.py`, all run
2026-12-29. Full statistical detail and caveats in `FINAL_POSITION.md`
§4.3–4.4; figure index in `FIGURES.md`; open work in `TODO.md`.*
