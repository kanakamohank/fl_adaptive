# KeTS (arXiv 2501.06729v1) — related work, and what our result says about extending it

**Provenance.** The paper was read in full from
`https://arxiv.org/html/2501.06729v1` on 2026-12-25. Every figure below is
as reported there; **none of it has been reproduced locally**, and the paper
has no public code link that was found. Treat all KeTS numbers on this page
as *claims from the paper*, not as measurements, until reproduced — the
distinction this project applies to its own numbers applies doubly here.

**KeTS: Kernel-based Trust Segmentation against Model Poisoning Attacks.**
Ankit Gangwal, Mauro Conti, Tommaso Pauselli. arXiv, 12 Jan 2025. No venue
stated.

---

## 1. What KeTS does, and why it is the complement of our work

**Their signal is temporal; ours is spatial.** That one sentence is the
whole relationship.

| | this thesis (TAVS-ESP) | KeTS |
|---|---|---|
| **what is measured** | cross-client: a client's block distance to a leave-one-out median of *other* verified clients, on ESP projections | temporal self-consistency: cosine similarity and L2 between **the same client's own** consecutive updates (Eq. 3–4) |
| **what the score drives** | *who gets verified* — a verification schedule under a budget | *who gets aggregated* — segment and exclude |
| **trust dynamics** | backoff with recovery; trust rises again | `Trust^t = max(0, Trust^{t−1} − β·d)`, **monotone decreasing**; a client at 0 is removed permanently |
| **cross-client step** | the leave-one-out median itself | only the KDE over trust scores, to find a cut point |
| **detector quality** | **measured: AUC 0.5151** pooled, 0.5220 unrationed | **not measured — no TPR, FPR, precision, recall or AUC is reported** |
| **budget** | explicit, ~21% of client-rounds verified | none; every sampled client is scored for free |

KeTS reports fidelity 83.67% / 61.31% (MNIST / Fashion-MNIST) against FedAvg
83.77% / 61.30%, robustness ">82%" and ">60%" under attack, and an abstract
claim of beating the best baseline by ">24%" and ">14%" — without stating
whether those are points or relative.

---

## 2. The one observation that matters most

**KeTS evaluates a detector using only end-task accuracy.** There are no
detection metrics anywhere in the paper.

This project's central methodological finding is that **end accuracy is a
poor proxy for detector quality**. We measured a detector at **AUC 0.5151 —
chance** — while the accuracy difference between two schedules built on it
was **+0.0008** (p = 0.6289). Accuracy simply does not resolve the thing the
defence is claiming to do. A defence can look excellent on accuracy for
reasons that have nothing to do with detection, and KeTS has a concrete
candidate for exactly that: flagged attackers' **data is removed from
training**, and the paper notes this excluded data "may contain the majority
of samples for a particular class". Whether the baselines receive the same
exclusion is not stated. If they do not, the comparison is confounded and
part of the reported gain is a data-curation effect rather than a detection
effect.

**So the first extension is not a new method — it is a measurement.**

---

## 3. Extensions, in priority order

> ## E1 is DONE (2026-12-27). Result: a genuine null at the campaign dose.
>
> The signal was instrumented, two arms were run, and both detectors were
> scored on the same client-rounds. At z = 1, KeTS d leads BVD by
> **+0.0342** AUC, 8 of 10 seeds, exact **p = 0.0703** against a floor of
> 0.0020 — the test could have found a difference and did not. At z = 10
> both work (KeTS d **0.7745**, BVD **0.6672** pooled at gap 1) and KeTS
> leads by **+0.1390, 10 of 10 seeds, p = 0.0020** at a floor of 0.0020 —
> with all ten seeds this IS a result, not just a measurement.
>
> **But it is a result about BVD, not about KeTS** (established
> 2026-12-28). Stratified by how many clients were verified, the lead goes
> from +0.1391 at cohort ≥ 1 to **+0.0047 (6/10, p = 0.8027)** at cohort
> ≥ 5, because KeTS is flat across strata (+0.0214, p = 0.3223) while BVD
> rises (+0.1558, 10/10, p = 0.0020). See `docs/FINAL_POSITION.md` §4.3.
>
> *(Superseded: this paragraph read "KeTS d 0.8199, BVD 0.6704 … +0.1631,
> but 3 seeds puts that at the 0.2500 floor". Those were the 3-seed
> figures.)*
>
> The answer to this section's own question — *"if it is near chance, then
> the accuracy gains come from the data-removal confound"* — is now:
> **near chance at z = 1, clearly above chance at z = 10.** The signal is
> real; it was swamped, not absent. Everything below is the plan as
> written before the data existed.

### E1. Measure KeTS's detector (highest value, lowest cost)

Compute the **AUC of the trust score** as a classifier of malicious vs
benign, per round, plus TPR/FPR at the KDE cut point. This is the number the
paper never reports and the one that decides whether the method works for
the reason claimed.

We already have the instrument: `verify_detector_cohort.py` computes
exactly this (AUC by cohort, flag rates, anchored), and
`verify_auc.py` computes the dose curve.

**Correction (2026-12-25): E1 cannot be done from the runs we already have.**
An earlier draft of this section said both scripts "would need only a new
score column". That was an assumption, and it is wrong. KeTS's signal is the
**cosine similarity and L2 distance between a client's own update this round
and its own update last round**. Checking a stored `pipeline_results.json`,
the only per-client fields recorded each round are:

```
['argmax_block', 'cohort_size_at_argmax', 'max_z',
 'rank_raw_at_argmax', 'raw_dist_at_argmax', 'sigma_sq_at_argmax']
```

No raw update vectors, and the `verified_cosines` / `promoted_cosines` lists
come back **empty**. There is nothing to compute a client-vs-its-own-past
distance from. *(Evidence: direct read of a stored results file for the
long500 ALIE arm, this session.)*

**So the actual E1 task is one step earlier:** instrument the strategy to
**log the KeTS temporal signal per client per round** (own-previous cosine
and L2), then re-run. The payoff is better than reproducing KeTS's paper: one
re-run yields **both detectors' AUC on identical data, identical clients,
identical attack** — a head-to-head our existing instrument can score the
moment the column exists. No public code for KeTS was found, so a from-scratch
reproduction would in any case be our implementation of their description, not
theirs.

**Cost:** two floats per client per round (~10 per round at cohort 10;
~5,000 floats over a 500-round run) plus one retained previous-update vector
per client. Cheap to log, but the retained vector is the real cost at scale:
one model-sized array per client, so it must be stored as the two scalars and
the vector dropped, not accumulated.

**Why it is decisive:** if the trust score has high AUC, KeTS is a genuinely
strong detector and §E4 becomes the interesting question. If it is near
chance, then the accuracy gains come from the data-removal confound, and
that is a publishable correction.

### E2. The adaptive adversary KeTS's assumption invites

KeTS rests on malicious updates "changing inconsistently" round to round.
Every attack it is tested against (Trim-Attack, Krum-Attack, Min-Max,
Min-Sum) was designed against **other** aggregators and is not re-optimised
against the cosine/L2 signal.

The attack the design invites is immediate: **keep cosine high and
consecutive L2 small while still poisoning** — project the poison onto the
previous update's direction and bound the step, i.e. momentum-smoothed
poisoning. Our `THREAT_MODEL.md` already names the adaptive adversary as the
capability that decides a scheduling thesis, and `TODO.md` item 3 names
on-off timing for the same reason. KeTS has the same exposure, and its
permanent-exclusion rule makes a *slow* attacker strictly better off than a
fast one.

### E3. Permanent exclusion is a one-way door, and the false-positive rate is unreported

Trust never increases and a zeroed client "is eliminated from the clients
pool". The paper reports **no benign false-positive rate**, only aggregate
accuracy — under Dirichlet α = 0.5 label skew, where benign clients
genuinely drift.

Our campaign measured that **79.1% of all flags land on honest clients**
(1,221 vs 323). Under a monotone, irreversible rule, that is not a nuisance,
it is permanent exclusion of honest participants — a fairness and
availability failure that aggregate accuracy hides, especially if the
excluded client holds most of a class. The experiment is cheap: run the
no-attack control and count permanently removed benign clients.

### E4. Verification scheduling on top of a better detector — the direct test of our thesis

This is the cleanest thesis-level extension, because **our negative result
makes a falsifiable prediction**.

`FINAL_POSITION.md` §1 claims: *the ceiling on any verification schedule is
the detector it schedules*; where the detector cannot be distinguished from
chance, there is no measured reason to expect concentrating checks to beat
spreading them, and concentrating carries a cost that spreading does not. We measured the turn: at
synthetic recall 0.3 the schedule's advantage reverses sign and is carried
by speed (RMTTD timing **−8.27** appearances, total −6.27, p = 0.0469).

**The prediction:** give the scheduler a detector materially above chance and
trust-adaptive scheduling should start to pay. If E1 shows KeTS's trust
score is such a detector, then scheduling verification by it is a direct
test — and a chance at the *positive* result this campaign could not produce,
on a prediction registered before the data.

Note this is also `TODO.md` item 5 made concrete. That item asks whether the
hybrid architecture — "free statistical score on every sampled client;
expensive proofs allocated by that score" — is worth building, and parks it
as **inert at AUC 0.5151**. KeTS *is* a free per-client statistical score.
It is the missing input, not a competing design.

### E5. Combine the two signals

Temporal self-consistency and cross-client deviation are orthogonal. Our
dose curve shows the spatial signal is strong at high amplitude (AUC 0.9881
at z = 10) and useless at low (0.5555 at z = 1); an attacker tuned to evade
one has no reason to be quiet on the other. A two-signal detector is the
obvious construction, and E2's smoothed attacker is precisely the case where
the spatial signal should still fire.

---

## 4. Methodological gaps worth fixing in any build-on

Reported as found in the paper; each would be fixed by this project's
existing discipline.

- **No variance.** "All the reported results are averaged over 10 runs" with
  no SD, CI or test anywhere. Our equivalent discipline: exact sign-flip
  tests, with the **attainable floor** printed beside every null.
- **Figure-only sweeps.** The Dirichlet, attacker-fraction, local-epoch and
  FLTrust-root results appear only as figures with no values in the text.
- **Single operating point.** α = 0.5 and 20% attackers for all main
  results; behaviour near the 50% bound is not shown in the text.
- **Undefined round 0.** Cosine similarity needs a previous update; the
  first round has none and the paper does not say what happens.
- **Stale "previous" update under partial participation.** With 80 of 100
  sampled, a client's "previous" update may be several rounds old; untested.
- **Secure aggregation.** The method needs per-client plaintext updates, so
  it is incompatible with secure aggregation. Not discussed.
- **Overhead unquantified.** "Minimal computation and storage" with no
  times, memory or bytes, while the server stores a full-model-sized
  previous update per client.
- **No limitations or future-work section.**

---

## 5. What I would do first

1. **E1**, because it is a measurement, not a method, and it decides whether
   the rest is worth doing. Reproducing KeTS on MNIST at α = 0.5 and
   computing the trust score's AUC is a few days, and either outcome is
   publishable.
2. **E3** alongside it — same runs, just count permanently excluded benign
   clients in the no-attack case.
3. **E2** next, because it is the attack the design invites and nobody has
   run it.
4. **E4** only if E1 returns a detector above chance. If it does not, E4 is
   this campaign's negative result repeated on someone else's detector, and
   the honest move is to say so rather than run it.
