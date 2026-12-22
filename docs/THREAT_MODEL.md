# Threat model

One model, fixed before any further experiment. It says **what verification
checks, who pays for it, which faults it can see, and what the attacker
knows**. Everything else in the thesis is derived from this page.

---

## 1. The system

A server runs `R` rounds. Each round it samples a cohort of `C` clients from
a population of `N`. Each sampled client trains locally and returns a model
update. The server may **verify** a client's submission; verification is the
expensive operation and is what the scheduler rations.

A round in which a client is sampled is an **appearance-round**. All
scheduling quantities are per appearance-round, because a client that is not
sampled cannot be checked.

## 2. The two participant classes, kept separate

| class | behaviour | detectable by |
|---|---|---|
| **Byzantine** | returns an update that is not the honest result of SGD on its data | computational verification (always), statistical detection (sometimes) |
| **Noisy-but-honest** | runs SGD correctly on data with wrong labels (CIFAR-10N) | statistical detection only — the computation is correct, so a proof of training passes |

These are different faults and we do not pool them. A proof-of-training
scheme has `d ≈ 1` against the first and `d ≈ 0` against the second. Any
claim that does not say which class it is about is ill-defined.

**This thesis's adversary is Byzantine.** Noisy clients are present as
realistic background heterogeneity — they make the honest population's
variance non-trivial, which is what makes statistical detection hard — but
they are not the thing being detected.

## 3. Verification: one abstract operation, two instantiations

The scheduler does not care how verification works. It needs two numbers:

* `c` — **cost per check**, in whatever unit the deployment pays in;
* `d` — **per-check detection probability**: given that a client submitted a
  faulty update *and* is checked this round, the probability it is caught.

Everything in this thesis is a function of `(c, d)`. That is the reason the
central result generalises: it never depends on the mechanism.

**Instantiation A — partial proof-of-training (the costly case).**
The client proves that `k` of its `E` SGD steps were executed correctly
(Yang et al. 2026 use `k/E = 5%`). Then

&nbsp;&nbsp;&nbsp;&nbsp;`d = 1 − (1 − m/E)^k` for an attacker corrupting `m` steps,

so `0 < d < 1` arises **naturally** from the sampling ratio, and `c` is the
client's prover time — reported at ~450 s for full verification against 24 s
at 5%, and ~54.7 min per ResNet-50 proof under Halo2 (zkFL). **The client
pays, not the server.** So rationing verification saves *participants'*
compute and latency, not the aggregator's. That is the honest incentive
story and it is different from the one an earlier draft told.

**Instantiation B — server-side statistical detection (the cheap case).**
The server compares each update against the cohort (our BVD). Here `c` is
negligible — a median and a distance — and `d` is whatever the detector
achieves: **measured 0.142 under full verification and 0.211 under backoff**
against ALIE at z=1, against a 0.107 false-positive rate on honest clients.

> **Not recomputed, flagged 2026-12-21.** Those three figures are from the
> **40-round** arm. The current 500-round operating point at n = 10 is
> **d = 0.1548, f = 0.1422** (`experiments/verify_information_bound.py`
> block 1). Every quantity in this section derived from `fpr = 0.107` —
> including the **t ≈ 8–50 crossover bracket** and the "first 10% of the
> horizon" prior it justifies — rests on an input that has moved by about a
> third, and has **not** been recomputed. An earlier attempt to flag this was
> spliced into the middle of the sentence above and destroyed it.

**Consequence, stated plainly:** under Instantiation B there is little cost
to ration, so the motivation for any adaptive schedule is weak. The
scheduling question only has economic force under Instantiation A. We
measure with B because it is what we can run, and we are explicit that the
cost axis belongs to A.

## 4. The adversary

**Capabilities.**

* Controls a fixed fraction `f` of the population; those clients may collude
  on strategy but, in our simulation, not on per-round statistics (Ray
  isolates client processes), so our ALIE is a non-colluding lower bound.
* Knows the scheduling policy, including `s`, `p_min` and `q`. Security
  through obscurity is not claimed.
* **Knows its own streak**, because it observes when it is asked to verify.
  This is unavoidable in Instantiation A: being asked for a proof is
  observable.
* Chooses **when** to start attacking. This is the capability that decides
  the thesis.

**Limits.**

* Cannot predict *this* round's verification draw before committing its
  update. The server's randomness must be unpredictable — a VRF or public
  beacon in deployment, a CSPRNG keyed on a server secret here. **Without
  this the whole scheme is void**: a client that learns it is unchecked
  before submitting simply cheats only in those rounds, and `d` becomes 0.
* Cannot forge identities beyond its fraction `f` (the bootstrap gate forces
  a check on any never-seen client).
* Cannot observe other clients' updates.

**The three strategies we distinguish, and why it matters.**

| strategy | defects | backoff vs fixed rate |
|---|---|---|
| **naive** | every round from the start | backoff wins — 3.3× lower delay at matched cost **at `fpr` = 0 and `q` = 0**; with attackers active from the start and the measured false-positive rate, Result 4 measures backoff *losing* (hazard 0.65×) |
| **on-off / strategic** | behaves honestly for `T`, then defects | **backoff loses; worst case 2.07–2.43× at `s`=1, 1.34–1.52× at `s`=0.5** |
| **evasive** | stands down whenever told it is being verified | defeated by decoys: 69.6% of verified attacker-rounds were hidden checks |

The on-off adversary is the textbook one, and it is where the mechanism
fails. Any claim for backoff must therefore carry an explicit **prior over
attack-start time**. The crossover, computed at `p_min = 0.05` with the
measured `fpr = 0.107`, is bracketed at **t ≈ 8–50 appearance-rounds** (the
ratio bands straddle 1 from defect-at-10 to defect-at-50), so the prior must
put most of its mass inside roughly the first 10% of the horizon. This is
derived from the real schedule, not measured from a run.

## 5. What happens on detection

Declared, because with a 10.7% false-positive rate this is not hypothetical:
a flagged client has its clean streak reset to zero and its aggregation
weight reduced. It is **not** permanently excluded. An honest client that is
falsely flagged therefore pays only in extra verification, not in exclusion
— which is the conservative choice, and it means our false-positive rate
costs cost, not accuracy.

## 6. What is out of scope

* Privacy. ESP runs server-side on updates the server already holds in full,
  so it provides none, and we do not claim any.
* Secure aggregation — incompatible with per-client inspection by
  construction.
* Cross-device FL. Backoff needs persistent, repeatedly-sampled clients to
  accumulate a streak; phones sampled once or twice never do. **The setting
  is cross-silo.**
* Targeted backdoors. No trigger or target label exists in the codebase and
  `attack_success_rates` is empty, so only clean-accuracy damage is measured.

## 7. What this model commits us to

1. The claim is about **Byzantine** faults, not label noise.
2. The cost axis is **Instantiation A** (client-paid proving); the detection
   axis is measured under **B**. Both are stated wherever a number appears.
3. The adversary **chooses when to start**, so every scheduling claim is
   conditional on a prior over that choice.
4. Results are quoted in **appearance-rounds**, converted explicitly when
   communication rounds are meant.
