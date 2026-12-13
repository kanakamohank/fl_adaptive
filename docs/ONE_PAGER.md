# Does trust-adaptive verification beat a fixed rate?
### A negative result, and the conditions under which it reverses

**Terms.** *Appearance-round*: a round in which a client is sampled. *d*:
probability a faulty client is caught, given it is checked this round.
*on-off adversary*: behaves honestly for a while, then defects.

**The setting (full model: `docs/THREAT_MODEL.md`).** A server samples a
cohort each round and may *verify* a client's update. Verification is the
expensive operation. It is treated abstractly as a cost `c` per check and a
detection probability `d`, with two instantiations: **partial
proof-of-training**, where `d = 1 − (1 − m/E)^k` follows from the fraction
of SGD steps proved and `c` is the **client's** prover time (~450 s full vs
24 s at 5%; ~54.7 min per ResNet-50 proof in zkFL); and **server-side
statistical detection**, where `c` is negligible. The adversary is
**Byzantine**; label-noise clients are present as honest background
heterogeneity, not as the detection target. Rationing verification saves
*participants'* compute, not the aggregator's.

**The mechanism under test.** `p(verify) = max(p_min, (j+1)^(−s))`, `j` =
consecutive clean checks — "behave well, get checked less". At least six FL
papers use this control loop (zkVFL, Pro-ZkFL, VFL-TS, ZKP-DTN, Pan & Tang,
HiAudit-FL); the mechanism predates FL, appearing in Dodge's CSP-1 (1943)
continuous sampling plans, which already price relaxation against outgoing
defect rate. **None of them tests whether it beats checking at a fixed
rate.** That is the question here.

**Result 1 — an exact cost/delay analysis (derived, validated).** Because
the streak advances only on a check, the chain solves in closed form:

&nbsp;&nbsp;&nbsp;&nbsp;`E[appearance-rounds to detection] = Σᵢ (1−d)ⁱ · min(1/p_min, (j+i+1)^s)`

while honest cost grows as `T^(1/(1+s))` — `O(T)` at `s=0`, `O(√T)` at
`s=1`. Validated against Monte Carlo of the same chain (49.59 vs 49.60).

**Result 2 — the mechanism is priced, not refuted.** Against an **on-off
adversary** (honest for `T` appearances, then defects), compared with a
fixed rate **matched on cost**, backoff is worse on worst-case delay — but
by a **bounded constant**, not unboundedly. Measured against the real
schedule, the ratio converges to exactly **(1+s)**: at T=20,000, d=0.5 it is
1.250 / 1.500 / 1.754 / 2.015 for s = 0.25 / 0.5 / 0.75 / 1.0. So the
reviewer's prediction that the products tie at `T/d` with `s` cancelling was
right in scaling; the residue is the factor (1+s) ≤ 2.

**Three qualifications, each of which cuts the loss:**

* **With the configured floor, and a perfect detector, the loss nearly
  disappears.** At `p_min = 0.05` (what the system runs; an earlier table
  used 0) the ratio at s=1.0 falls from 2.22 to **1.38** at T=500 and
  2.13 to **1.09** at T=2000. **But that assumes zero false positives.**
  Put the measured 10.7% honest flag rate into the same chain — honest
  streaks reset when the detector misfires — and the ratio goes back up to
  **2.43** (T=500) and **2.18** (T=2000), because the attacker now arrives
  at its defection with a streak of **14**, not 34.
* **Correlated misses cut it further.** A deterministic detector against a
  fixed strategy misses the same client repeatedly. In the fully-correlated
  limit the ratio is **(1+s) for every `d`** (1.99 at d = 0.9, 0.5, 0.211
  and 0.142 alike), so the "penalty grows as `d` falls" pattern is an
  artifact of assuming independent misses, and is withdrawn.
* **The fixed rate is a member of the same family.** `p(verify) =
  max(q, p_min, (j+1)^(−s))` becomes a fixed rate when `p_min = p` with
  large `s`. So this is not mechanism A losing to mechanism B; it is that
  **the family's optimum against a late defector sits at its boundary**.

**Result 2b — with a realistic detector the cost saving also goes.** The
economic case for backing off is that cost grows as `T^(1/(1+s))` rather
than `T`. That law assumes the detector never misfires. Fitted growth
exponents over T = 250…2000 at `p_min = 0.05`:

| s | fpr = 0 | fpr = 0.107 (measured) | law predicts |
|---|---|---|---|
| 0.5 | 0.670 | **0.974** | 0.667 |
| 1.0 | 0.772 | **0.890** | 0.500 |

At the measured false-positive rate the cost is **near-linear in T** — the
sublinear saving, which is the whole reason to back off, is largely gone.
(Even at fpr = 0 the s=1 exponent is 0.772 rather than 0.500, because the
floor makes cost linear once it binds.) So the honest summary is that with
a realistic detector backoff **neither saves much cost nor matches a fixed
rate on worst-case delay**.

**Result 3 — the answer is a game, and it depends on two things we must
state.** Defect time is swept as a free axis, and every cell is bracketed
between **independent misses** (each check a fresh coin) and **fully
correlated misses** (a deterministic detector either can see this attacker
or never can). The truth is in between. At the realistic setting
`p_min = 0.05`, `fpr = 0.107`, `d = 0.211`, `T = 500`, `s = 1.0`:

| defect at | 0 | 10 | 25 | 50 | 200 | 500 |
|---|---|---|---|---|---|---|
| ratio band | **0.14–0.65** | 0.55–1.06 | 0.83–1.33 | 1.10–1.59 | 1.79–2.21 | **2.07–2.43** |

* **Worst case (attacker picks the worst moment): backoff loses, 2.07–2.43×.**
  The minimax never favours backoff at any `s` tested, and the loss grows
  with `s` — at `s = 0.5` it is only 1.34–1.52, so **gentler decay is safer**.
* **Under a prior on when attacks start, the answer flips.** Expected ratio:
  immediate defection **0.14–0.65** (backoff clearly wins); geometric with
  mean 50 appearances **0.54–1.05** (a wash to a win); uniform over the
  horizon **1.13–1.59** (loses).
* **Crossover is t ≈ 10–25 appearance-rounds**, far earlier than the ~80 I
  reported before adding false positives.

So the defensible claim is conditional and must name both assumptions:
*backoff beats a fixed rate only against adversaries that defect within the
first few percent of the horizon, and never in the worst case.*

**Corollary — a schedule cannot exceed its detector.** `p(verify)` depends
on the clean streak, which resets only when the detector fires. Our detector
achieves 14.2% recall (45/316) against a 10.7% false-positive rate
(344/3202) — a 3.5 pp gap, **not significant** (z ≈ 1.7, p ≈ 0.09), and the
316 checks cluster within ~10 attackers × 10 seeds, so the effective n is far
smaller. A detector near its own false-positive rate cannot separate
streaks, so attacker and honest skip rates coincide (47.5% vs 47.4%). This
follows from Result 1 and is reported as a corollary, not a finding.

**Supporting negative result.** Stealth here is a *detector design* limit,
not an information-theoretic one: under a χ² benchmark for an unknown attack
direction, detection needs Δ ≳ (2d)^(1/4) ≈ 38 at d = 1.1M, and we measure
Δ ≈ 157. The signal is present; the detector discards it by compressing each
client to one scalar. (Estimate is coarse — many `τ` are exactly zero at this
dimension — but survives the threshold by a wide margin.)

**Validity.** An earlier attacker arm executed zero attacks while appearing
to show a successful defence; every run now logs `attack_execution` and no
number is read before `executed > 0`.

**Limits.** Results 2 and 3 are analytical, and no empirical run supports
them yet. Defect time *is* now a swept axis and the answer is reported at
its worst case, not at one pinned time; the cost law is measured with the
false-positive term (Result 2b) rather than assumed; `q = 0` throughout.
The remaining gap is empirical, not analytical. Experiments are 40 rounds (~8 appearances/client) — too short to
observe a ~111-round detection delay, so Results 2 and 3 are analytical,
computed from the real schedule, and the empirical frontier is pending at
500+ rounds. `p_min` never binds at this horizon. Skip-parity needs ground
truth, so it is an evaluation metric. Setting is cross-silo.

**What this contributes.** A mechanism in current use across at least six FL
papers is **priced** for the first time: at matched cost it costs a bounded
factor ≤ (1+s) in worst-case detection delay against a late defector, ties
at long horizons once its own floor is active, and wins only against early
defection. The analysis that prices it is the same analysis proposed to
justify it. This is a constant factor, not a refutation — it bounds the
mechanism rather than killing it.
