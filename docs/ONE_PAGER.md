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

**Result 2 — the mechanism does not work, and this is the thesis.** Against
an **on-off adversary**, compared with a fixed rate **matched on cost**,
backoff **loses in all 48 cells tested** (`s ∈ {0.25…1.0}` × `T ∈ {100, 500,
2000}` × `d ∈ {0.142…0.9}`). At `d = 0.211`, `T = 500`:

| s | backoff cost | backoff delay | matched p | fixed delay | ratio |
|---|---|---|---|---|---|
| 0.25 | 172.05 | 17.28 | 0.3441 | 13.77 | **1.25** |
| 1.00 | 31.12 | 169.38 | 0.0622 | 76.13 | **2.22** |

The penalty **grows monotonically with `s`** and **grows as `d` falls**,
reaching **2.87×** at `d = 0.142`. A detector-independent audit floor does
not rescue it: for the same worst-case delay cap it costs strictly more than
a fixed rate (at `q=0.05`, 34.50 vs 25.00 checks). The cause is in our own
exact formula — the streak keeps growing while checks miss — so the analysis
that was meant to justify the mechanism is what refutes it.

**Result 3 — where it reverses, precisely.** Backoff is **3.3× better**
against an adversary that defects immediately, with crossover at **~50
appearance-rounds** (ratio 0.30 at t=0, 0.92 at t=50, 2.22 at t=500). So the
mechanism is defensible only under a **prior over attack-start time** with
most mass in the first ~10% of the horizon. That prior is a required part of
any claim, not an afterthought.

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

**Limits.** Experiments are 40 rounds (~8 appearances/client) — too short to
observe a ~111-round detection delay, so Results 2 and 3 are analytical,
computed from the real schedule, and the empirical frontier is pending at
500+ rounds. `p_min` never binds at this horizon. Skip-parity needs ground
truth, so it is an evaluation metric. Setting is cross-silo.

**What this contributes.** A mechanism in current use across at least six FL
papers is shown not to do what it is assumed to do, with the exact condition
under which it does — and the analysis refuting it is the same analysis
proposed to justify it.
