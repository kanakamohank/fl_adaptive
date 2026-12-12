# How fast may verification back off?
### Trust-adaptive verification scheduling in federated learning — thesis summary

**Terms.** *Appearance-round*: a round in which a client is sampled. At our
10-of-50 participation one appearance-round ≈ 5 communication rounds.
*z*: an attack's perturbation measured in units of the client's own
per-coordinate update spread.

**The problem.** A federated server aggregates updates from many clients,
some faulty or malicious. It can *verify* a client — re-check its work — but
verification is the expensive part, and dominantly so when it is
cryptographic: generating a proof of correct local training is reported at
~54.7 min per ResNet-50 client-round (zkFL, arXiv 2310.02554, Halo2), and
Yang et al. 2026 price full verification at 450 s against 24 s when only 5%
of SGD steps are checked. Deployed schemes therefore verify a **fixed**
fraction (OPFL 1–10%, Nautilus 5%, VFL-TS 20%, Yang et al.'s static α; see
the novelty-search record).

**The gap.** Making that fraction depend on a client's history is not new:
at least six FL papers do it (zkVFL, Pro-ZkFL, VFL-TS, ZKP-DTN, Pan & Tang,
HiAudit-FL), and the mechanism exists outside FL since 1982. But **no
abstract among 863 screened discusses the rate of decay**, and of the six
closest papers read in full, none prices decay against detection.

**The claim.** We study

&nbsp;&nbsp;&nbsp;&nbsp;`p(verify) = max(p_min, (j+1)^(-s))`,&nbsp;&nbsp;`j` = consecutive clean checks,

and characterise the trade-off `s` controls. *Caveat:* the deployed policy
also force-verifies clients never seen before and clients below a trust
floor, so only **81.5%** of client-rounds in our main arm are governed by
this formula (12.5% bootstrap, ~6.0% trust floor).

**Result 1 — the cost/delay law (derived, validated against simulation).**
Because the streak advances only on a verification, the wait between checks
is geometric, and the chain solves exactly:

&nbsp;&nbsp;&nbsp;&nbsp;`E[appearance-rounds to detection] = Σᵢ (1−d)ⁱ · min(1/p_min, (j+i+1)^s)`

for a detector with per-check detection probability `d`. Verification cost is
bracketed between an exact renewal inversion and the continuum **asymptote**
`T^(1/(1+s))` — `O(T)` at `s=0`, `O(√T)` at `s=1` — verified at T=40 and
T=200 for `s ∈ {0.25, 0.5, 1}`. The delay formula matches a Monte Carlo of
the same chain to 49.59 vs 49.60; **end-to-end delay has not yet been
measured on the pipeline**, which is the next instrument to build.

Applied to our own detector's recall under backoff (`d` = 0.211): expected
detection takes **22.3 appearance-rounds ≈ 111 communication rounds**, far
beyond our 40-round experiments. The attacker is not caught within them.

**Result 2 — the scheduler inherits the detector's blind spot (measured).**
`p(verify)` depends on the clean streak, which resets when the detector
fires *or* when the behaviour score falls below a cutoff; the analysis holds
the second path fixed. Against a correctly implemented ALIE attack at z=1
our detector achieves **14.2% recall (45/316 attacker-verifications) under
full verification**, against a **10.7% false-positive rate on honest
clients (344/3202)**. A detector operating at roughly its own false-positive
rate cannot move one group's streaks relative to the other's, and the skip
rates duly coincide: **47.5% (150/316) for attackers against 47.4%
(1519/3202) for honest clients — statistically indistinguishable, ±2.8 pp at
n=316**. Stealth converts into verification holidays.

A conditional generalisation is available and worth proving: *if*
P(flag | attacker) ≈ P(flag | honest), *then* skip rates coincide for any
streak-based rule. That follows in two lines from Result 1's chain. Until it
is written, the finding is one detector, one attack family, one dataset.

**Result 3 — that blind spot is a design limit, not clearly a fundamental
one.** Under a Gaussian independent-coordinate model the best possible test
has power `Φ(Δ − z₁₋α)` with `Δ = z·‖σ/τ‖`. Our estimate gives `Δ ≫ 1.23` for
z ≥ 1, so the ceiling is not binding there and the signal is present in the
update — the detector discards it by compressing each client to one scalar.
**But the estimate is weak:** ‖σ/τ‖ is not estimable at d = 1.1M from 12
clients (many `τ` exactly zero, raw norm `inf`, trimmed at p99), and the
independence assumption is violated (9.0% of between-client variance is a
shared per-tensor mean). The conclusion survives only because the effective
dimension would have to fall from 1.1M to ~100 for the ceiling to bind. Read
it as "no impossibility result is available here", not as a theorem.

**Supporting finding.** Ephemeral structured projection cannot carry
fine-grained detection: its injected noise is ~455× the label-noise signal,
so recovery would need k ≈ 2.6M dimensions per block — larger than most
blocks, i.e. impossible rather than merely costly.

**Limits.** CIFAR-10N, 50 clients, 40 rounds, a 1.1M-parameter CNN.
`p_min` is inert for *cost* at this horizon (no client exceeds 14
verifications in the valid arm) though it does move *delay* by ~5%.
Skip-rate parity needs ground truth, so it is an evaluation metric a
deployed server cannot compute. The setting is cross-silo: backoff needs
persistent, repeatedly-sampled clients, which cross-device FL does not give.

**Remaining work.** A detection-delay instrument in the pipeline; the `s`
sweep producing the measured cost–delay frontier; detector strength as a
controlled variable; a matched-cost fixed-rate baseline alongside Krum and
trimmed-mean. Note `s = 0` is rejected by the implementation, so the
fixed-rate baseline is an analytical limit and must be realised another way.
