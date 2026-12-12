# How fast may verification back off?
### Trust-adaptive verification scheduling in federated learning — thesis summary

**The problem.** In federated learning a server aggregates model updates from
many clients, some of which are faulty or malicious. It can *verify* a client
— re-check its work — but verification is the expensive part. Where
verification is cryptographic, it dominates everything else: generating a
proof of correct local training costs ~54.7 minutes per ResNet-50 client-round
(zkFL, Halo2), and VeriFL prices full verification at 450 s against 24 s when
only 5% of steps are checked. Every deployed scheme therefore verifies a
**fixed** fraction: OPFL 1–10%, Nautilus 5%, VFL-TS 20%, VeriFL a static
sampling ratio α.

**The gap.** Making that fraction depend on a client's history is not new —
at least six FL papers do it (zkVFL, Pro-ZkFL, VFL-TS, ZKP-DTN, Pan & Tang,
HiAudit-FL), and the mechanism exists outside FL since 1982. But across 863
abstracts screened in a structured search, **no paper analyses how fast the
rate may decay**. zkVFL decays geometrically without asking what that costs in
detection; VeriFL's own future work names adaptive sampling as open. The decay
exponent is the unclaimed variable.

**The claim.** We study the schedule

&nbsp;&nbsp;&nbsp;&nbsp;`p(verify) = max(p_min, k^(-s))`,&nbsp;&nbsp; `k` = consecutive clean checks,

and characterise the trade-off that `s` controls, in finite horizon rather
than asymptotically.

**Result 1 — the cost/delay law (derived, validated).** Because the streak
advances only on a verification, the wait between checks is geometric and the
chain solves exactly:

&nbsp;&nbsp;&nbsp;&nbsp;`E[rounds to detection] = Σᵢ (1−d)ⁱ · min(1/p_min, (k+i+1)^s)`

for a detector with per-check detection probability `d`, while verification
cost grows as `T^(1/(1+s))` — `O(T)` at `s=0` (the fixed-rate baseline every
prior scheme uses) down to `O(√T)` at `s=1`. Both validated against simulation
driving the real scheduler: delay 49.59 predicted vs 49.60 measured at
`s=1, d=0.142`; cost bracketed in all 12 cells tested. One dial, both sides
priced.

**Result 2 — the scheduler inherits the detector's blind spot (measured).**
`p(verify)` depends on the clean streak, and the streak resets only when the
detector fires. Against a correctly implemented ALIE attack at z=1 our
detector achieves 14.2% recall *under full verification*, and the consequence
is exact: the attacker's skip rate is **47.5%** against honest clients'
**47.4%**, over all 4,000 client-rounds. Stealth converts directly into
verification holidays. This holds for *any* detector, which is why it survives
our own detector being weak — and no choice of `s` or `p_min` removes it.

**Result 3 — that blind spot is a design limit, not a fundamental one.** A
two-point bound on the best possible test gives a power ceiling of 1.0 at
every attack strength (Δ = 157 at z=1 over 1.1M coordinates). The signal is
present in the update; the detector discards it by compressing each client to
a single scalar. So stealth here is an artefact of the statistic, not of the
data — which bounds how far the negative result generalises.

**Supporting findings.** Ephemeral structured projection cannot be the vehicle
for fine-grained detection: its noise is ~405× the label-noise signal, so
recovery would need k ≈ 2.4M dimensions per block. A client-reported trust
statistic allowed attackers to end with *higher* trust than honest clients
(0.7859 vs 0.7083) — a trust-adaptive schedule is only as sound as the
provenance of the statistic it earns trust from.

**Validity.** An earlier attacker arm executed zero attacks while appearing to
show a successful defence; every run now logs `attack_execution` and no number
is read before `executed > 0` is confirmed.

**Limits, stated.** Results are CIFAR-10N, 50 clients, 40 rounds, a 1.1M-param
CNN. `p_min` is inert at this horizon (no client exceeds streak 17), so the
floor is analysed but not measured. Skip-rate parity needs ground truth, so it
is an evaluation metric, not something a deployed server can compute. The
setting is cross-silo: backoff needs persistent clients, which cross-device FL
does not provide.

**Remaining work.** A detection-delay instrument in the pipeline; the `s`
sweep producing the measured cost–delay frontier; detector strength as a
controlled variable; a matched-cost fixed-rate baseline alongside Krum and
trimmed-mean.
