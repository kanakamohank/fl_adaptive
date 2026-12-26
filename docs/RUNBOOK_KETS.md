# Runbook: the KeTS-instrumented 500-round run

**Purpose in one sentence.** Log a second, orthogonal detector signal on the
same cells our published AUC comes from, so "the ceiling is the detector"
stops resting on a single detector.

---

## Why this run exists

`FINAL_POSITION.md` argues the ceiling on a verification schedule is the
detector it schedules. The evidence for the detector half is **one**
measurement: BVD's pooled **AUC 0.5151**, and its attacker-vs-honest flag
gap is **not statistically significant** (d = 323/2086 = 0.154842,
f = 1221/8588 = 0.142175, z = **1.475**, p = **0.1401**; two-proportion test
on the counts `verify_information_bound.py` block 1 prints).

A claim about detectors resting on one detector — whose signal is not
distinguishable from chance — is thin. This run adds a second signal that
asks a **different question**, measured on **identical** clients, attacks and
rounds, so the comparison is paired rather than across papers.

* **BVD (spatial):** is this client unlike *the other clients* this round?
* **KeTS (temporal):** is this client unlike *itself* last time we saw it?

---

## The command

Do not retype it. `experiments/preflight_kets.py` **derives it from the
stored config of the comparison cells** and prints it, so it cannot drift
from what actually produced 0.5151:

```bash
python3 experiments/preflight_kets.py     # exits 0 and prints the command
```

It was run end-to-end at `--rounds 2` before this runbook was written:
exit 0, the signal present, the directory correctly tagged.

**One trap it protects you from.** `run_long500_all.sh` defaults
`RESCALE=0.6,1.5`, but the cells behind 0.5151 were run at
**`0.5,20`** (read from their stored `tavs_config`). Retyping from the shell
script would have produced a *different arm* and a meaningless comparison.

---

## What it costs

| | measured |
|---|---|
| wall clock | **11.2 h** — 10 cells x **67.5 min** median (min 64.3, max 77.2) over the **115** long500 cells on disk |
| extra disk | **~0.38 MB** per results file |
| extra memory | **218.9 MiB** — one previous update per client, 50 x 1,147,466 float32 |

An overnight job. One seed at a time; `--skip-completed` makes it resumable.

---

## Why 10 seeds and not 3

AUC pools client-rounds, so 3 cells would already give plenty of
observations. **10 is for the paired test, not the AUC.** This project's
standard is an exact paired sign-flip test, and its attainable floor is
`2 / 2^(non-tied seeds)`: at n = 3 the smallest p the test can return is
**0.250**, so a null would be uninformative by construction. At n = 10 the
floor is **0.002**. Running 3 seeds would buy a number we could not test.

---

## What you get, and the one caveat that matters

The signal lands in `scheduling_history[*].kets_per_client`, keyed by client
id so it **joins to `det_per_client`** for the head-to-head.

Two fields per client per round, plus bookkeeping:

* `kets_cosine` — cosine to this client's own previous update (`None` if
  either update has zero norm; the angle is undefined there, and 0.0 would
  read as "orthogonal", a lie that would land mid-range in an AUC)
* `kets_l2` — distance to that same previous update
* `kets_prev_round`, `kets_gap` — which round it is compared against
* `kets_first_sight: true` — a client seen for the first time

**THE CAVEAT: the gap is not 1.** KeTS's own method assumes *consecutive*
rounds. Here a client is sampled with probability `q = m/N = 10/50 = 0.2`,
so **the typical gap is about 5 rounds, not 1** — measured in the dry run,
round 2 scored only **2 of 10** clients, the rest being first sights. So
`kets_cosine` is "distance to my update ~5 rounds ago". That inflates
distance for reasons that have nothing to do with attacking, which is
exactly why `kets_gap` is recorded and **must be controlled for** rather
than averaged over. Any analysis that ignores the gap is measuring the
schedule, not the client.

Expected yield per cell: each client appears ~100 times in 500 rounds, so
~99 scored observations each, ~4,950 scored client-rounds per cell —
against BVD's **1,067** checks per cell (10,674 over 10 cells). KeTS scores
**every returned client**; BVD can only score where it verified.

---

## After the run

1. `python3 experiments/verify_detector_cohort.py` — must still reproduce
   **0.5151**. If it does not, stop: the comparison cells have moved.
2. Score the KeTS signal on the same cells. **That scorer is not written
   yet** — deliberately. It needs the real signal in hand so it is built
   against actual data rather than an imagined schema, and the gap control
   above has to be designed from the measured gap distribution.

## What this run cannot settle

It measures a *signal*, not KeTS the *system*. KeTS also has a monotone
trust score, KDE segmentation and permanent exclusion, none of which run
here. And KeTS's own paper reports **no TPR, FPR or AUC** on MNIST /
Fashion-MNIST, so there is no published number to check ours against — the
head-to-head is ours against ours, which is the stronger comparison anyway.
