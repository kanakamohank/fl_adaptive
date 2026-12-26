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

Its check [6] **runs the real runner on the command it is about to print**,
with `--validate-only`, so a command that will not parse can no longer be
handed over with "PREFLIGHT PASSED" above it. It was also run end-to-end at
`--rounds 2`: exit 0, signal present, directory correctly tagged.

**Validate any long command before starting it:**

```bash
PYTHONPATH=. .venv/bin/python3 experiments/pilot_skip_comparison.py <flags> --validate-only
```

It parses, runs every check, prints the resolved settings and the output
directory tag, and exits 0 **without training**.

**Two traps that bit on handover, both now prevented:**

* `--seeds` takes **one comma-separated argument**: `--seeds 1,2,3`, not
  `--seeds 1 2 3`. The space-separated form makes argparse reject the whole
  command as stray positionals.
* Write the interpreter path literally. An unset `$PY` makes the shell try
  to execute the `.py` file, which fails with `permission denied` because
  it is not marked executable.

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

**THE GAP IS ~5, NOT 1 — and this is now settled, not an open worry.**

KeTS compares a client to **its own last stored update** (their Algorithm
A.2 line 2: `ClientsUpdates[c][-1]`), i.e. its last *participation*. Their
experiments run at **80 of 100 clients per round** (their Table 1), so that
gap is ~1.25. We sample **10 of 50**, so ours is ~5.

**It is not caused by backoff.** Backoff rations *verification*; this signal
is computed from *participation*, and the cohort draw is `rng.sample` over
the full partition map with no trust, streak or flag input
(`tavs_esp_strategy.py:920-923`).

**Measured on the 10 cells already on disk — 49,500 gaps, full population:**

| | attacker | honest |
|---|---|---|
| mean gap | **4.936** | **4.964** |
| share at gap = 1 | **0.2028** | **0.2049** |
| appearances per client per cell | 100.4 | 99.9 |

Cohort size was **exactly 10 every round** (min = max = 10). So the gap is
**noise, not bias** — it cannot favour either class. But it does *dilute*,
which would push KeTS's AUC toward 0.5 and make it look worse than it is.

**The fix needs no change to the run.** Analyse within gap strata, with
**gap = 1 as the primary** — the regime KeTS assumes. Measured yield:
**2,016 attacker + 8,107 honest = 10,123** observations, against BVD's
**2,086 + 8,588 = 10,674** checks. That is **96.6%** of BVD's attacker
count: power-matched by luck, and free. `kets_gap` is logged precisely so
this stratification is possible.

Registered in full, before the data exists, as `PREREGISTRATION.md`
**Part B12**, including the prediction that AUC at gap = 1 will be at least
the AUC pooled over all gaps.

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
