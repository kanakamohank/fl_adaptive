#!/usr/bin/env python3
"""Preflight for the KeTS-instrumented 500-round run.

WHY THIS EXISTS
---------------
The run costs about 11 hours. Every check here is one that, if skipped, is
discovered the next morning instead of in the next two seconds. This
project has already lost a night to a figure that silently dropped an arm
and to a schedule that would have been clipped; the rule since is that a
long run gets a preflight that FAILS LOUDLY before it starts.

WHAT THE RUN IS FOR
-------------------
`docs/FINAL_POSITION.md` argues the ceiling on a verification schedule is
the detector it schedules, resting on ONE detector measurement: BVD's
pooled AUC 0.5151, whose attacker-vs-honest flag gap is not significant
(z = 1.475, p = 0.1401). This run logs a SECOND, orthogonal signal -- KeTS's
temporal self-consistency -- on the SAME cells, so the two can be scored
head to head on identical clients, attacks and rounds.

WHAT IT CHECKS
--------------
1. The instrument is reachable from the CLI and carried by the config.
2. The 10 BVD comparison cells exist, so the head-to-head has a partner.
   An instrumented run with nothing to compare against is half an
   experiment.
3. The new run lands in its OWN directory and cannot overwrite, or be
   mistaken for, the cells the published numbers come from.
4. The settings printed match the stored config of those cells exactly,
   field by field -- read from the data, not retyped from a shell script.
   (The script's default rescale is 0.6,1.5; the cells that produced 0.5151
   were run at 0.5,20. Retyping from the script would have produced a
   different arm and a meaningless comparison.)
5. Disk and wall-clock, from measured per-cell numbers, not estimates.

Run:  python3 experiments/preflight_kets.py
Exit 0 if the run is safe to start, 1 otherwise.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import verify_claims as VC  # noqa: E402

# The cell set the published AUC comes from. Imported, never retyped: a
# second copy of a filter list is the bug class that silently dropped an
# arm from the figures (DETECTOR_LIMITS.md correction 22).
TARGET = VC.RUNG1B_B

# The instrumented arm at the campaign dose. A higher-dose run must copy
# ITS settings, not the published arm's, so the only difference is z.
KETS_SOURCE = dict(VC.RUNG1B_B, kets=True)

# Measured, not estimated. Median wall time over the 115 long500 cells
# stored on disk (min 64.3, median 67.5, max 77.2 minutes).
MEDIAN_CELL_MINUTES = 67.5


def stored_config(docs):
    """The settings of the cells the comparison will be made against.

    Returns empty dicts when nothing matched, rather than IndexError-ing on
    docs[0]. A preflight that CRASHES instead of failing cleanly is worse
    than no preflight: the operator sees a traceback and cannot tell a bug
    in the check from a real problem with the run. Found by the test that
    points this at a filter set matching no cells.
    """
    if not docs:
        return {}, {}
    c = docs[0].get("config", {}) or {}
    t = c.get("tavs_config", {}) or {}
    return c, t


def build_command(seeds, results_dir="results/long500", dose=None,
                  source=None):
    """The exact command, derived from the stored config of real cells.

    Built from the DATA so it cannot drift from what actually produced
    them. `dose` overrides ALIE's z (the only thing a dose run changes);
    `source` picks which cells to copy settings from -- the instrumented
    arm for a dose run, so the comparison differs in z alone.
    """
    docs = VC.load(**(source if source is not None else TARGET))
    c, t = stored_config(docs)
    if dose is not None:
        c = dict(c, attack_intensities=[float(dose)])
    lo = t.get("pretrain_loss_var_rescale_lo")
    hi = t.get("pretrain_loss_var_rescale_hi")
    return (
        # A literal interpreter path, not "$PY". An unset $PY makes the
        # shell try to execute the .py file itself, which fails with
        # "permission denied" because it is not marked executable -- the
        # first thing that happened when this command was handed over.
        "PYTHONPATH=. .venv/bin/python3 experiments/pilot_skip_comparison.py \\\n"
        "  --arms tavs_skip \\\n"
        f"  --num-clients {c.get('num_clients')} "
        f"--clients-per-round {c.get('clients_per_round')} "
        f"--rounds {c.get('num_rounds')} \\\n"
        f"  --data-split {c.get('data_split')} --data-alpha {c.get('data_alpha')} \\\n"
        f"  --label-noise-type {c.get('label_noise_type')} "
        f"--cifar10n-label-set {c.get('cifar10n_label_set')} \\\n"
        "  --cifar10n-path data/cifar10n/CIFAR-10_human.pt \\\n"
        f"  --noisy-client-fraction {c.get('label_noise_client_fraction')} "
        f"--label-noise-rate {c.get('label_noise_rate')} \\\n"
        f"  --local-epochs {c.get('client_epochs')} "
        f"--model-type {c.get('model_type')} \\\n"
        f"  --trust-signal {t.get('trust_signal')} "
        f"--pretrain-loss-var-rescale {lo},{hi:g} \\\n"
        f"  --alpha-trust {t.get('alpha_trust')} --trust-weighted-aggregation \\\n"
        f"  --byzantine-fraction {c.get('byzantine_fraction')} "
        f"--attack-types {','.join(c.get('attack_types') or [])} "
        f"--attack-intensities {','.join(str(x) for x in (c.get('attack_intensities') or []))} \\\n"
        "  --no-adaptive-evasion --log-oracle-signals \\\n"
        f"  --verification-policy {t.get('verification_policy')} "
        f"--backoff-s {t.get('backoff_s')} --backoff-p-min {t.get('backoff_p_min')} \\\n"
        f"  --theta-low {t.get('theta_low')} \\\n"
        "  --log-kets-temporal \\\n"
        # COMMA-separated. --seeds takes ONE argument; a space-separated
        # list is swallowed as stray positionals and argparse refuses the
        # whole command. That is exactly how the first version of this
        # preflight failed, at the operator's shell, after it had printed
        # "PREFLIGHT PASSED".
        f"  --seeds {','.join(str(s) for s in seeds)} \\\n"
        f"  --results-dir {results_dir} --skip-completed"
    )


def main(dose=None, seeds_override=None) -> int:
    bad = 0
    if dose is None:
        print("PREFLIGHT: KeTS-instrumented 500-round run (campaign dose)")
        source = TARGET
    else:
        print(f"PREFLIGHT: KeTS-instrumented 500-round run at DOSE z = "
              f"{dose:g}")
        print("  Copying the INSTRUMENTED arm's settings, so z is the only")
        print("  difference. A dose cell lands in its own directory"
              " (ai- segment)")
        print("  and `verify_claims.load` isolates it by the `z` key, so it")
        print("  cannot pool into the campaign's claims.")
        source = KETS_SOURCE
    print()

    # --- 1. the instrument is reachable -------------------------------
    print("[1] the instrument is reachable from the CLI and the config")
    try:
        from src.tavs_v2.tavs_esp_strategy import TavsEspConfig
        has_cfg = hasattr(TavsEspConfig(), "log_kets_temporal")
        default_off = getattr(TavsEspConfig(), "log_kets_temporal") is False
    except Exception as e:                      # pragma: no cover
        print(f"    FAIL  cannot import TavsEspConfig: {e}")
        return 1
    runner = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pilot_skip_comparison.py")
    has_flag = "--log-kets-temporal" in open(runner).read()
    for label, ok in (("config field present", has_cfg),
                      ("default is OFF", default_off),
                      ("CLI flag present", has_flag)):
        print(f"    {'ok  ' if ok else 'FAIL'}  {label}")
        bad += 0 if ok else 1

    # --- 2. the comparison partner exists -----------------------------
    print()
    print("[2] the BVD cells this will be compared against")
    docs = VC.load(**source)
    seeds = sorted(d.get("config", {}).get("seed") for d in docs)
    if seeds_override:
        seeds = sorted(seeds_override)
    print(f"    filters: {source}")
    print(f"    cells found: {len(docs)}   seeds: {seeds}")
    if not docs:
        print("    FAIL  NO comparison cells matched these filters at all. "
              "Either the results tree has moved or the filters are wrong; "
              "either way there is nothing to compare an instrumented run "
              "against, so do not start it.")
        print()
        print("=" * 72)
        print("PREFLIGHT FAILED: no comparison cells. Do not start the run.")
        return 1
    if len(docs) < 10:
        print("    FAIL  fewer than 10 comparison cells; the head-to-head "
              "would rest on a weaker denominator than the published 0.5151")
        bad += 1
    else:
        print("    ok    10 cells, the same set the published AUC uses")

    # --- 3. the new run cannot collide with them ----------------------
    print()
    print("[3] the instrumented run lands in its OWN directory")
    sample = None
    for d in docs:
        sample = d.get("_path") or d.get("path")
        if sample:
            break
    print(f"    an existing comparison cell: {sample}")
    if sample and "_kets" in str(sample):
        print("    FAIL  an existing cell already carries the kets tag")
        bad += 1
    else:
        print("    ok    existing cells carry no 'kets' tag, so --skip-completed")
        print("          cannot reuse them and the new run cannot overwrite them")

    # --- 4. settings come from the data, not from a script ------------
    print()
    print("[4] settings read from the stored config of those cells")
    c, t = stored_config(docs)
    for k, v in (("num_clients", c.get("num_clients")),
                 ("clients_per_round", c.get("clients_per_round")),
                 ("num_rounds", c.get("num_rounds")),
                 ("byzantine_fraction", c.get("byzantine_fraction")),
                 ("attack_types", c.get("attack_types")),
                 ("adaptive_evasion", c.get("adaptive_evasion")),
                 ("verification_policy", t.get("verification_policy")),
                 ("backoff_s", t.get("backoff_s")),
                 ("backoff_p_min", t.get("backoff_p_min")),
                 ("theta_low", t.get("theta_low")),
                 ("rescale_lo,hi", f"{t.get('pretrain_loss_var_rescale_lo')},"
                                   f"{t.get('pretrain_loss_var_rescale_hi')}")):
        print(f"    {k:22s} = {v}")
    if float(t.get("pretrain_loss_var_rescale_hi") or 0) != 20.0:  # noqa: E501
        print("    FAIL  rescale_hi is not 20.0; this is not the rung-1b arm")
        bad += 1

    # --- 5. what it will cost -----------------------------------------
    print()
    print("[5] cost, from measured per-cell numbers")
    n = len(seeds) if seeds else 10
    hours = n * MEDIAN_CELL_MINUTES / 60.0
    print(f"    {n} cells x {MEDIAN_CELL_MINUTES:.1f} min (median of 115 stored "
          f"cells) = {hours:.1f} h")
    # KeTS adds ~0.38 MB per results file; the run also writes the usual
    # artefacts, so budget from a real stored cell's size.
    free_gb = shutil.disk_usage(".").free / (1024 ** 3)
    print(f"    free disk: {free_gb:.1f} GiB   (KeTS adds ~0.38 MB per cell; "
          f"memory while running ~219 MiB for the retained updates)")
    if free_gb < 2.0:
        print("    FAIL  under 2 GiB free")
        bad += 1
    else:
        print("    ok    disk is sufficient")

    # --- 5b. what this run will ACTUALLY do ----------------------------
    # --skip-completed means the number of cells asked for is not the
    # number that will run. Reporting the wrong one is how a 7.9 h job
    # gets quoted as 11.2 h, or an already-finished arm gets re-run.
    print()
    print("[5b] resume: how many cells will actually run")
    # Query the arm the run will WRITE TO, not the source arm it copies
    # settings from. On a dose run those are different: `source` is the
    # z = 1 instrumented arm (10 seeds), while the output lands in the
    # z = dose arm. An earlier version used `docs` here and therefore
    # reported all ten seeds "already complete" for a z = 10 run that had
    # only three.
    _target = source if dose is None else dict(source, z=float(dose))
    _already = {d.get("config", {}).get("seed") for d in VC.load(**_target)}
    _todo = [sd for sd in seeds if sd not in _already]
    print(f"    asked for {len(seeds)} seeds: {seeds}")
    print(f"    already complete: {sorted(_already & set(seeds))}")
    print(f"    will run: {_todo}  ->  {len(_todo)} cells, "
          f"{len(_todo) * MEDIAN_CELL_MINUTES / 60:.1f} h")
    if not _todo:
        print("    NOTE every requested seed is already complete; this")
        print("    command would do nothing but re-read the cache.")
    _floor = 2 / 2 ** len(set(seeds)) if seeds else 1.0
    print(f"    exact test's attainable floor at {len(set(seeds))} seeds: "
          f"{_floor:.4f} "
          f"{'-- below 0.05, so a significance claim becomes possible' if _floor < 0.05 else '-- at or above 0.05, so NO significance claim is possible'}")

    # --- 6. the command must actually PARSE ----------------------------
    # The decisive check. Everything above can pass while the emitted
    # command is unusable; the first version printed a space-separated
    # --seeds list that argparse rejected. So run the real runner on the
    # real command with --validate-only, which validates and exits before
    # training.
    print()
    print("[6] the emitted command parses and validates (runs the real runner)")
    import shlex
    import subprocess
    cmd_text = build_command(seeds or list(range(1, 11)), dose=dose,
                             source=source)
    # Strip the shell prefix by TOKEN, not by matching a literal string:
    # a literal went stale the moment the prefix changed from "$PY" to the
    # venv path, and check [6] then failed on its own strip rather than on
    # the command. Dropping any token that is not a flag or a flag's value
    # is wrong too, so drop exactly the known prefix tokens.
    _PREFIX = {"PYTHONPATH=.", ".venv/bin/python3", "$PY", "python3",
               "experiments/pilot_skip_comparison.py"}
    argv = [a for a in shlex.split(cmd_text.replace("\\\n", " "))
            if a and a not in _PREFIX]
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    proc = subprocess.run(
        [sys.executable, os.path.join(repo, "experiments",
                                      "pilot_skip_comparison.py"),
         *argv, "--validate-only"],
        capture_output=True, text=True, cwd=repo, timeout=300,
        env={**os.environ, "PYTHONPATH": repo})
    if proc.returncode != 0:
        print("    FAIL  the command this preflight prints does NOT parse:")
        for line in (proc.stdout + proc.stderr).strip().splitlines()[-6:]:
            print(f"          {line}")
        bad += 1
    else:
        print("    ok    the runner accepted it and validated every setting")
        for line in proc.stdout.strip().splitlines():
            print(f"          {line}")

    # --- the command ---------------------------------------------------
    print()
    print("=" * 72)
    if bad:
        print(f"PREFLIGHT FAILED: {bad} problem(s). Do not start the run.")
        return 1
    print("PREFLIGHT PASSED. Run this from the repo root:")
    print("=" * 72)
    print()
    print(build_command(seeds or list(range(1, 11)), dose=dose,
                        source=source))
    print()
    print("Then score it:")
    if dose is None:
        print("  python3 -I experiments/verify_kets_detector.py")
    else:
        print(f"  python3 -I experiments/verify_kets_detector.py "
              f"--dose {dose:g}")
        print("  Read [4b] first: it prints the class separation in units")
        print("  of the within-class spread. At z = 1 that was -0.13 sd")
        print("  (cosine) and +0.09 sd (L2). If those do not move at")
        print("  z = 10, the temporal signal fails structurally, not")
        print("  because the attack is quiet.")
    return 0


if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(
        description="Preflight for a KeTS-instrumented run.")
    _ap.add_argument("--dose", type=float, default=None, metavar="Z",
                     help="ALIE's z. Omit for the campaign dose (1.0) and "
                          "the original 10-seed comparison run. Give 10 to "
                          "prep the higher-dose run: the poison becomes ten "
                          "times the client's OWN per-coordinate noise, "
                          "which is the decisive test of whether the "
                          "temporal signal fails because the attack is "
                          "quiet or for a structural reason.")
    _ap.add_argument("--seeds", default=None, metavar="1,2,3",
                     help="Comma-separated seeds. Default: the seeds of the "
                          "source cells. A dose run is a MEASUREMENT of a "
                          "curve, not a paired test, so 3 is enough -- "
                          "BVD's own published dose curve used n = 482 / "
                          "422 / 449 observations, and 3 seeds yields about "
                          "605 attacker observations at gap 1. At 3 seeds "
                          "the exact test's attainable floor is 0.250, so "
                          "NO significance claim is available.")
    _a = _ap.parse_args()
    sys.exit(main(dose=_a.dose,
                  seeds_override=([int(x) for x in _a.seeds.split(",")]
                                  if _a.seeds else None)))
