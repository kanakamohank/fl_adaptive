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


def build_command(seeds, results_dir="results/long500"):
    """The exact command, derived from the stored config of the target cells.

    Built from the DATA so it cannot drift from what actually produced the
    comparison cells.
    """
    docs = VC.load(**TARGET)
    c, t = stored_config(docs)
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


def main() -> int:
    bad = 0
    print("PREFLIGHT: KeTS-instrumented 500-round run")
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
    docs = VC.load(**TARGET)
    seeds = sorted(d.get("config", {}).get("seed") for d in docs)
    print(f"    filters: {TARGET}")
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
    cmd_text = build_command(seeds or list(range(1, 11)))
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
    print(build_command(seeds or list(range(1, 11))))
    print()
    print("Then score both detectors on the SAME cells:")
    print("  python3 experiments/verify_detector_cohort.py   # BVD, reproduces 0.5151")
    print("  (KeTS scorer is not written yet -- the signal has to exist first.)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
