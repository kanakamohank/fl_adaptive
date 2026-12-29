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
(z = 1.475, p = 0.1401). (2026-12-29: that is BVD AS PUBLISHED; the
reference-set repair reads 0.5960 at this dose on 3 of 10 seeds, which is
untestable at 3 seeds. See TODO item 6.) This run logs a SECOND,
orthogonal signal -- KeTS's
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
                  source=None, refall=False, kets=True):
    """The exact command, derived from the stored config of real cells.

    Built from the DATA so it cannot drift from what actually produced
    them. `dose` overrides ALIE's z (the only thing a dose run changes);
    `source` picks which cells to copy settings from -- the instrumented
    arm for a dose run, so the comparison differs in z alone.

    `refall` adds --bvd-reference-all-sampled, which widens BVD's reference
    centre from the verified cohort to every returned client. Everything
    else in the command is byte-identical to the run it is compared
    against, because both are built from the same stored config: the ONLY
    difference is the reference set. That is the whole point -- a second
    difference would make the comparison unreadable.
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
        + ("  --log-kets-temporal \\\n" if kets else "")
        + ("  --bvd-reference-all-sampled \\\n" if refall else "") +
        # COMMA-separated. --seeds takes ONE argument; a space-separated
        # list is swallowed as stray positionals and argparse refuses the
        # whole command. That is exactly how the first version of this
        # preflight failed, at the operator's shell, after it had printed
        # "PREFLIGHT PASSED".
        f"  --seeds {','.join(str(s) for s in seeds)} \\\n"
        f"  --results-dir {results_dir} --skip-completed"
    )


def _validate(cmd_text, timeout=300):
    """Run the real runner on an emitted command with --validate-only.

    Shared by [3] and [6] so the command that is checked for a directory
    collision is the same text that is checked for parsing, and neither
    can drift from the command that is finally printed.
    """
    import shlex
    import subprocess
    # Strip the shell prefix by TOKEN, not by matching a literal string:
    # a literal went stale the moment the prefix changed from "$PY" to the
    # venv path, and the check then failed on its own strip rather than on
    # the command.
    _PREFIX = {"PYTHONPATH=.", ".venv/bin/python3", "$PY", "python3",
               "experiments/pilot_skip_comparison.py"}
    argv = [a for a in shlex.split(cmd_text.replace("\\\n", " "))
            if a and a not in _PREFIX]
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    return subprocess.run(
        [sys.executable, os.path.join(repo, "experiments",
                                      "pilot_skip_comparison.py"),
         *argv, "--validate-only"],
        capture_output=True, text=True, cwd=repo, timeout=timeout,
        env={**os.environ, "PYTHONPATH": repo})


def _output_tag(cmd_text):
    """The directory name the runner says a command would write to.

    Read from the runner's own --validate-only output rather than rebuilt
    here: a second copy of the tag logic is this repo's recurring bug
    shape. Returns None if the command does not validate, so a caller
    reports "could not determine" instead of a confident wrong answer.
    """
    proc = _validate(cmd_text)
    if proc.returncode != 0:
        return None
    for line in proc.stdout.splitlines():
        if "output tag" in line and ":" in line:
            return line.split(":", 1)[1].strip()
    return None


def main(dose=None, seeds_override=None, refall=False) -> int:
    bad = 0
    if refall:
        print("PREFLIGHT: BVD REFERENCE-SET REPAIR"
              + (f" at DOSE z = {dose:g}" if dose is not None else
                 " at the campaign dose"))
        print("  --bvd-reference-all-sampled widens BVD's reference centre")
        print("  from the VERIFIED cohort to every RETURNED client. Only")
        print("  verified clients are still scored and flagged; the change")
        print("  is whose updates form the centre they are measured")
        print("  against. Under server-side detection the server already")
        print("  holds those updates, so this costs projections, not trust.")
        print()
        print("  WHY IT HAS TO BE RE-RUN rather than re-scored offline:")
        print("  the stored artefacts keep only the FINAL score")
        print("  (oracle_signal_history[round][cid]['bvd_max_z']), not the")
        print("  projections, and the raw updates are never written to")
        print("  disk at all. There is nothing on disk to recompute a")
        print("  wider centre from. The flag also changes the flags, so")
        print("  trust and aggregation diverge: it is a different run,")
        print("  not a different read of the same run.")
        print()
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

    # The arm this run WRITES TO, resolved before anything builds a
    # command: block [3] asks the runner for the output directory, and
    # that directory depends on whether the instrument is on.
    _target = source if dose is None else dict(source, z=float(dose))
    if refall:
        # The run writes to the refall arm, which is a DIFFERENT arm from
        # the partner queried in [2]. Omitting this would read the
        # partner's finished seeds as this run's and report "every
        # requested seed is already complete" for a job that has not
        # started -- the dose-run bug, one arm over.
        _target = dict(_target, refall=True)

    # WHICH ARM'S INSTRUMENT SETTING APPLIES depends on what the run is
    # FOR, and getting this backwards breaks one of the two runs:
    #
    #   * A non-refall run EXISTS to add the instrument. Its identity is
    #     kets=True by definition, whatever any other arm carries. An
    #     earlier version of this matched the published arm here, dropped
    #     --log-kets-temporal, and emitted a command that would have
    #     re-run the published arm instead of instrumenting it.
    #   * A refall run is about the REFERENCE SET; the instrument is
    #     incidental. So it matches the arm it is extending -- the z = 1
    #     repair arm was run WITHOUT the instrument, and adding it to 7
    #     new cells would have split one arm into two (a different
    #     directory tag and a different `kets` filter key), silently
    #     excluding the 3 existing cells from their own arm.
    _kets_on = True
    if refall:
        _probe = VC.load(**dict(_target, kets=False)) or VC.load(
            **dict(_target, kets=True))
        if _probe:
            _flags = {bool((d.get("config", {}).get("tavs_config") or {})
                           .get("log_kets_temporal")) for d in _probe}
            if len(_flags) == 1:
                _kets_on = _flags.pop()
                print(f"    instrument: matching the {len(_probe)} existing "
                      f"cell(s) in this arm -- log_kets_temporal "
                      f"= {_kets_on}")
            else:
                print(f"    FAIL  the target arm is MIXED on "
                      f"log_kets_temporal ({_flags}); it is already not one "
                      f"experiment. Resolve that before extending it.")
                bad += 1
    _target = dict(_target, kets=_kets_on)
    _target_docs = VC.load(**_target)
    _already = {d.get("config", {}).get("seed") for d in _target_docs}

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
    # WHICH cells are the partner is not always the cells the settings are
    # copied from. For a dose run the partner is the z = 1 instrumented arm
    # (the dose curve is read against it). For a reference-set run the
    # partner is the SAME-DOSE, same-instrument, narrow-reference arm --
    # the only honest comparison, because refall is then the one thing
    # that differs. Querying `source` here would have pointed a z = 10
    # repair run at the z = 1 cells, which is the same mistake that once
    # reported ten seeds "already complete" for a run that had three.
    _cmp = (dict(source, z=float(dose))
            if (refall and dose is not None) else source)
    docs = VC.load(**_cmp)
    seeds = sorted(d.get("config", {}).get("seed") for d in docs)
    if seeds_override:
        seeds = sorted(seeds_override)
    print(f"    filters: {_cmp}")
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
    # THIS CHECK USED TO BE VACUOUS. It read d["_path"], a key
    # `verify_claims.load` has never written, so `sample` was always None,
    # the `if sample and ...` guard was always false, and it printed "ok"
    # on every run without testing anything -- a check that cannot fail,
    # which is the same defect an external review had just caught in
    # verify_kets_detector's `_survives`. Found by running it for a
    # reference-set run and noticing it reported "an existing comparison
    # cell: None".
    #
    # It now asks the RUNNER for the directory name, through the same
    # _config_tag the runner itself uses to place results, so the segment
    # being checked is the segment that will be on disk.
    sample = None
    for d in docs:
        sample = d.get("_path") or d.get("path")
        if sample:
            break
    _tag = "refall" if refall else "kets"
    if not sample:
        # Ask the RUNNER where this run would land, then derive the
        # partner's name by removing the one segment under test. An
        # earlier version of this built the partner by flipping `refall`,
        # which is wrong for the instrumented run: the feature under test
        # there is the INSTRUMENT, so flipping refall produced a partner
        # whose name still contained "_kets" and failed the check on two
        # runs that were fine. Caught by the two end-to-end tests.
        _mine = _output_tag(build_command(seeds or list(range(1, 11)),
                                          dose=dose, source=source,
                                          refall=refall, kets=_kets_on))
        print("    (the results index stores no path; asked the runner "
              "itself)")
        print(f"    this run would land in:   {_mine}")
        if not _mine:
            print("    FAIL  the runner would not say where this lands; "
                  "see [6] for why the command did not validate")
            bad += 1
        elif f"_{_tag}" not in _mine:
            print(f"    FAIL  the directory carries no '{_tag}' segment, so "
                  f"--skip-completed cannot tell this run from its partner")
            bad += 1
        else:
            sample = _mine.replace(f"_{_tag}", "", 1)
            # Cross-check the derivation against the tree: the partner
            # name must be a directory that EXISTS. Without this the
            # whole block is still only string arithmetic.
            import glob as _glob
            _hits = _glob.glob(os.path.join(
                os.path.dirname(os.path.abspath(__file__)), "..",
                "results", "**", sample), recursive=True)
            print(f"    partner on disk: {'found' if _hits else 'NOT FOUND'}"
                  f" ({len(_hits)} match)")
            if not _hits:
                print("    NOTE could not confirm the partner directory on "
                      "this machine; [2] still found its cells, so this is "
                      "a path-layout difference, not a missing arm.")
    print(f"    an existing comparison cell: {sample}")
    # WHICH tag separates this run from its partner depends on the run.
    # For the instrumented run it is 'kets'. For a reference-set run the
    # partner ALREADY carries 'kets' -- that is what makes it the partner
    # -- so checking for 'kets' here would fail the preflight on the one
    # run it was asked to clear. The separating segment is 'refall'.
    # (_tag is set above, before the partner name is derived from it.)
    if sample and f"_{_tag}" in str(sample):
        print(f"    FAIL  an existing cell already carries the {_tag} tag")
        bad += 1
    else:
        print(f"    ok    existing cells carry no '{_tag}' tag, so "
              f"--skip-completed")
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
    cmd_text = build_command(seeds or list(range(1, 11)), dose=dose,
                             source=source, refall=refall,
                             kets=_kets_on)
    proc = _validate(cmd_text)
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
                        source=source, refall=refall,
                        kets=_kets_on))
    print()
    print("Then score it:")
    if refall:
        print(f"  python3 -I experiments/verify_kets_detector.py"
              f"{f' --dose {dose:g}' if dose is not None else ''} --refall")
        print("  (--refall support in the scorer is NOT written yet; it")
        print("  goes in while this run is in flight.) What it has to")
        print("  print is the [5c] table twice -- narrow reference and")
        print("  wide -- so BVD's own cohort gradient can be read before")
        print("  and after. The measured narrow-reference baseline it")
        print("  must reproduce, from this session's own output:")
        print("    cohort >= 1  BVD 0.6458   >= 2  0.6609")
        print("    cohort >= 3  BVD 0.6907   >= 5  0.8016")
        print("  Outcomes, decided BEFORE the run: BVD's >= 1 figure rises")
        print("  toward its own 0.8016 -> the small-cohort weakness is an")
        print("  implementation defect and the walk-back does not survive")
        print("  as worded. It does not move -> the weakness is a property")
        print("  of spatial detection under a starved cohort, and the")
        print("  walk-back stands on a second, independent arm.")
    elif dose is None:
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
    _ap.add_argument("--refall", action="store_true",
                     help="Prep the BVD reference-set repair run: add "
                          "--bvd-reference-all-sampled, which widens BVD's "
                          "reference centre from the verified cohort to "
                          "every returned client. Combine with --dose 10 "
                          "to pair it against the 10-seed z = 10 "
                          "instrumented arm, where BVD's cohort gradient "
                          "was measured (AUC 0.6458 at cohort >= 1 rising "
                          "to 0.8016 at >= 5). This is the one experiment "
                          "that separates 'spatial detection needs a "
                          "cohort' from 'this implementation starved its "
                          "own reference set'.")
    _a = _ap.parse_args()
    sys.exit(main(dose=_a.dose,
                  seeds_override=([int(x) for x in _a.seeds.split(",")]
                                  if _a.seeds else None),
                  refall=_a.refall))
