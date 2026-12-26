"""Tests for the KeTS run preflight.

A preflight that cannot fail is decoration. These check it actually
catches the things it claims to catch, and that the command it emits is
derived from the stored config rather than retyped.
"""

import importlib.util
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]


def _load():
    path = _REPO / "experiments" / "preflight_kets.py"
    spec = importlib.util.spec_from_file_location("_pf_kets", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


M = _load()


# ------------------------------------------------------------------
# The filter set must be SHARED, not copied.
# ------------------------------------------------------------------

def test_the_target_filters_are_the_same_object_as_verify_claims():
    # REGRESSION for this repo's recurring bug class: three scripts each
    # kept their own copy of the arm list, adding an arm reached two of
    # them, and the figures silently dropped an entire arm while every
    # anchor passed (DETECTOR_LIMITS.md correction 22).
    import sys
    sys.path.insert(0, str(_REPO / "experiments"))
    import verify_claims as VC
    assert M.TARGET is VC.RUNG1B_B


# ------------------------------------------------------------------
# The command must come from the DATA.
# ------------------------------------------------------------------

def test_the_command_carries_the_stored_rescale_not_the_script_default():
    # The decisive one. run_long500_all.sh defaults RESCALE=0.6,1.5 but the
    # cells behind AUC 0.5151 were run at 0.5,20. A command retyped from
    # the shell script would produce a DIFFERENT arm and a meaningless
    # comparison.
    cmd = M.build_command([1])
    assert "--pretrain-loss-var-rescale 0.5,20" in cmd
    assert "0.6,1.5" not in cmd


def test_the_command_turns_the_instrument_on():
    assert "--log-kets-temporal" in M.build_command([1])


def test_the_command_matches_the_published_cells_field_by_field():
    cmd = M.build_command(list(range(1, 11)))
    for expected in ("--num-clients 50", "--clients-per-round 10",
                     "--rounds 500", "--byzantine-fraction 0.2",
                     "--attack-types alie", "--verification-policy backoff",
                     "--backoff-s 1.0", "--backoff-p-min 0.05",
                     "--theta-low 0.0", "--no-adaptive-evasion",
                     "--data-split dirichlet", "--data-alpha 1.0"):
        assert expected in cmd, f"missing: {expected}"


def test_the_seeds_are_comma_separated_not_space_separated():
    # REGRESSION, and a bad one: --seeds takes ONE argument. The first
    # version emitted "--seeds 1 2 3 4 5 6 7 8 9 10"; argparse read 2..10
    # as stray positionals and refused the whole command -- after the
    # preflight had already printed "PREFLIGHT PASSED". The old test
    # asserted the broken form, so it CERTIFIED the bug.
    cmd = M.build_command([1, 2, 3])
    assert "--seeds 1,2,3" in cmd
    assert "--seeds 1 2 3" not in cmd
    assert "--seeds 7" in M.build_command([7])


def test_the_command_names_a_real_interpreter_not_an_unset_variable():
    # "$PY" unset makes the shell execute the .py file directly and fail
    # with "permission denied". Emit a path that works as printed.
    cmd = M.build_command([1])
    assert "$PY" not in cmd
    assert "python3" in cmd


def test_the_emitted_command_actually_parses():
    # THE decisive test, and the one whose absence let the --seeds bug
    # through: feed the emitted command to the REAL runner with
    # --validate-only and require exit 0. Text assertions cannot catch an
    # argparse error; running it can.
    import os
    import shlex
    import subprocess
    import sys as _sys
    cmd = M.build_command([1, 2])
    argv = shlex.split(cmd.replace("\\\n", " ")
                          .replace("PYTHONPATH=. .venv/bin/python3", ""))
    argv = [a for a in argv if a and a != "experiments/pilot_skip_comparison.py"]
    proc = subprocess.run(
        [_sys.executable, str(_REPO / "experiments" / "pilot_skip_comparison.py"),
         *argv, "--validate-only"],
        capture_output=True, text=True, cwd=str(_REPO), timeout=300,
        env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert proc.returncode == 0, (
        f"the emitted command does not parse:\n"
        f"{(proc.stdout + proc.stderr)[-1500:]}")
    assert "VALIDATE-ONLY" in proc.stdout
    assert "kets temporal    : True" in proc.stdout


def test_validate_only_exits_before_training():
    # It must validate and STOP. If it ever started training, every
    # preflight would kick off an 11-hour run.
    import os
    import subprocess
    import sys as _sys
    proc = subprocess.run(
        [_sys.executable, str(_REPO / "experiments" / "pilot_skip_comparison.py"),
         "--rounds", "500", "--seeds", "1", "--validate-only"],
        capture_output=True, text=True, cwd=str(_REPO), timeout=300,
        env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert proc.returncode == 0
    assert "VALIDATE-ONLY" in proc.stdout
    # No training banner, no results written.
    assert "late acc" not in proc.stdout


def test_validate_only_still_rejects_a_bad_command():
    # A validator that passes everything is worthless.
    import os
    import subprocess
    import sys as _sys
    proc = subprocess.run(
        [_sys.executable, str(_REPO / "experiments" / "pilot_skip_comparison.py"),
         "--attack-types", "not_an_attack", "--byzantine-fraction", "0.2",
         "--validate-only"],
        capture_output=True, text=True, cwd=str(_REPO), timeout=300,
        env={**os.environ, "PYTHONPATH": str(_REPO)})
    assert proc.returncode != 0
    assert "unknown" in (proc.stdout + proc.stderr).lower()


def test_skip_completed_is_set_so_the_run_is_resumable():
    # 11 hours. An interrupted run must not start from zero.
    assert "--skip-completed" in M.build_command([1])


# ------------------------------------------------------------------
# The cost figures must be the measured ones.
# ------------------------------------------------------------------

def test_the_per_cell_time_is_the_measured_median():
    # 67.5 min, the median over the 115 long500 cells on disk. If someone
    # replaces it with a guess, the 11.2 h estimate stops being evidence.
    assert M.MEDIAN_CELL_MINUTES == pytest.approx(67.5)
    assert 10 * M.MEDIAN_CELL_MINUTES / 60 == pytest.approx(11.25, abs=0.1)


# ------------------------------------------------------------------
# It must run, and pass, on the real tree.
# ------------------------------------------------------------------

def test_the_preflight_passes_on_the_real_tree():
    assert M.main() == 0


def test_the_preflight_can_fail(monkeypatch):
    # A check that cannot fail proves nothing. Point it at a filter set
    # that matches no cells and confirm it refuses.
    import sys
    sys.path.insert(0, str(_REPO / "experiments"))
    import verify_claims as VC
    monkeypatch.setattr(M, "TARGET",
                        dict(VC.RUNG1B_B, atk="no_such_attack"))
    assert M.main() == 1


def test_it_refuses_when_the_instrument_is_unreachable(monkeypatch):
    # If the CLI flag were removed, the preflight must not cheerfully
    # print a command that silently records nothing.
    import builtins
    real_open = builtins.open

    def fake_open(path, *a, **k):
        if str(path).endswith("pilot_skip_comparison.py"):
            from io import StringIO
            return StringIO("no flag here")
        return real_open(path, *a, **k)

    monkeypatch.setattr(builtins, "open", fake_open)
    assert M.main() == 1
