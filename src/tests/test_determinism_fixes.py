"""The two determinism gaps found on 2026-12-30.

A one-cell re-run moved detector AUC by 0.0718 -- larger than any effect
this project measures -- while the config recorded `deterministic: True`.
Two gaps explained how a run could believe it was reproducible and not be:

  1. os.environ["PYTHONHASHSEED"] assigned INSIDE the process is a no-op.
     CPython reads it once at interpreter start-up.
  2. torch.use_deterministic_algorithms(True, warn_only=True) PERMITS a
     non-deterministic op to run after logging a warning.

These tests pin both fixes and, more importantly, pin that a run RECORDS
whether it actually achieved determinism.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
_RUNNER = _REPO / "experiments" / "pilot_skip_comparison.py"
_PIPE = _REPO / "src" / "tavs_v2" / "end_to_end_pipeline.py"


# ------------------------------------------------------------------
# Gap 1: PYTHONHASHSEED
# ------------------------------------------------------------------

def test_the_in_process_assignment_is_gone():
    src = _PIPE.read_text()
    assert 'os.environ["PYTHONHASHSEED"] = str(self.config.seed)' not in src, (
        "the no-op assignment is back; it changes only what CHILD "
        "processes inherit, never this interpreter's hash salt")


def test_the_launcher_reexecs_when_the_seed_is_unset():
    src = _RUNNER.read_text()
    assert "_reexec_with_hash_seed" in src
    assert "os.execve" in src, (
        "a new interpreter is the only way to change the hash salt")
    assert '_reexec_with_hash_seed()' in src.split('if __name__')[1], (
        "the re-exec must run before main(), or the process it fixes has "
        "already started doing work")


def test_the_reexec_is_guarded_against_looping():
    src = _RUNNER.read_text()
    body = src[src.index("def _reexec_with_hash_seed"):src.index("if __name__")]
    assert 'os.environ.get("PYTHONHASHSEED") is not None' in body
    assert "return" in body, "an unguarded re-exec would fork-bomb"


def test_the_runner_actually_gets_a_stable_hash_seed():
    # End to end: the real runner, with PYTHONHASHSEED absent from the
    # environment, must still report a set value by the time it validates.
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}
    env["PYTHONPATH"] = str(_REPO)
    r = subprocess.run(
        [sys.executable, str(_RUNNER), "--arms", "tavs_skip", "--rounds", "1",
         "--seeds", "1", "--validate-only"],
        capture_output=True, text=True, timeout=600, cwd=_REPO, env=env)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    assert "re-executing with PYTHONHASHSEED=0" in r.stdout, (
        "the runner did not re-exec, so its string hashing is randomised")


def test_an_explicit_seed_is_respected_and_no_reexec_happens():
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "7"
    env["PYTHONPATH"] = str(_REPO)
    r = subprocess.run(
        [sys.executable, str(_RUNNER), "--arms", "tavs_skip", "--rounds", "1",
         "--seeds", "1", "--validate-only"],
        capture_output=True, text=True, timeout=600, cwd=_REPO, env=env)
    assert r.returncode == 0, r.stdout[-1000:]
    assert "re-executing" not in r.stdout, (
        "an operator's explicit PYTHONHASHSEED must win")


# ------------------------------------------------------------------
# Gap 2: warn_only
# ------------------------------------------------------------------

def test_strict_mode_exists_and_defaults_off():
    from src.tavs_v2.end_to_end_pipeline import PipelineConfig
    c = PipelineConfig()
    assert hasattr(c, "deterministic_strict")
    assert c.deterministic_strict is False, (
        "strict must default OFF: a missing deterministic kernel raises "
        "mid-run and would kill a 67-minute cell")


def test_warn_only_follows_the_strict_flag():
    # Check the CODE, not the prose: the comment above the call explains
    # what warn_only=True did, so a naive substring ban fails on the
    # explanation rather than on the bug.
    src = _PIPE.read_text()
    code = "\n".join(l for l in src.splitlines()
                     if not l.lstrip().startswith("#"))
    assert "warn_only=not _strict" in code, (
        "warn_only must be driven by the flag, not hardcoded True")
    assert "use_deterministic_algorithms(True, warn_only=True)" not in code, (
        "the hardcoded permissive call is back")


def test_the_cli_exposes_strict_mode():
    src = _RUNNER.read_text()
    assert '"--deterministic-strict"' in src
    assert "deterministic_strict=bool(" in src, (
        "the flag is parsed but never reaches PipelineConfig")


# ------------------------------------------------------------------
# The point of both: a run must RECORD whether it was reproducible.
# ------------------------------------------------------------------

def test_provenance_records_the_hash_seed():
    from src.tavs_v2.end_to_end_pipeline import _provenance
    p = _provenance()
    assert "pythonhashseed" in p, (
        "`deterministic: True` in the config says the flag was asked for, "
        "not that it took effect; the recorded value is the difference")


def test_an_unset_hash_seed_is_recorded_as_unset(monkeypatch):
    from src.tavs_v2.end_to_end_pipeline import _provenance
    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    assert _provenance()["pythonhashseed"] == "unset"


def test_the_recorded_value_is_the_real_one(monkeypatch):
    from src.tavs_v2.end_to_end_pipeline import _provenance
    monkeypatch.setenv("PYTHONHASHSEED", "12345")
    assert _provenance()["pythonhashseed"] == "12345"
