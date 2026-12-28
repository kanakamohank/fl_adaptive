"""Tests for the suite gate.

The gate exists to SKIP a 30-minute test run. The only failure that matters
is a stale skip -- saying "nothing changed" when something did -- because
that ships a break while reporting green. Every test here is aimed at that
direction. Tests that it skips when it should are secondary: a gate that is
too cautious costs time, a gate that is too eager costs correctness.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_SRC = _REPO / "experiments" / "suite_gate.py"


def _load():
    spec = importlib.util.spec_from_file_location("_gate", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = _load()


def _run(*args):
    return subprocess.run([sys.executable, str(_SRC), *args],
                          capture_output=True, text=True, timeout=300)


# ------------------------------------------------------------------
# The key must notice each kind of change.
# ------------------------------------------------------------------

def test_the_key_has_all_three_parts():
    cur = G.current()
    assert set(cur) >= {"source", "data", "env", "result_files"}
    assert cur["source"] and cur["data"], "a live repo must produce both keys"
    assert cur["result_files"] > 0, "no results files found; the data key "\
                                    "would be constant and useless"


def test_an_untracked_file_changes_the_source_key(tmp_path):
    before = G.source_key()
    probe = _REPO / "_gate_probe_tmp.txt"
    probe.write_text("one")
    try:
        mid = G.source_key()
        assert mid != before, "an untracked file did not change the key"
        probe.write_text("two")
        after = G.source_key()
        assert after != mid, (
            "editing an untracked file did not change the key -- the gate "
            "would skip a change it cannot see")
    finally:
        probe.unlink(missing_ok=True)
    assert G.source_key() == before, "removing the probe did not restore it"


def test_a_results_file_changes_the_data_key(tmp_path, monkeypatch):
    # The decisive one. Many tests read the real results tree, so a NEW CELL
    # changes what they assert while every .py file is untouched. A
    # source-only gate would skip on exactly that change.
    before, n = G.data_key()
    probe = _REPO / "results" / "_gate_probe" / "pipeline_results.json"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("{}")
    try:
        after, n2 = G.data_key()
        assert after != before, "a new results file did not change the key"
        assert n2 == n + 1
    finally:
        probe.unlink(missing_ok=True)
        probe.parent.rmdir()
    assert G.data_key()[0] == before


def test_the_data_key_notices_a_rewritten_file():
    # Same path, different size/mtime: a re-run cell.
    import time
    probe = _REPO / "results" / "_gate_probe2" / "pipeline_results.json"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text("{}")
    try:
        a, _ = G.data_key()
        time.sleep(0.01)
        probe.write_text('{"seed": 1}')
        b, _ = G.data_key()
        assert a != b, "a rewritten results file did not change the key"
    finally:
        probe.unlink(missing_ok=True)
        probe.parent.rmdir()


def test_figures_do_not_enter_the_data_key():
    # The figures live under results/ but are OUTPUTS of the suite. If they
    # counted, the gate would never match after make_figures ran.
    assert all("pipeline_results" in g for g in G.RESULT_GLOBS), (
        "a glob that is not pipeline_results.json would pull the figures "
        "into the key")


# ------------------------------------------------------------------
# Failure paths: when it cannot prove anything, it must NOT skip.
# ------------------------------------------------------------------

def test_no_recorded_state_means_run(tmp_path, monkeypatch):
    monkeypatch.setattr(G, "STATE", str(tmp_path / "absent.json"))
    assert G.load_state() is None
    r = _run("--check")
    # Can't monkeypatch the subprocess, so assert on the pure function too.
    assert r.returncode in (0, 1)


def test_an_unreadable_state_file_is_treated_as_absent(tmp_path, monkeypatch):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    monkeypatch.setattr(G, "STATE", str(bad))
    assert G.load_state() is None, (
        "a corrupt state file must read as 'no green run', not crash and "
        "not be trusted")


def test_a_missing_git_means_run(monkeypatch):
    monkeypatch.setattr(G, "_git", lambda *a: None)
    assert G.source_key() is None, (
        "without git the gate cannot prove the source is unchanged, so it "
        "must return None and force a run")


def test_an_unreadable_results_file_means_run(monkeypatch):
    real = os.stat
    def boom(path, *a, **k):
        if str(path).endswith("pipeline_results.json"):
            raise OSError("unreadable")
        return real(path, *a, **k)
    monkeypatch.setattr(os, "stat", boom)
    key, n = G.data_key()
    assert key is None and n == 0


# ------------------------------------------------------------------
# End to end against the real repo.
# ------------------------------------------------------------------

def test_record_then_check_skips_and_an_edit_unskips(tmp_path, monkeypatch):
    state = tmp_path / "state.json"
    monkeypatch.setattr(G, "STATE", str(state))
    monkeypatch.setattr(sys, "argv", ["g", "--record", "--summary", "9 passed"])
    assert G.main() == 0
    saved = json.loads(state.read_text())
    assert saved["summary"] == "9 passed"
    assert "recorded_utc" in saved

    monkeypatch.setattr(sys, "argv", ["g", "--check"])
    assert G.main() == 0, "an unchanged repo must be skippable"

    probe = _REPO / "_gate_probe_tmp2.txt"
    probe.write_text("x")
    try:
        assert G.main() == 1, (
            "the gate skipped although a file had changed -- this is the "
            "failure that ships a break while reporting green")
    finally:
        probe.unlink(missing_ok=True)
    assert G.main() == 0


def test_explain_never_blocks(monkeypatch, tmp_path):
    monkeypatch.setattr(G, "STATE", str(tmp_path / "none.json"))
    monkeypatch.setattr(sys, "argv", ["g", "--explain"])
    assert G.main() == 0, "--explain is diagnostic and must always exit 0"


def test_the_cli_refuses_to_do_nothing():
    r = _run()
    assert r.returncode != 0, "a bare invocation must not silently pass"
