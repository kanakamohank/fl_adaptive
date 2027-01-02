"""The fast suite may only record a green state it can stand behind.

WHY THIS FILE EXISTS. On 2027-01-02 the suite gate was changed so a fast
run (slow integration tests excluded) may record a green state. The first
version guarded that with `git diff HEAD -- <paths>`, and an adversarial
reviewer broke it three ways the same day:

  1. `git diff HEAD` cannot see a COMMITTED change, so edit a slow test,
     commit, run the fast suite -> green recorded, no slow test ran.
  2. `git diff` never sees UNTRACKED paths, so a new results cell -- the
     exact case the gate exists for -- read as "results/ unchanged".
  3. A typo in a pathspec exits 0, so a misspelled entry was a permanent
     silent no-op rather than an error.

The guard now compares CONTENT hashes against the recorded green
(`slow_src_key`) and uses the gate's own `data_key` for results/. Each
test below is one of those three holes, plus the fail-safe behaviour.
"""

import hashlib
import json
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import suite_gate as SG  # noqa: E402


# ------------------------------------------------------------- the table

def test_every_slow_marked_test_file_is_in_the_dependency_table():
    """A slow file absent from SLOW_DEPS would never be promoted.

    Detected by pytest COLLECTION, not by grepping for "pytest.mark.slow":
    the first version of this test grepped, and matched its own prose,
    reporting this file as a slow test.
    """
    import subprocess
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "src/tests", "-m", "slow",
         "--collect-only", "-q", "--no-header",
         "--ignore=src/tests/test_phase5_scalability.py"],
        cwd=str(_REPO), capture_output=True, text=True,
        env={"PYTHONPATH": str(_REPO), "PATH": "/usr/bin:/bin"})
    marked = {line.split("::")[0] for line in out.stdout.splitlines()
              if "::" in line and line.startswith("src/tests/")}
    assert marked, "collected no slow tests at all: %s" % out.stdout[-500:]
    missing = marked - set(SG.SLOW_DEPS)
    assert not missing, "slow test files with no dependency entry: %s" % missing


def test_every_listed_dependency_exists_on_disk():
    """A typo must be caught here, not become a permanent silent no-op."""
    bad = []
    for test, deps in SG.SLOW_DEPS.items():
        for rel in [test] + deps:
            if not (_REPO / rel).is_file():
                bad.append(rel)
    assert not bad, "SLOW_DEPS names files that do not exist: %s" % bad


def test_a_missing_dependency_hashes_as_MISSING_not_skipped(monkeypatch):
    """Hole 3: a typo'd path must read as a permanent mismatch."""
    monkeypatch.setitem(SG.SLOW_DEPS, "src/tests/test_made_up.py",
                        ["experiments/does_not_exist.py"])
    key = SG.slow_src_key()
    assert key["experiments/does_not_exist.py"] == "MISSING"
    assert key["src/tests/test_made_up.py"] == "MISSING"


def test_the_table_covers_the_modules_each_slow_test_imports():
    """Dependency-completeness, not just name-completeness.

    A reviewer found the first version complete by NAME but missing 16
    transitively reachable modules. This checks the direct imports of each
    slow test and of its listed experiments modules -- and it found a real
    gap when first run: test_signal_ceiling reaches power_analysis via
    verify_detector_cohort.
    """
    import re
    for test, deps in SG.SLOW_DEPS.items():
        listed = set(deps) | {test}
        sources = [test] + [d for d in deps if d.startswith("experiments/")]
        for src in sources:
            txt = (_REPO / src).read_text()
            for mod in re.findall(r"^\s*import (\w+)(?: as \w+)?$",
                                  txt, re.M):
                cand = "experiments/%s.py" % mod
                if (_REPO / cand).is_file():
                    assert cand in listed, (
                        "%s reaches %s via %s but it is not listed"
                        % (test, cand, src))


# ------------------------------------------------------- content hashing

def test_slow_src_key_is_content_not_git_state():
    """Hole 1: a committed change must still be visible.

    The hash is of file BYTES, so whether the change is committed, staged
    or only in the working tree is irrelevant -- which is the whole point.
    """
    key = SG.slow_src_key()
    rel = "experiments/verify_accumulation.py"
    expect = hashlib.sha256((_REPO / rel).read_bytes()).hexdigest()
    assert key[rel] == expect


def test_changed_slow_files_promotes_exactly_the_affected_tests():
    old = {"slow_src": SG.slow_src_key()}
    cur = {"slow_src": dict(old["slow_src"])}
    cur["slow_src"]["experiments/verify_accumulation.py"] = "different"
    got = SG.changed_slow_files(old, cur)
    assert got == ["src/tests/test_accumulation.py"]


def test_a_shared_dependency_promotes_every_test_that_reads_it():
    """power_analysis is reached by several slow tests; all must run."""
    old = {"slow_src": SG.slow_src_key()}
    cur = {"slow_src": dict(old["slow_src"])}
    cur["slow_src"]["experiments/power_analysis.py"] = "different"
    got = SG.changed_slow_files(old, cur)
    assert len(got) >= 3
    assert "src/tests/test_accumulation.py" in got
    assert "src/tests/test_dose_intervals.py" in got
    assert "src/tests/test_arm_contrast_anchors.py" in got


def test_no_change_promotes_nothing():
    key = SG.slow_src_key()
    assert SG.changed_slow_files({"slow_src": key}, {"slow_src": key}) == []


def test_a_state_without_slow_hashes_forces_everything():
    """Fail safe: an OLD state file must not be read as 'nothing changed'."""
    assert SG.changed_slow_files({}, {"slow_src": {}}) is None
    assert SG.changed_slow_files(None, {"slow_src": {}}) is None


def test_a_dependency_that_disappears_is_a_change():
    old = {"slow_src": {"experiments/power_analysis.py": "abc"}}
    cur = {"slow_src": {}}
    assert SG.changed_slow_files(old, cur) != []


# ------------------------------------------------------------- data_key

def test_data_key_counts_untracked_results_files(tmp_path, monkeypatch):
    """Hole 2: a NEW results cell is the case the gate exists for.

    data_key stats every file the result globs match on disk, so an
    untracked -- or gitignored -- cell moves the key. `git diff` would not
    have seen it.
    """
    monkeypatch.setattr(SG, "_ROOT", str(tmp_path))
    d = tmp_path / "results" / "newcell" / "r1"
    d.mkdir(parents=True)
    before, n_before = SG.data_key()
    (d / "pipeline_results.json").write_text("{}")
    after, n_after = SG.data_key()
    assert n_after == n_before + 1
    assert after != before


def test_data_key_is_none_when_a_results_file_vanishes_mid_scan(monkeypatch):
    """Failure path: unreadable state must never read as 'unchanged'."""
    monkeypatch.setattr(SG.os, "stat", lambda *a, **k: (_ for _ in ()).throw(
        OSError("gone")))
    key, n = SG.data_key()
    assert key is None and n == 0


# --------------------------------------------------------------- the CLI

def _plan(tmp_path, monkeypatch, old_state, cur):
    """Run --slow-plan against a synthetic state, return its stdout lines."""
    monkeypatch.setattr(SG, "STATE", str(tmp_path / "state.json"))
    if old_state is not None:
        (tmp_path / "state.json").write_text(json.dumps(old_state))
    monkeypatch.setattr(SG, "current", lambda: cur)
    monkeypatch.setattr(sys, "argv", ["suite_gate.py", "--slow-plan"])
    import io
    import contextlib
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = SG.main()
    assert rc == 0, "--slow-plan always exits 0; the caller reads line 1"
    return buf.getvalue().splitlines()


def _cur(data="d1", slow=None, src="s1"):
    return {"source": src, "data": data, "result_files": 1,
            "env": "e", "slow_src": slow if slow is not None else {"a": "1"}}


def test_plan_says_NONE_when_nothing_the_slow_tests_read_has_moved(
        tmp_path, monkeypatch):
    cur = _cur()
    old = dict(cur)
    assert _plan(tmp_path, monkeypatch, old, cur)[0] == "NONE"


def test_plan_says_ALL_when_the_results_tree_moved(tmp_path, monkeypatch):
    cur = _cur(data="d2")
    old = _cur(data="d1")
    out = _plan(tmp_path, monkeypatch, old, cur)
    assert out[0] == "ALL"
    assert "results tree moved" in out[1]


def test_plan_says_ALL_with_no_recorded_state(tmp_path, monkeypatch):
    assert _plan(tmp_path, monkeypatch, None, _cur())[0] == "ALL"


def test_plan_says_ALL_when_the_state_predates_slow_hashes(
        tmp_path, monkeypatch):
    old = {"source": "s1", "data": "d1", "result_files": 1, "env": "e"}
    assert _plan(tmp_path, monkeypatch, old, _cur())[0] == "ALL"


def test_plan_says_ALL_when_the_repository_state_is_unreadable(
        tmp_path, monkeypatch):
    cur = _cur()
    cur["data"] = None
    assert _plan(tmp_path, monkeypatch, _cur(), cur)[0] == "ALL"


def test_plan_says_SOME_and_names_the_files(tmp_path, monkeypatch):
    real = SG.slow_src_key()
    old = _cur(slow=real)
    moved = dict(real)
    moved["experiments/verify_signal_ceiling.py"] = "different"
    out = _plan(tmp_path, monkeypatch, old, _cur(slow=moved))
    assert out[0] == "SOME"
    assert out[1:] == ["src/tests/test_signal_ceiling.py"]


# ------------------------------------------------------------ the script

def test_run_suite_no_longer_asks_git_for_the_slow_guard():
    """The regression this whole file is about."""
    sh = (_REPO / "experiments" / "run_suite.sh").read_text()
    assert "slow_changed" not in sh, "the git-based guard must be gone"
    assert "--slow-plan" in sh, "the script must ask the gate"


def test_run_suite_counts_errors_in_the_targeted_slow_run():
    """'1 passed, 1 error' parsed to zero failures and recorded green."""
    sh = (_REPO / "experiments" / "run_suite.sh").read_text()
    assert 'E2=' in sh
    assert '"${E2:-0}" -gt 0' in sh


def test_run_suite_refuses_a_targeted_run_that_passed_no_slow_test():
    """A skipif hiding every slow test is not coverage."""
    sh = (_REPO / "experiments" / "run_suite.sh").read_text()
    assert 'P2=' in sh
    assert '"${P2:-0}" -eq 0' in sh
    assert '-m slow' in sh, "select ONLY slow tests so 0-passed is visible"


def test_run_suite_rechecks_the_gate_after_pytest():
    """A results file landing mid-run must not be recorded over."""
    sh = (_REPO / "experiments" / "run_suite.sh").read_text()
    assert "RECHECK" in sh


def test_an_unrecognised_plan_word_runs_everything():
    """Fail safe: only NONE and SOME may take the cheap path."""
    sh = (_REPO / "experiments" / "run_suite.sh").read_text()
    i = sh.index("case \"$PLAN_HEAD\" in")
    j = sh.index("esac", i)
    tail = sh[i:j].split("*)")[-1]
    assert "RUN_SLOW=1" in tail, "the default branch must run everything"


def test_promoting_most_of_the_slow_set_falls_back_to_one_full_pass():
    """Measured: 5 of 7 promoted cost 8m55s against 452 s for --all.

    The targeted pass re-runs each promoted file WHOLE, duplicating the
    fast tests the first pass just ran, so past about half the set two
    passes are more expensive than one.
    """
    sh = (_REPO / "experiments" / "run_suite.sh").read_text()
    assert '"${#EXTRA_SLOW[@]}" -ge 4' in sh
    i = sh.index('"${#EXTRA_SLOW[@]}" -ge 4')
    block = sh[i:i + 400]
    assert "RUN_SLOW=1" in block and "EXTRA_SLOW=()" in block
