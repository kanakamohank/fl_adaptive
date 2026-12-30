"""The run must record WHICH CODE produced it.

Until 2026-12-30 a run recorded its host and library versions and nothing
about the code. When the z = 1 repair arm split into two groups of seeds
that disagreed, "which commit produced these cells?" could not be
answered from the artefacts: the only way to date a cell was to inspect
which keys its scheduling_history rows carried, and by that fingerprint
the published arm turned out to be mixed across three code generations.

These tests exist so that can never recur, and so the probe can never
take a run down with it.
"""

import inspect
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))

from src.tavs_v2.end_to_end_pipeline import _code_version, _provenance  # noqa: E402


def test_provenance_records_the_commit():
    p = _provenance()
    assert "git_sha" in p, (
        "a run that does not record its commit cannot be traced to the "
        "code that produced it -- the defect this test exists for")
    assert "git_dirty" in p, (
        "a sha without a dirty flag implies a clean checkout, which is "
        "the common case to be WRONG about while developing")


def test_the_sha_is_the_real_head():
    real = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO,
                          capture_output=True, text=True, timeout=30)
    if real.returncode != 0:
        pytest.skip("no git repository here")
    assert _code_version()["git_sha"] == real.stdout.strip()


def test_the_dirty_flag_matches_git():
    real = subprocess.run(["git", "status", "--porcelain", "-uall"],
                          cwd=_REPO, capture_output=True, text=True,
                          timeout=60)
    if real.returncode != 0:
        pytest.skip("no git repository here")
    assert _code_version()["git_dirty"] is bool(real.stdout.strip())


def test_an_untracked_file_makes_the_run_dirty(tmp_path):
    # A new module the run imported is a code difference the sha does not
    # capture, so -uall is deliberate.
    probe = _REPO / "_prov_probe_tmp.py"
    before = _code_version()["git_dirty"]
    probe.write_text("# probe\n")
    try:
        assert _code_version()["git_dirty"] is True
    finally:
        probe.unlink(missing_ok=True)
    assert _code_version()["git_dirty"] is before


# ------------------------------------------------------------------
# Failure paths. A provenance probe must never take down a 67-minute run.
# ------------------------------------------------------------------

def test_a_missing_git_is_recorded_not_raised(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(subprocess, "run", boom)
    out = _code_version()
    assert str(out["git_sha"]).startswith("unavailable")
    assert out["git_dirty"] == "unknown"


def test_a_hanging_git_is_recorded_not_raised(monkeypatch):
    def slow(*a, **k):
        raise subprocess.TimeoutExpired(cmd="git", timeout=5)
    monkeypatch.setattr(subprocess, "run", slow)
    out = _code_version()
    assert str(out["git_sha"]).startswith("unavailable: TimeoutExpired")


def test_a_non_repository_is_recorded_not_raised(monkeypatch):
    class R:
        returncode, stdout, stderr = 128, "", "not a git repository"
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: R())
    out = _code_version()
    assert out["git_sha"] == "unavailable: rc=128"
    assert out["git_dirty"] == "unknown"


def test_the_probe_is_bounded_in_time():
    # On a network filesystem git can block. Every call must carry a
    # timeout, or the probe can hang a run indefinitely.
    src = (_REPO / "src" / "tavs_v2" / "end_to_end_pipeline.py").read_text()
    body = src[src.index("def _code_version"):src.index("def _code_version") + 2600]
    assert "timeout=" in body, "the git probe must be time-bounded"


def test_provenance_still_carries_what_it_always_did():
    # The new fields must be additive: existing cells are read by
    # analyse_long500's homogeneity check, which looks these up.
    p = _provenance()
    for k in ("hostname", "platform", "python", "torch", "numpy"):
        assert k in p, f"provenance lost {k}"


def test_the_record_survives_json():
    import json
    assert json.loads(json.dumps(_provenance()))["git_sha"] == \
        _code_version()["git_sha"]


# ------------------------------------------------------------------
# git_dirty is True by construction; git_dirty_code is the useful one.
# ------------------------------------------------------------------

def test_git_dirty_code_excludes_the_results_tree():
    """MEASURED 2026-12-30: probe E recorded git_dirty=True when its only
    uncommitted content was its own output under results/.

    A run writes into results/ while it runs, so the whole-tree flag is
    True for every run that reaches the provenance probe. A field that is
    always True answers nothing -- and `git_dirty` was added that same
    morning precisely to answer "is this run the commit it names?".
    """
    import importlib
    mod = importlib.import_module("src.tavs_v2.end_to_end_pipeline")
    src = inspect.getsource(mod._code_version)
    assert '":!results"' in src, (
        "git_dirty_code must exclude results/, or it repeats the defect")
    assert '"git_dirty_code"' in src


def test_both_dirtiness_fields_are_recorded():
    import importlib
    mod = importlib.import_module("src.tavs_v2.end_to_end_pipeline")
    out = mod._code_version()
    assert "git_dirty" in out and "git_dirty_code" in out, sorted(out)
    # In this repo, with results/ present, the two can legitimately
    # disagree -- that disagreement is the whole point of the pair.
    for k in ("git_dirty", "git_dirty_code"):
        assert out[k] in (True, False, "unknown"), (k, out[k])


def test_a_failure_still_records_both_fields():
    """Failure path: no git, or a timeout. Neither field may go missing,
    because a missing field reads as 'clean' to anything using .get()."""
    import importlib
    mod = importlib.import_module("src.tavs_v2.end_to_end_pipeline")
    src = inspect.getsource(mod._code_version)
    tail = src[src.index("except Exception"):]
    assert 'setdefault("git_dirty"' in tail
    assert 'setdefault("git_dirty_code"' in tail, (
        "the except branch must default git_dirty_code too, or a git "
        "failure silently reads as a clean tree")
