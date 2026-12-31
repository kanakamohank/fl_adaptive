"""Tests for verify_claims' cell index.

The index makes `load` parse ~10 files instead of 135. The only failure
that matters is it returning a DIFFERENT set of cells from the unindexed
code, because every published number is computed from whatever `load`
returns -- a wrong selection would move numbers silently while every test
about those numbers still passed.

This repo has added a filter field four times (`atk`, `refall`, `kets`,
`z`), and each time the field was missing somewhere it mattered. A cached
key written before such a field existed is the same bug with a longer
fuse, so the fingerprint test below is the important one.
"""

import importlib
import json
import os
import sys
import time
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "experiments"))

import verify_claims as VC  # noqa: E402


def _seeds(docs):
    return sorted((d.get("config", {}) or {}).get("seed") for d in docs)


def _filters():
    """Every published filter, plus the KeTS/dose/refall variants."""
    out = []
    for name in dir(VC):
        v = getattr(VC, name)
        if name.startswith("RUNG") and isinstance(v, dict):
            out.append((name, v))
        elif name == "CAMPAIGN_ARMS":
            for i, a in enumerate(v):
                if isinstance(a, dict):
                    out.append((f"{name}[{i}]", a))
                elif isinstance(a, (list, tuple)):
                    for j, b in enumerate(a):
                        if isinstance(b, dict):
                            out.append((f"{name}[{i}][{j}]", b))
    out += [("kets z1", dict(VC.RUNG1B_B, kets=True)),
            ("kets z10", dict(VC.RUNG1B_B, kets=True, z=10.0)),
            ("refall z10", dict(VC.RUNG1B_B, kets=True, z=10.0, refall=True))]
    return out


# ------------------------------------------------------------------
# THE test: indexed and unindexed must agree, over the whole tree.
# ------------------------------------------------------------------

@pytest.mark.slow   # 282 CPU-s: a FULL parse of every result file,
                    # which is the point -- it proves the index agrees
                    # with the thing it replaces. See pytest.ini.
def test_the_index_selects_exactly_the_same_cells_as_a_full_parse():
    fl = _filters()
    assert len(fl) >= 5, "no filters discovered; this test would prove nothing"
    os.environ["FL_NO_CELL_INDEX"] = "1"
    try:
        ref = {n: _seeds(VC.load(**f)) for n, f in fl}
    finally:
        os.environ.pop("FL_NO_CELL_INDEX", None)
    VC._INDEX = None
    got = {n: _seeds(VC.load(**f)) for n, f in fl}      # builds the index
    VC._INDEX = None
    again = {n: _seeds(VC.load(**f)) for n, f in fl}    # reads it back
    for n, _ in fl:
        assert ref[n] == got[n], f"{n}: index changed the selection"
        assert ref[n] == again[n], f"{n}: cached index changed the selection"


def test_the_index_actually_avoids_parsing_everything():
    # If it quietly stopped caching, every number would still be right and
    # the 14x would be gone with nobody noticing.
    import glob
    total = len(glob.glob(VC.GLOB, recursive=True))
    VC._INDEX = None
    VC.load(**VC.RUNG1B_B)                              # warm
    VC._INDEX = None
    real, calls = json.load, [0]
    def counting(f, *a, **k):
        calls[0] += 1
        return real(f, *a, **k)
    json.load = counting
    try:
        docs = VC.load(**VC.RUNG1B_B)
    finally:
        json.load = real
    assert calls[0] <= len(docs) + 2, (
        f"parsed {calls[0]} files to return {len(docs)} cells; the index is "
        f"not being used")
    assert total > calls[0] * 2, (
        f"the tree has {total} files but only {calls[0]} were parsed -- "
        f"check this test is still meaningful")


# ------------------------------------------------------------------
# Invalidation. Each of these, if it failed, returns stale answers.
# ------------------------------------------------------------------

def test_a_changed_cell_key_discards_the_whole_index():
    # THE important one. Adding a filter field has happened four times. A
    # key cached before the field existed would make `load` match on an
    # incomplete identity -- exactly how `kets` cells once pooled into a
    # published arm.
    fp_before = VC._fingerprint()
    src = VC.cell_key.__doc__
    original = VC.cell_key
    def patched(doc):
        """different source -> different fingerprint"""
        return original(doc)
    VC.cell_key = patched
    try:
        assert VC._fingerprint() != fp_before, (
            "changing cell_key did not change the fingerprint, so a stale "
            "index would survive a new filter field")
        VC._INDEX = None
        assert VC._index() == {}, (
            "a fingerprint mismatch must discard the cached keys")
    finally:
        VC.cell_key = original
        VC._INDEX = None
    assert VC._fingerprint() == fp_before
    assert src is not None


def test_a_rewritten_cell_is_re_read():
    probe = _REPO / "results" / "long500" / "_idx_probe" / "pipeline_results.json"
    probe.parent.mkdir(parents=True, exist_ok=True)
    good = {"config": {"seed": 999, "tavs_config": {
        "verification_policy": "backoff", "theta_low": 0.0},
        "byzantine_fraction": 0.0, "attack_intensities": [1.0]}}
    probe.write_text(json.dumps(good))
    try:
        VC._INDEX = None
        n1 = len(VC.load(policy="backoff", byz=0.0))
        time.sleep(0.01)
        # Same path, different content: a re-run cell.
        good["config"]["byzantine_fraction"] = 0.2
        probe.write_text(json.dumps(good))
        VC._INDEX = None
        n2 = len(VC.load(policy="backoff", byz=0.0))
        assert n2 == n1 - 1, (
            "a rewritten cell kept its old cached key, so `load` matched it "
            "on settings it no longer has")
    finally:
        probe.unlink(missing_ok=True)
        probe.parent.rmdir()
        VC._INDEX = None


def test_a_new_cell_is_picked_up_without_clearing_anything():
    VC._INDEX = None
    before = len(VC.load(policy="backoff", byz=0.0))
    probe = _REPO / "results" / "long500" / "_idx_probe2" / "pipeline_results.json"
    probe.parent.mkdir(parents=True, exist_ok=True)
    probe.write_text(json.dumps({"config": {"seed": 998, "tavs_config": {
        "verification_policy": "backoff", "theta_low": 0.0},
        "byzantine_fraction": 0.0, "attack_intensities": [1.0]}}))
    try:
        VC._INDEX = None
        assert len(VC.load(policy="backoff", byz=0.0)) == before + 1
    finally:
        probe.unlink(missing_ok=True)
        probe.parent.rmdir()
        VC._INDEX = None


# ------------------------------------------------------------------
# Failure paths.
# ------------------------------------------------------------------

def test_a_corrupt_index_file_is_ignored_not_fatal(tmp_path, monkeypatch):
    bad = tmp_path / "cell_index.json"
    bad.write_text("{not json")
    monkeypatch.setattr(VC, "_INDEX_PATH", str(bad))
    VC._INDEX = None
    assert VC._index() == {}
    VC._INDEX = None
    assert len(VC.load(**VC.RUNG1B_B)) == 10, (
        "a corrupt index must fall back to a full parse, not break load")
    VC._INDEX = None


def test_an_index_without_a_fingerprint_is_discarded(tmp_path, monkeypatch):
    bad = tmp_path / "cell_index.json"
    bad.write_text(json.dumps({"cells": {"/x": {"size": 1, "mtime_ns": 1,
                                                "key": {}}}}))
    monkeypatch.setattr(VC, "_INDEX_PATH", str(bad))
    VC._INDEX = None
    assert VC._index() == {}
    VC._INDEX = None


def test_the_bypass_switch_works(monkeypatch):
    monkeypatch.setenv("FL_NO_CELL_INDEX", "1")
    VC._INDEX = None
    assert _seeds(VC.load(**VC.RUNG1B_B)) == sorted(range(1, 11))
    VC._INDEX = None


def test_the_index_is_not_committed():
    # 1,073 cached keys would churn on every run and leak absolute paths.
    gi = (_REPO / ".gitignore").read_text()
    assert ".cache" in gi, ".cache/ must be gitignored"
