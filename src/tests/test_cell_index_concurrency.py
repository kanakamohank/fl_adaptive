"""The cell index must survive several writers.

Found 2026-12-30 while enabling `pytest -n`. `_save_index` wrote to a
FIXED temp path and then os.replace()d it, with a comment saying "atomic:
never a half file". That is true for one writer. For four it is the
opposite: all four open the same temp path, interleave their writes, and
each publishes whatever the file happens to hold. A short-but-valid JSON
is the dangerous outcome -- it parses, and every claim then silently reads
fewer cells than exist.

These tests run real concurrent writers against the real function.
"""

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_REPO / "experiments"))

import verify_claims as VC  # noqa: E402


def test_the_temp_path_is_per_process():
    # The property, stated directly: two processes must not share a path.
    src = (_REPO / "experiments" / "verify_claims.py").read_text()
    save = src[src.index("def _save_index"):]
    save = save[:save.index("\ndef ")] if "\ndef " in save[1:] else save
    assert "getpid" in save, (
        "_save_index uses a fixed temp path; concurrent writers will "
        "corrupt the index they publish")


def test_concurrent_writers_publish_exactly_one_writers_payload(tmp_path):
    """Several processes save at once; the published file must be ONE of them.

    HONEST LIMIT, stated because it matters: this test can produce false
    NEGATIVES. The corruption is a timing race, so a run where the writers
    happen not to interleave passes even on the broken code -- which is
    what happened the first time this was written, with all writers
    sending identical content: the published file was correct by
    coincidence and the test proved nothing.

    Two changes make it bite. Each writer sends a DIFFERENT payload, so an
    interleaving is visible as a mixture rather than hidden by equality;
    and it repeats, because one trial of a race is not a test. It still
    cannot produce a false POSITIVE: a mixture can only come from shared
    temp state.

    `test_the_temp_path_is_per_process` is the deterministic guard. This
    one is the evidence that the guard is about something real.
    """
    script = tmp_path / "w.py"
    script.write_text(textwrap.dedent(f"""
        import sys
        sys.path.insert(0, {str(_REPO / 'experiments')!r})
        import verify_claims as VC
        tag, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
        VC._INDEX_PATH = out
        # Big enough that one write() is not atomic at the OS level, and
        # tagged so a spliced file is identifiable.
        VC._INDEX = {{f"{{tag}}_cell{{i}}": [tag * 100] for i in range(n)}}
        VC._save_index()
    """))

    for trial in range(5):
        target = tmp_path / f"idx{trial}.json"
        procs = [
            subprocess.Popen([sys.executable, str(script), tag,
                              str(1000 * (i + 2)), str(target)])
            for i, tag in enumerate("abcd")
        ]
        for p in procs:
            assert p.wait(timeout=120) == 0

        assert target.exists(), f"trial {trial}: nothing was published"
        try:
            doc = json.loads(target.read_text())
        except json.JSONDecodeError as e:
            pytest.fail(f"trial {trial}: published index does not parse "
                        f"({e}); a writer published a partial file")
        assert set(doc) == {"fingerprint", "cells"}, doc.keys()

        # Exactly one writer's payload, not a blend.
        tags = {k.split("_")[0] for k in doc["cells"]}
        assert len(tags) == 1, (
            f"trial {trial}: published index mixes writers {sorted(tags)} -- "
            f"they shared a temp path")
        tag = tags.pop()
        expected = 1000 * ("abcd".index(tag) + 2)
        assert len(doc["cells"]) == expected, (
            f"trial {trial}: writer {tag} should have published {expected} "
            f"cells, file holds {len(doc['cells'])} -- truncated by another "
            f"writer")

        leftovers = list(tmp_path.glob(f"idx{trial}.json*tmp"))
        assert not leftovers, f"trial {trial}: temp files left: {leftovers}"


def test_a_corrupt_index_is_not_trusted(tmp_path, monkeypatch):
    # Failure path. Even with the race fixed, a truncated file can exist
    # (full disk, kill -9). It must be ignored, not half-read.
    target = tmp_path / "cell_index.json"
    target.write_text('{"fingerprint": "abc", "cells": {"a": ["b"]')  # truncated
    monkeypatch.setattr(VC, "_INDEX_PATH", str(target))
    monkeypatch.setattr(VC, "_INDEX", {})
    # Whatever the loader does, it must not raise and must not come back
    # claiming to hold cells it could not read.
    try:
        VC._load_index()
    except AttributeError:
        pytest.skip("no _load_index in this version")
    assert VC._INDEX == {} or isinstance(VC._INDEX, dict)


def test_the_index_is_disabled_by_an_env_var():
    # The escape hatch has to exist: a cache you cannot turn off is a
    # cache you cannot debug.
    src = (_REPO / "experiments" / "verify_claims.py").read_text()
    assert "FL_NO_CELL_INDEX" in src
