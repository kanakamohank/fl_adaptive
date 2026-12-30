"""docs/REPRODUCIBILITY_REGISTER.md must cover every randomness site.

WHY THIS TEST EXISTS. The same defect -- a decision seeded from Flower's
per-run-random cid -- was found three times in this repo: cohort sampling,
the verification roll (`algo1_tavs_scheduler.py:383`), and the synthetic
detector (`tavs_esp_strategy.py:2167`). Each was found by comparing two
runs, never by reading the code. Reading did not catch any of them.

So the guard is not "read more carefully". It is: a new seeding call
cannot enter `src/` without being written down and classified. This test
fails on an unregistered site and names it.

It is deliberately a LINT, not a semantic check: it cannot tell whether a
row's claim is true. The run-pair in run_overnight.sh does that.
"""

import re
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[2]
_REGISTER = _REPO / "docs" / "REPRODUCIBILITY_REGISTER.md"

# Calls that create or reseed a random stream. A bare torch.randn is NOT
# included: it consumes a stream rather than keying one, and there are
# hundreds. The stream it consumes is covered by whichever site seeded it.
_SEEDING = re.compile(
    r"\b("
    r"manual_seed"
    r"|np\.random\.seed"
    r"|numpy\.random\.seed"
    r"|random\.seed"
    r"|random\.Random"
    r"|default_rng"
    r"|os\.urandom"
    r"|torch\.Generator"
    r")\s*\("
)

# A sha256 is a seeding site only when its digest is turned into a number
# that drives a draw. Matching sha256( alone would flag content hashing
# (the cell index, the suite gate), which is not randomness.
_HASH_SEED = re.compile(r"hashlib\.sha256\(")

_SKIP_DIRS = {"tests", "__pycache__"}


def _source_files():
    for p in sorted((_REPO / "src").rglob("*.py")):
        if any(part in _SKIP_DIRS for part in p.parts):
            continue
        yield p


def _sites():
    """[(relative path, line number, matched text)] for every seeding call."""
    out = []
    for p in _source_files():
        for i, line in enumerate(p.read_text().splitlines(), 1):
            code = line.split("#", 1)[0]
            if not code.strip():
                continue
            m = _SEEDING.search(code) or _HASH_SEED.search(code)
            if m:
                out.append((str(p.relative_to(_REPO)), i, m.group(0)))
    return out


def test_the_register_exists():
    assert _REGISTER.exists(), (
        "docs/REPRODUCIBILITY_REGISTER.md is gone. It is the only record of "
        "which randomness sites are run-invariant.")


def test_every_source_file_with_a_seeding_call_is_named_in_the_register():
    text = _REGISTER.read_text()
    sites = _sites()
    assert sites, "found no seeding calls at all -- the regex is broken"
    missing = sorted({f for f, _, _ in sites if Path(f).name not in text})
    assert not missing, (
        "these files seed randomness but are not named in "
        "docs/REPRODUCIBILITY_REGISTER.md:\n  " + "\n  ".join(missing) +
        "\nAdd a row saying what each is keyed on and whether that key is "
        "the same in two runs of the same config.")


def test_the_register_lists_a_line_number_near_each_decision_path_site():
    # File-level coverage is not enough for the files that decide what the
    # experiment measures: those need the specific line, because one file
    # holds both safe and unsafe sites.
    text = _REGISTER.read_text()
    critical = {"algo1_tavs_scheduler.py", "tavs_esp_strategy.py",
                "tavs_flower_client.py", "algo2_esp_projection.py"}
    unlisted = []
    for f, ln, _ in _sites():
        name = Path(f).name
        if name not in critical:
            continue
        # Accept the exact line or one within 12 lines: a row cites the
        # call, and edits above it shift the number.
        if not any(f"{name}:{ln + d}" in text or f":{ln + d}" in text
                   for d in range(-12, 13)):
            unlisted.append(f"{f}:{ln}")
    assert not unlisted, (
        "decision-path seeding sites with no line cited in the register:\n  "
        + "\n  ".join(unlisted))


def test_the_register_marks_which_sites_are_not_run_invariant():
    # A register that said "yes" everywhere would be decoration. Pin that
    # it still carries the open ones, so closing them is a deliberate edit.
    text = _REGISTER.read_text()
    assert "**no**" in text, (
        "no site is marked not-run-invariant. Either every one was fixed "
        "(then say so and update this test) or the register has been "
        "flattened into something that cannot fail.")
    assert "Open" in text, (
        "the register names no open item; the two attack-path sites were "
        "open as of 2026-12-30")


def test_the_cid_rule_is_stated():
    text = _REGISTER.read_text()
    assert "_stable_id" in text, (
        "the register must state the rule that client-keyed randomness "
        "goes through _stable_id, not the raw cid")


# ------------------------------------------------------------------
# The rule the register states, checked against the code.
# ------------------------------------------------------------------

def test_no_decision_path_hashes_a_raw_cid():
    """The actual defect, as a grep.

    Three sites hashed `str(cid)`. This fails if a fourth appears.
    """
    strat = (_REPO / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    offenders = []
    for i, line in enumerate(strat.splitlines(), 1):
        code = line.split("#", 1)[0]
        if "str(cid)" in code and ("sha256" in code or "seed" in code.lower()):
            offenders.append(f"tavs_esp_strategy.py:{i}: {code.strip()}")
    assert not offenders, (
        "a decision is seeded from the raw cid again. Flower regenerates "
        "the cid every run; use _stable_id(cid).\n  " + "\n  ".join(offenders))


def test_stable_id_exists_and_prefers_the_partition_id():
    from importlib import import_module
    pytest.importorskip("torch")
    pytest.importorskip("flwr")
    mod = import_module("src.tavs_v2.tavs_esp_strategy")
    cls = mod.TavsEspStrategy
    assert hasattr(cls, "_stable_id")
    s = cls.__new__(cls)
    s._cid_to_partition = {"abc": 7}
    s._partition_map_status = "ready"
    assert s._stable_id("abc") == 7
    # Partition 0 must not be treated as missing.
    s._cid_to_partition = {"z": 0}
    assert s._stable_id("z") == 0


def test_stable_id_falls_back_loudly_not_silently():
    from importlib import import_module
    pytest.importorskip("torch")
    pytest.importorskip("flwr")
    mod = import_module("src.tavs_v2.tavs_esp_strategy")
    s = mod.TavsEspStrategy.__new__(mod.TavsEspStrategy)
    s._cid_to_partition = {}
    s._partition_map_status = "not_applicable"
    import logging
    h = logging.handlers.MemoryHandler(100)
    lg = logging.getLogger(mod.__name__)
    lg.addHandler(h)
    try:
        assert s._stable_id("unknown") == "unknown"
    finally:
        lg.removeHandler(h)
    assert any("NOT reproducible" in r.getMessage() for r in h.buffer), (
        [r.getMessage() for r in h.buffer])
