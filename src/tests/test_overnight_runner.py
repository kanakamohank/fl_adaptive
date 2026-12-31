"""The unattended runner must never be able to hang on a question.

MEASURED 2026-12-30, and it cost most of a day. The first real launch
finished probe E at 12:51 UTC, then called `git push`, which printed

    Username for 'https://github.com':

and waited. A background job that reads the terminal is suspended by the
shell (SIGTTIN), so the run froze there. Probe F never started. From the
outside -- git, the status file, the pushed artefacts -- it looked exactly
like a slow run for five hours.

Two guards, both pinned here: git cannot prompt, and push credentials are
checked at minute 0 rather than at minute 68.
"""

from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SH = _REPO / "experiments" / "run_overnight.sh"


def _src():
    return _SH.read_text()


def test_the_script_exists_and_is_executable():
    import os
    assert _SH.exists()
    assert os.access(_SH, os.X_OK), "run_overnight.sh is not executable"


def test_git_can_never_prompt():
    s = _src()
    assert "export GIT_TERMINAL_PROMPT=0" in s, (
        "without this, a missing credential ASKS instead of failing, and a "
        "background run is suspended by the shell the moment it asks")
    assert "GIT_ASKPASS" in s


def test_push_credentials_are_checked_before_the_compute():
    s = _src()
    assert "push --dry-run" in s, (
        "the runner must authenticate against the remote at startup; "
        "finding out at the first real push is 68 minutes of wasted compute")
    # The check must come BEFORE the probes, or it is pointless.
    assert s.index("push --dry-run") < s.index('run_one "results/$PROBE_A"')


def test_a_push_failure_does_not_abort_the_experiment():
    s = _src()
    body = s[s.index("push_results results/det_probe_e".split()[0]):] if False else s
    # push_results is called bare, never with `|| exit`, so a failed
    # delivery never destroys hours of finished compute.
    for line in body.splitlines():
        st = line.strip()
        if st.startswith("push_results "):
            assert "||" not in st and "&&" not in st, (
                f"push_results is chained to control flow: {st!r}. A failed "
                f"PUSH must not end the run; the results are already on disk")


def test_no_push_still_commits():
    s = _src()
    seg = s[s.index("push_results() {"):]
    seg = seg[:seg.index("\n}")]
    assert "git commit" in seg
    assert 'NO_PUSH' in seg, "NO_PUSH must skip only the push, not the commit"
    # The commit must come BEFORE the NO_PUSH early return.
    assert seg.index("git commit") < seg.index('"${NO_PUSH:-0}" = "1"'), (
        "NO_PUSH returns before committing, so results would be left "
        "uncommitted and a container reset would lose them")


def test_the_failure_message_names_a_remedy():
    s = _src()
    assert "gh auth login" in s or "setup-git" in s
    assert "NO_PUSH=1" in s, (
        "a user who cannot fix credentials now must be told how to run "
        "without pushing rather than being blocked")


# ------------------------------------------------------------------
# Not destroying a finished result.
# ------------------------------------------------------------------

def test_probe_directories_are_parametrised():
    """MEASURED 2026-12-30: the pair was hardcoded to det_probe_e/f, a
    relaunch re-ran probe E into the SAME directory and replaced it --
    598,114 lines. It survived only because git held the old copy, and it
    then turned out to be the more valuable of the two (the first real
    determinism pair came from comparing old-E against new-E)."""
    s = _src()
    assert "PROBE_A=${PROBE_A:-" in s and "PROBE_B=${PROBE_B:-" in s
    body = s[s.index("if [ \"$MODE\" = probe ]"):]
    assert "results/det_probe_e" not in body, (
        "det_probe_e is still hardcoded in the run path")
    assert "results/det_probe_f" not in body, (
        "det_probe_f is still hardcoded in the run path")


def test_the_runner_refuses_to_overwrite_a_finished_cell():
    s = _src()
    seg = s[s.index("run_one() {"):]
    seg = seg[:seg.index("\n}")]
    assert "OVERWRITE" in seg, (
        "run_one does not guard an existing cell; the runner overwrites "
        "rather than skipping, so a relaunch destroys finished results")
    assert "pipeline_results.json" in seg
    # The guard must come before the runner is invoked.
    assert seg.index("OVERWRITE") < seg.index("pilot_skip_comparison")


def test_the_refusal_names_a_way_forward():
    s = _src()
    seg = s[s.index("run_one() {"):]
    seg = seg[:seg.index("\n}")]
    assert "PROBE_A=" in seg, "tell the user how to pick a fresh name"
    assert "OVERWRITE=1" in seg, "and how to override deliberately"


# ------------------------------------------------------------------
# The verdict must mean what it says.
# ------------------------------------------------------------------

def test_the_identical_verdict_compares_values_not_just_auc():
    """MEASURED 2026-12-31 by a reviewer. Applying z -> 1000*z + 7 to all
    791 scored rows of a real probe left AUC at 0.6101497504159734, rows
    at 791 and verified at 500/500 -- and `compare()` printed
    "IDENTICAL -- reproducible". `auc` is Mann-Whitney, a RANK statistic,
    invariant to any strictly monotone transform. A verdict of
    bit-identity that cannot see the values is decoration."""
    src = (_REPO / "experiments" / "analyse_overnight.py").read_text()
    seg = src[src.index("    identical = ("):]
    seg = seg[:seg.index("\n    print(")]
    assert "values_equal" in seg, (
        "the IDENTICAL verdict rests on AUC and counts alone; a monotone "
        "transform of every score would pass it")
    body = src[src.index("def compare("):]
    assert "rx[k] == ry[k]" in body, "no value-level comparison"
    assert "set(rx) == set(ry)" in body, (
        "populations are compared by SIZE only; two different row sets of "
        "equal size would pass")


def test_the_arms_are_interleaved_so_a_pair_lands_early():
    """The comparison is PAIRED. Running arm 1 to completion and then arm
    2 means the first complete pair does not exist until half the budget
    is spent -- 11.3 h of the 22.6 h, with nothing comparable to look at.
    Interleaving by seed lands a usable pair every ~2.3 h."""
    s = _src()
    assert "run_cell " in s, "no per-cell runner; arms are still run whole"
    tail = s[s.index("REPAIR_DIR="):]
    # Inside one loop over seeds, BOTH arms must be invoked.
    assert tail.count("run_cell z1_repair") == 1
    assert tail.count("run_cell z1_published") == 1
    loop = tail[tail.index("for sd in"):tail.index("\ndone")]
    assert "run_cell z1_repair" in loop and "run_cell z1_published" in loop, (
        "the two arms are not inside the same per-seed loop, so a complete "
        "pair does not land until the first arm finishes entirely")


def test_a_failed_cell_does_not_abort_the_remaining_seeds():
    s = _src()
    seg = s[s.index("run_cell() {"):]
    seg = seg[:seg.index("\n}")]
    assert "return 1" in seg, "a failed cell must report, not exit"
    assert "exit " not in seg, (
        "a single failed cell must not end the run; the other seeds are "
        "still worth having")
