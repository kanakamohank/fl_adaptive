#!/usr/bin/env python3
"""The backoff verification policy: one rule replacing three tiers.

WHAT IT REPLACES
Under `verification_policy="backoff"` a client at level k is verified with
probability `max(p_min, k ** -s)`. That single rule stands in for Tier 1/2/3,
the constant p_decoy, and the Phase-2 weight budget.

THE PROPERTY THAT MAKES IT SAFE
Total expected checks for one client over T rounds is `sum_k k**-s`. For
s <= 1 that diverges, so every client is re-checked forever. For s > 1 it
CONVERGES (s=2 totals pi^2/6 ~ 1.64), meaning a client stops being checked
after a finite number of looks -- a permanent free pass. The constructor
rejects s > 1, and test_s_above_one_is_rejected pins it.

THE PROPERTY THAT MAKES IT WORK
The level must snap back instantly when a client misbehaves. Measured on
the replay harness, streak-keyed backoff retains +6.3 points of selectivity
(noisy share among verified minus among skipped) while trust-keyed retains
only +0.1 -- because one bad check resets a streak to 0 and takes p(verify)
from 0.05 straight back to 1.0, while the same check moves the trust EMA at
alpha=0.7 from 0.051 to only 0.088. test_streak_snaps_back_faster_than_trust
pins that difference.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler  # noqa: E402

BASE = dict(gamma_budget=0.35, theta_low=0.3, theta_high=0.7,
            alpha_trust=0.7, tau_ramp=5.0, k_trust=3)


def _sched(**kw):
    return TavsScheduler(**{**BASE, **kw})


def _settled(s, cids, streak=20, trust=0.95, last_verified=19):
    """Clients past the bootstrap gate, with history."""
    for c in cids:
        s.trust_scores[c] = trust
        s.join_rounds[c] = 1
        s.clean_streaks[c] = streak
        s.last_verified_round[c] = last_verified
        s.appearances_since_verified[c] = 0


def test_default_policy_is_unchanged():
    """`tiered` must stay the default: every result on disk used it."""
    assert _sched().verification_policy == "tiered"
    print("✓ default policy is still 'tiered'")
    return True


def test_s_above_one_is_rejected():
    """s > 1 makes sum(k**-s) converge, so a client eventually stops being
    checked forever. That is the free pass the bootstrap gate exists to
    prevent, so it must be impossible to configure."""
    for bad in (1.0001, 1.5, 2.0, 10.0):
        try:
            _sched(verification_policy="backoff", backoff_s=bad)
        except ValueError as e:
            assert "backoff_s" in str(e)
            continue
        raise AssertionError(f"backoff_s={bad} must be rejected (converges)")
    for bad in (0.0, -0.5):
        try:
            _sched(verification_policy="backoff", backoff_s=bad)
        except ValueError:
            continue
        raise AssertionError(f"backoff_s={bad} must be rejected")
    for ok in (0.25, 0.5, 0.75, 1.0):
        assert _sched(verification_policy="backoff",
                      backoff_s=ok).backoff_s == ok
    print("✓ backoff_s > 1 rejected (the divergence condition is enforced)")
    return True


def test_probability_follows_the_power_law():
    """p_k = max(p_min, k**-s) with k = clean_streak + 1, hand-checked."""
    s = _sched(verification_policy="backoff", backoff_s=1.0,
               backoff_p_min=0.05)
    for streak, want in ((0, 1.0), (1, 0.5), (2, 1 / 3), (4, 0.2), (9, 0.1)):
        s.clean_streaks["a"] = streak
        got = s.backoff_probability("a")
        assert abs(got - want) < 1e-12, (streak, got, want)
    # The floor binds for a long streak, and is what replaces the caps.
    s.clean_streaks["a"] = 999
    assert abs(s.backoff_probability("a") - 0.05) < 1e-12
    # A client with no clean history cannot skip at all.
    s.clean_streaks["b"] = 0
    assert s.backoff_probability("b") == 1.0
    print("✓ p_k = max(p_min, k**-s), floor binds, k=1 means always verify")
    return True


def test_a_long_streak_actually_skips():
    """End to end through schedule_verifications, not just the formula."""
    s = _sched(verification_policy="backoff", backoff_p_min=0.0,
               backoff_s=1.0)
    cids = [f"c{i}" for i in range(20)]
    _settled(s, cids, streak=999)
    V, P, _D = s.schedule_verifications(cids, 25)
    assert len(P) >= 18, f"a 999-streak cohort must mostly skip: {len(P)}/20"
    assert len(V) + len(P) == 20
    print(f"✓ settled clients skip: {len(P)}/20 promoted")
    return True


def test_the_bootstrap_gate_still_holds():
    """A never-verified client must be verified however high its streak --
    otherwise a fresh identity could be promoted on no evidence."""
    s = _sched(verification_policy="backoff", backoff_p_min=0.0)
    s.trust_scores["new"] = 0.99
    s.join_rounds["new"] = 1
    s.clean_streaks["new"] = 999          # but no last_verified_round
    V, P, _ = s.schedule_verifications(["new"], 30)
    assert V == {"new"} and not P, (V, P)
    print("✓ a never-verified client is always verified, streak regardless")
    return True


def test_theta_low_still_floors_collapsed_trust():
    """The streak forgets a bad history after k_trust clean checks; trust
    does not. theta_low is kept so a client whose trust has collapsed is
    verified even if it has strung together some clean checks."""
    s = _sched(verification_policy="backoff", backoff_p_min=0.0)
    _settled(s, ["x"], streak=999, trust=0.05)     # long streak, dead trust
    V, P, _ = s.schedule_verifications(["x"], 30)
    assert V == {"x"} and not P, (V, P)
    print("✓ theta_low still forces verification when trust has collapsed")
    return True


def test_every_skipped_client_was_subject_to_the_roll():
    """The coverage gap this policy exists to close.

    Under `tiered`, the decoy roll sits inside the Tier-3 branch, so Tier-2
    clients -- 62.8% of client-rounds in the measured runs -- are promoted
    with no possibility of a surprise check. Under `backoff` there is no
    tier that escapes it: a client is either verified or it passed a roll.
    """
    s = _sched(verification_policy="backoff", backoff_p_min=1.0)
    cids = [f"c{i}" for i in range(30)]
    _settled(s, cids, streak=999)
    V, P, _D = s.schedule_verifications(cids, 25)
    assert not P and len(V) == 30, (
        f"at p_min=1.0 the roll must catch every client: {len(P)} escaped"
    )
    print("✓ no tier escapes the roll: p_min=1.0 verifies all 30")
    return True


def test_streak_snaps_back_faster_than_trust():
    """WHY the level is keyed on the streak, not on trust.

    Trust is the better discriminator in the abstract, but it is an EMA at
    alpha=0.7, so one bad check barely moves it. The streak resets to 0,
    which returns p(verify) to 1.0 immediately. Measured on the replay
    harness this is the difference between +6.3 and +0.1 points of
    selectivity, so it is the load-bearing design choice.
    """
    before, after = {}, {}
    for key in ("streak", "trust"):
        s = _sched(verification_policy="backoff", backoff_key=key)
        _settled(s, ["x"], streak=20, trust=0.95, last_verified=1)
        before[key] = s.backoff_probability("x", 30)
        s.update_trust("x", behavior_score=0.0, was_verified=True,
                       round_num=30)
        after[key] = s.backoff_probability("x", 31)
    assert after["streak"] == 1.0, after
    assert after["trust"] < 0.2, after
    assert after["streak"] / before["streak"] > 10 * (
        after["trust"] / before["trust"]), (before, after)
    print(f"✓ one bad check: streak {before['streak']:.3f}->{after['streak']:.3f}, "
          f"trust {before['trust']:.3f}->{after['trust']:.3f}")
    return True


def test_budget_demotion_is_deterministic_under_ties():
    """REGRESSION. Phase 2 sorted a SET by trust alone, so clients at equal
    effective trust were ordered by hash, which Python randomises PER
    PROCESS. The same seed and config demoted different clients on
    different runs. Measured across PYTHONHASHSEED 0/1/2 on the replay
    harness: selectivity +11.5 / +12.1 / +11.1 points, skip rate 31.9 /
    31.5 / 32.2%.

    MUST RUN ACROSS PROCESSES. A first version of this test called the
    scheduler 12 times in one process and compared the answers -- which
    always agree, because hash order is fixed once a process starts. It
    passed against a mutation that restored the bug. Only separate
    interpreters with different PYTHONHASHSEED values can see it.
    """
    import os
    import subprocess
    import sys as _sys
    snippet = (
        "import sys; sys.path.insert(0, %r)\n"
        "from src.tavs_v2.algo1_tavs_scheduler import TavsScheduler\n"
        "s = TavsScheduler(gamma_budget=0.35, theta_low=0.3, theta_high=0.7,\n"
        "                  alpha_trust=0.7, tau_ramp=5.0, k_trust=3)\n"
        "cids = ['client_%%02d' %% i for i in range(10)]\n"
        "for c in cids:\n"
        "    s.trust_scores[c] = 0.9; s.join_rounds[c] = 1\n"
        "    s.clean_streaks[c] = 5; s.last_verified_round[c] = 19\n"
        "    s.appearances_since_verified[c] = 0\n"
        "V, P, _ = s.schedule_verifications(cids, 25)\n"
        "print(','.join(sorted(P)))\n"
    ) % str(ROOT)

    seen = set()
    for hashseed in ("0", "1", "2", "3", "4"):
        env = dict(os.environ, PYTHONHASHSEED=hashseed)
        r = subprocess.run([_sys.executable, "-c", snippet],
                           capture_output=True, text=True, env=env,
                           timeout=120)
        assert r.returncode == 0, r.stderr[-400:]
        seen.add(r.stdout.strip())
    assert len(seen) == 1, (
        f"the promoted set differs across PYTHONHASHSEED values -- the "
        f"tie-break has gone back to set-iteration order. Saw: {sorted(seen)}"
    )
    promoted = next(iter(seen))
    assert promoted, "fixture should leave some clients promoted"
    print(f"✓ demotion is deterministic across 5 PYTHONHASHSEED values "
          f"(promoted: {promoted})")
    return True


def test_an_unknown_policy_is_rejected():
    for bad in ("tier", "Backoff", "", None):
        try:
            _sched(verification_policy=bad)
        except ValueError:
            continue
        raise AssertionError(f"policy {bad!r} must be rejected")
    print("✓ an unknown verification_policy is rejected")
    return True


def test_backoff_reaches_the_scheduler_from_the_config():
    """Guard the wiring end to end, WITHOUT importing the strategy.

    A field nothing threads through is a field that silently does nothing --
    this repo already hit exactly that with model_type, where the strategy
    read it off the wrong config object and shipped a CIFARCNN while holding
    ResNet-18 blocks.

    Parsed with ast rather than imported because tavs_esp_strategy imports
    torch, which is not installed in every environment this suite runs in.
    A test that silently skips is worse than one that fails, so this checks
    the source directly and always runs.
    """
    import ast
    src = (ROOT / "src" / "tavs_v2" / "tavs_esp_strategy.py").read_text()
    tree = ast.parse(src)

    # (a) the dataclass carries the fields with the historical defaults
    cfg = next(n for n in ast.walk(tree)
               if isinstance(n, ast.ClassDef) and n.name == "TavsEspConfig")
    defaults = {}
    for stmt in cfg.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.value is not None:
                try:
                    defaults[stmt.target.id] = ast.literal_eval(stmt.value)
                except ValueError:
                    pass
    for field, want in (("verification_policy", "tiered"),
                        ("backoff_s", 1.0), ("backoff_p_min", 0.05),
                        ("backoff_key", "streak")):
        assert field in defaults, f"{field} missing from TavsEspConfig"
        assert defaults[field] == want, (field, defaults[field], want)

    # (b) the TavsScheduler(...) call actually forwards them
    call = next(n for n in ast.walk(tree)
                if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Name)
                and n.func.id == "TavsScheduler")
    forwarded = {k.arg for k in call.keywords}
    for field in ("verification_policy", "backoff_s", "backoff_p_min",
                  "backoff_key"):
        assert field in forwarded, (
            f"{field} is on the config but never passed to TavsScheduler, "
            f"so setting it would do nothing")
    print(f"✓ 4 backoff fields on TavsEspConfig, all forwarded to the "
          f"scheduler (ast, no import)")
    return True


def test_the_pilot_exposes_backoff_on_the_cli():
    """The flags must exist with the right choices and defaults.

    Also ast-parsed: the pilot imports matplotlib and the pipeline, so it
    cannot be run as a subprocess in every environment. Checking the parser
    definition is weaker than running it, but it always runs and it catches
    the realistic failure -- a flag that was never added, or added with the
    wrong default so existing runs change meaning.
    """
    import ast
    src = (ROOT / "experiments" / "pilot_skip_comparison.py").read_text()
    tree = ast.parse(src)
    found = {}
    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "add_argument" and n.args):
            try:
                flag = ast.literal_eval(n.args[0])
            except ValueError:
                continue
            kw = {}
            for k in n.keywords:
                try:
                    kw[k.arg] = ast.literal_eval(k.value)
                except ValueError:
                    kw[k.arg] = None
            found[flag] = kw
    for flag, default, choices in (
        # "uniform" added for P5: the fixed-rate comparator every prior FL
        # scheme uses. It cannot be expressed as backoff_s=0, which the
        # scheduler rejects, so it is its own policy.
        ("--verification-policy", "tiered", ["tiered", "backoff", "uniform"]),
        ("--backoff-s", 1.0, None),
        ("--backoff-p-min", 0.05, None),
        ("--backoff-key", "streak", ["streak", "trust"]),
    ):
        assert flag in found, f"{flag} is not on the CLI"
        assert found[flag].get("default") == default, (
            f"{flag} default is {found[flag].get('default')!r}, expected "
            f"{default!r} -- changing it silently changes every existing run")
        if choices is not None:
            assert found[flag].get("choices") == choices, (
                f"{flag} choices are {found[flag].get('choices')}, "
                f"expected {choices}")
    print("✓ 4 backoff flags on the CLI with historical defaults and choices")
    return True


def test_staleness_caps_warn_when_set_under_backoff():
    """REVIEW FINDING. _schedule_backoff never calls is_stale, so the caps
    are no-ops under this policy. Silence would be worse than noise: the
    config tag used to still write sa/sr segments, splitting two
    behaviourally identical runs across two directories where a later
    analysis could read pure noise between them as a caps effect."""
    import warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        _sched(verification_policy="backoff", s_max_rounds=20)
        assert any("NO EFFECT" in str(x.message) for x in w), [str(x.message) for x in w]
    # Defaults must stay quiet, and the tiered policy must never warn.
    for kw in ({"verification_policy": "backoff"},
               {"verification_policy": "tiered", "s_max_rounds": 20},
               {"verification_policy": "tiered", "s_max_appearances": 8}):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            _sched(**kw)
            assert not [x for x in w if "NO EFFECT" in str(x.message)], kw
    print("✓ staleness caps warn under backoff, stay silent under tiered")
    return True


def test_tag_omits_noop_caps_and_keeps_k_scale():
    """REVIEW FINDINGS, both about directory naming.

    (a) Under backoff the caps do nothing, so tagging them would name a
        directory after a setting that had no effect.
    (b) backoff_k_scale DOES change behaviour for the trust-keyed variant,
        and was absent from the tag -- so k_scale 20 and 50 collided in one
        directory, which --skip-completed would silently reuse.

    _config_tag is extracted with ast and exec'd on its own: the pilot
    imports matplotlib and flwr, which are not present in every environment
    this suite runs in, and a test that silently skips is worse than one
    that fails.
    """
    import ast
    src = (ROOT / "experiments" / "pilot_skip_comparison.py").read_text()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "_config_tag")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "pilot", "exec"), ns)
    tag = ns["_config_tag"]

    class A:
        def __init__(self, **kw):
            d = dict(data_split="iid", data_alpha=0.3, num_clients=100,
                     clients_per_round=20, noisy_client_fraction=0.4,
                     label_noise_rate=0.3, label_noise_type="uniform",
                     label_noise_num_classes=10, cifar10n_label_set="random1",
                     trust_signal="bvd", small_loss_rescale=None,
                     local_epochs=None, log_oracle_signals=False,
                     dataset="cifar10")
            d.update(kw)
            for k, v in d.items():
                setattr(self, k, v)

    base = tag(A())
    # (a) caps tag under tiered, do NOT tag under backoff
    assert "sr20" in tag(A(s_max_rounds=20))
    assert "sr20" not in tag(A(verification_policy="backoff", s_max_rounds=20))
    # ... and the two backoff runs must therefore share a directory, because
    # they genuinely behave identically.
    assert (tag(A(verification_policy="backoff", s_max_rounds=20))
            == tag(A(verification_policy="backoff"))), "no-op caps must not split runs"
    # (b) k_scale must separate trust-keyed runs, and be ignored otherwise
    t20 = tag(A(verification_policy="backoff", backoff_key="trust"))
    t50 = tag(A(verification_policy="backoff", backoff_key="trust",
                backoff_k_scale=50.0))
    assert t20 != t50, (t20, t50)
    assert tag(A(verification_policy="backoff", backoff_k_scale=50.0)) == \
        tag(A(verification_policy="backoff")), "k_scale is inert for streak"
    assert tag(A(verification_policy="tiered")) == base
    print("✓ tag drops no-op caps under backoff; k_scale separates "
          "trust-keyed runs")
    return True


def main():
    ok = [
        test_default_policy_is_unchanged(),
        test_s_above_one_is_rejected(),
        test_probability_follows_the_power_law(),
        test_a_long_streak_actually_skips(),
        test_the_bootstrap_gate_still_holds(),
        test_theta_low_still_floors_collapsed_trust(),
        test_every_skipped_client_was_subject_to_the_roll(),
        test_streak_snaps_back_faster_than_trust(),
        test_budget_demotion_is_deterministic_under_ties(),
        test_an_unknown_policy_is_rejected(),
        test_backoff_reaches_the_scheduler_from_the_config(),
        test_the_pilot_exposes_backoff_on_the_cli(),
        test_staleness_caps_warn_when_set_under_backoff(),
        test_tag_omits_noop_caps_and_keeps_k_scale(),
    ]
    if all(ok):
        print("\n\U0001F3AF All backoff-policy tests PASSED!")
        return True
    return False


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
