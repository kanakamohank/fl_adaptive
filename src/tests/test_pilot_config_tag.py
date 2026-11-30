#!/usr/bin/env python3
"""
Tests for `experiments.pilot_skip_comparison._config_tag`.

Its whole purpose is preventing accidental overwrite of existing pilot
results when a knob changes. If it produces the same tag for two runs that
are not byte-identical in config, one silently overwrites the other. If it
produces different tags for two argparse-equivalent invocations, the
--skip-completed cache is broken. Both are subtle; both matter; both are
tested here.
"""
import importlib.util
import os
import sys


def _load_pilot_module():
    """Import experiments/pilot_skip_comparison.py as a module for
    direct access to `_config_tag` without invoking main()."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(here, "experiments", "pilot_skip_comparison.py")
    spec = importlib.util.spec_from_file_location("pilot_skip_comparison", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Args:
    """Minimal argparse-like object with the defaults `_config_tag` reads."""
    def __init__(self, **overrides):
        self.data_split = "iid"
        self.data_alpha = 0.3
        self.num_clients = 100
        self.clients_per_round = 20
        self.noisy_client_fraction = 0.4
        self.label_noise_rate = 0.3
        self.label_noise_type = "uniform"
        self.label_noise_num_classes = 10
        # cifar10n label-set, ignored by _config_tag unless label_noise_type
        # == "cifar10n". Default matches the CLI default.
        self.cifar10n_label_set = "random1"
        # Trust signal, ignored by _config_tag unless it's non-default ("bvd").
        self.trust_signal = "bvd"
        # Optional small-loss-fraction rescale, 'lo,hi'. Ignored by
        # _config_tag unless trust_signal == 'small_loss_fraction'.
        self.small_loss_rescale = None
        # Oracle experiment flags; both default off / unset so historical
        # tags are preserved.
        self.local_epochs = None
        self.log_oracle_signals = False
        # CIFAR-100 wiring: dataset defaults to cifar10, K to 10. Non-default
        # dataset lands in its own tag.
        self.dataset = "cifar10"
        for k, v in overrides.items():
            setattr(self, k, v)


def test_historical_default_tag_is_preserved():
    """The 100-clients / 20-cpr / uniform-noise / K=10 combination MUST
    produce `split-iid_noiseC40_R30`. That is the tag under which the
    n=10 5-arm pilot results already live; any drift would orphan them
    from --skip-completed reuse."""
    m = _load_pilot_module()
    tag = m._config_tag(_Args())
    assert tag == "split-iid_noiseC40_R30", (
        f"historical default tag drifted: got {tag!r}, "
        f"expected 'split-iid_noiseC40_R30'"
    )
    print("✓ historical default 100/20/uniform/K10 tag preserved: 'split-iid_noiseC40_R30'")
    return True


def test_priority_configurations_get_distinct_tags():
    """The three planned upcoming experiments each land in a fresh dir.
    Regression test the exact strings so a future refactor of _config_tag
    catches unintended path collapses."""
    m = _load_pilot_module()
    cases = {
        "priority_2_50clients":
            (_Args(num_clients=50, clients_per_round=10),
             "split-iid_N50_C10_noiseC40_R30"),
        "priority_3_pairflip":
            (_Args(noisy_client_fraction=0.4, label_noise_rate=0.25,
                   label_noise_type="pairflip"),
             "split-iid_noiseC40_R25_type-pairflip"),
        "priority_2_plus_3":
            (_Args(num_clients=50, clients_per_round=10,
                   label_noise_type="pairflip"),
             "split-iid_N50_C10_noiseC40_R30_type-pairflip"),
        "priority_1b_2pct":
            (_Args(noisy_client_fraction=0.2, label_noise_rate=0.1),
             "split-iid_noiseC20_R10"),
        "priority_1b_4_5pct":
            (_Args(noisy_client_fraction=0.3, label_noise_rate=0.15),
             "split-iid_noiseC30_R15"),
        # cifar10n annotator-stream variants must each land in their own
        # directory, and must not collide with pair-flip or uniform tags.
        "cifar10n_worst":
            (_Args(label_noise_type="cifar10n", cifar10n_label_set="worst"),
             "split-iid_noiseC40_R30_type-cifar10n-worst"),
        "cifar10n_aggre":
            (_Args(label_noise_type="cifar10n", cifar10n_label_set="aggre"),
             "split-iid_noiseC40_R30_type-cifar10n-aggre"),
        "cifar10n_random1":
            (_Args(label_noise_type="cifar10n", cifar10n_label_set="random1"),
             "split-iid_noiseC40_R30_type-cifar10n-random1"),
        # Non-default trust signals must land in their own path so a bvd
        # baseline and a small-loss-fraction run at the SAME noise never
        # overwrite each other on disk.
        "slf_cifar10n_random1":
            (_Args(label_noise_type="cifar10n", cifar10n_label_set="random1",
                   trust_signal="small_loss_fraction"),
             "split-iid_noiseC40_R30_type-cifar10n-random1_trust-small-loss-fraction"),
        "slf_pairflip":
            (_Args(label_noise_type="pairflip",
                   trust_signal="small_loss_fraction"),
             "split-iid_noiseC40_R30_type-pairflip_trust-small-loss-fraction"),
        # Rescale encodes two percentages so different rescale windows at
        # the SAME trust signal + noise land in separate directories.
        "slf_cifar10n_rescale":
            (_Args(label_noise_type="cifar10n", cifar10n_label_set="random1",
                   trust_signal="small_loss_fraction",
                   small_loss_rescale="0.3,0.7"),
             "split-iid_noiseC40_R30_type-cifar10n-random1_trust-small-loss-fraction_rescale-30-70"),
        # Oracle run: non-default local_epochs + log_oracle_signals land in
        # their own path so the oracle data never collides with a pilot run
        # at the same noise config.
        "oracle_cifar10n":
            (_Args(label_noise_type="cifar10n", cifar10n_label_set="random1",
                   local_epochs=5, log_oracle_signals=True),
             "split-iid_noiseC40_R30_type-cifar10n-random1_ep5_oracle"),
        "oracle_pairflip":
            (_Args(label_noise_type="pairflip",
                   local_epochs=5, log_oracle_signals=True),
             "split-iid_noiseC40_R30_type-pairflip_ep5_oracle"),
        # CIFAR-100 lands in its own path; also verify the dataset suffix
        # appears alongside the usual N/C/noise encoding.
        "cifar100_oracle":
            (_Args(num_clients=50, clients_per_round=10,
                   noisy_client_fraction=0.1, label_noise_rate=0.08,
                   dataset="cifar100", label_noise_num_classes=100,
                   local_epochs=5, log_oracle_signals=True),
             "split-iid_N50_C10_cifar100_noiseC10_R08_K100_ep5_oracle"),
    }
    seen = set()
    for label, (args, expected) in cases.items():
        got = m._config_tag(args)
        assert got == expected, f"{label}: expected {expected!r} got {got!r}"
        assert got not in seen, f"{label}: tag {got!r} collides with an earlier priority"
        seen.add(got)
    print(f"✓ {len(cases)} planned experiments produce distinct expected tags")
    return True


def test_partial_noise_config_raises():
    """Regression: --noisy-client-fraction 0.4 --label-noise-rate 0 used to
    silently produce `split-iid_clean`, colliding with genuinely clean
    runs AND with other partial configs. The new guard raises on any
    mismatched pair."""
    m = _load_pilot_module()
    # Both zero -> "clean" (fine).
    tag_clean = m._config_tag(_Args(noisy_client_fraction=0.0, label_noise_rate=0.0))
    assert tag_clean.endswith("_clean"), f"pure clean should tag as clean; got {tag_clean}"

    # One knob positive, the other zero -> refuse.
    for a, b in [(0.4, 0.0), (0.0, 0.3)]:
        try:
            m._config_tag(_Args(noisy_client_fraction=a, label_noise_rate=b))
        except ValueError as e:
            assert "noise" in str(e).lower()
            continue
        raise AssertionError(f"_config_tag should raise for ({a}, {b})")
    print("✓ partial (one-zero) noise config refused; genuine clean allowed")
    return True


def test_streak_score_cutoff_tag():
    """The new --streak-score-cutoff must be untagged at its default and
    tagged otherwise, exactly like the staleness caps.

    Untagged at 0.8 is load-bearing, not cosmetic: every run already on disk
    used the hardcoded 0.8, and if an explicit 0.8 produced a different
    directory name those runs would stop matching --skip-completed and the
    whole corpus would silently re-run under a new path.
    """
    m = _load_pilot_module()
    base = m._config_tag(_Args())
    # Absent attribute and explicit default must both give the historical tag.
    assert m._config_tag(_Args(streak_score_cutoff=0.8)) == base, (
        "an explicit 0.8 must not change the directory name"
    )
    # Float noise must not tag either -- 0.1+0.7 != 0.8 exactly in binary.
    assert m._config_tag(_Args(streak_score_cutoff=0.1 + 0.7)) == base, (
        "the default check must tolerate float representation error"
    )
    for val, suffix in ((0.6, "ssc060"), (0.95, "ssc095"), (0.0, "ssc000")):
        tag = m._config_tag(_Args(streak_score_cutoff=val))
        assert tag == f"{base}_{suffix}", (val, tag)
    print("✓ streak-score-cutoff: untagged at 0.8, tagged as sscNNN otherwise")
    return True


def test_model_type_tag():
    """A different backbone must never share a results directory with the
    cifar_cnn runs: the numbers are not comparable, and --skip-completed
    would reuse them. Untagged at cifar_cnn so existing paths survive."""
    m = _load_pilot_module()
    base = m._config_tag(_Args())
    assert m._config_tag(_Args(model_type="cifar_cnn")) == base, (
        "an explicit cifar_cnn must not change existing directory names"
    )
    assert m._config_tag(_Args(model_type=None)) == base, (
        "a None model_type must fall back to the default, not crash"
    )
    tag = m._config_tag(_Args(model_type="resnet18"))
    assert tag != base and "model-resnet18" in tag, tag
    print("✓ model-type: untagged at cifar_cnn, model-resnet18 otherwise")
    return True


def test_gamma_budget_and_byzantine_tags():
    """Both knobs change the system materially, so neither may share a
    directory with the honest / default-budget runs already on disk.

    Untagged at their current values is load-bearing: every result in
    results/ was produced at gamma_budget=0.35 with no attacker, and
    --skip-completed would silently reuse them if the tag did not change.
    """
    m = _load_pilot_module()
    base = m._config_tag(_Args())

    # Defaults, explicit or absent, must reproduce the historical tag.
    assert m._config_tag(_Args(gamma_budget=0.35)) == base
    assert m._config_tag(_Args(byzantine_fraction=0.0)) == base
    # Float noise must not tag (0.1+0.25 != 0.35 exactly in binary).
    assert m._config_tag(_Args(gamma_budget=0.1 + 0.25)) == base

    # Non-defaults must each produce their own distinct directory.
    seen = {base}
    for gb, suffix in ((0.55, "gb055"), (1.0, "gb100")):
        t = m._config_tag(_Args(gamma_budget=gb))
        assert t == f"{base}_{suffix}", (gb, t)
        seen.add(t)
    t = m._config_tag(_Args(byzantine_fraction=0.2,
                            attack_types="null_space"))
    assert "byz020" in t and "atk-null_space" in t, t
    seen.add(t)
    # Two attacks collapse into one readable segment.
    t2 = m._config_tag(_Args(byzantine_fraction=0.2,
                             attack_types="null_space,layerwise"))
    assert "atk-null_space-layerwise" in t2, t2
    seen.add(t2)
    # The sweep arms must not collide with each other.
    assert len(seen) == 5, sorted(seen)
    print("✓ gamma-budget and byzantine tags: untagged at defaults, "
          "distinct otherwise")
    return True


def test_sweep_flag_validation_rejects_the_destructive_values():
    """REVIEW FINDINGS. Both new float flags have a value that is silently
    destructive rather than loud, so both are range-checked in main().

    gamma_budget=0 empties the promoted set every round -- measured directly
    on the scheduler: 10 clients at trust 0.9, streak 5, freshly verified
    give verified=10 promoted=0 at 0.0, versus 7/3 at 0.35 and 3/7 at 1.0.
    That IS the full_verify arm, under a directory named gb000 that looks
    like a deliberate TAVS setting.

    byzantine_fraction=1.0 leaves num_honest = 0, a run with no honest
    client whose accuracy collapse reads as a defence failure.

    attack_types had no choices= (unlike --model-type), so a typo only
    raised inside a Ray worker after the run had started.
    """
    import subprocess
    import sys as _sys
    from pathlib import Path as _Path
    root = _Path(__file__).resolve().parents[2]
    script = root / "experiments" / "pilot_skip_comparison.py"
    cases = [
        (["--gamma-budget", "0"], "--gamma-budget must be in"),
        (["--gamma-budget", "-0.1"], "--gamma-budget must be in"),
        (["--gamma-budget", "1.5"], "--gamma-budget must be in"),
        (["--byzantine-fraction", "1.0"], "--byzantine-fraction must be in"),
        (["--byzantine-fraction", "-0.1"], "--byzantine-fraction must be in"),
        (["--attack-types", "null-space"], "--attack-types: unknown"),
        (["--attack-types", "null_space,bogus"], "--attack-types: unknown"),
    ]
    for args, expect in cases:
        # timeout is load-bearing, not defensive. If a guard is ever removed,
        # the bad value stops being rejected and the subprocess goes on to
        # start a REAL training run -- which hangs the suite instead of
        # failing it. Found exactly that way while mutation-testing these
        # guards. A guard that works exits in well under a second.
        try:
            r = subprocess.run([_sys.executable, str(script), *args,
                                "--rounds", "40", "--seeds", "1"],
                               capture_output=True, text=True,
                               cwd=str(root), timeout=60)
        except subprocess.TimeoutExpired:
            raise AssertionError(
                f"{args} was NOT rejected -- the process got past validation "
                f"and began a real run. The guard is missing or broken."
            )
        out = r.stdout + r.stderr
        assert expect in out, f"{args} was not rejected; got: {out[-300:]}"
        assert r.returncode != 0, f"{args} must exit non-zero"
    print(f"✓ all {len(cases)} destructive flag values are rejected at the CLI")
    return True


def main():
    print("🧪 pilot _config_tag Test Suite")
    print("=" * 60)
    tests = [
        test_historical_default_tag_is_preserved,
        test_priority_configurations_get_distinct_tags,
        test_partial_noise_config_raises,
        test_streak_score_cutoff_tag,
        test_model_type_tag,
        test_gamma_budget_and_byzantine_tags,
        test_sweep_flag_validation_rejects_the_destructive_values,
    ]
    for t in tests:
        assert t() is True
    print("\n🎯 All pilot _config_tag tests PASSED!")
    return True


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)
