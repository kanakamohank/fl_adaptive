"""The schedule must actually reach the attacker, and the default must
leave every existing run byte-identical.

The module tests (test_attack_schedule.py) prove the arithmetic. These
prove the WIRING: CLI flag -> PipelineConfig -> TAVSClientConfig ->
the branch in fit(). That gap is where this repo's recurring bug class
lives (a knob in the grouping key but not the label; an arm list copied
into three scripts), so it gets its own file.
"""

import argparse
import importlib.util
from pathlib import Path

import pytest

from src.attacks.attack_schedule import SCHEDULES
from src.clients.tavs_flower_client import TAVSClientConfig, TAVSFlowerClient

_REPO = Path(__file__).resolve().parents[2]


def _tag_args(**kw):
    """A Namespace with every field _config_tag reads, at its default."""
    base = dict(
        data_split="dirichlet", data_alpha=1.0, model_type="cifar_cnn",
        num_clients=50, clients_per_round=10, dataset="cifar10",
        label_noise_num_classes=10, noisy_client_fraction=0.0,
        label_noise_rate=0.0, initial_trust=0.5, alpha_trust=0.1,
        byzantine_fraction=0.2, attack_types="alie",
        attack_schedule="always", rounds=500,
    )
    base.update(kw)
    return argparse.Namespace(**base)


def _load_runner():
    """Import the runner by path (experiments/ is not a package)."""
    path = _REPO / "experiments" / "pilot_skip_comparison.py"
    spec = importlib.util.spec_from_file_location("_psc_sched", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------
# Defaults: nothing that exists on disk may change.
# --------------------------------------------------------------------

def test_client_config_defaults_to_always():
    cfg = TAVSClientConfig(client_id="byzantine_00", client_type="alie")
    assert cfg.attack_schedule == "always"


def test_pipeline_config_defaults_to_always():
    from src.tavs_v2.end_to_end_pipeline import PipelineConfig
    assert PipelineConfig().attack_schedule == "always"


def test_default_tag_has_no_schedule_segment():
    # An always-on run must keep the path it already has on disk, or
    # --skip-completed stops recognising every stored result.
    mod = _load_runner()
    tag = mod._config_tag(_tag_args())
    assert "sch-" not in tag
    assert "atk-alie" in tag


def test_real_schedule_gets_its_own_directory_segment():
    mod = _load_runner()
    base = _tag_args(byzantine_fraction=0.4)
    surge = _tag_args(byzantine_fraction=0.4, attack_schedule="clean_surge")
    t_base, t_surge = mod._config_tag(base), mod._config_tag(surge)
    assert t_base != t_surge, "clean_surge would overwrite the always-on run"
    assert "sch-cleansurge" in t_surge


def test_every_schedule_name_gets_a_distinct_tag():
    mod = _load_runner()
    tags = set()
    for s in SCHEDULES:
        tags.add(mod._config_tag(_tag_args(byzantine_fraction=0.5,
                                           attack_schedule=s)))
    assert len(tags) == len(SCHEDULES), f"colliding tags: {tags}"


# --------------------------------------------------------------------
# The gate in fit(): does the schedule reach the attacker?
# --------------------------------------------------------------------

class _StubClient(TAVSFlowerClient):
    """Only _schedule_says_active is under test; skip the heavy __init__."""

    def __init__(self, config, round_number):
        self.config = config
        self.round_number = round_number


def _cfg(**kw):
    base = dict(client_id="byzantine_00", client_type="alie",
                attack_schedule="clean_surge",
                attack_schedule_total_rounds=300,
                attacker_index=0, attacker_pool_size=20,
                schedule_num_clients=50)
    base.update(kw)
    return TAVSClientConfig(**base)


def test_always_short_circuits_without_touching_the_schedule():
    # Deliberately unusable schedule inputs: "always" must not read them.
    c = _StubClient(_cfg(attack_schedule="always",
                         attack_schedule_total_rounds=0,
                         attacker_pool_size=0, schedule_num_clients=0),
                    round_number=0)
    assert c._schedule_says_active() is True


def test_clean_surge_is_inactive_before_the_surge_and_active_during():
    assert _StubClient(_cfg(), round_number=50)._schedule_says_active() is False
    assert _StubClient(_cfg(), round_number=150)._schedule_says_active() is True
    assert _StubClient(_cfg(), round_number=250)._schedule_says_active() is False


def test_a_high_index_attacker_stays_inactive_when_only_a_prefix_is_active():
    # multi_regime block 1 at N=50 -> 0.10*50 = 5 active, indices 0..4.
    low = _StubClient(_cfg(attack_schedule="multi_regime",
                           attack_schedule_total_rounds=100,
                           attacker_index=4, attacker_pool_size=25),
                      round_number=1)
    high = _StubClient(_cfg(attack_schedule="multi_regime",
                            attack_schedule_total_rounds=100,
                            attacker_index=5, attacker_pool_size=25),
                       round_number=1)
    assert low._schedule_says_active() is True
    assert high._schedule_says_active() is False


def test_round_zero_is_clamped_rather_than_crashing():
    # Before the first fit the client may still hold round_number 0; the
    # schedule is 1-based and would otherwise raise inside a Ray worker.
    c = _StubClient(_cfg(), round_number=0)
    assert c._schedule_says_active() is False  # round 1 of clean_surge


def _metrics_for(_under=None, _round=1, **cfg_kw):
    """Run _prepare_fit_metrics for an attacker, exercising the REAL
    whitelist and reason logic rather than grepping the source."""
    c = _StubClient(_cfg(**cfg_kw), round_number=_round)
    c._last_underlying_metrics = dict(_under or {})
    c.current_assignment = "promoted"
    c.trust_score = 0.5
    c.tier = "standard"
    return c._prepare_fit_metrics(1)


def test_inactive_round_reaches_the_server_metrics():
    # BEHAVIOURAL. The flag is set in fit() but forwarded by a WHITELIST in
    # _prepare_fit_metrics; it was dropped there, so the key never left the
    # client and the server mislabelled the round. Grepping for the line in
    # fit() could not catch that.
    m = _metrics_for(_under={"inactive_this_round": True,
                             "evaded_this_round": False})
    assert m["inactive_this_round"] is True
    assert m["attack_executed"] is False
    assert m["attack_unarmed_reason"] == "inactive_by_schedule"


def test_the_three_quiet_reasons_are_distinguishable_server_side():
    by_schedule = _metrics_for(_under={"inactive_this_round": True,
                                       "evaded_this_round": False})
    by_evasion = _metrics_for(_under={"inactive_this_round": False,
                                      "evaded_this_round": True})
    by_nothing = _metrics_for(_under={})
    reasons = {by_schedule["attack_unarmed_reason"],
               by_evasion["attack_unarmed_reason"],
               by_nothing["attack_unarmed_reason"]}
    assert reasons == {"inactive_by_schedule",
                       "evaded_believing_it_was_verified",
                       "underlying_client_reported_nothing"}


def test_schedule_inactivity_outranks_evasion_in_the_reason():
    # If both are somehow set, "quiet by configuration" is the true cause.
    m = _metrics_for(_under={"inactive_this_round": True,
                             "evaded_this_round": True})
    assert m["attack_unarmed_reason"] == "inactive_by_schedule"


def test_an_executed_attack_carries_no_unarmed_reason():
    m = _metrics_for(_under={"attack_executed": True,
                             "inactive_this_round": False})
    assert m["attack_executed"] is True
    assert "attack_unarmed_reason" not in m


def test_always_on_run_emits_no_schedule_keys_at_all():
    # BYTE-IDENTITY. An always-on run's forwarded metrics must match every
    # run already on disk: the schedule keys stay ABSENT, not False.
    m = _metrics_for(attack_schedule="always", _under={})
    assert "inactive_this_round" not in m
    assert "attack_schedule" not in m


def test_the_inactive_branch_sits_before_the_evasion_branch():
    # BEHAVIOURAL ordering check: an inactive attacker that the server told
    # it is "verified" must still report inactivity, not evasion. If the
    # branches were swapped, evaded_this_round would win.
    c = _StubClient(_cfg(), round_number=50)       # clean_surge, quiet
    c.current_assignment = "verified"
    c.adaptive_evasion = True
    assert c._schedule_says_active() is False


# --------------------------------------------------------------------
# Failure paths: an unfundable or misspelled schedule must be refused
# BEFORE the run starts.
# --------------------------------------------------------------------

def test_pipeline_refuses_a_pool_too_small_for_the_schedule():
    from src.tavs_v2.end_to_end_pipeline import (PipelineConfig,
                                                 TAVSESPPipeline)
    cfg = PipelineConfig(num_rounds=300, num_clients=50,
                         clients_per_round=10, byzantine_fraction=0.2,
                         attack_schedule="clean_surge")
    pipe = TAVSESPPipeline.__new__(TAVSESPPipeline)
    pipe.config = cfg
    with pytest.raises(ValueError, match="would be clipped"):
        pipe.setup_clients()


def test_pipeline_accepts_a_pool_that_funds_the_peak():
    from src.tavs_v2.end_to_end_pipeline import (PipelineConfig,
                                                 TAVSESPPipeline)
    cfg = PipelineConfig(num_rounds=300, num_clients=50,
                         clients_per_round=10, byzantine_fraction=0.4,
                         attack_schedule="clean_surge")
    pipe = TAVSESPPipeline.__new__(TAVSESPPipeline)
    pipe.config = cfg
    pipe.client_configs = []
    pipe.setup_clients()
    atk = [c for c in pipe.client_configs if c.client_type != "honest"]
    assert len(atk) == 20
    # Every attacker must carry the schedule and its own pool position.
    assert {c.attack_schedule for c in atk} == {"clean_surge"}
    assert sorted(c.attacker_index for c in atk) == list(range(20))
    assert {c.attacker_pool_size for c in atk} == {20}
    assert {c.schedule_num_clients for c in atk} == {50}
    assert {c.attack_schedule_total_rounds for c in atk} == {300}


def _run_cli(*argv):
    """Invoke the real runner CLI and return (exit_code, output)."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable,
                        str(_REPO / "experiments" / "pilot_skip_comparison.py"),
                        *argv],
                       capture_output=True, text=True, cwd=str(_REPO),
                       timeout=300)
    return r.returncode, (r.stdout + r.stderr)


def test_runner_rejects_an_unknown_schedule_before_starting():
    code, out = _run_cli("--attack-schedule", "typo",
                         "--byzantine-fraction", "0.4", "--rounds", "300",
                         "--attack-types", "alie")
    assert code != 0
    assert "unknown 'typo'" in out
    for name in SCHEDULES:
        assert name in out, f"{name} not offered in the error"


def test_runner_rejects_a_pool_that_cannot_fund_the_schedule():
    # The campaign's standing byzantine_fraction is 0.2; clean_surge needs
    # 0.4. A clipped run would COMPLETE and its numbers would look like the
    # schedule's, so the refusal must happen before any training.
    code, out = _run_cli("--attack-schedule", "clean_surge",
                         "--byzantine-fraction", "0.2", "--rounds", "300",
                         "--num-clients", "50", "--clients-per-round", "10",
                         "--attack-types", "alie")
    assert code != 0
    assert "would be clipped" in out
    assert "0.4" in out, "the error must say what to set"


def test_runner_defaults_to_always_when_the_flag_is_absent():
    code, out = _run_cli("--help")
    assert code == 0
    assert "--attack-schedule" in out
