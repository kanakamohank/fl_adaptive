r"""Detection delay: rounds from first executed attack to first flag.

WHY THIS FILE EXISTS
The schedule's whole claim is verification cost traded against detection
delay (docs/ANALYSIS.md P0.1), and until now nothing measured the second
axis -- `grep detection_delay src/ experiments/` returned nothing, so every
delay figure in the project was analytical. These tests pin the properties
the instrument must have for that axis to mean anything:

  1. a client that never attacks is not "at risk" and never appears
  2. an attacker never flagged is CENSORED, not given a delay of 0 or
     silently dropped from the denominator
  3. means are over detected clients only, are NAMED as such, and the
     censoring rate is reported beside them
  4. both clocks are recorded -- communication rounds and appearance-rounds
     -- because conflating them understates exposure ~5x at 10-of-50
  5. the first flag wins; later flags do not move the delay
  6. a flag BEFORE any attack does not start the clock
  7. the flag that stops the clock is the same event that resets the streak
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))


class _Strategy:
    """The delay logic in isolation, driven exactly as the strategy drives it.

    Mirrors the two call sites in TavsEspStrategy.aggregate_fit: the metrics
    loop that starts/advances the clocks, and the outlier loop that stops
    them. The summary method itself is the REAL one, bound from the class,
    so the arithmetic under test is production code and not a copy.
    """

    def __init__(self):
        self._detection_delay = {}

    def observe(self, server_round, submissions, outliers=()):
        """submissions: {cid: attack_executed_bool}; outliers: flagged cids."""
        for cid, executed in submissions.items():
            d = self._detection_delay.get(cid)
            if d is None:
                d = self._detection_delay[cid] = {
                    "first_attack_round": None,
                    "first_flag_round": None,
                    "appearances_since_first_attack": 0,
                    "attacked_rounds": 0,
                    "flagged": False,
                    "last_round_observed": None,
                }
            d["last_round_observed"] = server_round
            if executed:
                d["attacked_rounds"] += 1
                if d["first_attack_round"] is None:
                    d["first_attack_round"] = server_round
            if d["first_attack_round"] is not None and not d["flagged"]:
                d["appearances_since_first_attack"] += 1
        for cid in outliers:
            d = self._detection_delay.get(cid)
            if d is not None and d["first_attack_round"] is not None \
                    and not d["flagged"]:
                d["flagged"] = True
                d["first_flag_round"] = server_round


def _summary(st):
    from src.tavs_v2.tavs_esp_strategy import TavsEspStrategy
    return TavsEspStrategy.detection_delay_summary(st)


# ---- 1. only attackers are at risk -----------------------------------
def test_honest_clients_never_enter_the_population():
    st = _Strategy()
    for r in (1, 2, 3):
        st.observe(r, {"h0": False, "h1": False})
    s = _summary(st)
    assert s["attackers_at_risk"] == 0
    assert s["per_client"] == {}
    assert s["censoring_rate"] is None
    assert s["mean_delay_comm_rounds_detected_only"] is None


def test_an_honest_client_flagged_as_a_false_positive_is_not_counted():
    """A false positive must not create a delay row out of nothing."""
    st = _Strategy()
    st.observe(1, {"h0": False}, outliers=["h0"])
    s = _summary(st)
    assert s["attackers_at_risk"] == 0, "FP on an honest client became a row"


# ---- 2/3. censoring ---------------------------------------------------
def test_undetected_attacker_is_censored_not_given_zero_delay():
    st = _Strategy()
    for r in (1, 2, 3, 4):
        st.observe(r, {"a0": True})
    s = _summary(st)
    assert s["attackers_at_risk"] == 1
    assert s["detected"] == 0
    assert s["censored"] == 1
    assert s["censoring_rate"] == 1.0
    row = s["per_client"]["a0"]
    assert row["flagged"] is False
    assert row["delay_comm_rounds"] is None, "censored client given a delay"
    assert row["delay_appearances"] is None
    assert s["mean_delay_comm_rounds_detected_only"] is None


def test_mean_excludes_censored_and_the_rate_is_reported():
    r"""The survivorship trap, pinned.

    a0 is caught fast, a1 is never caught. A mean over both as if a1 had
    some finite delay would flatter the detector; a mean over a0 alone is
    correct ONLY if the censoring rate travels with it.
    """
    st = _Strategy()
    st.observe(1, {"a0": True, "a1": True})
    st.observe(2, {"a0": True, "a1": True}, outliers=["a0"])
    for r in (3, 4, 5):
        st.observe(r, {"a1": True})
    s = _summary(st)
    assert s["attackers_at_risk"] == 2
    assert s["detected"] == 1 and s["censored"] == 1
    assert s["censoring_rate"] == 0.5
    assert s["mean_delay_comm_rounds_detected_only"] == 1.0
    # Censored exposure must survive, or the censoring rate is
    # uninterpretable and no unbiased estimator can be computed.
    assert s["censored_exposure_appearances"] == 5, \
        "a1's five at-risk appearances were discarded"
    assert s["total_exposure_appearances"] == 7
    assert abs(s["hazard_per_appearance"] - 1 / 7) < 1e-9
    assert s["per_client"]["a1"]["exposure_appearances"] == 5
    assert s["per_client"]["a1"]["last_round_observed"] == 5


# ---- 4. two clocks ----------------------------------------------------
def test_appearance_and_communication_clocks_differ_when_sampling_is_sparse():
    r"""The conflation that understates exposure.

    The attacker attacks at round 1, is sampled only every 5th round, and is
    flagged at round 16. Communication-round delay is 15; appearance-round
    delay is 4 (rounds 1, 6, 11, 16). Quoting the appearance figure as
    wall-clock would understate exposure by ~4x.
    """
    st = _Strategy()
    for r in (1, 6, 11, 16):
        st.observe(r, {"a0": True}, outliers=["a0"] if r == 16 else [])
    row = _summary(st)["per_client"]["a0"]
    assert row["delay_comm_rounds"] == 15
    assert row["delay_appearances"] == 4
    assert row["delay_comm_rounds"] > row["delay_appearances"]


def test_same_round_detection_counts_as_one_appearance_not_zero():
    """Flagged on the first attacking round: it still got one shot in."""
    st = _Strategy()
    st.observe(7, {"a0": True}, outliers=["a0"])
    row = _summary(st)["per_client"]["a0"]
    assert row["delay_comm_rounds"] == 0
    assert row["delay_appearances"] == 1


# ---- 5/6. clock start and stop ---------------------------------------
def test_first_flag_wins_and_later_flags_do_not_move_it():
    st = _Strategy()
    st.observe(1, {"a0": True})
    st.observe(2, {"a0": True}, outliers=["a0"])
    st.observe(3, {"a0": True}, outliers=["a0"])
    st.observe(9, {"a0": True}, outliers=["a0"])
    row = _summary(st)["per_client"]["a0"]
    assert row["first_flag_round"] == 2
    assert row["delay_comm_rounds"] == 1
    assert row["delay_appearances"] == 2


def test_a_flag_before_any_attack_does_not_start_the_clock():
    r"""An attacker that stood down, was flagged anyway, then attacked.

    The delay must be measured from the ATTACK, not from an earlier false
    positive -- otherwise an unlucky honest-behaving round would hand the
    defence a free head start.
    """
    st = _Strategy()
    st.observe(1, {"a0": False}, outliers=["a0"])     # flagged, not attacking
    st.observe(2, {"a0": True})                        # first real attack
    st.observe(5, {"a0": True}, outliers=["a0"])
    row = _summary(st)["per_client"]["a0"]
    assert row["first_attack_round"] == 2
    assert row["first_flag_round"] == 5
    assert row["delay_comm_rounds"] == 3


def test_unarmed_rounds_do_not_count_as_attacks():
    """attack_executed=False (evasion, or an unarmed attack) is not an attack."""
    st = _Strategy()
    st.observe(1, {"a0": False})
    st.observe(2, {"a0": False})
    s = _summary(st)
    assert s["attackers_at_risk"] == 0
    st.observe(3, {"a0": True})
    assert _summary(st)["per_client"]["a0"]["first_attack_round"] == 3


def test_attacked_rounds_counts_every_executed_attack():
    st = _Strategy()
    st.observe(1, {"a0": True})
    st.observe(2, {"a0": False})
    st.observe(3, {"a0": True})
    assert _summary(st)["per_client"]["a0"]["attacked_rounds"] == 2


# ---- median and multi-client aggregation ------------------------------
def test_median_is_reported_and_is_over_detected_clients():
    st = _Strategy()
    # delays of 1, 2 and 3 appearance-rounds, plus one censored client
    plan = {"a1": 1, "a2": 2, "a3": 3}
    for cid, k in plan.items():
        for r in range(1, k + 1):
            st.observe(r, {cid: True}, outliers=[cid] if r == k else [])
    for r in (1, 2, 3, 4):
        st.observe(r, {"a4": True})
    s = _summary(st)
    assert s["attackers_at_risk"] == 4 and s["detected"] == 3
    assert s["censored"] == 1 and s["censoring_rate"] == 0.25
    assert s["median_delay_appearances_detected_only"] == 2
    assert abs(s["mean_delay_appearances_detected_only"] - 2.0) < 1e-9


def test_summary_is_json_serialisable():
    import json
    st = _Strategy()
    st.observe(1, {"a0": True})
    st.observe(3, {"a0": True}, outliers=["a0"])
    round_trip = json.loads(json.dumps(_summary(st)))
    assert round_trip["per_client"]["a0"]["delay_comm_rounds"] == 2


def test_pipeline_results_carries_the_field():
    from src.tavs_v2.end_to_end_pipeline import PipelineResults
    assert "detection_delay" in PipelineResults.__dataclass_fields__


def test_pipeline_actually_populates_the_field():
    """The dataclass field existing is not enough; the kwarg must be passed.

    Dropping `detection_delay=...` at the construction site would leave the
    field defaulting to {} forever and the earlier test would still pass.
    """
    import inspect
    from src.tavs_v2 import end_to_end_pipeline as eep
    src = inspect.getsource(eep)
    assert "detection_delay=(" in src, \
        "PipelineResults is never given a detection_delay value"
    assert "detection_delay_summary()" in src, \
        "the summary method is never called by the pipeline"


# ---- the stand-in must not drift from the real call sites -------------
def test_standin_matches_the_production_call_sites():
    r"""Pin the stand-in against aggregate_fit's own source.

    The tests above drive a local mirror of the two call sites, so a
    regression in `aggregate_fit` itself -- deleting the blocks, changing
    the key space, moving the stop loop -- would not fail them. This test
    closes the worst of that gap by asserting the production source still
    contains the exact operations the mirror imitates. It is a source
    check, not a behaviour check, and it is here because the alternative
    (standing up Flower proxies and a full aggregate_fit) costs more than
    it returns for this instrument.
    """
    import inspect
    from src.tavs_v2.tavs_esp_strategy import TavsEspStrategy
    src = inspect.getsource(TavsEspStrategy.aggregate_fit)

    # clocks are keyed on str(proxy.cid) and stopped on str(cid) from the
    # outlier set -- str() on BOTH sides, which is what makes the join work
    assert "_cid = str(_proxy.cid)" in src, "clock key changed"
    assert "self._detection_delay.get(str(_cid))" in src, \
        "stop-loop lookup changed; a key-space mismatch would censor everyone"

    # the clock only starts on an EXECUTED attack
    assert 'if _m.get("attack_executed"):' in src
    assert '_d["first_attack_round"] = server_round' in src

    # the stop loop must iterate the final outlier set, and must run BEFORE
    # update_trust so the flag that stops the clock is the same event that
    # resets the streak
    assert "for _cid in outliers:" in src
    stop = src.index("for _cid in outliers:")
    trust = src.index("self.scheduler.update_trust(")
    assert stop < trust, \
        "clock stop moved after update_trust; it is no longer the same event"

    # and the mirror's field set must match the production one
    for field in ("first_attack_round", "first_flag_round",
                  "appearances_since_first_attack", "attacked_rounds",
                  "flagged", "last_round_observed"):
        assert field in src, f"production no longer tracks {field}"
        assert field in inspect.getsource(_Strategy.observe), \
            f"stand-in has drifted: missing {field}"


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    sys.exit(1 if failed else 0)
