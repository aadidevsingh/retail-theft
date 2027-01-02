"""False-alert breakdown by cue family (eval/false_alerts.py).

The families mirror rtd.cues' evidence families, so these tests pin
the grouping that matters: hand-to-body visits and their repeated
summary are one family counted once per alert, context is not
corroboration, and alerts with no cue information stay visible as
'unknown' instead of vanishing from the denominator.
"""
from eval.false_alerts import cue_family, false_alert_breakdown


def _raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ValueError mentioning {needle!r}")


def test_cue_families_match_the_evidence_grouping():
    assert cue_family("hand_at_waist") == "hand_to_body"
    assert cue_family("repeated_hand_to_body") == "hand_to_body"
    assert cue_family("stood_still") == "context"
    assert cue_family("crouching") == "corroborator"
    assert cue_family("item_concealed_pocket") == "item"
    assert cue_family("left_without_checkout") == "zone"
    assert cue_family("some_future_cue") == "other"


def test_alert_counts_once_per_family_however_many_cues():
    # Three hand-to-body cues on one alert are one piece of evidence,
    # the same double-counting rule as risk scoring.
    result = false_alert_breakdown([
        {"clip_id": "a", "time_s": 5.0,
         "cues": ["hand_at_waist", "hand_in_pocket",
                  "repeated_hand_to_body", "stood_still"]},
    ])
    assert result["false_alerts"] == 1
    assert result["by_family"]["hand_to_body"] == {
        "alerts": 1, "share": 1.0}
    assert result["by_family"]["context"]["alerts"] == 1
    assert result["by_family"]["corroborator"]["alerts"] == 0
    assert result["by_cue"] == {
        "hand_at_waist": 1, "hand_in_pocket": 1,
        "repeated_hand_to_body": 1, "stood_still": 1}


def test_cue_mappings_and_trigger_strings_both_count():
    # Runner records may carry cue mappings; the pilot benchmark
    # recorded a single trigger name per false alert.
    result = false_alert_breakdown([
        {"clip_id": "a", "time_s": 1.0,
         "cues": [{"kind": "scanning"}, {"kind": "hand_hidden"}]},
        {"clip_id": "b", "time_s": 2.0, "trigger": "hand_at_waist"},
        {"clip_id": "b", "time_s": 3.0,
         "trigger": "repeated_hand_to_body"},
    ])
    assert result["by_family"]["hand_to_body"]["alerts"] == 3
    assert result["by_family"]["corroborator"]["alerts"] == 1
    assert result["by_clip"] == {"a": 1, "b": 2}
    assert result["by_family"]["hand_to_body"]["share"] == 1.0


def test_alerts_without_cue_information_stay_visible():
    result = false_alert_breakdown([
        {"clip_id": "a", "time_s": 1.0},
        {"clip_id": "a", "time_s": 2.0, "cues": []},
        {"clip_id": "a", "time_s": 3.0, "cues": ["hand_at_waist"]},
    ])
    assert result["by_family"]["unknown"]["alerts"] == 2
    assert result["by_family"]["hand_to_body"]["share"] == 1 / 3
    assert "unknown" not in result["by_cue"]


def test_unknown_cue_kinds_are_other_not_dropped():
    result = false_alert_breakdown([
        {"clip_id": "a", "time_s": 1.0, "cues": ["brand_new_cue"]}])
    assert result["by_family"]["other"]["alerts"] == 1
    assert result["by_cue"] == {"brand_new_cue": 1}


def test_no_false_alerts_shares_are_undefined_not_zero():
    result = false_alert_breakdown([])
    assert result["false_alerts"] == 0
    assert result["by_cue"] == {} and result["by_clip"] == {}
    for family in ("hand_to_body", "context", "corroborator", "item",
                   "zone", "other", "unknown"):
        assert result["by_family"][family] == {
            "alerts": 0, "share": None}


def test_duplicate_cue_kinds_on_one_alert_count_once():
    result = false_alert_breakdown([
        {"clip_id": "a", "time_s": 1.0,
         "cues": ["crouching", "crouching"]}])
    assert result["by_cue"] == {"crouching": 1}
    assert result["by_family"]["corroborator"]["alerts"] == 1


def test_invalid_alerts_fail_loudly():
    _raises(lambda: false_alert_breakdown([{"time_s": 1.0}]), "clip_id")
    _raises(lambda: false_alert_breakdown(
        [{"clip_id": "a", "time_s": -1.0}]), "time_s")
    _raises(lambda: false_alert_breakdown(
        [{"clip_id": "a", "cues": "hand_at_waist"}]), "cues must be a list")
    _raises(lambda: false_alert_breakdown(
        [{"clip_id": "a", "cues": [{"no_kind": 1}]}]), "cue kind")
    _raises(lambda: false_alert_breakdown(
        [{"clip_id": "a", "trigger": ""}]), "trigger")
    _raises(lambda: cue_family(""), "cue kind")
