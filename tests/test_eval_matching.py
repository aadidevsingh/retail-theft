"""Alert-to-window matching (eval/matching.py): tolerance, one-to-one
assignment, and the unmatched lists precision/recall will consume."""
from eval.ground_truth import Window, parse_ground_truth
from eval.matching import match_alerts


def _gt(*windows):
    return parse_ground_truth({"version": 1, "windows": [
        {"clip_id": clip, "start_s": start, "end_s": end}
        for clip, start, end in windows]})


def _alerts(clip_id, *times):
    return [{"clip_id": clip_id, "time_s": t} for t in times]


def _raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ValueError mentioning {needle!r}")


def test_alert_inside_window_matches_with_zero_offset():
    result = match_alerts(_gt(("a", 21, 24)), _alerts("a", 22.5))
    assert result["matched"] == [{
        "clip_id": "a", "alert_time_s": 22.5,
        "window_start_s": 21.0, "window_end_s": 24.0, "offset_s": 0.0}]
    assert result["unmatched_alerts"] == []
    assert result["unmatched_windows"] == []


def test_tolerance_boundaries_are_inclusive():
    gt = _gt(("a", 21, 24))
    # Exactly tolerance_s before the start / after the end still hits;
    # a hair beyond does not, and the window then counts as missed.
    early = match_alerts(gt, _alerts("a", 18), tolerance_s=3)
    assert early["matched"][0]["offset_s"] == -3.0
    late = match_alerts(gt, _alerts("a", 27), tolerance_s=3)
    assert late["matched"][0]["offset_s"] == 3.0
    for t in (17.9, 27.1):
        result = match_alerts(gt, _alerts("a", t), tolerance_s=3)
        assert result["matched"] == []
        assert result["unmatched_alerts"] == [{"clip_id": "a", "time_s": t}]
        assert result["unmatched_windows"] == [
            {"clip_id": "a", "start_s": 21.0, "end_s": 24.0}]


def test_zero_tolerance_means_inside_only():
    gt = _gt(("a", 21, 24))
    assert match_alerts(gt, _alerts("a", 21), tolerance_s=0)["matched"]
    assert match_alerts(gt, _alerts("a", 24), tolerance_s=0)["matched"]
    assert not match_alerts(gt, _alerts("a", 20.9), tolerance_s=0)["matched"]


def test_one_window_takes_one_alert_refires_are_unmatched():
    # Five alerts on one incident: one hit, four unmatched -- a
    # re-firing detector must not inflate its hit count.
    result = match_alerts(_gt(("a", 21, 24)), _alerts("a", 22, 22.5, 23, 23.5, 24))
    assert [m["alert_time_s"] for m in result["matched"]] == [22.0]
    assert [a["time_s"] for a in result["unmatched_alerts"]] == [22.5, 23.0, 23.5, 24.0]


def test_alert_in_two_tolerances_goes_to_earliest_window():
    # Windows [10,12] and [16,18], tolerance 3: t=14 is within both
    # expanded ranges; it takes the earliest, leaving [16,18] for t=17.
    gt = _gt(("a", 10, 12), ("a", 16, 18))
    result = match_alerts(gt, _alerts("a", 17, 14), tolerance_s=3)
    assert [(m["alert_time_s"], m["window_start_s"]) for m in result["matched"]] == [
        (14.0, 10.0), (17.0, 16.0)]
    assert result["unmatched_windows"] == []


def test_alerts_on_other_or_normal_clips_are_unmatched():
    gt = _gt(("a", 21, 24))
    result = match_alerts(gt, _alerts("normal-1", 22) + _alerts("a", 100))
    assert result["matched"] == []
    assert result["unmatched_alerts"] == [
        {"clip_id": "a", "time_s": 100.0},
        {"clip_id": "normal-1", "time_s": 22.0}]
    assert len(result["unmatched_windows"]) == 1


def test_empty_inputs():
    result = match_alerts(_gt(), [])
    assert result == {"tolerance_s": 3.0, "matched": [],
                      "unmatched_alerts": [], "unmatched_windows": []}
    # All-normal ground truth: every alert is unmatched.
    result = match_alerts(_gt(), _alerts("n", 5))
    assert result["unmatched_alerts"] == [{"clip_id": "n", "time_s": 5.0}]


def test_accepts_window_iterable_and_rejects_overlap():
    windows = [Window("a", 21.0, 24.0)]
    assert match_alerts(windows, _alerts("a", 22))["matched"]
    _raises(lambda: match_alerts(
        [Window("a", 10.0, 20.0), Window("a", 15.0, 25.0)], []), "overlap")
    _raises(lambda: match_alerts([{"clip_id": "a"}], []), "expected Window")


def test_rejects_bad_tolerance_and_alerts():
    gt = _gt(("a", 21, 24))
    _raises(lambda: match_alerts(gt, [], tolerance_s=-1), "non-negative")
    _raises(lambda: match_alerts(gt, [], tolerance_s=float("nan")), "non-negative")
    _raises(lambda: match_alerts(gt, [{"time_s": 1}]), "clip_id")
    _raises(lambda: match_alerts(gt, _alerts("a", -1)), "time_s")
    _raises(lambda: match_alerts(gt, _alerts("a", True)), "time_s")
