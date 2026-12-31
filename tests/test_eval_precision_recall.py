"""Precision/recall (eval/precision_recall.py): TP/FP/FN counts,
undefined ratios staying None, and the per-clip breakdown."""
from eval.ground_truth import parse_ground_truth
from eval.precision_recall import precision_recall, score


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


def test_counts_and_ratios_from_a_mixed_run():
    # Two windows on "a", one on "b". Alerts hit one "a" window,
    # miss the other, fire once on normal clip "n", never reach "b":
    # TP=1, FP=1, FN=2.
    gt = _gt(("a", 10, 12), ("a", 30, 32), ("b", 5, 7))
    result = score(gt, _alerts("a", 11) + _alerts("n", 3))
    assert (result["tp"], result["fp"], result["fn"]) == (1, 1, 2)
    assert result["precision"] == 0.5
    assert result["recall"] == 1 / 3
    assert abs(result["f1"] - 0.4) < 1e-12
    assert result["tolerance_s"] == 3.0


def test_perfect_run_scores_one():
    result = score(_gt(("a", 10, 12)), _alerts("a", 11))
    assert result["precision"] == result["recall"] == result["f1"] == 1.0


def test_no_alerts_means_no_precision_not_perfect_precision():
    result = score(_gt(("a", 10, 12)), [])
    assert result["precision"] is None
    assert result["recall"] == 0.0
    assert result["f1"] is None


def test_no_windows_means_no_recall():
    # All-normal ground truth: every alert is a false alert, and
    # recall is undefined rather than 0 -- nothing was there to catch.
    result = score(_gt(), _alerts("n", 5, 9))
    assert (result["tp"], result["fp"], result["fn"]) == (0, 2, 0)
    assert result["precision"] == 0.0
    assert result["recall"] is None
    assert result["f1"] is None


def test_empty_run_is_all_undefined():
    result = score(_gt(), [])
    assert (result["tp"], result["fp"], result["fn"]) == (0, 0, 0)
    assert result["precision"] is None
    assert result["recall"] is None
    assert result["f1"] is None
    assert result["per_clip"] == {}


def test_alerts_and_windows_but_no_match_scores_zero():
    result = score(_gt(("a", 10, 12)), _alerts("a", 100))
    assert result["precision"] == 0.0
    assert result["recall"] == 0.0
    assert result["f1"] == 0.0


def test_refires_count_against_precision():
    # One incident, three alerts on it: matching keeps one hit, the
    # re-fires are false positives, so precision is 1/3 not 1.
    result = score(_gt(("a", 10, 12)), _alerts("a", 10.5, 11, 11.5))
    assert (result["tp"], result["fp"], result["fn"]) == (1, 2, 0)
    assert result["precision"] == 1 / 3
    assert result["recall"] == 1.0


def test_per_clip_breakdown_only_lists_clips_with_evidence():
    gt = _gt(("a", 10, 12), ("b", 5, 7))
    result = score(gt, _alerts("a", 11) + _alerts("n", 3))
    assert sorted(result["per_clip"]) == ["a", "b", "n"]
    assert result["per_clip"]["a"]["precision"] == 1.0
    assert result["per_clip"]["a"]["recall"] == 1.0
    # "b": window missed, no alerts -> recall 0, precision undefined.
    assert result["per_clip"]["b"]["recall"] == 0.0
    assert result["per_clip"]["b"]["precision"] is None
    # "n": alert on a normal clip -> precision 0, recall undefined.
    assert result["per_clip"]["n"]["precision"] == 0.0
    assert result["per_clip"]["n"]["recall"] is None


def test_tolerance_flows_through_to_the_score():
    gt = _gt(("a", 10, 12))
    # 2s after the window ends: a hit at the default 3s tolerance,
    # a miss plus a false alert at zero tolerance.
    assert score(gt, _alerts("a", 14))["tp"] == 1
    strict = score(gt, _alerts("a", 14), tolerance_s=0)
    assert (strict["tp"], strict["fp"], strict["fn"]) == (0, 1, 1)
    assert strict["tolerance_s"] == 0.0


def test_rejects_malformed_match_results():
    _raises(lambda: precision_recall([]), "mapping")
    _raises(lambda: precision_recall({"matched": []}), "unmatched_alerts")
    _raises(lambda: precision_recall({
        "matched": [{"time_s": 1}], "unmatched_alerts": [],
        "unmatched_windows": []}), "clip_id")
    # A hand-built result without tolerance_s still scores.
    result = precision_recall({
        "matched": [{"clip_id": "a"}], "unmatched_alerts": [],
        "unmatched_windows": []})
    assert result["precision"] == 1.0
    assert "tolerance_s" not in result
