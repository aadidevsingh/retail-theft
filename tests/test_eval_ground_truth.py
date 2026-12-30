"""Ground-truth window loader validation (eval/ground_truth.py)."""
import json
import tempfile
from pathlib import Path

from eval.ground_truth import (
    GroundTruthError, load_ground_truth, parse_ground_truth)
from eval.manifest import load_manifest, parse_manifest

ROOT = Path(__file__).resolve().parents[1]


def _data(windows=None, **over):
    data = {"version": 1, "name": "t", "windows": windows if windows is not None else [
        {"clip_id": "b", "start_s": 10, "end_s": 14},
        {"clip_id": "a", "start_s": 21, "end_s": 24, "label": "theft"},
        {"clip_id": "a", "start_s": 40, "end_s": 42},
    ]}
    data.update(over)
    return data


def _manifest():
    return parse_manifest({"version": 1, "clips": [
        {"id": "a", "path": "a.mp4", "label": "theft", "duration_s": 49},
        {"id": "b", "path": "b.mp4", "label": "theft"},
        {"id": "n", "path": "n.mp4", "label": "normal", "duration_s": 60},
    ]}, base_dir="/data")


def _raises(data, needle, manifest=None):
    try:
        parse_ground_truth(data, manifest=manifest)
    except GroundTruthError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected GroundTruthError mentioning {needle!r}")


def test_windows_sorted_and_grouped():
    gt = parse_ground_truth(_data(), manifest=_manifest())
    assert [(w.clip_id, w.start_s) for w in gt.windows] == [
        ("a", 21.0), ("a", 40.0), ("b", 10.0)]
    assert gt.windows[0].label == "theft" and gt.windows[0].duration_s == 3.0
    assert [w.start_s for w in gt.by_clip()["a"]] == [21.0, 40.0]
    assert gt.total_duration_s == 9.0


def test_empty_windows_is_valid_all_normal_truth():
    gt = parse_ground_truth(_data(windows=[]))
    assert gt.windows == () and gt.total_duration_s == 0.0


def test_example_loads_against_example_manifest():
    manifest = load_manifest(ROOT / "eval" / "manifest.example.json")
    gt = load_ground_truth(
        ROOT / "eval" / "ground_truth.example.json", manifest=manifest)
    assert [(w.clip_id, w.start_s, w.end_s) for w in gt.windows] == [
        ("shoplifting-016", 21.0, 24.0)]


def test_load_round_trip_and_errors():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "gt.json"
        p.write_text(json.dumps(_data()))
        assert len(load_ground_truth(p).windows) == 3
        p.write_text("{not json")
        try:
            load_ground_truth(p)
            raise AssertionError("expected GroundTruthError")
        except GroundTruthError as e:
            assert "not valid JSON" in str(e)
    try:
        load_ground_truth("/nonexistent/gt.json")
        raise AssertionError("expected GroundTruthError")
    except GroundTruthError as e:
        assert "cannot read" in str(e)


def test_rejects_bad_shape_and_windows():
    _raises(_data(version=2), "version must be 1")
    _raises(_data(windows={}), "windows must be a list")
    _raises(_data(extra=1), "unknown field")
    _raises([], "expected an object")
    _raises(_data(windows=[{"clip_id": "", "start_s": 0, "end_s": 1}]), "'clip_id'")
    _raises(_data(windows=[{"clip_id": "a", "start_s": -1, "end_s": 1}]), "start_s must be >= 0")
    _raises(_data(windows=[{"clip_id": "a", "start_s": 5, "end_s": 5}]), "must be after start_s")
    _raises(_data(windows=[{"clip_id": "a", "start_s": True, "end_s": 5}]), "finite number")
    _raises(_data(windows=[{"clip_id": "a", "start_s": 0, "end_s": float("inf")}]), "finite number")
    _raises(_data(windows=[{"clip_id": "a", "start_s": 0, "end_s": 5, "label": "normal"}]),
            "label must be one of")
    _raises(_data(windows=[{"clip_id": "a", "start_s": 0, "end_s": 5, "fps": 30}]),
            "unknown field")


def test_rejects_overlapping_windows_but_allows_touching():
    _raises(_data(windows=[
        {"clip_id": "a", "start_s": 10, "end_s": 20},
        {"clip_id": "a", "start_s": 15, "end_s": 25}]), "overlap")
    gt = parse_ground_truth(_data(windows=[
        {"clip_id": "a", "start_s": 10, "end_s": 20},
        {"clip_id": "a", "start_s": 20, "end_s": 25},
        {"clip_id": "b", "start_s": 15, "end_s": 25}]))  # other clip may overlap in time
    assert len(gt.windows) == 3


def test_manifest_cross_checks():
    manifest = _manifest()
    _raises(_data(windows=[{"clip_id": "ghost", "start_s": 0, "end_s": 1}]),
            "unknown clip", manifest=manifest)
    _raises(_data(windows=[{"clip_id": "n", "start_s": 0, "end_s": 1}]),
            "labelled normal", manifest=manifest)
    _raises(_data(windows=[{"clip_id": "a", "start_s": 45, "end_s": 50}]),
            "exceeds clip duration", manifest=manifest)
    # Unknown duration (clip b): no duration check is invented.
    gt = parse_ground_truth(
        _data(windows=[{"clip_id": "b", "start_s": 500, "end_s": 510}]),
        manifest=manifest)
    assert gt.windows[0].end_s == 510.0
