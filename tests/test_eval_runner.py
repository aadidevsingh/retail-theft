"""Batch runner with a synthetic detector stub (eval/runner.py).

No footage and no real detector: the stub returns canned alerts per
clip id, which is exactly the seam the runner was built around.
"""
import json
import tempfile
from pathlib import Path

from eval.manifest import parse_manifest
from eval.runner import read_alerts, run_manifest


def _manifest():
    return parse_manifest({"version": 1, "clips": [
        {"id": "theft-1", "path": "clips/t.mp4", "label": "theft", "duration_s": 60},
        {"id": "normal-1", "path": "clips/n.mp4", "label": "normal", "duration_s": 120},
        {"id": "quiet-1", "path": "clips/q.mp4", "label": "normal", "duration_s": 30},
    ]}, base_dir="/data")


def _stub(alerts_by_clip):
    def detector(clip):
        yield from alerts_by_clip.get(clip.id, [])
    return detector


def test_run_writes_tagged_jsonl_and_summary():
    stub = _stub({
        "theft-1": [{"time_s": 12.5, "score": 0.9, "cues": ["concealment"]},
                    {"time_s": 40.0, "score": 0.7}],
        "normal-1": [{"time_s": 5.0, "track_id": 3}],
    })
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "nested" / "alerts.jsonl"  # parent dir is created
        summary = run_manifest(_manifest(), stub, out)
        assert summary == {"clips": 3, "alerts": 3,
                           "alerts_per_clip": {"theft-1": 2, "normal-1": 1,
                                               "quiet-1": 0},
                           "out": str(out)}
        alerts = read_alerts(out)
    # Every line is tagged with its clip and label; detector fields pass through.
    assert alerts[0] == {"clip_id": "theft-1", "label": "theft", "time_s": 12.5,
                         "score": 0.9, "cues": ["concealment"]}
    assert alerts[2] == {"clip_id": "normal-1", "label": "normal",
                         "time_s": 5.0, "track_id": 3}


def test_detector_cannot_spoof_clip_tag():
    stub = _stub({"theft-1": [{"time_s": 1.0, "clip_id": "normal-1",
                               "label": "normal"}]})
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "alerts.jsonl"
        run_manifest(_manifest(), stub, out)
        (alert,) = read_alerts(out)
    assert alert["clip_id"] == "theft-1" and alert["label"] == "theft"


def test_no_alerts_still_writes_empty_file():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "alerts.jsonl"
        summary = run_manifest(_manifest(), _stub({}), out)
        assert summary["alerts"] == 0
        assert out.read_text() == "" and read_alerts(out) == []


def test_alert_without_time_s_is_rejected():
    for bad in ({"score": 0.5}, "not-a-mapping", 42):
        stub = _stub({"theft-1": [bad]})
        with tempfile.TemporaryDirectory() as d:
            try:
                run_manifest(_manifest(), stub, Path(d) / "a.jsonl")
                raise AssertionError(f"expected ValueError for {bad!r}")
            except ValueError as e:
                assert "theft-1" in str(e) and "time_s" in str(e)


def test_detector_exception_aborts_with_partial_jsonl():
    def detector(clip):
        if clip.id == "normal-1":
            raise RuntimeError("decoder died")
        yield {"time_s": 1.0}

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "alerts.jsonl"
        try:
            run_manifest(_manifest(), detector, out)
            raise AssertionError("expected RuntimeError")
        except RuntimeError:
            pass
        # The first clip's alert is on disk, but no summary was returned,
        # so the partial run cannot be mistaken for a complete one.
        assert [a["clip_id"] for a in read_alerts(out)] == ["theft-1"]


def test_read_alerts_skips_blank_lines_and_names_bad_json():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "alerts.jsonl"
        p.write_text(json.dumps({"clip_id": "a", "time_s": 1}) + "\n\n")
        assert read_alerts(p) == [{"clip_id": "a", "time_s": 1}]
        p.write_text('{"clip_id": "a"}\n{broken\n')
        try:
            read_alerts(p)
            raise AssertionError("expected ValueError")
        except ValueError as e:
            assert ":2:" in str(e) and "invalid JSON" in str(e)
