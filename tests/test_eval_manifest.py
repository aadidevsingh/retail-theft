"""Manifest loader validation (eval/manifest.py)."""
import json
import tempfile
from pathlib import Path

from eval.manifest import ManifestError, load_manifest, parse_manifest

ROOT = Path(__file__).resolve().parents[1]


def _data(**over):
    data = {"version": 1, "name": "t", "clips": [
        {"id": "a", "path": "clips/a.mp4", "label": "theft", "duration_s": 49},
        {"id": "b", "path": "/abs/b.mp4", "label": "normal"}]}
    data.update(over)
    return data


def _raises(data, needle):
    try:
        parse_manifest(data, base_dir="/data")
    except ManifestError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ManifestError mentioning {needle!r}")


def test_example_manifest_loads():
    m = load_manifest(ROOT / "eval" / "manifest.example.json")
    assert [c.id for c in m.clips] == ["shoplifting-016", "normal-001"]
    assert m.clips[0].label == "theft" and m.clips[0].duration_s == 49.0
    assert m.clips[0].path == ROOT / "eval" / "clips" / "Shoplifting016.mp4"
    assert m.total_duration_s == 169.0


def test_paths_resolve_against_manifest_dir():
    m = parse_manifest(_data(), base_dir="/data")
    assert m.clips[0].path == Path("/data/clips/a.mp4")
    assert m.clips[1].path == Path("/abs/b.mp4")  # absolute stays absolute
    assert m.total_duration_s is None  # clip b has no duration: no partial total


def test_load_manifest_round_trip_and_errors():
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.json"
        p.write_text(json.dumps(_data()))
        assert load_manifest(p).clips[0].path == Path(d) / "clips" / "a.mp4"
        p.write_text("{not json")
        try:
            load_manifest(p)
            raise AssertionError("expected ManifestError")
        except ManifestError as e:
            assert "not valid JSON" in str(e)
    try:
        load_manifest("/nonexistent/m.json")
        raise AssertionError("expected ManifestError")
    except ManifestError as e:
        assert "cannot read" in str(e)


def test_rejects_bad_version_and_shape():
    _raises(_data(version=2), "version must be 1")
    _raises(_data(clips=[]), "non-empty list")
    _raises(_data(extra=1), "unknown field")
    _raises([], "expected an object")


def test_rejects_bad_clips():
    _raises(_data(clips=[{"id": "a", "path": "x", "label": "maybe"}]), "label must be one of")
    _raises(_data(clips=[{"id": "", "path": "x", "label": "normal"}]), "'id'")
    _raises(_data(clips=[{"id": "a", "label": "normal"}]), "'path'")
    _raises(_data(clips=[{"id": "a", "path": "x", "label": "normal", "fps": 30}]),
            "unknown field")
    _raises(_data(clips=[{"id": "a", "path": "x", "label": "normal", "duration_s": 0}]),
            "duration_s must be a positive number")
    _raises(_data(clips=[{"id": "a", "path": "x", "label": "normal", "duration_s": True}]),
            "duration_s must be a positive number")


def test_rejects_duplicate_ids():
    clip = {"id": "a", "path": "x.mp4", "label": "normal"}
    _raises(_data(clips=[clip, dict(clip)]), "duplicate clip id")
