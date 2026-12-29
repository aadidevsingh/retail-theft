"""UCF pilot adapter (eval/ucf_pilot.py): committed benchmark output
converted into harness manifest/alerts, with consistency validation.
"""
import json
import tempfile
from pathlib import Path

from eval.metrics import summarize
from eval.ucf_pilot import load_pilot, pilot_report


def _raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ValueError mentioning {needle!r}")


def test_committed_pilot_at_default_threshold():
    manifest, alerts, metrics = load_pilot()
    assert len(manifest.clips) == 12
    labels = [c.label for c in manifest.clips]
    assert labels.count("normal") == 4 and labels.count("theft") == 8
    # Sampled seconds from results.json, as in docs/PILOT.md (11.31 min).
    assert abs(manifest.total_duration_s - 678.6) < 1e-6
    assert len(alerts) == 5
    assert all(a["label"] == "theft" for a in alerts)
    assert metrics["caught"] == 3 and metrics["incidents"] == 10
    summary = summarize(manifest, alerts)
    assert summary["alerts_per_clip"]["Shoplifting001_x264"] == 2
    assert summary["per_label"]["normal"]["alerts"] == 0
    assert abs(summary["per_label"]["normal"]["duration_s"] - 194.2) < 1e-6
    assert abs(summary["alerts_per_camera_hour"] - 5 / 0.1885) < 1e-6


def test_other_thresholds_convert_their_own_alerts():
    _, alerts_065, _ = load_pilot(threshold=0.65)
    _, alerts_085, _ = load_pilot(threshold=0.85)
    assert len(alerts_065) == 13
    assert sum(a["label"] == "normal" for a in alerts_065) == 1
    assert alerts_085 == []


def test_unknown_threshold_lists_available():
    _raises(lambda: load_pilot(threshold=0.5), "available: [0.65, 0.75, 0.85]")


def _write_benchmark(directory, sources, clips):
    directory = Path(directory)
    (directory / "sources.csv").write_text(
        "folder,file,sha256,frames\n" + "".join(
            f"{folder},{filename},x,30\n" for folder, filename in sources))
    (directory / "results.json").write_text(json.dumps(
        [{"threshold": 0.75, "metrics": {}, "clips": clips}]))


def test_sources_results_mismatch_is_rejected():
    with tempfile.TemporaryDirectory() as d:
        _write_benchmark(d, [("theft", "A_x264.mp4")],
                         [{"video": "B_x264", "seconds": 10,
                           "alert_times_s": []}])
        _raises(lambda: load_pilot(d), "disagree on clips")


def test_alert_outside_clip_is_rejected():
    with tempfile.TemporaryDirectory() as d:
        _write_benchmark(d, [("normal", "N_x264.mp4")],
                         [{"video": "N_x264", "seconds": 10,
                           "alert_times_s": [11.0]}])
        _raises(lambda: load_pilot(d), "outside clip duration")


def test_report_carries_provenance_and_caveats():
    report = pilot_report()
    assert report["threshold"] == 0.75
    assert "not fresh inference" in report["provenance"]
    assert any("uninformative" in c for c in report["caveats"])
    assert report["summary"]["alerts"] == 5
    assert len(report["clips"]) == 12 and len(report["alerts"]) == 5
