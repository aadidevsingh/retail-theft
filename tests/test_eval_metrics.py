"""Alert-rate metrics (eval/metrics.py): per-camera-hour rates,
cooldown collapsing, and the edge cases that skew them if mishandled.
"""
from eval.manifest import parse_manifest
from eval.metrics import alerts_per_camera_hour, collapse_cooldown, summarize


def _manifest(clips=None):
    return parse_manifest({"version": 1, "clips": clips or [
        {"id": "theft-1", "path": "t.mp4", "label": "theft", "duration_s": 1800},
        {"id": "normal-1", "path": "n.mp4", "label": "normal", "duration_s": 1800},
    ]}, base_dir="/data")


def _alerts(clip_id, *times):
    return [{"clip_id": clip_id, "time_s": t} for t in times]


def _raises(fn, needle):
    try:
        fn()
    except ValueError as e:
        assert needle in str(e), f"{needle!r} not in {e}"
    else:
        raise AssertionError(f"expected ValueError mentioning {needle!r}")


def test_alerts_per_camera_hour():
    assert alerts_per_camera_hour(6, 3600) == 6.0       # 6 alerts, 1 hour
    assert alerts_per_camera_hour(6, 1800) == 12.0      # same alerts, half hour
    assert alerts_per_camera_hour(0, 3600) == 0.0
    assert alerts_per_camera_hour(6, None) is None      # unknown duration


def test_zero_or_negative_duration_raises():
    # Zero duration is a data bug: a rate would divide by ~zero and
    # report an absurd noise number instead of failing loudly.
    _raises(lambda: alerts_per_camera_hour(1, 0), "must be positive")
    _raises(lambda: alerts_per_camera_hour(1, -60), "must be positive")
    _raises(lambda: alerts_per_camera_hour(-1, 3600), "non-negative int")


def test_cooldown_collapses_refires_per_clip():
    alerts = _alerts("a", 0, 5, 9, 30) + _alerts("b", 3, 4)
    kept = collapse_cooldown(alerts, cooldown_s=10)
    # Clip a: 0 kept, 5 and 9 inside its window, 30 is a new event.
    # Clip b has its own window: 3 kept, 4 collapsed.
    assert [(a["clip_id"], a["time_s"]) for a in kept] == [
        ("a", 0), ("a", 30), ("b", 3)]


def test_cooldown_window_runs_from_last_kept_not_last_seen():
    # 8 is collapsed into 0's window; 16 must survive because the
    # window is anchored at the last KEPT alert (0), not at 8 —
    # otherwise a steadily re-firing detector would suppress forever.
    kept = collapse_cooldown(_alerts("a", 0, 8, 16), cooldown_s=10)
    assert [a["time_s"] for a in kept] == [0, 16]
    # Exactly at the boundary still counts as the same event.
    kept = collapse_cooldown(_alerts("a", 0, 10, 20), cooldown_s=10)
    assert [a["time_s"] for a in kept] == [0, 20]


def test_cooldown_zero_and_unsorted_input():
    kept = collapse_cooldown(_alerts("a", 30, 0, 30, 10), cooldown_s=0)
    # Sorted on output; the duplicate timestamp collapses to one event.
    assert [a["time_s"] for a in kept] == [0, 10, 30]
    _raises(lambda: collapse_cooldown([], cooldown_s=-1), "non-negative")


def test_summarize_rates_and_label_split():
    alerts = _alerts("theft-1", 100, 200, 300) + _alerts("normal-1", 50)
    s = summarize(_manifest(), alerts)
    assert s["clips"] == 2 and s["duration_s"] == 3600.0
    assert s["camera_hours"] == 1.0
    assert s["alerts_raw"] == s["alerts"] == 4
    assert s["alerts_per_camera_hour"] == 4.0
    assert s["alerts_per_clip"] == {"theft-1": 3, "normal-1": 1}
    # The normal-footage rate is the false-alert number: 1 per half hour.
    assert s["per_label"]["normal"]["alerts_per_camera_hour"] == 2.0
    assert s["per_label"]["theft"]["alerts_per_camera_hour"] == 6.0


def test_summarize_applies_cooldown_to_rates_not_raw_count():
    alerts = _alerts("theft-1", 0, 2, 4, 6, 100)  # one burst + one later
    s = summarize(_manifest(), alerts, cooldown_s=10)
    assert s["alerts_raw"] == 5 and s["alerts"] == 2
    assert s["alerts_per_camera_hour"] == 2.0


def test_summarize_unknown_duration_gives_none_rates():
    manifest = _manifest([
        {"id": "theft-1", "path": "t.mp4", "label": "theft", "duration_s": 1800},
        {"id": "normal-1", "path": "n.mp4", "label": "normal"},  # no duration
    ])
    s = summarize(manifest, _alerts("normal-1", 5))
    assert s["duration_s"] is None and s["camera_hours"] is None
    assert s["alerts_per_camera_hour"] is None
    assert s["per_label"]["normal"]["alerts_per_camera_hour"] is None
    # The label whose durations are all known still gets a real rate.
    assert s["per_label"]["theft"]["alerts_per_camera_hour"] == 0.0


def test_summarize_rejects_bad_alerts():
    m = _manifest()
    _raises(lambda: summarize(m, _alerts("nope", 1)), "unknown clip")
    _raises(lambda: summarize(m, _alerts("theft-1", -1)), "time_s")
    _raises(lambda: summarize(m, [{"clip_id": "theft-1"}]), "time_s")
    _raises(lambda: summarize(m, ["junk"]), "must be a mapping")
