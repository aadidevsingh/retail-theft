from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np

from evaluate import load_videos, score
from rtd.scenarios import BY_NAME, run_scenario


def measure(events, times):
    video = dict(label=1, name="v", duration=30)
    alerts = [SimpleNamespace(time_s=t, track_id=1, cues=[], is_update=False) for t in times]
    return score([(video, alerts)], {"v": events})


def test_overlapping_tolerances_do_not_double_count():
    m = measure([(9, 10, 1), (14, 15, 1)], [12])
    assert m["caught"] == 1 and m["recall"] == 0.5


def test_assignment_keeps_constrained_hit():
    assert measure([(5, 15, None), (5, 6, 1)], [5, 14])["caught"] == 2


def test_wrong_track_and_duplicate_are_unmatched():
    m = measure([(5, 6, 1), (10, 12, 2)], [5, 6, 12])
    assert m["false_alerts"] == 2 and m["caught"] == 1


def test_full_duration_even_without_tracks():
    with TemporaryDirectory() as d:
        np.savez(f"{d}/empty.npz", video="empty", fps=10, label=0, frame_count=500)
        assert load_videos(d)[0]["duration"] == 50


def test_separate_runs_produce_distinct_incidents():
    a, b = [run_scenario(BY_NAME["conceal_then_exit"]).alerts for _ in range(2)]
    assert a[0].incident_id != b[0].incident_id

