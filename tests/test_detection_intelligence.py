import numpy as np
from _util import Detection, TheftMonitor, synth_track, times
from rtd.cues import Cue, extract_cues, corroborators, _item_state
from rtd.pose import PoseTracker
from pathlib import Path


def test_pickup_cannot_corroborate_other_hand_or_earlier_visit():
    cue = Cue("hand_at_waist", "", 3, 6, 0.5, "right")
    def sequence(side, start):
        return corroborators([cue, Cue("item_picked", "", start, 4, 0.1, side)])
    assert sequence("right", 1)
    assert not sequence("left", 1)
    assert not sequence("right", 3.5)


def test_visible_item_never_becomes_ongoing_disappearance():
    kp, _, bag = synth_track("theft", 160, np.random.default_rng(3), seg=(60, 92),
                             style="pocket_item", with_bag=True, forced=[])
    cues = extract_cues(kp[:76], times(76), np.ones((76, 2)), bag=bag[:76])
    assert any("remains visible" in c.text for c in cues)
    assert not any(c.kind.startswith("item_concealed") for c in cues)


def test_sparse_evidence_is_unknown():
    assert _item_state(np.array([np.nan, 1, 0, np.nan]), 0, 4, 0.5, 0.3) is None


def test_isolated_item_flashes_do_not_form_pickup():
    held = np.zeros((60, 2))
    held[[30, 34], 0] = 1
    kp = synth_track("normal", 60, np.random.default_rng(3), forced=[])
    assert not any(c.kind == "item_picked" for c in extract_cues(kp, times(60), held))


def test_occlusion_resets_motion_without_resetting_cooldown():
    mon = TheftMonitor(fps=10, use_rules=True, reset_gap_s=1.2)
    d = Detection(4, (0, 0, 30, 100), np.zeros((17, 3)))
    mon.update(0, 0, [d])
    mon.update(3, 0.3, [d])
    track = mon.tracks[4]
    assert len(track.frames) == 2
    track.last_alert, track.pending, track.ema = 0.3, (0, "left"), 0.99
    mon.update(22, 2.2, [d])
    assert list(track.frames) == [22] and track.last_alert == 0.3
    assert track.pending is None and track.ema is None


def test_continuity_allows_low_scores_only_for_recovery():
    tracker = PoseTracker.__new__(PoseTracker)
    tracker.enable_continuity()
    config = Path(tracker.tracker).read_text()
    assert tracker.conf == 0.1 and "new_track_thresh: 0.4" in config


def test_lingering_and_scanning_still_observed_without_false_grabs():
    from rtd.scenarios import BY_NAME, make_monitor, stream
    sc = BY_NAME["loiter_premium"]
    mon = make_monitor(sc)
    kinds = set()
    for _, _, _, alerts in stream(sc, sc.build(), mon):
        assert not alerts
        kinds.update(c.kind for c in mon.current_cues.get(1, []))
    assert {"lingering_watch", "scanning"} <= kinds
    assert "rapid_grabs" not in kinds


def test_empty_frame_skips_object_inference():
    from rtd.objects import HeldItemDetector
    detector = HeldItemDetector.__new__(HeldItemDetector)
    assert detector.annotate(None, []) == []


def test_weak_object_detection_cannot_resolve_other_wrist_incident():
    from rtd.cues import Cue
    from unittest.mock import patch
    mon = TheftMonitor(fps=10, use_rules=True, eval_every=1, min_hist_s=0)
    d = Detection(2, (0, 0, 30, 100), np.zeros((17, 3)))
    for i in range(7):
        mon.update(i, i / 10, [d])
    track = mon.tracks[2]
    track.last_alert, track.pending = 0.5, (0.3, "left")
    track.alerted_kinds.add("item_concealed")
    other = Cue("item_concealed_pocket", "test", 0.3, 0.6, 0.9, "right")
    with patch("rtd.monitor.extract_cues", return_value=[other]):
        alerts, _ = mon.update(7, 0.7, [d])
    assert not alerts and track.pending == (0.3, "left")


def test_early_check_adds_one_evaluation_without_shifting_cadence():
    d = Detection(4, (0, 0, 30, 100), np.zeros((17, 3)))
    for early in (True, False):
        mon = TheftMonitor(fps=10, use_rules=True, early_check=early)
        ticks = []
        for i in range(33):
            mon.update(i, i / 10, [d])
            if 4 in mon.evaluated_ids and i >= 24:
                ticks.append(i + 1)
        assert ticks == ([25, 28, 32] if early else [28, 32])


def test_storyboard_uses_only_the_relevant_wrist():
    from rtd.evidence import item_state, key_moments
    from rtd.cues import Cue
    from types import SimpleNamespace
    assert item_state((1, 0), side="right") == "item in hand: no"
    assert item_state((1, np.nan), side="right") == "item in hand: unknown"
    pickup = Cue("item_picked", "", 1, 2, 0.1, "left")
    pocket = Cue("item_concealed_pocket", "", 2, 4, 0.9, "right")
    story = SimpleNamespace(cues=[pickup, pocket], time_s=5)
    assert key_moments(story)[0][1] == "Before"
    pickup.side = "right"
    assert key_moments(story)[0][1] == "Item in hand"
