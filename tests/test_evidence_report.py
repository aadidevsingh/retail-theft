import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2

from _util import *  # noqa
from rtd.cues import Cue
from rtd.evidence import compose_storyboard, crop_window, item_state, key_moments, make_storyboard
from rtd.monitor import Alert, Detection
from rtd.report import build_html, group_incidents, load_rows, write_report


def A(cues, t=10.0, **kw):
    return Alert(1, t, None, (0, 0, 10, 10), "rules", 0.9, cues, "h", [], priority="P2", confidence="high",
                 incident_id="INC-001", summary="Person #1: something", **kw)


def cue(kind, t0, t1, sev=0.9, ongoing=False):
    return Cue(kind, kind, t0, t1, sev, ongoing=ongoing)


# ------------------------------------------------------------------------------- key moments
def test_a_concealment_story_starts_with_the_item_in_the_hand():
    m = key_moments(A([cue("item_picked", 6.2, 7.0, .1), cue("item_concealed_pocket", 7.0, 9.0)]))
    labels = [l for _, l in m]
    assert labels == ["Item in hand", "Hand goes in", "During", "After"]
    assert [t for t, _ in m] == sorted(t for t, _ in m) and all(t <= 10.0 for t, _ in m)
    assert 6.2 < m[0][0] <= 6.4 + 1e-6                     # item visibly in the hand, and clearly before the hand goes in


def test_without_a_pickup_the_first_frame_is_just_before():
    m = key_moments(A([cue("item_concealed_pocket", 7.0, 9.0)]))
    assert m[0][1] == "Before" and abs(m[0][0] - 5.8) < 1e-6


def test_an_unfinished_concealment_ends_on_now_and_zone_events_get_three_moments():
    assert key_moments(A([cue("item_concealed_pocket", 7.0, 9.5, ongoing=True)], t=9.5))[-1] == (9.5, "Now")
    z = key_moments(A([cue("left_without_checkout", 20.0, 20.0, .85)], t=20.0))
    assert [l for _, l in z] == ["Earlier", "Moments before", "The moment"]
    assert len(key_moments(A([], t=5.0))) == 3             # model-only alert: generic three frames


def test_moments_closer_than_half_a_second_are_merged():
    m = key_moments(A([cue("item_concealed_pocket", 7.0, 7.3)], t=7.3))
    assert all(b[0] - a[0] >= 0.5 for a, b in zip(m, m[1:]))


def test_item_state_wording():
    assert item_state(None) == "item detector off" and item_state((np.nan, np.nan)) == "item in hand: unknown"
    assert item_state((0.0, 1.0)) == "item in hand: YES" and item_state((0.0, np.nan)) == "item in hand: no"


def test_item_caption_uses_a_majority_so_one_flicker_cannot_contradict_the_story():
    flicker = (1.0, 0.0)                               # one stray detection...
    neighbours = [(0.0, 0.0)] * 6 + [flicker] + [(0.0, 0.0)] * 2
    assert item_state(flicker, neighbours) == "item in hand: no"
    held = [(1.0, 0.0)] * 6 + [(0.0, 0.0)] * 2
    assert item_state((0.0, 0.0), held) == "item in hand: YES"                    # a sustained item wins over one miss
    assert item_state((np.nan, np.nan), [(np.nan, np.nan)] * 5) == "item in hand: unknown"


# ------------------------------------------------------------------------------- storyboard
def _scene_entries(n=60, rng_seed=0, noise=True):
    """A 640x480 'camera' with a person (white box) among two decoys, for 6 seconds."""
    rng = np.random.default_rng(rng_seed)
    entries = []
    for i in range(n):
        frame = rng.integers(0, 60, (480, 640, 3), dtype=np.uint8) if noise else np.zeros((480, 640, 3), np.uint8)
        kp = synth_track("normal", 2, np.random.default_rng(0), scale=40, forced=[])[0].copy()

        def person(x, y, tid, held=None):
            k = kp.copy(); k[:, 0] += x - k[:, 0].mean(); k[:, 1] += y - k[:, 1].mean(); k[:, 2] = 0.9
            return Detection(tid, (k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), k, held)
        me = person(450, 300, 1, (1.0, 0.0) if i < 30 else (0.0, 0.0))
        dets = [me, person(120, 300, 2), person(280, 320, 3)]
        x1, y1, x2, y2 = (int(v) for v in me.box)
        frame[y1:y2, x1:x2] = 255                                   # the person we flag is a white block
        entries.append((i / 10.0, frame, dets))
    return entries


def test_storyboard_is_cropped_on_the_flagged_person_in_a_crowd():
    alert = A([cue("item_picked", 1.0, 1.8, .1), cue("item_concealed_pocket", 2.0, 4.0)], t=4.5)
    board = make_storyboard(_scene_entries(), alert, privacy="none", tile_h=240)
    assert board is not None
    n = len(key_moments(alert))
    tw = int(240 * 0.8)
    assert board.shape[1] == n * tw and board.shape[0] == 52 + 240 + 34
    tiles = board[52:52 + 240]
    for j in range(n):                                              # the white person is in the middle of every tile
        centre = tiles[100:140, j * tw + tw // 2 - 10: j * tw + tw // 2 + 10]
        assert centre.mean() > 120, j


def test_storyboard_captions_state_the_item_detector_result_per_moment():
    alert = A([cue("item_picked", 1.0, 1.8, .1), cue("item_concealed_pocket", 2.0, 4.0)], t=4.5)
    board = make_storyboard(_scene_entries(), alert, privacy="none")
    assert board is not None
    green = ((board[:, :, 1] > 200) & (board[:, :, 0] < 140)).sum()  # the green "item in hand: YES" caption exists
    assert green > 20


def test_skeleton_privacy_storyboard_contains_no_camera_pixels():
    alert = A([cue("item_concealed_pocket", 2.0, 4.0)], t=4.5)
    a = make_storyboard(_scene_entries(rng_seed=1), alert, privacy="skeleton")
    b = make_storyboard(_scene_entries(rng_seed=2), alert, privacy="skeleton")     # different "camera noise"
    assert a is not None and np.array_equal(a, b)


def test_no_footage_for_the_moments_means_no_storyboard():
    far = [(t + 100.0, f, d) for t, f, d in _scene_entries(10)]
    assert make_storyboard(far, A([cue("item_concealed_pocket", 2.0, 4.0)], t=4.5), privacy="none") is None
    assert make_storyboard([], A([]), privacy="none") is None


def test_crop_window_keeps_the_person_centred_even_at_the_frame_edge():
    x1, y1, x2, y2 = crop_window((600, 100, 640, 220), (480, 640))
    assert abs((x1 + x2) / 2 - 620) < 1 and abs((y1 + y2) / 2 - 160) < 1 and x2 > 640     # may extend past the edge (it is padded)


# ------------------------------------------------------------------------------- report
def _rows(tmp):
    img = Path(tmp) / "board.jpg"
    cv2.imwrite(str(img), np.zeros((40, 100, 3), np.uint8))
    mk = lambda **k: {"video_time_s": 10.0, "track_id": 3, "source": "rules", "priority": "P2", "confidence": "high", "incident_id": "INC-002",
                      "headline": "h", "summary": "s", "behaviours": [], "consider": [], "related": [], "where": [],
                      "evidence": {"storyboard": str(img), "clip": str(Path(tmp) / "c.mp4")}, "is_update": False, **k}
    return [mk(incident_id="INC-002", priority="P3", confidence="low", headline="a quiet one <script>alert(1)</script>"),
            mk(incident_id="INC-001", priority="P2", video_time_s=5.0, behaviours=[
                {"kind": "item_concealed_pocket", "text": "Left hand went into the pocket", "t_start": 7.0, "t_end": 9.0, "severity": 0.9}]),
            mk(incident_id="INC-001", priority="P1", video_time_s=20.0, is_update=True, source="escalation", related=[4], where=["Door"],
               headline="Reached Door after hiding an item", consider=["May have paid at another till."])]


def test_incidents_group_by_id_with_the_most_urgent_priority_first():
    inc = group_incidents(_rows(tempfile.mkdtemp()))
    assert [i["id"] for i in inc] == ["INC-001", "INC-002"]                    # P1 story before the P3 one
    first = inc[0]
    assert first["priority"] == "P1" and len(first["rows"]) == 2 and first["related"] == [4] and first["where"] == ["Door"]
    assert first["headline"] == "Reached Door after hiding an item" and first["behaviours"][0]["kind"] == "item_concealed_pocket"


def test_report_html_is_escaped_linked_relatively_and_script_free():
    d = Path(tempfile.mkdtemp())
    (d / "alerts.jsonl").write_text("\n".join(json.dumps(r) for r in _rows(d)))
    out = write_report(d)
    page = out.read_text()
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page and "<script" not in page          # log text can never run
    assert 'src="board.jpg"' in page                                                          # relative: the folder can be mailed
    assert page.index("INC-001") < page.index("INC-002") and "Consider before acting" in page and "Reached Door" in page
    assert "needs human review" in page.lower() and "not proof" in page.lower()


def test_old_logs_without_the_new_fields_still_render():
    d = Path(tempfile.mkdtemp())
    (d / "alerts.jsonl").write_text(json.dumps({"video_time_s": 3.0, "track_id": 1, "source": "rules", "headline": "old format",
                                                "behaviours": [], "evidence": {}}) + "\n")
    assert "old format" in write_report(d).read_text()


def test_report_cli_runs_on_a_real_detect_log():
    from test_pipeline import _patched_yolo, _run_script, _theft_script, _write_video
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 170)
    with _patched_yolo([_theft_script()]):
        _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules", "--held-items", "--alerts-dir", d / "alerts", "--fps", 10])
    r = subprocess.run([sys.executable, "make_report.py", "--alerts-dir", d / "alerts"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    page = (d / "alerts" / "report.html").read_text()
    incident = json.loads((d / "alerts" / "alerts.jsonl").read_text().splitlines()[0])["incident_id"]
    assert incident.startswith("INC-") and incident in page and "came out with no visible item" in page and ".storyboard.jpg" in page
