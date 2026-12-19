import http.server
import json
import threading

import cv2

from _util import *  # noqa
from rtd.assess import assess
from rtd.cues import Cue
from rtd.notify import alert_payload, notify_async, send_webhook, slack_payload
from rtd.privacy import apply_privacy, head_box, pixelate
from rtd.scenarios import BY_NAME, run_scenario


# ------------------------------------------------------------------------------- groups
def _group_tracks(far=False, handoff=True):
    tr = BY_NAME["handoff_accomplice"].build()
    if far:  # same story, but the two people are nowhere near each other
        import rtd.scenarios as S
        a = S.person("normal", 150, 11, path=[(300, 500), (301, 500)], stops=[(0, 400)], side=1, forced=[("carry", 20, 80)])
        b = S.person("normal", 150, 12, path=[(900, 500), (901, 500)], stops=[(0, 400)], side=-1,
                     forced=[("carry", 80, 96), ("pocket", 95, 117)])
        tr = {1: a, 2: b}
    return tr


def test_handoff_is_found_between_people_who_are_close():
    mon, alerts = play(_group_tracks(), use_rules=True)
    b = [c.kind for c in mon.tracks[2].group_events]
    a = [c.kind for c in mon.tracks[1].group_events]
    assert "item_handoff_received" in b and "stood_close_to_other" in b and "item_handoff_given" in a
    assert {x.track_id for x in alerts} == {2}                   # only the person who concealed it alerts


def test_no_group_cues_between_people_far_apart():
    mon, alerts = play(_group_tracks(far=True), use_rules=True)
    assert not mon.tracks[2].group_events and not mon.tracks[1].group_events


def test_two_people_standing_together_with_nothing_happening_make_no_cues():
    import rtd.scenarios as S
    a = S.person("normal", 120, 31, path=[(300, 500), (301, 500)], stops=[(0, 400)])
    b = S.person("normal", 120, 32, path=[(352, 500), (353, 500)], stops=[(0, 400)])
    mon, alerts = play({1: a, 2: b}, use_rules=True)
    assert not alerts and not mon.tracks[1].group_events and not mon.tracks[2].group_events


# ------------------------------------------------------------------------------- assessment
def C(kind, sev, ongoing=False):
    return Cue(kind, kind, 1.0, 2.0, sev, ongoing=ongoing)


def test_confidence_reflects_independent_evidence_not_guilt():
    assert assess([C("item_concealed_pocket", .9), C("scanning", .5)], True)[0] == "high"
    assert assess([C("item_concealed_pocket", .8, ongoing=True)], True)[0] == "medium"
    assert assess([C("scanning", .5), C("stood_still", .3)], True)[0] == "low"
    assert assess([], True, model_flagged=True)[0] == "low"
    assert assess([C("left_without_checkout", .85), C("item_concealed_waist", .9)], True)[0] == "high"


def test_considerations_name_innocent_explanations_and_data_gaps():
    conf, notes = assess([C("hand_in_pocket", .4), C("scanning", .5)], item_detector_on=False)
    text = " ".join(notes).lower()
    assert "phone" in text and "companion" in text and "item detector was off" in text
    assert "cannot name" in " ".join(assess([], True, model_flagged=True)[1])
    assert "still in progress" in " ".join(assess([C("item_concealed_pocket", .8, ongoing=True)], True)[1])
    assert len(assess([C(k, .5) for k in ("scanning", "stood_still", "crouching", "hand_in_bag", "hand_in_pocket", "rapid_grabs")], True)[1]) <= 6


def test_alerts_carry_confidence_and_considerations():
    r = run_scenario(BY_NAME["pocket_theft"])
    a = r.alerts[0]
    assert a.confidence in ("high", "medium", "low") and a.considerations


# ------------------------------------------------------------------------------- privacy
def _person_det(seed=0, shift=0.0):
    class D:
        pass
    kp = synth_track("normal", 5, np.random.default_rng(seed), scale=60)[0].copy()
    kp[:, 0] += shift
    kp[:, 2] = 0.9
    d = D()
    d.kpts, d.box, d.track_id = kp, (kp[:, 0].min(), kp[:, 1].min(), kp[:, 0].max(), kp[:, 1].max()), int(shift) + 1
    return d


def _noisy_frame():
    return np.random.default_rng(0).integers(0, 255, (720, 1280, 3), dtype=np.uint8)


def test_head_box_surrounds_the_face_keypoints():
    d = _person_det()
    x1, y1, x2, y2 = head_box(d.kpts, d.box)
    nose = d.kpts[0, :2]
    assert x1 < nose[0] < x2 and y1 < nose[1] < y2
    assert (y2 - y1) < 0.3 * (d.box[3] - d.box[1]) and (x2 - x1) < 0.3 * (d.box[3] - d.box[1])   # the head, not the body


def test_pixelate_changes_only_the_region():
    img = _noisy_frame(); ref = img.copy()
    pixelate(img, (100, 100, 200, 200))
    assert np.array_equal(img[:90], ref[:90]) and not np.array_equal(img[100:200, 100:200], ref[100:200, 100:200])
    assert len(np.unique(img[100:200, 100:200].reshape(-1, 3), axis=0)) <= 25     # a coarse 5x5 mosaic


def test_blur_others_hides_bystanders_and_keeps_the_flagged_face():
    a, b = _person_det(0, 0), _person_det(1, 400)
    a.track_id, b.track_id = 1, 2
    frame = _noisy_frame(); ref = frame.copy()
    out = apply_privacy(frame, [a, b], "blur-others", flagged={1})
    assert np.array_equal(frame, ref)                                             # input is never modified
    ha, hb = (tuple(int(v) for v in head_box(d.kpts, d.box)) for d in (a, b))
    crop = lambda im, h: im[max(h[1], 0):h[3], max(h[0], 0):h[2]]
    assert np.array_equal(crop(out, ha), crop(ref, ha))                           # flagged person: untouched
    assert not np.array_equal(crop(out, hb), crop(ref, hb))                       # bystander: pixelated
    alls = apply_privacy(frame, [a, b], "blur-all", flagged={1})
    assert not np.array_equal(crop(alls, ha), crop(ref, ha))


def test_skeleton_mode_contains_no_camera_pixels():
    a = _person_det(0, 0)
    f1 = _noisy_frame()
    f2 = np.random.default_rng(99).integers(0, 255, f1.shape, dtype=np.uint8)           # a completely different "camera view"
    o1, o2 = (apply_privacy(f, [a], "skeleton", flagged={1}) for f in (f1, f2))
    assert o1.shape == f1.shape and np.array_equal(o1, o2)                              # output depends only on the skeletons
    assert len(np.unique(o1.reshape(-1, 3), axis=0)) < 1000                              # a noise frame has ~16 million colours


def test_privacy_modes_are_validated_and_none_is_a_noop():
    f = _noisy_frame()
    assert apply_privacy(f, [], "none") is f
    try:
        apply_privacy(f, [], "sharpen")
        raise AssertionError("unknown mode should fail")
    except ValueError:
        pass


# ------------------------------------------------------------------------------- notifications
class _Hook(http.server.BaseHTTPRequestHandler):
    got = []

    def do_POST(self):
        _Hook.got.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
        self.send_response(200); self.end_headers()

    def log_message(self, *a):
        pass


def _server():
    srv = http.server.HTTPServer(("127.0.0.1", 0), _Hook)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_port}/hook"


def test_webhook_payload_and_slack_format_without_blocking_or_leaking():
    _Hook.got.clear()
    srv, url = _server()
    a = run_scenario(BY_NAME["pocket_theft"]).alerts[0]
    p = alert_payload(a, {"snapshot": "x.jpg"}, camera="till-3")
    assert p["status"] == "needs_human_review" and p["camera"] == "till-3" and p["behaviours"] and p["consider"]
    assert "frame" not in p and "image" not in p and not any(isinstance(v, bytes) for v in p.values())
    notify_async(url, p).join(5)
    notify_async(url, p, fmt="slack").join(5)
    srv.shutdown()
    assert _Hook.got[0]["headline"] == p["headline"]
    assert "text" in _Hook.got[1] and "needs human review" in _Hook.got[1]["text"].lower() and "consider" in _Hook.got[1]["text"].lower()


def test_dead_webhook_never_raises():
    assert send_webhook("http://127.0.0.1:9/nothing", {"a": 1}, timeout=0.5) is False
    notify_async("http://127.0.0.1:9/nothing", {"a": 1}, timeout=0.5).join(3)
