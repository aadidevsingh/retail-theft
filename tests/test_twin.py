import tempfile
from pathlib import Path
from types import SimpleNamespace

import cv2

from _util import *  # noqa
from rtd.monitor import Alert, Detection
from rtd.storescan import Finding
from rtd.twin import ALERT, OK, WATCH, append_panel, foot_position, render_twin, risk_colour
from rtd.zones import Scene

FRAME = (1280, 720)
ZONES = {"zones": [{"name": "Tills", "role": "checkout", "polygon": [[0.55, 0.60], [0.80, 0.60], [0.80, 0.90], [0.55, 0.90]]},
                   {"name": "Door", "role": "exit", "polygon": [[0.86, 0.40], [1.00, 0.40], [1.00, 0.95], [0.86, 0.95]]}]}


def _person(tid=1, box=(620, 300, 660, 360), risk=0.1, alerted=False):
    return {"track_id": tid, "box": box, "risk": risk, "alerted": alerted}


# ------------------------------------------------------------------------------- the panel itself
def test_an_empty_store_still_renders_a_panel():
    panel = render_twin(FRAME)
    assert panel.shape == (640, 440, 3) and panel.dtype == np.uint8
    assert np.array_equal(panel, render_twin(FRAME))                    # pure function: same input, same panel
    assert render_twin(FRAME, panel_size=(300, 300)).shape == (300, 300, 3)


def test_risk_colour_bands_and_the_alert_override():
    assert risk_colour(0.0) == OK and risk_colour(0.44) == OK and risk_colour(None) == OK
    assert risk_colour(0.45) == WATCH and risk_colour(0.74) == WATCH
    assert risk_colour(0.75) == ALERT and risk_colour(0.1, alerted=True) == ALERT   # alerted always wins
    assert foot_position((100, 50, 200, 400)) == (150.0, 400.0)         # bottom-centre: where they stand


def test_people_are_dots_at_their_foot_position_coloured_by_risk():
    calm = render_twin(FRAME, [_person()])                              # foot (640, 360): the middle of the frame
    assert tuple(calm[148, 220]) == OK                                  # ...is the middle of the map
    hot = render_twin(FRAME, [_person(risk=0.9, alerted=True)])
    assert tuple(hot[148, 220]) == ALERT
    assert (hot[148, 220 + 9] == 255).all()                             # white ring around an alerted person
    left = render_twin(FRAME, [_person(box=(20, 300, 60, 360))])        # foot near the left edge...
    assert tuple(left[148, 23]) == OK and tuple(left[148, 220]) != OK   # ...draws on the left, not the middle


def test_detections_may_be_objects_dicts_or_tuples():
    kp = np.zeros((17, 3), np.float32)
    forms = [Detection(1, (620, 300, 660, 360), kp), _person(), (1, (620, 300, 660, 360), 0.1),
             SimpleNamespace(track_id=1, box=(620, 300, 660, 360), risk=0.1, alerted=False)]
    panels = [render_twin(FRAME, [d]) for d in forms]
    assert all(tuple(p[148, 220]) == OK for p in panels)                # every form puts the dot in the same place
    assert render_twin(FRAME, [None, {"track_id": 9}]).shape == (640, 440, 3)   # junk entries are skipped, not fatal


def test_zones_are_drawn_labelled_areas_under_the_people():
    scene = Scene.from_dict(ZONES, FRAME)
    bare, zoned = render_twin(FRAME), render_twin(FRAME, [_person(box=(1100, 300, 1200, 650), risk=0.9)], zones=scene)
    door = (slice(150, 240), slice(380, 425))                            # inside the Door zone on the map
    assert np.abs(zoned[door].astype(int) - bare[door].astype(int)).mean() > 5
    for zones in ([{"name": "Door", "role": "exit", "polygon": ZONES["zones"][1]["polygon"]}],
                  [{"name": "Door", "role": "exit", "box": (1100, 288, 1280, 684)}],
                  [("Door", "exit", (1100, 288, 1280, 684))], scene.zones):
        panel = render_twin(FRAME, zones=zones)                         # every accepted zone form draws the area
        assert np.abs(panel[door].astype(int) - bare[door].astype(int)).mean() > 5


def test_recent_findings_and_alerts_are_listed_under_the_map():
    finding = Finding("SCAN-001", "loitering", "security", "person", 4, "aisle C4", 0.8,
                      "Has been standing still at aisle C4 for 47 s", {}, 0.0, 47.0, (400, 600))
    alert = Alert(2, 42.0, None, (0, 0, 10, 10), "rules", 0.9, [], "Reached Door holding an item",
                  [], priority="P1", incident_id="INC-001")
    bare = render_twin(FRAME)
    panel = render_twin(FRAME, findings=["a plain string finding", finding], alerts=[alert], time_s=42)
    assert np.abs(panel[300:].astype(int) - bare[300:].astype(int)).mean() > 1   # text appeared below the map
    many = render_twin(FRAME, findings=[f"finding {i} " + "x" * 200 for i in range(20)])
    assert many.shape == (640, 440, 3)                                  # long/many findings wrap and cap, never overflow


def test_a_small_panel_and_out_of_frame_people_do_not_crash():
    panel = render_twin((160, 120), [_person(box=(-50, 0, 300, 999), risk=0.9, alerted=True)],
                        zones=Scene.from_dict(ZONES, (160, 120)), findings=["something happened"],
                        panel_size=(300, 120))                          # the size detect.py asks for on a tiny frame
    assert panel.shape == (120, 300, 3)
    for frame, size in (((0, 720), (440, 640)), (FRAME, (100, 640)), (FRAME, (440, 50))):
        try:
            render_twin(frame, panel_size=size)
            raise AssertionError("should refuse")
        except ValueError:
            pass


def test_append_panel_puts_the_twin_on_the_right_without_touching_the_frame():
    frame = np.full((120, 160, 3), 80, np.uint8)
    out = append_panel(frame, render_twin((160, 120), panel_size=(300, 120)))
    assert out.shape == (120, 460, 3) and (out[:, :160] == 80).all() and out[:, 160:].std() > 0
    assert (frame == 80).all()                                          # the caller's frame is not mutated
    assert append_panel(frame, render_twin(FRAME)).shape == (120, 600, 3)   # panel resized to the frame height


# ------------------------------------------------------------------------------- detect.py wiring
def test_detect_twin_appends_the_panel_to_the_saved_video():
    from test_pipeline import _patched_yolo, _run_script, _write_video
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 40)                                      # 160x120 frames
    script = {1: synth_track("normal", 40, np.random.default_rng(0), with_bag=True)}
    with _patched_yolo([script]):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules", "--held-items", "--twin",
                                        "--save-video", d / "out.mp4", "--alerts-dir", d / "alerts", "--fps", 10])
    assert "twin=on" in out
    cap = cv2.VideoCapture(str(d / "out.mp4"))
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (120, 460, 3)                          # 160 camera + 300 twin, same height
    assert frame[:, 160:].std() > 0                                     # the panel is really drawn, not blank


def test_a_short_panel_shows_the_newest_alert_not_the_first():
    # Regression: at CCTV panel height only a line or two fits, and the list used to stay
    # stuck on INC-001 for the whole clip because the oldest findings were drawn first.
    findings = [f"INC-00{i} P2 #3: alert number {i}" for i in range(1, 7)]
    small = render_twin((320, 240), findings=findings, panel_size=(300, 240))
    newest_only = render_twin((320, 240), findings=findings[-1:], panel_size=(300, 240))
    oldest_only = render_twin((320, 240), findings=findings[:1], panel_size=(300, 240))
    assert np.array_equal(small, newest_only)
    assert not np.array_equal(small, oldest_only)
