"""End-to-end through the real command-line scripts. Only YOLO is stubbed (it needs weights + network)."""
import contextlib
import io
import json
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import joblib

from _util import *  # noqa
import selftest
from rtd.monitor import Detection

PY = sys.executable


def _cli(*args):
    r = subprocess.run([PY, *map(str, args)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _write_video(path, n, fps=10, size=(160, 120)):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for _ in range(n):
        vw.write(np.full((size[1], size[0], 3), 80, np.uint8))
    vw.release()


class _FakeYolo:
    """Stands in for PoseTracker + HeldItemDetector, replaying scripted people frame by frame."""
    scripts = []          # one {tid: (kp, held, bag)} per video, in the order the script visits them
    video = -1
    cur = 0               # index of the frame being processed, shared by the pose and object "detectors"
    recenter = True       # keep people inside the tiny test frame (False: use the true store coordinates)

    def __init__(self, *a, **k):
        self.i = 0

    def reset(self):
        _FakeYolo.video += 1
        self.i = 0

    def update(self, frame):
        sc, i, out = _FakeYolo.scripts[_FakeYolo.video], self.i, []
        _FakeYolo.cur = i
        self.i += 1
        for tid, (kp, held, bag) in sc.items():
            k = kp[i] - [kp[i][:, 0].mean() - 80, kp[i][:, 1].mean() - 60, 0] if _FakeYolo.recenter else kp[i]
            out.append(Detection(tid, (k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), k.astype(np.float32)))
        return out

    def annotate(self, frame, dets):  # the "object detector"
        sc, i = _FakeYolo.scripts[_FakeYolo.video], _FakeYolo.cur
        for d in dets:
            d.held, d.bag = tuple(sc[d.track_id][1][i]), tuple(sc[d.track_id][2][i])
        return dets


@contextlib.contextmanager
def _patched_yolo(scripts, recenter=True):
    import rtd.objects
    import rtd.pose
    saved = (rtd.pose.PoseTracker, rtd.objects.HeldItemDetector)
    rtd.pose.PoseTracker = _FakeYolo
    rtd.objects.HeldItemDetector = lambda *a, **k: _FakeYolo()
    _FakeYolo.scripts, _FakeYolo.video = scripts, -1
    _FakeYolo.recenter = recenter
    try:
        yield
    finally:
        rtd.pose.PoseTracker, rtd.objects.HeldItemDetector = saved


def _run_script(script, argv):
    buf = io.StringIO()
    old = sys.argv
    sys.argv = [script, *map(str, argv)]
    try:
        with contextlib.redirect_stdout(buf):
            runpy.run_path(str(ROOT / script), run_name="__main__")
    finally:
        sys.argv = old
    return buf.getvalue()


def _theft_script(n=170, seed=3):
    rng = np.random.default_rng(seed)
    return {7: synth_track("theft", n, rng, seg=(60, 92), style="pocket_item", with_bag=True, forced=[])}


def test_extract_poses_stores_poses_and_item_flags():
    d = Path(tempfile.mkdtemp())
    _write_video(d / "videos/normal/n1.mp4", 140)
    _write_video(d / "videos/theft/t1.mp4", 170)
    normal = {1: synth_track("normal", 140, np.random.default_rng(1), with_bag=True)}
    with _patched_yolo([normal, _theft_script()]):
        out = _run_script("extract_poses.py", ["--videos", d / "videos", "--out", d / "poses", "--held-items"])
    assert "2 tracks" not in out
    n, t = np.load(d / "poses/normal__n1.npz"), np.load(d / "poses/theft__t1.npz")
    assert int(n["label"]) == 0 and int(t["label"]) == 1
    assert {"k7", "f7", "h7", "b7"} <= set(t.files) and t["h7"].shape == (170, 2)
    assert float(t["fps"]) == 10.0
    assert int(t["frame_count"]) == 170 and int(n["frame_count"]) == 140
    script = _theft_script()[7]
    assert np.allclose(t["h7"], script[1], equal_nan=True) and np.allclose(t["b7"], script[2], equal_nan=True)


def test_train_then_evaluate_through_the_cli():
    d = Path(tempfile.mkdtemp())
    ann = selftest.make_synthetic(d / "poses", 25, 25)
    out = _cli("train.py", "--poses", d / "poses", "--annotations", ann, "--backend", "gbm", "--out", d / "m.joblib")
    assert "saved" in out and "backend: gbm" in out and "event-level calibration" in out and (d / "m.joblib").exists()
    ck = joblib.load(d / "m.joblib")
    assert ck["kind"] == "gbm" and ck["uses_flags"] is True and 0 < ck["threshold"] < 1 and ck["win"] == 32
    ev = _cli("evaluate.py", "--poses", d / "poses", "--annotations", ann, "--model", d / "m.joblib", "--out", d / "ev.json")
    assert "split=test" in ev and "per camera-hour" in ev
    res = json.loads((d / "ev.json").read_text())
    assert res["incidents"] > 0 and 0 <= res["recall"] <= 1
    rules = _cli("evaluate.py", "--poses", d / "poses", "--annotations", ann, "--mode", "rules", "--sweep", "0.5,0.9")
    assert rules.count("per camera-hour") == 2          # one sweep row per threshold


def test_event_calibration_beats_the_strict_window_threshold_on_held_out_incidents():
    import re
    d = Path(tempfile.mkdtemp())
    ann = selftest.make_synthetic(d / "poses", 25, 25)
    out = _cli("train.py", "--poses", d / "poses", "--annotations", ann, "--backend", "gbm", "--out", d / "m.joblib")
    m = re.search(r"threshold ([0-9.]+) \(window\) -> ([0-9.]+)", out)
    assert m, out
    thr_window, thr_event = float(m.group(1)), float(m.group(2))
    assert abs(joblib.load(d / "m.joblib")["threshold"] - thr_event) < 1e-6      # the calibrated value is what gets saved
    import evaluate
    from rtd.data import load_annotations, split_videos
    from rtd.monitor import TheftMonitor
    from rtd.gbm import load_gbm_scorer
    scorer, ck = load_gbm_scorer(d / "m.joblib")
    vids = evaluate.load_videos(d / "poses")
    _, _, te = split_videos(np.array([v["label"] for v in vids]))
    test = [vids[i] for i in te]
    annot = load_annotations(ann)
    rec = {}
    for name, thr in (("window", thr_window), ("event", thr_event)):
        mk = lambda fps, t=thr: TheftMonitor(scorer, fps=fps, win=ck["win"], threshold=t, flag_features=ck["uses_flags"],
                                             attribute=False, track_cues=False)
        rec[name] = evaluate.score([(v, evaluate.replay(v, mk)) for v in test], annot)
    assert rec["event"]["recall"] >= rec["window"]["recall"]
    assert rec["event"]["false_alerts"] <= 1


def test_evaluate_is_stricter_on_false_alerts_when_the_threshold_rises():
    d = Path(tempfile.mkdtemp())
    ann = selftest.make_synthetic(d / "poses", 15, 15)
    import evaluate
    vids = evaluate.load_videos(d / "poses")
    from rtd.monitor import TheftMonitor
    res = {}
    for thr in (0.3, 0.95):
        mk = lambda fps, t=thr: TheftMonitor(fps=fps, use_rules=True, rule_threshold=t, attribute=False)
        res[thr] = evaluate.score([(v, evaluate.replay(v, mk)) for v in vids], load_annotations_for(ann))
    assert res[0.3]["false_alerts"] >= res[0.95]["false_alerts"] and res[0.3]["recall"] >= res[0.95]["recall"]


def load_annotations_for(path):
    from rtd.data import load_annotations
    return load_annotations(path)


def test_detect_rules_mode_writes_captioned_evidence_and_explained_log():
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 170)
    with _patched_yolo([_theft_script()]):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules", "--held-items",
                                         "--alerts-dir", d / "alerts", "--fps", 10])
    assert "mode=rules" in out and "[ALERT]" in out and "[ALERT UPDATE]" in out
    assert "came out with no visible item" in out
    rows = [json.loads(l) for l in (d / "alerts/alerts.jsonl").read_text().splitlines()]
    assert [r["is_update"] for r in rows] == [False, True]
    assert all(r["status"] == "needs_human_review" for r in rows)
    kinds = {b["kind"] for b in rows[-1]["behaviours"]}
    assert "item_concealed_pocket" in kinds and "scanning" in kinds
    jpgs = list((d / "alerts").glob("*.jpg"))
    boards = [p for p in jpgs if p.name.endswith(".storyboard.jpg")]
    assert len(boards) == 2 and len(jpgs) == 4 and len(list((d / "alerts").glob("*.mp4"))) == 2   # snapshot + storyboard + clip per alert
    img = cv2.imread(str(boards[0]))
    assert img.shape[1] > 1.5 * img.shape[0] and img.shape[0] > 250                                # a readable wide strip of key moments
    assert {r["incident_id"] for r in rows} == {rows[0]["incident_id"]} and rows[0]["incident_id"].startswith("INC-")   # alert + update = one incident
    assert all(r["priority"] in ("P1", "P2", "P3") and r["summary"] and r["evidence"]["storyboard"] for r in rows)


def test_detect_warns_when_a_flag_trained_model_runs_without_the_object_detector():
    d = Path(tempfile.mkdtemp())
    ann = selftest.make_synthetic(d / "poses", 20, 20)
    _cli("train.py", "--poses", d / "poses", "--annotations", ann, "--backend", "gbm", "--out", d / "m.joblib")
    _write_video(d / "in.mp4", 170)
    with _patched_yolo([_theft_script()]):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--model", d / "m.joblib", "--mode", "model",
                                         "--alerts-dir", d / "alerts"])     # note: no --held-items
    assert "[WARNING]" in out and "--held-items" in out


def test_detect_model_mode_requires_a_model_file():
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 20)
    try:
        with _patched_yolo([_theft_script(20)]):
            _run_script("detect.py", ["--source", d / "in.mp4", "--model", d / "missing.joblib", "--mode", "model"])
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert "No model" in str(e)


def test_detect_with_zones_skeleton_privacy_and_webhook_end_to_end():
    import time
    from test_groups_assess_privacy import _Hook, _server
    from rtd.scenarios import BY_NAME, STORE
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 175, size=(1280, 720))
    (d / "zones.json").write_text(json.dumps(STORE))
    srv, url = _server()
    _Hook.got.clear()
    with _patched_yolo([BY_NAME["walkout"].build()], recenter=False):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules", "--held-items", "--zones", d / "zones.json",
                                         "--privacy", "skeleton", "--webhook", url, "--camera", "door-cam",
                                         "--alerts-dir", d / "alerts", "--fps", 10])
    for _ in range(30):
        if _Hook.got:
            break
        time.sleep(0.1)
    srv.shutdown()
    assert "zones=on" in out and "privacy=skeleton" in out and "Reached Door holding an item without stopping at checkout" in out
    assert "consider:" in out and "confidence=" in out
    row = json.loads((d / "alerts/alerts.jsonl").read_text().splitlines()[0])
    assert row["confidence"] and row["consider"] and row["evidence"]["privacy"] == "skeleton"
    assert _Hook.got and _Hook.got[0]["camera"] == "door-cam" and _Hook.got[0]["headline"].startswith("Reached Door")
    snap = cv2.imread(str(next((d / "alerts").glob("*.jpg"))))
    assert 15 < float(np.median(snap[300:500])) < 45      # dark skeleton canvas (28), NOT the camera's grey (80)


def test_staff_are_announced_and_muted_end_to_end():
    from rtd.scenarios import BY_NAME, STORE
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 170, size=(1280, 720))
    (d / "zones.json").write_text(json.dumps(STORE))
    with _patched_yolo([BY_NAME["staff_restocking"].build()], recenter=False):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules", "--held-items", "--zones", d / "zones.json",
                                         "--alerts-dir", d / "alerts", "--fps", 10])
    assert "treated as staff" in out and "[ALERT]" not in out
    assert not (d / "alerts/alerts.jsonl").exists()


def test_evaluate_accepts_a_zone_map():
    d = Path(tempfile.mkdtemp())
    selftest.make_synthetic(d / "poses", 6, 6)
    from rtd.scenarios import STORE
    (d / "zones.json").write_text(json.dumps(STORE))
    out = _cli("evaluate.py", "--poses", d / "poses", "--mode", "rules", "--zones", d / "zones.json")
    assert "per camera-hour" in out


# ------------------------------------------------------------------------------- StoreScan in the live path
def test_detect_storescan_learns_a_profile_from_ordinary_footage():
    from rtd.storescan import StoreProfile
    d = Path(tempfile.mkdtemp())
    _write_video(d / "in.mp4", 170)
    normal = {1: synth_track("normal", 170, np.random.default_rng(1), with_bag=True)}
    with _patched_yolo([normal]):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules",
                                        "--storescan-learn", d / "profiles/store_profile.json",
                                        "--alerts-dir", d / "alerts", "--fps", 10])
    assert "storescan=learning" in out and "StoreScan profile saved to" in out
    prof = StoreProfile.load(d / "profiles/store_profile.json")   # parent dir created, profile round-trips
    assert prof.frame_size == (160, 120) and prof.people == 1 and prof.hours > 0
    assert not (d / "alerts/storescan.jsonl").exists()            # learning only observes: no findings


def test_detect_storescan_profile_reports_logs_and_webhooks_findings():
    import time
    from test_groups_assess_privacy import _Hook, _server
    from rtd.scan_scenarios import collapse
    from rtd.scenarios import STORE
    from rtd.storescan import StoreProfile
    d = Path(tempfile.mkdtemp())
    kp, held, bag = collapse(0, 600)
    n = 374                                                       # the person is present (non-NaN) for 374 frames
    _write_video(d / "in.mp4", n, size=(1280, 720))
    (d / "zones.json").write_text(json.dumps(STORE))
    # person_down needs no baseline, so an empty-but-valid profile still sweeps for it
    StoreProfile((1280, 720), (8, 6), 1.0, 100, {}, {}, {}, {}).save(d / "store_profile.json")
    srv, url = _server()
    _Hook.got.clear()
    with _patched_yolo([{100: (kp[:n], held[:n], bag[:n])}], recenter=False):
        out = _run_script("detect.py", ["--source", d / "in.mp4", "--mode", "rules", "--zones", d / "zones.json",
                                        "--storescan-profile", d / "store_profile.json", "--twin",
                                        "--save-video", d / "annotated.mp4",
                                        "--webhook", url, "--camera", "aisle-cam",
                                        "--alerts-dir", d / "alerts", "--fps", 10])
    for _ in range(30):
        if _Hook.got:
            break
        time.sleep(0.1)
    srv.shutdown()
    assert "storescan=scanning" in out and "[STORESCAN]" in out and "person_down" in out
    assert "lying on the floor" in out and "not proof of anything" in out
    rows = [json.loads(l) for l in (d / "alerts/storescan.jsonl").read_text().splitlines()]
    assert rows and rows[0]["kind"] == "person_down" and rows[0]["category"] == "safety"
    assert rows[0]["priority"] == "P1" and rows[0]["track_id"] == 100
    assert rows[0]["status"] == "needs_human_review" and rows[0]["camera"] == "aisle-cam"
    assert _Hook.got and _Hook.got[0]["event"] == "store_anomaly" and _Hook.got[0]["kind"] == "person_down"
    assert (d / "annotated.mp4").exists()                         # --twin path ran with findings to list


def test_detect_storescan_flags_are_validated_before_the_source_opens():
    d = Path(tempfile.mkdtemp())
    for argv, want in ((["--storescan-profile", d / "p.json", "--storescan-learn", d / "p.json"], "cannot be combined"),
                       (["--storescan-profile", d / "missing.json"], "No StoreScan profile")):
        try:
            with contextlib.redirect_stderr(io.StringIO()) as err:   # argparse errors go to stderr
                _run_script("detect.py", ["--source", d / "does-not-exist.mp4", "--mode", "rules", *argv])
            raise AssertionError("expected SystemExit")
        except SystemExit as e:
            assert want in str(e) or want in err.getvalue(), (want, e, err.getvalue())
