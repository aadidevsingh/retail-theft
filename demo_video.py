"""
Render a short demo video so you can SEE what the system does - no camera, GPU, or YOLO needed.

Two synthetic people are shown as skeletons. The real feature extractor, kinesic-cue extractor and
TheftMonitor run on them frame by frame. The right-hand "Behaviours detected" panel is the same
plain-English explanation the real alerts contain.

  --scenario pocket (default)
    Track #1  grabs an item at a shelf, puts a hand in a pocket, and the hand comes out EMPTY.
    Track #2  harmless look-alike: puts a hand in a pocket and takes a PHONE out (item comes OUT).
  --scenario bag
    Track #1  grabs an item at a shelf, puts it into a BAG at their side, and the hand comes out empty.
    Track #2  harmless look-alike: just CARRIES a bag, one hand resting on it the whole time.

(The classifier is a scikit-learn stand-in trained on synthetic data, so this demonstrates the
pipeline, not real-world accuracy.)

    python demo_video.py                     # writes demo.mp4
    python demo_video.py --scenario bag --out demo_bag.mp4
"""
import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from rtd.textutil import wrap_px as _wrap_px
from rtd.cues import risk_score
from rtd.data import build_dataset, load_annotations, split_videos
from rtd.gbm import fit_gbm, gbm_scorer
from rtd.draw import ITEM_COLOURS, draw_figure, draw_store, outfit_for
from rtd.features import L_HIP, L_SHO, R_HIP, R_SHO
from rtd.metrics import pick_threshold
from rtd.monitor import Detection, TheftMonitor
from selftest import FPS, make_synthetic, synth_track

EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
         (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]
BG, PANEL, WHITE, GREY = (28, 24, 22), (40, 35, 32), (235, 235, 235), (130, 130, 130)
GREEN, AMBER, RED, CYAN = (110, 200, 90), (60, 170, 240), (80, 80, 240), (210, 190, 70)
W_PANEL, H_SKEL, H_GRAPH, H_HEAD, H_FOOT = 640, 340, 130, 44, 34
FONT = cv2.FONT_HERSHEY_SIMPLEX


def train_standin(tmp):
    ann = make_synthetic(Path(tmp) / "poses")
    ds = build_dataset(Path(tmp) / "poses", 32, 8, load_annotations(ann), flip=True)
    tr_v, va_v, _ = split_videos(ds.video_labels)
    tr, va = np.isin(ds.group, tr_v), np.isin(ds.group, va_v) & (ds.aug == 0)
    scorer = gbm_scorer(fit_gbm(ds.X[tr], ds.y[tr]))
    return scorer, pick_threshold(ds.y[va], scorer(ds.X[va]), 0.8)


_FLOOR = {}


def _floor(w, h):
    """A patch of the store floor (from the shared store drawing) to stand people on."""
    if (w, h) not in _FLOOR:
        _FLOOR[(w, h)] = cv2.resize(draw_store()[430:700, 150:1130], (w, h), interpolation=cv2.INTER_AREA)
    return _FLOOR[(w, h)]


def draw_skeleton(img, kp, ox, oy, px_per_torso=56, held=None, bag_side=None, hand_at_bag=False, tid=1, role=None):
    """Draw a dressed person centred at (ox, oy) on the panel, anti-aliased (drawn 3x, shrunk). Returns keypoints in panel pixels.
    held: (2,) item-in-hand flags. bag_side: -1/+1 draws a handbag on that side."""
    mid_hip = kp[[L_HIP, R_HIP], :2].mean(0)
    torso = np.linalg.norm(kp[[L_SHO, R_SHO], :2].mean(0) - mid_hip)
    pts = (kp[:, :2] - mid_hip) / torso * px_per_torso + [ox, oy]
    W, H, SS = 290, 320, 3
    x0, y0 = int(ox - W / 2), int(oy - 165)
    canvas = cv2.resize(_floor(W, H), (W * SS, H * SS), interpolation=cv2.INTER_LINEAR)
    draw_figure(canvas, (pts - [x0, y0]) * SS, kp[:, 2], outfit_for(tid, role), held=held, bag_side=bag_side,
                at_bag=hand_at_bag, item_kind=tid, item_colour=ITEM_COLOURS[tid % len(ITEM_COLOURS)])
    patch = cv2.resize(canvas, (W, H), interpolation=cv2.INTER_AREA)
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + H, img.shape[0]), min(x0 + W, img.shape[1])
    img[ys:ye, xs:xe] = patch[ys - y0:ye - y0, xs - x0:xe - x0]
    cv2.rectangle(img, (xs, ys), (xe - 1, ye - 1), (74, 74, 80), 1)      # a camera-window frame
    return pts


def draw_graph(img, x0, y0, w, h, model_hist, risk_hist, thr, cur, n, alert_frames):
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), PANEL, -1)
    yy = lambda v: int(y0 + h - 8 - v * (h - 16))
    xx = lambda f: int(x0 + 8 + f / (n - 1) * (w - 16))
    for val, col, label in ((thr, AMBER, f"model alert threshold {thr:.2f}"), (0.75, GREY, "cue-risk threshold 0.75")):
        for x in range(x0, x0 + w, 12):
            cv2.line(img, (x, yy(val)), (x + 6, yy(val)), col, 1)
        cv2.putText(img, label, (x0 + w - 190, yy(val) - 4), FONT, 0.36, col, 1, cv2.LINE_AA)
    for hist, col in ((risk_hist, CYAN), (model_hist, GREEN)):
        pts = [(xx(f), yy(s)) for f, s in hist if f <= cur]
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts)], False, col, 2, cv2.LINE_AA)
    for af in alert_frames:
        if af <= cur:
            cv2.line(img, (xx(af), y0 + 4), (xx(af), y0 + h - 4), RED, 2)
    cv2.line(img, (xx(cur), y0), (xx(cur), y0 + h), GREY, 1)
    cv2.putText(img, "model score", (x0 + 8, y0 + 14), FONT, 0.4, GREEN, 1, cv2.LINE_AA)
    cv2.putText(img, "behaviour (cue) risk", (x0 + 100, y0 + 14), FONT, 0.4, CYAN, 1, cv2.LINE_AA)


def text_rows(cues, max_w):
    """Cue list -> [(text, colour)] rows for the 'Behaviours detected' panel."""
    has_hide = any(c.kind.startswith("item_concealed") for c in cues)
    shown = [c for c in cues if c.kind != "item_picked" or has_hide]
    rows = []
    for c in sorted(shown, key=lambda c: c.t_start)[-7:]:
        col = RED if c.severity >= 0.8 else AMBER if c.severity >= 0.3 else GREY
        for j, line in enumerate(_wrap_px(f"{c.t_start:.1f}s  {c.text}", 0.42, 1, max_w)):
            rows.append((("   " if j else "") + line, col))
    return rows[:15]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="demo.mp4")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--scenario", choices=["pocket", "bag"], default="pocket")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        print("training stand-in scorer on synthetic data ...")
        scorer, thr = train_standin(tmp)

    rng = np.random.default_rng(args.seed)
    n = 170
    if args.scenario == "pocket":
        tracks = {1: synth_track("theft", n, rng, seg=(60, 92), style="pocket_item", with_bag=True, forced=[]),
                  2: synth_track("normal", n, rng, with_bag=True, forced=[("phone", 48, 60), ("look", 105, 120)])}
    else:
        carrier = lambda t: np.nanmax(np.nanmean(t[2], axis=0)) > 0.8
        t2 = synth_track("normal", n, rng, with_bag=True, forced=[("look", 105, 120)])
        while not carrier(t2):  # we want the harmless shopper who just carries a bag
            t2 = synth_track("normal", n, rng, with_bag=True, forced=[("look", 105, 120)])
        tracks = {1: synth_track("theft", n, rng, seg=(60, 92), style="bag_item", with_bag=True, forced=[]), 2: t2}
    # bags are drawn only in the bag scenario, on the side of the hand that uses/rests on them
    bag_side = {tid: (-1 if np.nansum(t[2], axis=0).argmax() == 0 else 1) if args.scenario == "bag" else None
                for tid, t in tracks.items()}
    mon = TheftMonitor(scorer, fps=FPS, win=32, threshold=thr, cooldown_s=30, use_rules=True, flag_features=True)

    W, H = 2 * W_PANEL, H_HEAD + H_SKEL + H_GRAPH + H_FOOT
    model_h, risk_h = {1: [], 2: []}, {1: [], 2: []}
    alert_f = {1: [], 2: []}
    banner = {1: None, 2: None}
    frames = []
    for f in range(n):
        dets = []
        for tid, (kp, held, bag) in tracks.items():
            k = kp[f]
            dets.append(Detection(tid, (k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), k, tuple(held[f]), tuple(bag[f])))
        alerts, _ = mon.update(f, f / FPS, dets)
        for al in alerts:
            alert_f[al.track_id].append(f)
            banner[al.track_id] = ("UPDATE" if al.is_update else "ALERT", al.headline)
        for tid in (1, 2):
            tr = mon.tracks.get(tid)
            if tr is not None and tr.ema is not None:
                model_h[tid].append((f, tr.ema))
            if tid in mon.current_cues:
                risk_h[tid].append((f, risk_score(mon.current_cues[tid])))

        img = np.full((H, W, 3), BG, np.uint8)
        cv2.putText(img, f"time {f / FPS:4.1f}s    skeleton -> behaviours (kinesics) -> model + rules -> alert + reason",
                    (14, 28), FONT, 0.55, WHITE, 1, cv2.LINE_AA)
        for col, tid in enumerate((1, 2)):
            x0 = col * W_PANEL
            flagged = banner[tid] is not None
            cv2.rectangle(img, (x0 + 8, H_HEAD), (x0 + W_PANEL - 8, H_HEAD + H_SKEL), PANEL, -1)
            cx, cy = x0 + 153, H_HEAD + 175
            pts = draw_skeleton(img, tracks[tid][0][f], cx, cy, held=tracks[tid][1][f], bag_side=bag_side[tid],
                                hand_at_bag=bool(np.nanmax(np.nan_to_num(tracks[tid][2][f], nan=0)) >= 0.5), tid=tid)
            bx1, by1, bx2, by2 = pts[:, 0].min() - 28, pts[:, 1].min() - 14, pts[:, 0].max() + 28, pts[:, 1].max() + 12
            colour = RED if flagged else GREEN
            cv2.rectangle(img, (int(bx1), int(by1)), (int(bx2), int(by2)), colour, 2)
            cv2.putText(img, f"Track #{tid}", (x0 + 18, H_HEAD + H_SKEL - 14), FONT, 0.55, colour, 1, cv2.LINE_AA)

            tx = x0 + 300
            cv2.putText(img, "Behaviours detected:", (tx, H_HEAD + 62), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
            rows = text_rows(mon.current_cues.get(tid, []), W_PANEL - 316)
            if not rows:
                cv2.putText(img, "(nothing notable yet)", (tx, H_HEAD + 84), FONT, 0.42, GREY, 1, cv2.LINE_AA)
            for i, (txt, c) in enumerate(rows):
                cv2.putText(img, txt, (tx, H_HEAD + 84 + 19 * i), FONT, 0.42, c, 1, cv2.LINE_AA)

            if flagged:  # alert banner: headline of what was seen
                kind, head = banner[tid]
                lines = _wrap_px(f"{kind}: {head}", 0.5, 2, W_PANEL - 40)[:2]
                cv2.rectangle(img, (x0 + 8, H_HEAD), (x0 + W_PANEL - 8, H_HEAD + 14 + 20 * len(lines)), RED, -1)
                for i, ln in enumerate(lines):
                    cv2.putText(img, ln, (x0 + 18, H_HEAD + 20 + 20 * i), FONT, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
            elif f > 40 and tid == 2:
                cv2.putText(img, "no alert: nothing concerning", (tx, H_HEAD + H_SKEL - 14), FONT, 0.45, GREEN, 1, cv2.LINE_AA)
            if tid == 2 and args.scenario == "bag":
                cv2.putText(img, "(just carrying a bag)", (tx, H_HEAD + H_SKEL - 36), FONT, 0.42, GREY, 1, cv2.LINE_AA)
            draw_graph(img, x0 + 8, H_HEAD + H_SKEL + 6, W_PANEL - 16, H_GRAPH - 6, model_h[tid], risk_h[tid], thr, f, n, alert_f[tid])
        cv2.putText(img, "Synthetic people.  Orange/purple box = item in hand, amber ring = hand out of view.  In real use the item/bag "
                         "signals come from an object detector.", (14, H - 11), FONT, 0.4, GREY, 1, cv2.LINE_AA)
        frames.append(img)
    for _ in range(20):  # hold the last frame
        frames.append(frames[-1])

    out = Path(args.out)
    raw = out.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for fr in frames:
        vw.write(fr)
    vw.release()
    if shutil.which("ffmpeg"):  # H.264 plays everywhere (browsers, phones)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
        raw.unlink()
    else:
        raw.rename(out)
    print(f"wrote {out}")
    for tid in (1, 2):
        print(f"Track #{tid}: alerts at {[round(x / FPS, 1) for x in alert_f[tid]]} s")
    if banner[1]:
        print("Track #1 final reason:", banner[1][1])


if __name__ == "__main__":
    main()
