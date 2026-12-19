"""
Render scenarios as video: a camera-style view of the store (dressed people, items, bags, zones) next to a live
panel of what the system noticed, ending with the ALERT CARD a reviewer would get (priority, confidence, the
storyboard of key moments, the behaviours and the innocent explanations to rule out).
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np

from .cues import _despike
from .draw import ITEM_COLOURS, chip, draw_figure, draw_store, outfit_for, skeleton_overlay
from .evidence import PRIORITY_COLOUR, compose_storyboard, crop_window, item_state, key_moments
from .scenarios import FRAME, STORE, Scenario, judge, make_monitor, stream
from .synth import FPS
from .textutil import wrap_px
from .zones import Scene

VIEW_W, VIEW_H, PANEL_W = 960, 540, 340
BG, PANEL, WHITE, GREY = (34, 30, 28), (46, 41, 38), (235, 235, 235), (150, 150, 150)
GREEN, AMBER, RED, BLUE, CYAN = (110, 200, 90), (60, 170, 240), (80, 80, 240), (205, 150, 90), (210, 190, 70)
FONT = cv2.FONT_HERSHEY_SIMPLEX
EXPECT_TEXT = {"alert": ("SHOULD ALERT", GREEN), "no_alert": ("SHOULD STAY QUIET", CYAN),
               "limitation_miss": ("KNOWN LIMITATION: this will be MISSED", AMBER),
               "limitation_false": ("KNOWN LIMITATION: this will FALSELY ALERT", AMBER)}
_STORE = {}


def _store():
    if "bg" not in _STORE:
        _STORE["bg"] = draw_store(*FRAME)
    return _STORE["bg"]


def _put(img, text, org, scale=0.45, col=WHITE, thick=1):
    cv2.putText(img, text, org, FONT, scale, col, thick, cv2.LINE_AA)


def _world_crop(bg, window):
    x0, y0, w, h = (int(round(v)) for v in window)
    H, W = bg.shape[:2]
    pad = max(0, -x0, -y0, x0 + w - W, y0 + h - H)
    if pad:
        bg = cv2.copyMakeBorder(bg, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x0, y0 = x0 + pad, y0 + pad
    return bg[y0:y0 + h, x0:x0 + w]


def bag_side_of(bag):
    """Which side a person has a bag on, or None. Needs a sustained stretch of detections (not detector noise)."""
    sustained = [np.nansum(_despike(bag[:, h], 6) >= 0.5) for h in (0, 1)]
    return None if max(sustained) < 8 else (-1 if sustained[0] >= sustained[1] else 1)


def render_world(tracks, f, *, window, out_size, flagged=(), staff=(), analysis=(), detector=True, roles=None,
                 bag_sides=None, show_ids=True, ss=2):
    """One camera view at frame f. `window` = (x, y, w, h) in store coordinates; people are dressed from their id."""
    ow, oh = out_size
    x0, y0, ww, wh = window
    z = ow / ww
    canvas = cv2.resize(_world_crop(_store(), window), (ow * ss, oh * ss), interpolation=cv2.INTER_LINEAR)
    people = []
    for tid, (kp, held, bag) in tracks.items():
        k = kp[f]
        if not np.isnan(k).any():
            people.append((float(k[[15, 16], 1].max()), tid, k, held[f], bag[f]))
    chips = []
    for _, tid, k, held, bag in sorted(people, key=lambda p: p[0]):
        pts = (k[:, :2] - [x0, y0]) * z * ss
        T = float(np.linalg.norm(pts[[5, 6]].mean(0) - pts[[11, 12]].mean(0)))
        foot = pts[[15, 16]].mean(0)
        ring = RED if tid in flagged else BLUE if tid in staff else None
        if ring is not None:
            cv2.ellipse(canvas, (int(foot[0]), int(foot[1] + 0.1 * T)), (int(1.25 * T), int(0.3 * T)), 0, 0, 360, ring, max(2, int(T * 0.07)), cv2.LINE_AA)
        side = (bag_sides or {}).get(tid)
        draw_figure(canvas, pts, k[:, 2], outfit_for(tid, (roles or {}).get(tid)), held=held if detector else None,
                    bag_side=side, at_bag=bool(side is not None and np.nanmax(np.nan_to_num(bag, nan=0)) >= 0.5),
                    item_kind=tid, item_colour=ITEM_COLOURS[tid % len(ITEM_COLOURS)])
        if tid in analysis:
            skeleton_overlay(canvas, pts, k[:, 2], thickness=max(1, int(T * 0.018)))
        chips.append((tid, pts[0] / ss, T / ss))
    view = cv2.resize(canvas, (ow, oh), interpolation=cv2.INTER_AREA)
    if show_ids:
        for tid, head, T in chips:
            col = RED if tid in flagged else BLUE if tid in staff else (92, 88, 96)
            chip(view, f"#{tid}" + (" staff" if tid in staff else ""), (head[0] - 12, head[1] - 0.52 * T - 6), col, 0.42)
    return view


def _panel(img, x0, sc, mon, present, flagged, staff, banner, t):
    cv2.rectangle(img, (x0, 0), (x0 + PANEL_W, VIEW_H), PANEL, -1)
    y = 26
    for line in wrap_px(sc.title, 0.55, 1, PANEL_W - 24)[:2]:
        _put(img, line, (x0 + 12, y), 0.55, WHITE, 1)
        y += 21
    _put(img, f"t = {t:4.1f}s     {len(present)} {'person' if len(present) == 1 else 'people'} in view", (x0 + 12, y + 2), 0.42, GREY)
    y += 26

    # the alert banner is measured first so the list above never runs into it
    b_lines, b_note, top = [], [], VIEW_H
    if banner:
        kind, a = banner
        b_lines = wrap_px(a.headline, 0.45, 2, PANEL_W - 28)[:3]
        b_note = wrap_px("Consider: " + (a.considerations or [""])[0], 0.37, 1, PANEL_W - 28)[:3]
        top = VIEW_H - (46 + 19 * len(b_lines) + 14 * len(b_note) + 10) - 8
    quiet = 0
    for tid in sorted(present):
        cues = [] if tid in staff else [c for c in mon.current_cues.get(tid, []) if c.severity >= 0.4 or c.kind.startswith("item_concealed")]   # trivial cues (standing still) stay out
        notable = bool(cues) or tid in flagged or tid in staff
        if not notable:
            quiet += 1
            continue
        col = BLUE if tid in staff else RED if tid in flagged else GREEN
        if y > top - 40:
            quiet += 1
            continue
        cv2.circle(img, (x0 + 18, y - 5), 5, col, -1, cv2.LINE_AA)
        _put(img, f"Person #{tid}" + ("  staff: alerts muted" if tid in staff else ""), (x0 + 30, y), 0.5, col, 1)
        y += 18
        for c in sorted(cues, key=lambda c: c.t_start)[-3:]:
            for j, ln in enumerate(wrap_px(f"{c.t_start:.0f}s {c.text}", 0.38, 1, PANEL_W - 44)[:2]):
                if y < top - 6:
                    _put(img, ("" if j == 0 else "  ") + ln, (x0 + 30, y), 0.38, RED if c.severity >= 0.8 else AMBER)
                    y += 14
        y += 6
    if quiet and y < top - 8:
        _put(img, f"{quiet} other{'s' if quiet != 1 else ''}: nothing notable", (x0 + 18, y + 2), 0.4, GREY)

    if banner:
        pc = PRIORITY_COLOUR.get(a.priority, (120, 120, 120))
        cv2.rectangle(img, (x0 + 6, top), (x0 + PANEL_W - 6, VIEW_H - 8), (56, 52, 150), -1)
        cv2.rectangle(img, (x0 + 6, top), (x0 + PANEL_W - 6, VIEW_H - 8), (90, 90, 230), 1)
        cv2.rectangle(img, (x0 + 14, top + 8), (x0 + 54, top + 32), pc, -1)
        _put(img, a.priority or "--", (x0 + 20, top + 27), 0.6, (255, 255, 255), 2)
        _put(img, f"{kind}  #{a.track_id}   {a.confidence} confidence", (x0 + 62, top + 20), 0.45, (255, 255, 255), 1)
        _put(img, f"{a.incident_id}" + (f"   at {', '.join(a.where)}" if a.where else ""), (x0 + 62, top + 36), 0.38, (225, 225, 255), 1)
        yy = top + 56
        for ln in b_lines:
            _put(img, ln, (x0 + 14, yy), 0.45, (255, 255, 255), 2)
            yy += 19
        for ln in b_note:
            _put(img, ln, (x0 + 14, yy), 0.37, (225, 225, 255), 1)
            yy += 14


def _card(lines, size=(VIEW_W + PANEL_W, VIEW_H)):
    img = np.full((size[1], size[0], 3), 24, np.uint8)
    y = 130
    for text, scale, col in lines:
        for ln in wrap_px(text, scale, 2 if scale > 0.8 else 1, size[0] - 160):
            _put(img, ln, (80, y), scale, col, 2 if scale > 0.8 else 1)
            y += int(34 * scale + 20)
        y += 10
    return img


def _alert_card(sc, alert, board):
    """What a reviewer would be handed: the storyboard, the behaviours, and what to rule out."""
    img = np.full((VIEW_H, VIEW_W + PANEL_W, 3), 24, np.uint8)
    _put(img, "ALERT CARD  (what the reviewer receives)", (24, 28), 0.55, GREY)
    if board is not None:
        h, w = board.shape[:2]
        k = min(900 / w, 380 / h)
        board = cv2.resize(board, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        img[40:40 + board.shape[0], 24:24 + board.shape[1]] = board
        by = 40 + board.shape[0] + 24
    else:
        by = 60
    x = 24 + 900 + 28
    _put(img, "Behaviours", (x, 62), 0.55, WHITE, 1)
    y = 84
    for ln in alert.explanation[:6]:
        for j, w_ in enumerate(wrap_px(ln, 0.4, 1, VIEW_W + PANEL_W - x - 20)[:3]):
            _put(img, ("" if j == 0 else "  ") + w_, (x, y), 0.4, AMBER if j == 0 else GREY)
            y += 15
        y += 3
    _put(img, "Consider before acting", (24, by), 0.55, WHITE, 1)
    y = by + 22
    for note in alert.considerations[:4]:
        for j, ln in enumerate(wrap_px("- " + note, 0.4, 1, 880)[:2]):
            _put(img, ("" if j == 0 else "  ") + ln, (24, y), 0.4, (205, 205, 210))
            y += 16
    rel = f"   related people: {', '.join('#' + str(r) for r in alert.related)}" if alert.related else ""
    _put(img, f"{alert.incident_id}   {alert.priority}   {alert.confidence} confidence{rel}   needs human review - not proof of anything",
         (24, VIEW_H - 14), 0.42, GREY)
    return img


def scenario_frames(sc: Scenario, cards: bool = True):
    """Yield BGR frames for one scenario: title card, the store with live panel, alert card(s), result card.
    A generator, so long videos stream to the encoder instead of sitting in memory."""
    label, lcol = EXPECT_TEXT[sc.expect]
    if cards:
        card = _card([(sc.title, 1.1, WHITE), (sc.story, 0.62, GREY), (label, 0.8, lcol)])
        for _ in range(int(2.6 * FPS)):
            yield card
    tracks = sc.build()
    mon = make_monitor(sc)
    scene = Scene.from_dict({**STORE, "rules": {**STORE["rules"], **sc.rules}}, FRAME) if sc.zones else None
    sides = {tid: bag_side_of(t[2]) for tid, t in tracks.items()}
    full = (0, 0, FRAME[0], FRAME[1])
    flagged_at, banner, alerts_seen = {}, None, []
    for f, t, dets, alerts in stream(sc, tracks, mon):
        for a in alerts:
            flagged_at[a.track_id] = t
            banner = ("UPDATE" if a.is_update and a.source != "escalation" else "ESCALATION" if a.source == "escalation" else "ALERT", a)
            alerts_seen.append(a)
        flagged = {tid for tid, ft in flagged_at.items() if t - ft < 8.0}
        present = [tid for tid, (kp, _, _) in tracks.items() if not np.isnan(kp[f]).any()]
        view = render_world(tracks, f, window=full, out_size=(VIEW_W, VIEW_H), flagged=flagged, staff=mon.staff_ids & set(present),
                            analysis=flagged, detector=sc.detector, roles=sc.roles, bag_sides=sides)
        if scene is not None:
            scene.draw(view, alpha=0.10)
        cv2.rectangle(view, (8, VIEW_H - 52), (196, VIEW_H - 28), (20, 20, 22), -1)
        cv2.circle(view, (22, VIEW_H - 40), 6, (60, 60, 230), -1, cv2.LINE_AA)
        _put(view, f"REC  CAM 01   {int(t // 60):02d}:{t % 60:04.1f}", (34, VIEW_H - 34), 0.45, (240, 240, 240), 1)
        img = np.full((VIEW_H, VIEW_W + PANEL_W, 3), BG, np.uint8)
        img[:, :VIEW_W] = view
        _panel(img, VIEW_W, sc, mon, present, flagged, mon.staff_ids, banner, t)
        _put(img, "Synthetic people. Purple/orange box = item in hand, ring = hand out of view; thin lines = what the pose model sees.",
             (10, VIEW_H - 8), 0.36, (210, 210, 210))
        yield img

    verdict, detail = judge(sc, alerts_seen)
    if cards:
        main = [a for a in alerts_seen if not a.is_update]
        if main:  # the alert cards: the concealment story (as completed), then the escalation if there was one
            done = [a for a in alerts_seen if a.source == "update" and a.track_id == main[0].track_id]
            picks = [done[-1] if done else main[0]] + [a for a in alerts_seen if a.source == "escalation" and a.track_id == main[0].track_id][:1]
            for a in picks:
                tid = a.track_id
                tiles, caps = [], []
                for tm, name in key_moments(a):
                    ff = int(np.clip(round(tm * FPS), 0, len(tracks[tid][0]) - 1))
                    k = tracks[tid][0][ff]
                    if np.isnan(k).any():
                        continue
                    win = crop_window((k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), FRAME, margin=0.55)
                    tiles.append(render_world(tracks, ff, window=(win[0], win[1], win[2] - win[0], win[3] - win[1]), out_size=(224, 280),
                                              flagged={tid}, staff=mon.staff_ids, detector=sc.detector, roles=sc.roles, bag_sides=sides,
                                              show_ids=False, ss=3))
                    held_here = [tracks[tid][1][j] for j in range(max(ff - 4, 0), min(ff + 5, len(tracks[tid][1])))]
                    caps.append((f"{ff / FPS:.1f}s  {name}", item_state(held_here[0] if sc.detector else None, held_here if sc.detector else [])))
                ac = _alert_card(sc, a, compose_storyboard(tiles, caps, a) if tiles else None)
                for _ in range(int(6 * FPS)):
                    yield ac
        col = GREEN if verdict == "PASS" else AMBER if verdict == "LIMITATION" else RED
        body = [(f"{verdict}: " + detail, 0.7, col)]
        if sc.note:
            body.append(("Why: " + sc.note, 0.6, GREY))
        end = _card([(sc.title, 0.9, WHITE)] + body)
        for _ in range(int(2.2 * FPS)):
            yield end


def _encode(frames, out):
    """Stream frames (an iterable) to an mp4; H.264 via ffmpeg when available so it plays everywhere."""
    out = Path(out)
    raw = out.with_suffix(".raw.mp4")
    vw, n = None, 0
    for fr in frames:
        if vw is None:
            h, w = fr.shape[:2]
            vw = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        vw.write(fr)
        n += 1
    vw.release()
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(raw), "-c:v", "libx264", "-crf", "24",
                        "-pix_fmt", "yuv420p", str(out)], check=True)
        raw.unlink()
    else:
        raw.rename(out)
    print(f"wrote {out} ({n / FPS:.0f}s)")


def render_scenario(sc: Scenario, out, cards: bool = True):
    _encode(scenario_frames(sc, cards), out)


def render_gallery(scenarios, out):
    intro = _card([("Retail behaviour detector: scenario gallery", 1.0, WHITE),
                   (f"{len(scenarios)} simulated situations in a small store. Some are thefts it should catch, some are harmless "
                    "look-alikes it must leave alone, and some are limitations it will get wrong. Alerts end with the card a "
                    "reviewer would receive. Synthetic people: this shows how the logic behaves, not how accurate it is on real footage.",
                    0.6, GREY)])

    def everything():
        for _ in range(int(4.5 * FPS)):
            yield intro
        for sc in scenarios:
            yield from scenario_frames(sc)
    _encode(everything(), out)
