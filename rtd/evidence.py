"""
Evidence a reviewer can read in five seconds.

A single snapshot at the moment of the alert usually shows a person standing still. What a reviewer needs is the
STORY: the item in the hand, the hand going in, the hand coming out. `make_storyboard` picks those key moments from
the recent video, crops each one tight on the flagged person (essential in a crowd), applies the privacy mode, labels
the time and whether the detector saw an item in the hand, and lines them up under a header with the alert summary.

    Item in hand      Hand goes in        During              After
    [item in hand]    [hand at pocket]    [hand hidden]       [hand out: no item]
"""
from __future__ import annotations

import cv2
import numpy as np

from .privacy import apply_privacy
from .textutil import wrap_px

PRIORITY_COLOUR = {"P1": (60, 60, 225), "P2": (50, 150, 240), "P3": (90, 190, 220)}
LABEL_H, HEADER_H = 34, 52


def key_moments(alert) -> list[tuple[float, str]]:
    """(time, label) pairs worth showing, oldest first, never later than the alert."""
    now = alert.time_s
    shown = list(alert.cues)
    conceal = [c for c in shown if c.kind.startswith("item_concealed")]
    main = max(conceal or shown, key=lambda c: c.severity, default=None)
    if main is None:
        moments = [(now - 3.0, "Earlier"), (now - 1.5, "Moments before"), (now, "Alert")]
    elif conceal:
        end = now if main.ongoing else min(main.t_end + 0.6, now)
        picks = [min(c.t_start + 0.3, c.t_end, main.t_start - 0.6) for c in shown
                 if c.kind == "item_picked" and c.side == main.side
                 and c.t_start <= main.t_start - 0.6 and c.t_end >= main.t_start - 1.2]
        # a moment when the item is visibly in the hand, but always clearly before the hand goes in
        first = (max(picks), "Item in hand") if picks else (main.t_start - 1.2, "Before")
        moments = [first, (main.t_start, "Hand goes in"),
                   ((main.t_start + min(main.t_end, now)) / 2, "During"), (end, "Now" if main.ongoing else "After")]
    else:
        moments = [(main.t_start - 3.0, "Earlier"), (main.t_start - 1.5, "Moments before"), (main.t_start, "The moment")]
    out: list[tuple[float, str]] = []
    for t, label in sorted(m for m in moments if m[0] <= now + 1e-6):
        if not out or t - out[-1][0] >= 0.5:
            out.append((t, label))
    return out


def item_state(held, around=(), side=None) -> str:
    """
    What the item detector said about the person's hands at that moment, judged by a majority over `around`
    (the same person's flags a few frames either side), so one flickering frame can't contradict the story.
    """
    if held is None and not around:
        return "item detector off"
    flags = [np.asarray(h, float) for h in ([held] if held is not None else []) + list(around) if h is not None]
    if side in ("left", "right"):
        index = 0 if side == "left" else 1
        flags = [h[index:index + 1] for h in flags]
    known = [float(np.nanmax(h)) for h in flags if not np.all(np.isnan(h))]
    if not known:
        return "item in hand: unknown"
    return "item in hand: YES" if np.mean([k >= 0.5 for k in known]) >= 0.5 else "item in hand: no"


def crop_window(box, shape, margin=0.45, aspect=0.8):
    """A portrait crop window (x1, y1, x2, y2) centred on `box`, with margin, as large as needed (may exceed the frame)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = max((y2 - y1) * (1 + margin), (x2 - x1) * (1 + margin) / aspect, 60.0)
    w = h * aspect
    return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2


def _crop(img, win, tile_h, aspect=0.8):
    x1, y1, x2, y2 = (int(round(v)) for v in win)
    H, W = img.shape[:2]
    pad = max(0, -x1, -y1, x2 - W, y2 - H)
    if pad:
        img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        x1, y1, x2, y2 = x1 + pad, y1 + pad, x2 + pad, y2 + pad
    return cv2.resize(img[y1:y2, x1:x2], (int(tile_h * aspect), tile_h), interpolation=cv2.INTER_AREA)


def compose_storyboard(tiles: list[np.ndarray], captions: list[tuple[str, str]], alert) -> np.ndarray:
    """tiles: equal-size images; captions: (time/label, item state) per tile. Adds labels and a summary header."""
    th, tw = tiles[0].shape[:2]
    cells = []
    for tile, (top, sub) in zip(tiles, captions):
        cell = np.full((th + LABEL_H, tw, 3), 26, np.uint8)
        cell[:th] = tile
        cv2.rectangle(cell, (0, 0), (tw - 1, th - 1), (60, 60, 64), 1)
        cv2.putText(cell, top, (6, th + 15), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
        colour = (110, 220, 120) if "YES" in sub else (150, 150, 150)
        cv2.putText(cell, sub, (6, th + 29), cv2.FONT_HERSHEY_SIMPLEX, 0.38, colour, 1, cv2.LINE_AA)
        cells.append(cell)
    strip = np.hstack(cells)
    W = strip.shape[1]
    header = np.full((HEADER_H, W, 3), 38, np.uint8)
    pc = PRIORITY_COLOUR.get(alert.priority, (120, 120, 120))
    cv2.rectangle(header, (8, 10), (52, 40), pc, -1)
    cv2.putText(header, alert.priority or "--", (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    line = wrap_px(alert.summary or alert.headline, 0.5, 1, W - 250)[:2]
    for i, ln in enumerate(line):
        cv2.putText(header, ln, (64, 22 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    cv2.putText(header, f"{alert.confidence} confidence  {alert.incident_id}", (W - 178, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1, cv2.LINE_AA)
    return np.vstack([header, strip])


def make_storyboard(entries, alert, privacy: str = "blur-others", scene=None, tile_h: int = 280, max_gap_s: float = 1.5):
    """
    entries: [(time_s, frame, detections)] oldest first (the recent-video buffer). Returns a BGR image, or None if
    there is no usable footage for the key moments.
    """
    if not entries:
        return None
    tiles, caps, last_box = [], [], None
    times = np.array([e[0] for e in entries])
    main = max((c for c in alert.cues if c.kind.startswith("item_concealed")),
               key=lambda c: c.severity, default=None)
    side = main.side if main else None
    for t, label in key_moments(alert):
        i = int(np.argmin(np.abs(times - t)))
        if abs(times[i] - t) > max_gap_s:
            continue
        _, frame, dets = entries[i]
        me = next((d for d in dets if d.track_id == alert.track_id), None)
        if me is not None:
            last_box = me.box
        if last_box is None:
            continue
        safe = apply_privacy(frame, dets, privacy, {alert.track_id}, scene)
        tiles.append(_crop(safe, crop_window(last_box, frame.shape), tile_h))
        near = [next((d.held for d in entries[j][2] if d.track_id == alert.track_id), None) for j in range(max(i - 4, 0), min(i + 5, len(entries))) if j != i]
        state = item_state(None if me is None else me.held, [h for h in near if h is not None], side)
        caps.append((f"{entries[i][0]:.1f}s  {label}", f"{side}: {state}" if side else state))
    return compose_storyboard(tiles, caps, alert) if tiles else None
