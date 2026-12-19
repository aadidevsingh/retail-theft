"""
Store twin: a small top-down panel of the store, drawn next to the camera view.

The camera frame answers "what does this person look like?"; the twin answers "where is everybody, and
who should I look at?" at a glance: one dot per person at their foot position (bottom-centre of the box,
the same position zones use), coloured by risk, over the zone map, with the most recent alerts /
StoreScan findings listed underneath. No camera pixels are used, so the panel itself is privacy-safe.

    panel = render_twin((1280, 720), detections, zones=scene, findings=scanner.open.values())
    shown = append_panel(annotated_frame, panel)          # detect.py --twin --save-video out.mp4

render_twin is a pure function of plain data (no video, no models), so it is testable on its own.
Detections may be objects with .track_id/.box (and optional .risk/.score/.alerted), dicts with those
keys, or (track_id, box[, risk[, alerted]]) tuples. Zones may be a rtd.zones.Scene, a list of Zone
objects, dicts {"name", "role", "polygon"} (normalised 0-1, as in zones.json) or {"name", "role",
"box"} (frame pixels), or (name, role, box) tuples. Findings/alerts may be strings, StoreScan Finding
objects, monitor Alert objects, or dicts with a "text"/"headline" (plus optional category/priority).
"""
from __future__ import annotations

import cv2
import numpy as np

from .textutil import wrap_px
from .zones import ROLE_COLOUR

BG = (26, 28, 32)            # BGR, matching the report page's dark theme
FLOOR = (38, 41, 47)
GRID = (52, 56, 64)
TEXT = (232, 232, 232)
MUTED = (150, 155, 160)
OK, WATCH, ALERT = (80, 200, 90), (0, 190, 255), (60, 60, 255)   # green / amber / red (BGR)
CATEGORY_COLOUR = {"safety": ALERT, "security": WATCH, "operations": (235, 180, 90)}
PRIORITY_COLOUR = {"P1": ALERT, "P2": WATCH, "P3": MUTED}


def risk_colour(risk=None, alerted: bool = False):
    """Dot colour for a person: red if alerted (or risk at/over the usual 0.75 bar), amber if elevated, else green."""
    if alerted or (risk is not None and risk >= 0.75):
        return ALERT
    if risk is not None and risk >= 0.45:
        return WATCH
    return OK


def foot_position(box) -> tuple[float, float]:
    """Where a person stands: bottom-centre of their box (the position zones and StoreScan use)."""
    x1, _y1, x2, y2 = (float(v) for v in box)
    return (x1 + x2) / 2.0, y2


def _get(obj, *names, default=None):
    for name in names:
        v = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if v is not None:
            return v
    return default


def _people(detections) -> list[dict]:
    out = []
    for d in detections or []:
        if isinstance(d, (tuple, list)):
            tid, box = d[0], d[1]
            risk = d[2] if len(d) > 2 else None
            alerted = bool(d[3]) if len(d) > 3 else False
        else:
            tid, box = _get(d, "track_id", "id", default="?"), _get(d, "box")
            risk, alerted = _get(d, "risk", "score"), bool(_get(d, "alerted", default=False))
        if box is not None:
            out.append({"track_id": tid, "box": box, "risk": None if risk is None else float(risk), "alerted": alerted})
    return out


def _zones(zones, frame_size) -> list[dict]:
    """Normalise every accepted zone form to {name, role, polygon in frame pixels}."""
    if zones is None:
        return []
    raw = zones.zones if hasattr(zones, "zones") else zones      # a Scene, or a list of zones
    W, H = frame_size
    out = []
    for z in raw or []:
        if isinstance(z, (tuple, list)):
            name, role, box = z[0], (z[1] if len(z) > 1 else ""), z[2]
            poly = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], float)
        else:
            name, role = _get(z, "name", default="zone"), _get(z, "role", default="")
            poly = _get(z, "polygon")
            if poly is None and _get(z, "box", "rect") is not None:
                b = _get(z, "box", "rect")
                poly = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]], float)
            else:
                poly = np.asarray(poly, float)
                if poly.size and poly.max() <= 1.5:              # normalised 0-1, as in zones.json
                    poly = poly * [W, H]
        if poly is not None and len(poly) >= 3:
            out.append({"name": str(name), "role": str(role), "polygon": poly})
    return out


def _finding_lines(findings, alerts) -> list[tuple[str, tuple]]:
    """(text, colour) per finding/alert, oldest first; the caller keeps the most recent that fit."""
    out = []
    for f in list(findings or []) + list(alerts or []):
        if isinstance(f, str):
            out.append((f, TEXT))
            continue
        text = _get(f, "text", "headline", "summary", default="")
        if not text:
            continue
        tag = _get(f, "incident_id", "id", default="")
        tid = _get(f, "track_id")
        prefix = " ".join(x for x in (str(tag), f"#{tid}" if tid is not None else "") if x)
        colour = CATEGORY_COLOUR.get(_get(f, "category", default="")) or \
            PRIORITY_COLOUR.get(_get(f, "priority", default=""), TEXT)
        out.append(((f"{prefix}: " if prefix else "") + str(text), colour))
    return out


def _text(img, s, x, y, scale, colour, thick=1):
    cv2.putText(img, str(s).encode("ascii", "replace").decode(), (int(x), int(y)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


def render_twin(frame_size, detections=(), zones=None, findings=(), alerts=(), panel_size=(440, 640),
                title="STORE TWIN", time_s=None, max_findings=6) -> np.ndarray:
    """
    Draw the twin panel. frame_size is the camera frame (width, height) the boxes/zones are in;
    panel_size is the image returned. The map keeps the frame's aspect ratio; people are dots at
    their foot position, coloured by risk (see risk_colour), zones are labelled areas underneath.
    """
    W, H = (float(v) for v in frame_size)
    pw, ph = (int(v) for v in panel_size)
    if W <= 0 or H <= 0 or pw < 160 or ph < 100:
        raise ValueError(f"need a positive frame_size and a panel of at least 160x100, got {frame_size} / {panel_size}")
    img = np.full((ph, pw, 3), BG, np.uint8)
    scale = 0.46 if pw >= 380 else 0.40
    margin, title_h = 10, 26 if ph >= 200 else 20
    _text(img, title, margin, title_h - 7, scale + 0.06, TEXT, 2)
    if time_s is not None:
        label = f"t={time_s:.0f}s"
        _text(img, label, pw - margin - cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0],
              title_h - 7, scale, MUTED)

    # --- the map: as large as fits above the findings, keeping the frame's aspect ratio
    reserve = 176 if ph >= 430 else 118 if ph >= 300 else 62 if ph >= 190 else 34
    avail_w, avail_h = pw - 2 * margin, max(ph - title_h - reserve, 30)
    map_w = min(avail_w, avail_h * W / H)
    map_h = map_w * H / W
    mx, my = (pw - map_w) / 2.0, float(title_h + 4)
    cv2.rectangle(img, (int(mx), int(my)), (int(mx + map_w), int(my + map_h)), FLOOR, -1)
    for i in range(1, 8):                                        # the coarse floor grid StoreScan talks about (aisle C4 ...)
        x = int(mx + map_w * i / 8)
        cv2.line(img, (x, int(my)), (x, int(my + map_h)), GRID, 1)
    for j in range(1, 6):
        y = int(my + map_h * j / 6)
        cv2.line(img, (int(mx), y), (int(mx + map_w), y), GRID, 1)
    to_map = lambda x, y: (mx + min(max(x / W, 0.0), 1.0) * map_w, my + min(max(y / H, 0.0), 1.0) * map_h)

    for z in _zones(zones, (W, H)):
        pts = np.array([to_map(x, y) for x, y in z["polygon"]], np.int32)
        colour = ROLE_COLOUR.get(z["role"], MUTED)
        layer = img.copy()
        cv2.fillPoly(layer, [pts], colour)
        img[:] = cv2.addWeighted(layer, 0.30, img, 0.70, 0)
        cv2.polylines(img, [pts], True, colour, 1, cv2.LINE_AA)
        label = z["name"] + (f" ({z['role']})" if z["role"] else "")
        while label and cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)[0][0] > max(pts[:, 0].max() - pts[:, 0].min() - 4, 30):
            label = label[:-1]
        _text(img, label, pts[:, 0].min() + 3, pts[:, 1].min() + 13, 0.36, colour)
    cv2.rectangle(img, (int(mx), int(my)), (int(mx + map_w), int(my + map_h)), GRID, 1)

    people = _people(detections)
    for p in sorted(people, key=lambda p: (p["alerted"], p["risk"] or 0)):   # calm first, alerted on top
        cx, cy = to_map(*foot_position(p["box"]))
        colour = risk_colour(p["risk"], p["alerted"])
        r = 8 if p["alerted"] else 6
        cv2.circle(img, (int(cx), int(cy)), r + 2, (255, 255, 255) if p["alerted"] else BG, -1)
        cv2.circle(img, (int(cx), int(cy)), r, colour, -1)
        label = f"#{p['track_id']}" + (f" {p['risk']:.2f}" if p["risk"] is not None else "")
        lw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0]
        lx = cx + r + 4 if cx + r + 4 + lw <= pw - margin else cx - r - 4 - lw   # near the right edge: label on the left
        _text(img, label, max(lx, margin), min(max(cy + 4, my + 12), my + map_h - 3), 0.4, colour)

    # --- legend + recent findings / alerts underneath
    y = my + map_h + 18
    if ph >= 260:
        x = margin
        for colour, word in ((OK, "ok"), (WATCH, "watch"), (ALERT, "alert")):
            cv2.circle(img, (int(x + 5), int(y - 4)), 5, colour, -1)
            _text(img, word, x + 14, y, 0.4, MUTED)
            x += 14 + cv2.getTextSize(word, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0] + 16
        _text(img, f"{len(people)} people, foot position", pw - margin -
              cv2.getTextSize(f"{len(people)} people, foot position", cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)[0][0], y, 0.4, MUTED)
        y += 22
    lines = _finding_lines(findings, alerts)[-max_findings:] if max_findings else []
    if y < ph - 14:
        _text(img, "Recent findings / alerts", margin, y, scale, TEXT, 1)
        y += 18
        if not lines:
            _text(img, "none", margin, y, scale, MUTED)
        line_h = int(30 * scale) + 4
        # Keep the NEWEST findings that fit: on a short panel only a line or two fits, and
        # taking the oldest first left the list stuck on the first alert for the whole clip.
        capacity = max(1, int((ph - 6 - y) // line_h))
        kept, used = [], 0
        for text, colour in reversed(lines):
            rows = min(2, len(wrap_px(text.encode("ascii", "replace").decode(), scale, 1, pw - 2 * margin - 12)))
            if kept and used + rows > capacity:
                break
            kept.append((text, colour))
            used += rows
        for text, colour in reversed(kept):
            rows = wrap_px(text.encode("ascii", "replace").decode(), scale, 1, pw - 2 * margin - 12)[:2]
            for i, row in enumerate(rows):
                if y > ph - 6:
                    return img
                _text(img, ("- " if i == 0 else "  ") + row, margin, y, scale, colour)
                y += line_h
    return img


def append_panel(frame: np.ndarray, panel: np.ndarray) -> np.ndarray:
    """The annotated frame with the twin panel on its right (panel resized to the frame's height if needed)."""
    if panel.shape[0] != frame.shape[0]:
        panel = cv2.resize(panel, (panel.shape[1], frame.shape[0]))
    return np.hstack([frame, panel])
