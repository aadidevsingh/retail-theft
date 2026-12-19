"""
Drawing: turn skeleton keypoints into people you can read at a glance, and give them a store to stand in.

  draw_figure      a dressed person (shirt, trousers, shoes, hair, a face that turns) with a floor shadow
  draw_item        a product in a hand (box or bottle)
  draw_bag         a handbag hanging at a hip, with strap
  draw_store       the shop floor: tiled floor in perspective, shelving full of products, tills, door, stockroom
  skeleton_overlay what the pose model actually sees, drawn thin on top

Everything is drawn from the same keypoints the detector uses, so what you see is what the system analysed.
People are dressed deterministically from their track id (never from anything about their behaviour).
Callers draw at 2x and shrink for smooth edges (see rtd/render.py).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .features import L_ANK, L_EAR, L_ELB, L_EYE, L_HIP, L_KNE, L_SHO, L_WRI, NOSE, R_ANK, R_EAR, R_ELB, R_EYE, R_HIP, R_KNE, R_SHO, R_WRI
from .privacy import EDGES

AA = cv2.LINE_AA


@dataclass(frozen=True)
class Outfit:
    shirt: tuple
    pants: tuple
    hair: tuple
    skin: tuple
    long_sleeves: bool = False
    badge: bool = False        # staff name badge + lanyard


# BGR colours; skin tones and hair deliberately varied and assigned only from the track id
PALETTE = [
    Outfit((200, 120, 55), (62, 52, 48), (28, 32, 42), (150, 182, 228)),
    Outfit((88, 160, 78), (92, 118, 140), (40, 92, 150), (140, 172, 218), True),
    Outfit((62, 62, 205), (140, 98, 62), (22, 22, 28), (112, 148, 198)),
    Outfit((70, 205, 232), (55, 50, 52), (70, 130, 195), (172, 198, 238)),
    Outfit((152, 74, 132), (80, 80, 86), (30, 40, 70), (128, 160, 208), True),
    Outfit((146, 146, 150), (40, 40, 44), (52, 62, 74), (98, 130, 178), True),
    Outfit((150, 162, 52), (150, 172, 192), (205, 205, 210), (158, 188, 230)),
    Outfit((45, 132, 232), (84, 54, 44), (24, 24, 30), (88, 118, 165)),
]
STAFF = Outfit((172, 98, 36), (46, 42, 42), (36, 44, 58), (140, 172, 220), badge=True)
SHOES = (30, 30, 36)
ITEM_COLOURS = [(205, 90, 232), (60, 150, 245), (190, 175, 40), (90, 200, 120), (70, 70, 225)]


def outfit_for(track_id: int, role: str | None = None) -> Outfit:
    return STAFF if role == "staff" else PALETTE[(int(track_id) * 5 + 3) % len(PALETTE)]


def _dark(c, k=0.45):
    return tuple(int(v * k) for v in c)


def _dim(c, k=0.55):
    return tuple(int(v * k + 40 * (1 - k)) for v in c)


def _I(p):
    return int(round(float(p[0]))), int(round(float(p[1])))


def _limb(img, a, b, width, col, edge=None):
    width = max(int(round(width)), 2)
    e = max(1, int(width * 0.14))
    for c, w in ((edge or _dark(col), width + 2 * e), (col, width)):
        cv2.line(img, _I(a), _I(b), c, w, AA)
        cv2.circle(img, _I(a), w // 2, c, -1, AA)
        cv2.circle(img, _I(b), w // 2, c, -1, AA)


def _soft_ellipse(img, centre, axes, colour, alpha):
    """Translucent ellipse blended inside its own bounding box only (cheap even on large canvases)."""
    h, w = img.shape[:2]
    x1, y1 = max(int(centre[0] - axes[0]) - 2, 0), max(int(centre[1] - axes[1]) - 2, 0)
    x2, y2 = min(int(centre[0] + axes[0]) + 3, w), min(int(centre[1] + axes[1]) + 3, h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    layer = roi.copy()
    cv2.ellipse(layer, (int(centre[0]) - x1, int(centre[1]) - y1), (max(int(axes[0]), 1), max(int(axes[1]), 1)), 0, 0, 360, colour, -1, AA)
    cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0, roi)


def draw_item(img, wrist, T, kind=0, colour=(205, 90, 232)):
    """A product held in the hand: a box (kind 0) or a bottle (kind 1)."""
    x, y = float(wrist[0]), float(wrist[1]) - 0.2 * T
    if kind % 2 == 0:
        w, h = 0.34 * T, 0.52 * T
        p1, p2 = (int(x - w / 2), int(y - h / 2)), (int(x + w / 2), int(y + h / 2))
        cv2.rectangle(img, p1, p2, colour, -1, AA)
        cv2.rectangle(img, (p1[0], int(y - h * 0.12)), (p2[0], int(y + h * 0.18)), (245, 245, 245), -1, AA)   # label
        cv2.rectangle(img, p1, p2, _dark(colour), max(1, int(T * 0.03)), AA)
    else:
        w, h = 0.24 * T, 0.58 * T
        cv2.ellipse(img, _I((x, y + h * 0.1)), (int(w / 2), int(h * 0.38)), 0, 0, 360, colour, -1, AA)
        cv2.rectangle(img, (int(x - w * 0.16), int(y - h * 0.5)), (int(x + w * 0.16), int(y - h * 0.15)), colour, -1, AA)
        cv2.rectangle(img, (int(x - w * 0.2), int(y - h * 0.56)), (int(x + w * 0.2), int(y - h * 0.46)), (235, 235, 235), -1, AA)
        cv2.ellipse(img, _I((x, y + h * 0.1)), (int(w / 2), int(h * 0.38)), 0, 0, 360, _dark(colour), max(1, int(T * 0.03)), AA)


def draw_bag(img, hip_mid, shoulder, T, side, at_bag=False, colour=(52, 88, 140)):
    """A handbag hanging at the hip on `side` (-1 left / +1 right) with a strap from that shoulder."""
    cx, cy = hip_mid[0] + side * 0.72 * T, hip_mid[1] + 0.58 * T
    w, h = 0.56 * T, 0.46 * T
    cv2.line(img, _I(shoulder), _I((cx - side * 0.1 * T, cy - h / 2)), _dark(colour, 0.5), max(2, int(T * 0.05)), AA)     # strap
    body = np.array([[cx - w * 0.42, cy - h / 2], [cx + w * 0.42, cy - h / 2], [cx + w / 2, cy + h / 2], [cx - w / 2, cy + h / 2]], np.int32)
    cv2.fillPoly(img, [body], colour, AA)
    cv2.line(img, _I((cx - w * 0.42, cy - h * 0.12)), _I((cx + w * 0.42, cy - h * 0.12)), _dark(colour, 0.6), max(1, int(T * 0.03)), AA)  # flap
    cv2.circle(img, _I((cx, cy - h * 0.12)), max(2, int(T * 0.04)), (90, 180, 220), -1, AA)                                     # clasp
    cv2.polylines(img, [body], True, (60, 190, 255) if at_bag else _dark(colour, 0.55), max(1, int(T * (0.06 if at_bag else 0.035))), AA)


def draw_figure(img, pts, conf, outfit: Outfit, held=None, bag_side=None, at_bag=False, item_kind=0,
                item_colour=(205, 90, 232), shadow=True, markers=True):
    """Draw one dressed person from COCO-17 keypoints (pixels on `img`). Hidden joints are dimmed and ringed."""
    pts, conf = np.asarray(pts, float), np.asarray(conf, float)
    mid_sho, mid_hip = pts[[L_SHO, R_SHO]].mean(0), pts[[L_HIP, R_HIP]].mean(0)
    T = max(float(np.linalg.norm(mid_sho - mid_hip)), 8.0)
    ok = lambda i: conf[i] >= 0.3
    shirt, pants, skin = outfit.shirt, outfit.pants, outfit.skin

    if shadow:
        foot_y = max(pts[L_ANK, 1], pts[R_ANK, 1])
        _soft_ellipse(img, ((pts[L_ANK, 0] + pts[R_ANK, 0]) / 2, foot_y + 0.06 * T), (0.95 * T, 0.2 * T), (10, 10, 12), 0.38)

    # legs
    for hip, kne, ank in ((L_HIP, L_KNE, L_ANK), (R_HIP, R_KNE, R_ANK)):
        c = pants if ok(kne) and ok(ank) else _dim(pants)
        _limb(img, pts[hip], pts[kne], 0.40 * T, c)
        _limb(img, pts[kne], pts[ank], 0.33 * T, c)
        cv2.ellipse(img, _I((pts[ank, 0], pts[ank, 1] + 0.04 * T)), (int(0.2 * T), int(0.11 * T)), 0, 0, 360, SHOES, -1, AA)

    if bag_side is not None:
        draw_bag(img, mid_hip, pts[L_SHO if bag_side < 0 else R_SHO], T, bag_side, at_bag)

    # torso with shoulders, belt and collar
    out = (mid_sho - mid_hip)
    side_v = pts[R_SHO] - pts[L_SHO]
    side_v = side_v / max(np.linalg.norm(side_v), 1e-6)
    poly = np.array([pts[L_SHO] - side_v * 0.10 * T, pts[R_SHO] + side_v * 0.10 * T,
                     pts[R_HIP] + side_v * 0.08 * T, pts[L_HIP] - side_v * 0.08 * T], np.float32)
    cv2.fillPoly(img, [poly.astype(np.int32)], shirt, AA)
    cv2.polylines(img, [poly.astype(np.int32)], True, _dark(shirt), max(1, int(T * 0.05)), AA)
    cv2.line(img, _I(pts[L_HIP] - side_v * 0.06 * T), _I(pts[R_HIP] + side_v * 0.06 * T), _dark(pants, 0.7), max(2, int(T * 0.1)), AA)   # belt
    for sh in (L_SHO, R_SHO):
        cv2.circle(img, _I(pts[sh]), int(0.14 * T), shirt, -1, AA)
    if outfit.badge:
        b = mid_sho - out * 0.32 - side_v * 0.18 * T
        cv2.rectangle(img, _I(b - (0.07 * T, 0.05 * T)), _I(b + (0.07 * T, 0.07 * T)), (245, 245, 245), -1, AA)
        cv2.line(img, _I(mid_sho - out * 0.05), _I(b), (235, 235, 235), max(1, int(T * 0.025)), AA)                     # lanyard

    # arms: short sleeves unless long_sleeves; hands in skin
    for sh, el, wr in ((L_SHO, L_ELB, L_WRI), (R_SHO, R_ELB, R_WRI)):
        wc = ok(wr)
        _limb(img, pts[sh], pts[el], 0.27 * T, shirt)
        fore = shirt if outfit.long_sleeves else skin
        _limb(img, pts[el], pts[wr], 0.21 * T, fore if wc else _dim(fore))
        cv2.circle(img, _I(pts[wr]), max(2, int(0.12 * T)), skin if wc else _dim(skin), -1, AA)
        if markers and not wc:
            cv2.circle(img, _I(pts[wr]), max(4, int(0.2 * T)), (60, 170, 240), max(1, int(T * 0.03)), AA)   # ring: hand out of view

    # head: neck, head, hair, ears, eyes, nose (so a turning head is visible)
    face_ids = [NOSE, L_EYE, R_EYE, L_EAR, R_EAR]
    vis = pts[face_ids][conf[face_ids] >= 0.3]
    hc = vis.mean(0) if len(vis) >= 2 else mid_sho + out * 0.62
    R = 0.31 * T
    _limb(img, mid_sho, hc + (0, R * 0.7), 0.17 * T, skin)
    cv2.circle(img, _I(hc), int(R), skin, -1, AA)
    for ear in (L_EAR, R_EAR):
        if ok(ear):
            cv2.circle(img, _I(pts[ear]), max(2, int(0.07 * T)), skin, -1, AA)
    cv2.ellipse(img, _I(hc), (int(R * 1.05), int(R * 1.05)), 0, 165, 375, outfit.hair, -1, AA)        # hair: a cap...
    cv2.ellipse(img, _I((hc[0], hc[1] + 0.26 * R)), (int(R * 0.88), int(R * 0.72)), 0, 0, 360, skin, -1, AA)   # ...with the face drawn over its lower part
    cv2.circle(img, _I(hc), int(R), _dark(skin, 0.6), max(1, int(T * 0.03)), AA)
    for eye in (L_EYE, R_EYE):
        if ok(eye):
            cv2.circle(img, _I(pts[eye]), max(1, int(0.04 * T)), (35, 28, 28), -1, AA)
    if ok(NOSE):
        cv2.line(img, _I(pts[NOSE] - (0, 0.02 * T)), _I(pts[NOSE] + (0, 0.07 * T)), _dark(skin, 0.7), max(1, int(T * 0.03)), AA)

    # an item in a hand (drawn last, on top of the fingers)
    if held is not None:
        for i, wr in enumerate((L_WRI, R_WRI)):
            if np.isfinite(held[i]) and held[i] >= 0.5 and ok(wr):
                draw_item(img, pts[wr], T, item_kind, item_colour)
    return T


def skeleton_overlay(img, pts, conf, colour=(255, 225, 110), thickness=1, alpha=0.6):
    """The pose model's view of the person: thin and translucent, so the figure underneath stays readable."""
    pts, conf = np.asarray(pts, float), np.asarray(conf, float)
    h, w = img.shape[:2]
    pad = 8
    x1, y1 = max(int(pts[:, 0].min()) - pad, 0), max(int(pts[:, 1].min()) - pad, 0)
    x2, y2 = min(int(pts[:, 0].max()) + pad, w), min(int(pts[:, 1].max()) + pad, h)
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    layer = roi.copy()
    off = np.array([x1, y1], float)
    for a, b in EDGES:
        if conf[a] >= 0.3 and conf[b] >= 0.3:
            cv2.line(layer, _I(pts[a] - off), _I(pts[b] - off), colour, thickness, AA)
    for i, p in enumerate(pts):
        if conf[i] >= 0.3:
            cv2.circle(layer, _I(p - off), thickness + 1, colour, -1, AA)
    cv2.addWeighted(layer, alpha, roi, 1 - alpha, 0, roi)


def chip(img, text, org, colour, scale=0.5, text_colour=(255, 255, 255)):
    """A small rounded label (track id, status)."""
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x, y = int(org[0]), int(org[1])
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 4, y + 4), colour, -1, AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, text_colour, 1, AA)


# ------------------------------------------------------------------------------------------------ the store
def _products(img, x1, y1, x2, y2, rng, rows=3):
    """Shelving: dark boards with rows of coloured product boxes."""
    cv2.rectangle(img, (x1, y1), (x2, y2), (44, 40, 38), -1)
    rh = (y2 - y1) / rows
    for r in range(rows):
        top = int(y1 + r * rh + 4)
        x = x1 + 4
        while x < x2 - 10:
            w = int(rng.integers(10, 22))
            h = int(rng.integers(int(rh * 0.45), int(rh * 0.82)))
            col = tuple(int(v) for v in rng.integers(70, 235, 3))
            cv2.rectangle(img, (x, int(top + rh - 8 - h)), (min(x + w, x2 - 4), int(top + rh - 8)), col, -1)
            cv2.rectangle(img, (x, int(top + rh - 8 - h)), (min(x + w, x2 - 4), int(top + rh - 8)), _dark(col, 0.5), 1)
            cv2.rectangle(img, (x + 2, int(top + rh - 8 - h * 0.6)), (min(x + w - 2, x2 - 6), int(top + rh - 8 - h * 0.35)), (240, 240, 240), -1)
            x += w + 2
        cv2.rectangle(img, (x1, int(y1 + (r + 1) * rh - 7)), (x2, int(y1 + (r + 1) * rh - 2)), (78, 72, 68), -1)    # shelf board
    cv2.rectangle(img, (x1, y1), (x2, y2), (24, 22, 22), 2)


def draw_store(w=1280, h=720, seed=7) -> np.ndarray:
    """The shop floor as seen by a ceiling camera. Layout matches rtd.scenarios.STORE."""
    rng = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    horizon = int(h * 0.27)
    # back wall
    img[:horizon] = (66, 62, 64)
    cv2.rectangle(img, (0, horizon - 12), (w, horizon), (46, 44, 46), -1)
    # floor with perspective tiles
    ys = np.linspace(0, 1, h - horizon)[:, None, None]
    img[horizon:] = (np.array((108, 114, 120)) * (0.78 + 0.28 * ys)).astype(np.uint8)
    vx, vy = w // 2, horizon - 260
    for k in range(-14, 15):
        x_bottom = w // 2 + k * 120
        cv2.line(img, (int(vx + (x_bottom - vx) * (horizon - vy) / (h - vy)), horizon), (x_bottom, h), (122, 128, 134), 1, AA)
    for k in range(1, 12):
        y = int(horizon + (h - horizon) * (k / 12) ** 1.55)
        cv2.line(img, (0, y), (w, y), (122, 128, 134), 1, AA)
    # wall shelving (left premium bay, right bay) and freestanding gondola in front of the premium bay
    _products(img, int(w * 0.05), 36, int(w * 0.37), horizon - 20, rng, rows=3)
    _products(img, int(w * 0.64), 36, int(w * 0.84), horizon - 20, rng, rows=3)
    cv2.rectangle(img, (int(w * 0.05), 6), (int(w * 0.37), 30), (30, 28, 90), -1)
    cv2.putText(img, "PREMIUM", (int(w * 0.17), 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2, AA)
    _products(img, int(w * 0.06), int(h * 0.455), int(w * 0.36), int(h * 0.52), rng, rows=2)                  # gondola front
    cv2.rectangle(img, (int(w * 0.06), int(h * 0.445)), (int(w * 0.36), int(h * 0.455)), (30, 30, 34), -1)
    # stockroom door
    cv2.rectangle(img, (int(w * 0.42), 30), (int(w * 0.58), horizon - 4), (58, 70, 96), -1)
    cv2.rectangle(img, (int(w * 0.42), 30), (int(w * 0.58), horizon - 4), (30, 34, 46), 3)
    cv2.rectangle(img, (int(w * 0.47), 6), (int(w * 0.53), 26), (40, 40, 200), -1)
    cv2.putText(img, "STAFF ONLY", (int(w * 0.4), 48), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 240), 1, AA)
    cv2.circle(img, (int(w * 0.565), 120), 5, (180, 190, 200), -1, AA)
    # tills: counters with registers and belts, hanging sign
    for i in range(3):
        x0 = int(w * (0.50 + 0.085 * i))
        cv2.rectangle(img, (x0, int(h * 0.50)), (x0 + int(w * 0.075), int(h * 0.62)), (52, 56, 62), -1)
        cv2.rectangle(img, (x0, int(h * 0.50)), (x0 + int(w * 0.075), int(h * 0.62)), (26, 28, 30), 2)
        cv2.rectangle(img, (x0 + 6, int(h * 0.455)), (x0 + 38, int(h * 0.50)), (30, 30, 34), -1)                # register screen
        cv2.rectangle(img, (x0 + 9, int(h * 0.462)), (x0 + 35, int(h * 0.485)), (150, 200, 120), -1)
        cv2.rectangle(img, (x0 + 44, int(h * 0.515)), (x0 + int(w * 0.07), int(h * 0.60)), (34, 34, 36), -1)      # belt
    cv2.rectangle(img, (int(w * 0.52), int(h * 0.40)), (int(w * 0.74), int(h * 0.44)), (70, 140, 60), -1)
    cv2.putText(img, "TILLS", (int(w * 0.585), int(h * 0.432)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (250, 250, 250), 2, AA)
    # exit: glass door on the right wall, mat on the floor
    dx = int(w * 0.905)
    cv2.rectangle(img, (dx, 20), (w - 8, int(h * 0.62)), (96, 112, 104), -1)
    cv2.rectangle(img, (dx, 20), (w - 8, int(h * 0.62)), (40, 44, 42), 4)
    cv2.line(img, ((dx + w - 8) // 2, 20), ((dx + w - 8) // 2, int(h * 0.62)), (40, 44, 42), 3)
    for off in (0.25, 0.7):
        cv2.line(img, (dx + 10, int(h * (0.1 + off * 0.4))), (dx + 40, int(h * (0.04 + off * 0.4))), (150, 170, 160), 3, AA)   # glass glint
    cv2.rectangle(img, (dx + 14, 4), (w - 22, 18), (40, 170, 70), -1)
    cv2.putText(img, "EXIT", (dx + 28, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, AA)
    cv2.rectangle(img, (int(w * 0.88), int(h * 0.62)), (w, int(h * 0.92)), (62, 62, 70), -1)                   # floor mat
    cv2.rectangle(img, (int(w * 0.88), int(h * 0.62)), (w, int(h * 0.92)), (44, 44, 50), 2)
    # staff door on the left
    cv2.rectangle(img, (0, int(h * 0.40)), (46, int(h * 0.80)), (84, 66, 52), -1)
    cv2.rectangle(img, (0, int(h * 0.40)), (46, int(h * 0.80)), (40, 32, 26), 3)
    cv2.putText(img, "STAFF", (4, int(h * 0.39)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 240), 1, AA)
    # CCTV look: soft vignette and a little grain
    yy, xx = np.mgrid[0:h, 0:w]
    vig = 1.0 - 0.34 * (((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2) / 2
    img = (img * vig[..., None]).clip(0, 255).astype(np.uint8)
    noise = rng.normal(0, 2.2, img.shape).astype(np.int16)
    return (img.astype(np.int16) + noise).clip(0, 255).astype(np.uint8)
