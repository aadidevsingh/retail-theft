"""
Privacy for the evidence the system saves and shows. Shoppers who did nothing wrong appear in every clip.

  none          raw video (reviewer sees everyone's face)
  blur-others   faces of everyone EXCEPT the flagged person are pixelated   (default)
  blur-all      every face is pixelated; the reviewer still sees body language, not identity
  skeleton      no camera pixels at all: only skeletons, boxes and zones on a dark canvas

Faces are located from the pose keypoints (nose / eyes / ears), so no face detector or face recognition is
involved. Pixelation (not a Gaussian blur) is used because it is much harder to reverse. A face the pose model
failed to see will NOT be hidden, so treat this as risk reduction, not a guarantee.
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import L_EAR, L_EYE, L_SHO, NOSE, R_EAR, R_EYE, R_SHO

MODES = ("none", "blur-others", "blur-all", "skeleton")
EDGES = [(0, 1), (0, 2), (1, 3), (2, 4), (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11),
         (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def head_box(kpts, box, conf_thr=0.3) -> tuple[float, float, float, float]:
    """Generous box around the head, from face keypoints (falls back to the top of the person's box)."""
    x1, y1, x2, y2 = box
    bh = max(y2 - y1, 1.0)
    pts = np.asarray(kpts, float)
    face = pts[[NOSE, L_EYE, R_EYE, L_EAR, R_EAR]]
    vis = face[face[:, 2] >= conf_thr, :2]
    cx, cy = vis.mean(0) if len(vis) else ((x1 + x2) / 2, y1 + 0.07 * bh)
    sho = pts[[L_SHO, R_SHO]]
    sw = np.linalg.norm(sho[0, :2] - sho[1, :2]) if (sho[:, 2] >= conf_thr).all() else 0.25 * bh
    r = max(0.5 * sw, 0.06 * bh)   # about one shoulder-width wide: covers head and hair, leaves the body visible
    return cx - r, cy - 1.0 * r, cx + r, cy + 1.2 * r


def pixelate(img: np.ndarray, box, blocks: int = 5) -> None:
    """Replace the region with a coarse mosaic, in place."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(int(box[0]), 0), max(int(box[1]), 0), min(int(box[2]), w), min(int(box[3]), h)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    small = cv2.resize(img[y1:y2, x1:x2], (blocks, blocks), interpolation=cv2.INTER_AREA)
    img[y1:y2, x1:x2] = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)


def skeleton_canvas(shape, dets, flagged=(), scene=None) -> np.ndarray:
    """A camera-free picture: skeletons and boxes on a dark canvas (flagged people in red)."""
    h, w = shape[:2]
    img = np.full((h, w, 3), 28, np.uint8)
    if scene is not None:
        scene.draw(img)
    for d in dets:
        col = (70, 70, 235) if d.track_id in flagged else (110, 200, 90)
        k = np.asarray(d.kpts, float)
        for a, b in EDGES:
            if k[a, 2] >= 0.3 and k[b, 2] >= 0.3:
                cv2.line(img, tuple(k[a, :2].astype(int)), tuple(k[b, :2].astype(int)), (235, 235, 235), 2, cv2.LINE_AA)
        x1, y1, x2, y2 = map(int, d.box)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
        cv2.putText(img, f"#{d.track_id}", (x1, max(y1 - 6, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
    return img


def apply_privacy(frame: np.ndarray, dets, mode: str = "blur-others", flagged=(), scene=None) -> np.ndarray:
    """Return a frame that is safe to save/show under `mode`. The input frame is never modified."""
    if mode not in MODES:
        raise ValueError(f"privacy mode must be one of {MODES}")
    if mode == "none":
        return frame
    if mode == "skeleton":
        return skeleton_canvas(frame.shape, dets, flagged, scene)
    out = frame.copy()
    for d in dets:
        if mode == "blur-all" or d.track_id not in flagged:
            pixelate(out, head_box(d.kpts, d.box))
    return out
