"""
"Is this hand holding an item?" - the signal that lets alerts say things like
"hand held an item, went into the pocket and came out with no visible item".

A pose model cannot see objects, so this runs a normal YOLO OBJECT detector next to the pose
model and checks whether a detected object sits at each wrist.

Per wrist the answer is 1.0 (object at the hand), 0.0 (hand visible, no object) or NaN (wrist not
visible, so nothing can be said). Items inside a closed fist are often invisible, so 0.0 means
"no visible item", never proof that the hand is empty.

Accuracy note: the default COCO weights only know ~80 everyday classes (bottle, cup, book...),
which covers few retail products. For real use, train a detector on your own store's products and
pass it with --object-weights: every class of that model then counts as a hand-held item.
"""
from __future__ import annotations

import numpy as np

from .features import L_HIP, L_SHO, L_WRI, R_HIP, R_SHO, R_WRI

# Containers a shoplifter might use. They are not "items"; instead we note when a hand goes to one.
BAG_CLASSES = {"backpack", "handbag", "suitcase", "bag", "shopping bag"}

# COCO classes that are NOT shop items: people, personal belongings (a phone going into a pocket
# is normal), bags worn on the body, and large furniture / vehicles / appliances.
DEFAULT_IGNORE = {
    "person", "cell phone", "backpack", "handbag", "suitcase", "tie", "umbrella",
    "chair", "couch", "bed", "dining table", "toilet", "tv", "laptop", "bench", "potted plant",
    "refrigerator", "oven", "microwave", "sink", "car", "truck", "bus", "bicycle", "motorcycle",
}


def items_near_wrists(kpts, item_boxes, person_box, radius=0.45, conf_thr=0.3, max_area_frac=0.25):
    """
    Pure geometry (no ML): returns (left, right) in {1.0, 0.0, NaN}.
    kpts: (17,3); item_boxes: (N,4) xyxy of candidate items; person_box: xyxy.
    An item counts if its box comes within `radius` torso-lengths of the wrist and is not huge.
    """
    kpts = np.asarray(kpts, float)
    px1, py1, px2, py2 = person_box
    torso = np.linalg.norm(kpts[[L_SHO, R_SHO], :2].mean(0) - kpts[[L_HIP, R_HIP], :2].mean(0))
    if not np.isfinite(torso) or torso < 5:
        torso = 0.3 * max(py2 - py1, 1.0)  # fall back to a fraction of the person's height
    r = radius * torso
    boxes = np.asarray(item_boxes, float).reshape(-1, 4)
    if len(boxes):
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        boxes = boxes[area <= max_area_frac * max((px2 - px1) * (py2 - py1), 1.0)]
    out = []
    for wri in (L_WRI, R_WRI):
        x, y, c = kpts[wri]
        if c < conf_thr or not np.isfinite(x):
            out.append(float("nan"))
            continue
        if len(boxes) == 0:
            out.append(0.0)
            continue
        dx = np.maximum(np.maximum(boxes[:, 0] - x, 0), x - boxes[:, 2])  # distance from wrist to box
        dy = np.maximum(np.maximum(boxes[:, 1] - y, 0), y - boxes[:, 3])
        out.append(1.0 if np.any(np.hypot(dx, dy) <= r) else 0.0)
    return tuple(out)


class HeldItemDetector:
    """Runs a YOLO object detector and fills `det.held` on pose detections."""

    def __init__(self, weights="yolov8n.pt", conf=0.25, imgsz=640, device=None, custom_classes=False):
        from ultralytics import YOLO  # lazy import
        self.model = YOLO(weights)
        self.conf, self.imgsz, self.device = conf, imgsz, device
        # custom store models: every class except bags counts as an item
        self.ignore = (set() if custom_classes else DEFAULT_IGNORE) | BAG_CLASSES

    def annotate(self, frame, detections):
        self.personal_boxes = []
        if not detections:
            return detections
        r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        boxes, bag_boxes = [], []
        if r.boxes is not None and len(r.boxes):
            names = r.names
            for b, c in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.int().cpu().tolist()):
                if names[c] in BAG_CLASSES | {"cell phone", "laptop", "umbrella"}:
                    self.personal_boxes.append(b)
                if names[c] in BAG_CLASSES:
                    bag_boxes.append(b)
                elif names[c] not in self.ignore:
                    boxes.append(b)
        for d in detections:
            d.held = items_near_wrists(d.kpts, boxes, d.box)
            # a hand AT a bag: close to the box (bags are big, so allow large boxes)
            d.bag = items_near_wrists(d.kpts, bag_boxes, d.box, radius=0.25, max_area_frac=0.7)
        return detections
