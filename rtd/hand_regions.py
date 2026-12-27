"""Experimental shelf inference on wrist-centred image regions."""
import numpy as np


def regions(shape, wrists):
    """Return bounded square slices. Reuse nearby views of the same area."""
    h, w = shape[:2]
    views = []
    for _, (x, y), _, scale in wrists:
        if not (0 <= x < w and 0 <= y < h):
            continue
        side = min(w, h, max(64, round(3 * scale)))
        left = min(w - side, max(0, round(x - side / 2)))
        top = min(h - side, max(0, round(y - side / 2)))
        if any(abs(x - (l + s/2)) <= s/4 and abs(y - (t + s/2)) <= s/4
               and s >= side for l, t, s in views):
            continue
        views.append((left, top, side))
    return views


def merge(predictions):
    """Greedy NMS in full-frame coordinates across overlapping views."""
    kept = []
    for score, box in sorted(predictions, key=lambda item: -item[0]):
        if not np.isfinite(score) or not np.isfinite(box).all() or min(box[2:] - box[:2]) <= 1:
            continue
        if kept:
            others = np.asarray(kept)
            overlap = np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])
            inter = np.prod(np.maximum(overlap, 0), axis=1)
            union = np.prod(box[2:] - box[:2]) + np.prod(others[:, 2:] - others[:, :2], axis=1) - inter
            if np.any(inter >= 0.5 * union):
                continue
        kept.append(box)
    return np.asarray(kept, dtype=float).reshape(-1, 4)


def predict_regions(model, frame, views, device=None):
    """Ultralytics returns xyxy in source crop pixels, before network resizing."""
    proposals = []
    for start in range(0, len(views), 8):
        batch = views[start:start + 8]
        crops = [frame[t:t+s, l:l+s] for l, t, s in batch]
        results = model.predict(crops, conf=0.25, imgsz=320, device=device, verbose=False)
        for (left, top, side), result in zip(batch, results, strict=True):
            boxes = result.boxes.xyxy.cpu().numpy()
            scores = result.boxes.conf.cpu().numpy()
            for box, score in zip(boxes, scores, strict=True):
                # Discard artificial crop-edge fragments before combining views.
                if ((left and box[0] <= 1) or (top and box[1] <= 1)
                        or (left + side < frame.shape[1] and box[2] >= side - 1)
                        or (top + side < frame.shape[0] and box[3] >= side - 1)):
                    continue
                proposals.append((score, np.clip(box, 0, side) + [left, top, left, top]))
    return merge(proposals)
