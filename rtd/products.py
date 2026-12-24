"""Optional, review-only shelf evidence. Never changes an alert or person score."""
from dataclasses import dataclass
from uuid import uuid4

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass
class Product:
    identity: int
    box: np.ndarray
    last: float
    shelf: str
    shelf_seen: int = 0
    owner: tuple | None = None
    contact: float | None = None
    origin: np.ndarray | None = None
    wrist: np.ndarray | None = None
    picked: float | None = None
    near_since: float | None = None
    reported: bool = False


def centres(boxes):
    return (boxes[..., :2] + boxes[..., 2:]) / 2


def associate(previous, boxes):
    """One-to-one spatial assignment with scale and displacement gates."""
    if not len(previous) or not len(boxes):
        return []
    a, b = previous[:, 2:] - previous[:, :2], boxes[:, 2:] - boxes[:, :2]
    ratio = a[:, None] / b
    delta = centres(previous)[:, None] - centres(boxes)
    cost = np.linalg.norm(delta / np.maximum(a[:, None], b), axis=2)
    valid = (cost <= 0.85) & ((ratio >= 0.5) & (ratio <= 2)).all(2)
    cost += 0.2 * np.abs(np.log(ratio)).sum(2)
    rows, cols = linear_sum_assignment(np.where(valid, cost, 1e5))
    return [(i, j) for i, j in zip(rows, cols) if valid[i, j]]


def hands(people):
    for person in people:
        kp = person.kpts
        torso = kp[[5, 6, 11, 12]]
        if not np.isfinite(torso).all() or torso[:, 2].min() < 0.4:
            continue
        hip = torso[2:, :2].mean(0)
        scale = np.linalg.norm(torso[:2, :2].mean(0) - hip)
        if scale < 12:
            continue
        for side, (x, y, conf) in zip(('left', 'right'), kp[9:11]):
            if np.isfinite([x, y, conf]).all() and conf >= 0.5:
                yield (person.track_id, side), np.array([x, y]), hip, scale


class ProductTracker:
    def __init__(self, scene):
        self.scene = scene
        self.tracks = []
        self.serial = 0
        self.session = uuid4().hex[:16]

    def update(self, t, boxes, people, personal=(), *, trace=None):
        """Inputs are pixel xyxy boxes. A watch polygon covers the shelf face."""
        boxes = np.asarray(boxes, float).reshape(-1, 4)
        valid = np.isfinite(boxes).all(1) & ((boxes[:, 2:] - boxes[:, :2]) > 1).all(1)
        boxes = boxes[valid]
        if trace is not None:
            trace.update(time_s=round(t, 4), invalid=int((~valid).sum()), proposals=[],
                         expired=[p.identity for p in self.tracks if not 0 <= t - p.last <= 0.4])
        self.tracks = [p for p in self.tracks if 0 <= t - p.last <= 0.4]
        pairs = associate(np.array([p.box for p in self.tracks]), boxes)
        matched = {j: self.tracks[i] for i, j in pairs}
        wrists = list(hands(people))
        if trace is not None:
            trace.update(wrists=len(wrists), people=len(people))
        # A wrist can support at most one product in dense displays.
        points = centres(boxes)
        nearest = {}
        for key, wrist, _, scale in wrists:
            distance = np.linalg.norm(points - wrist, axis=1)
            order = np.argsort(distance)
            if len(order) and (len(order) == 1 or distance[order[1]] - distance[order[0]] > 0.05 * scale):
                nearest[key] = order[0]
        events = []
        for j, box in enumerate(boxes):
            centre = centres(box)
            shelf = next((z.name for z in self.scene.zones_at(*centre) if z.role == "watch"), "")
            p = matched.get(j)
            if p is None:
                self.serial += 1
                p = Product(self.serial, box, t, shelf)
                self.tracks.append(p)
            gap = t - p.last
            p.last, p.box = t, box
            if trace is not None:
                row = dict(id=p.identity, linked=j in matched, on_shelf=bool(shelf),
                           had_contact=p.owner is not None)
                trace["proposals"].append(row)
            if p.reported:
                if trace is not None:
                    row["result"] = "already_reported"
                continue
            # A known phone, laptop or bag can overlap a product proposal.
            blocked = any(x <= centre[0] <= r and y <= centre[1] <= b for x, y, r, b in personal)
            nearby = [hand for hand in wrists if np.linalg.norm(hand[1] - centre) < 0.38 * hand[3]]
            candidates = [hand for hand in nearby if max(box[2:] - box[:2]) < 1.5 * hand[3]]
            reason = None
            if blocked:
                reason = "personal_veto"
            elif not wrists:
                reason = "no_usable_wrist"
            elif not nearby:
                reason = "too_far"
            elif not candidates:
                reason = "oversize"
            elif len(candidates) > 1:
                reason = "multiple_wrists"
            elif gap > 0.25:
                reason = "gap"
            elif candidates[0][0] not in nearest:
                reason = "ambiguous_boxes"
            elif nearest[candidates[0][0]] != j:
                reason = "other_box_closer"
            if reason:
                if trace is not None:
                    row["result"] = reason
                p.owner = p.picked = p.contact = p.near_since = None
                p.shelf_seen, p.shelf = 0, shelf
                continue
            key, wrist, hip, scale = candidates[0]
            if p.owner != key:
                if trace is not None:
                    row["result"] = "contact_on_shelf" if shelf else "contact_off_shelf"
                p.owner, p.contact, p.shelf = key, t, shelf
                p.shelf_seen = int(bool(shelf))
                p.origin, p.wrist = centre, wrist
                p.picked = p.near_since = None
                continue
            if not p.shelf:
                if trace is not None:
                    row["result"] = "no_origin"
                continue
            if p.picked is None:
                if t - p.contact > 3:
                    if trace is not None:
                        row["result"] = "timeout"
                    p.owner = None
                    continue
                if shelf == p.shelf:
                    p.shelf_seen += 1
                if p.shelf_seen < 2:
                    if trace is not None:
                        row["result"] = "need_second_sample"
                    continue
                travel, reach = centre - p.origin, wrist - p.wrist
                if shelf:
                    reason = "still_on_shelf"
                elif t - p.contact < 0.2:
                    reason = "too_early"
                elif np.linalg.norm(travel) < 0.45 * scale:
                    reason = "short_motion"
                elif np.linalg.norm(travel - reach) > 0.28 * scale:
                    reason = "motion_mismatch"
                if reason:
                    if trace is not None:
                        row["result"] = reason
                    continue
                p.picked = t
                kind = "shelf_departure"
            elif shelf or t - p.picked > 5:
                if trace is not None:
                    row["result"] = "returned_or_timeout"
                p.owner = None
                continue
            elif np.linalg.norm(centre - hip) <= 0.48 * scale:
                if p.near_since is None:
                    p.near_since = t
                if t - p.near_since < 0.3:
                    if trace is not None:
                        row["result"] = "waist_dwell"
                    continue
                p.reported = True
                kind = "product_near_waist"
            else:
                if trace is not None:
                    row["result"] = "away_from_waist"
                p.near_since = None
                continue
            if trace is not None:
                row["result"] = kind
            events.append(dict(product_id=f"{self.session}-{p.identity}", track_id=int(key[0]),
                               side=key[1], shelf=p.shelf, kind=kind, time_s=round(t, 3),
                               contact_s=round(p.contact, 3), departure_s=round(p.picked, 3)))
        return events


class ShelfObserver:
    def __init__(self, weights, scene, device=None, *, hand_regions=False):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.tracker = ProductTracker(scene)
        self.device = device
        self.hand_regions = hand_regions
        self.stats = dict(inference_frames=0, frames_with_boxes=0, boxes=0,
                          shelf_departure=0, product_near_waist=0)
        if hand_regions:
            self.stats.update(mode="hand_regions", crops=0)

    def update(self, t, frame, people, personal=(), *, trace=None):
        boxes = []
        if self.hand_regions:
            from .hand_regions import regions, predict_regions
            views = regions(frame.shape, hands(people))
            boxes = predict_regions(self.model, frame, views, self.device)
            self.stats["crops"] += len(views)
            if trace is not None:
                trace["views"] = len(views)
            inferred = bool(views)
        else:
            inferred = bool(people)
            if inferred:
                r = self.model.predict(frame, conf=0.25, imgsz=416, device=self.device, verbose=False)[0]
                boxes = r.boxes.xyxy.cpu().numpy()
        if inferred:
            self.stats["inference_frames"] += 1
            self.stats["frames_with_boxes"] += int(len(boxes) > 0)
            self.stats["boxes"] += len(boxes)
        events = self.tracker.update(t, boxes, people, personal, trace=trace)
        for event in events:
            self.stats[event["kind"]] += 1
        return events
