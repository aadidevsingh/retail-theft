"""Offline, fixed-camera motion check. No changes to the rules or shelf events."""
from collections import Counter, deque

import cv2
import numpy as np

from .products import hands


def background_shift(first, current, box):
    """Estimate camera translation from consistent features outside the contact."""
    if np.array_equal(first, current):
        return np.zeros(2)
    mask = np.full_like(first, 255)
    x, y, r, b = box
    mask[max(0, y-16):b+16, max(0, x-16):r+16] = 0
    points = cv2.goodFeaturesToTrack(first, 150, .015, 6, mask=mask)
    if points is None:
        return None
    dest, ok, error = cv2.calcOpticalFlowPyrLK(first, current, points, None)
    delta = (dest - points).reshape(-1, 2)[((ok > 0) & (error < 15)).ravel()]
    if len(delta) < 8:
        return None
    shift = np.median(delta, axis=0)
    if np.mean(np.linalg.norm(delta - shift, axis=1) <= 1.5) < .6:
        return None
    return shift


def follow(frames, box, wrist_id, *, min_side=4):
    """Follow the original contact patch over two subsequent samples."""
    if len(frames) < 3:
        return "incomplete"
    first, initial = frames[0]
    x, y, r, b = np.rint(box).astype(int)
    if min(box[2] - box[0], box[3] - box[1]) < min_side:
        return "too_small"
    template = first[y:b, x:r]
    if not template.size or template.std() < 8:
        return "low_texture"
    origin = np.array([x, y])
    positions = []
    for image, wrists in frames[1:]:
        shift = background_shift(first, image, (x, y, r, b))
        if shift is None:
            return "unstable_background"
        left, top = max(x-24, 0), max(y-24, 0)
        region = image[top:b+24, left:r+24]
        scores = cv2.matchTemplate(region, template, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        if best < .80:
            return "lost_patch"
        scores[max(v-2, 0):v+3, max(u-2, 0):u+3] = -1
        if scores.max() >= best - .06:
            return "ambiguous_patch"
        displacement = np.array([left+u, top+v]) - origin
        positions.append(displacement - shift)
        if np.linalg.norm(positions[-1]) < 2:
            return "stationary_or_slow"
        if wrist_id not in wrists or wrist_id not in initial:
            return "lost_wrist"
        if np.linalg.norm(wrists[wrist_id] - initial[wrist_id] - displacement) > 3:
            return "wrist_mismatch"
    if np.linalg.norm(positions[1]) < 4 or np.dot(positions[0], positions[1]-positions[0]) <= 0:
        return "inconsistent_motion"
    return "motion_supported"


class MotionAudit:
    """Keep three grayscale samples, six with gap recovery. Record one outcome per contact start."""
    def __init__(self, *, recovery=False):
        self.recovery = recovery
        self.recovered = []
        self.window = deque()
        self.results = []
        self.sensitivity = []

    def update(self, time, frame, people, tracker, trace):
        contacts = {row["id"] for row in trace["proposals"] if row["result"] == "contact_on_shelf"}
        starts = [(p.box.copy(), p.owner) for p in tracker.tracks if p.identity in contacts]
        if len(starts) != len(contacts):
            raise ValueError("contact track missing from current tracker")
        wrists = {key: point for key, point, _, _ in hands(people)}
        self.window.append((time, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), wrists, starts))
        if len(self.window) == (6 if self.recovery else 3):
            self._resolve()

    def _resolve(self):
        time, _, _, starts = self.window[0]
        frames = [(image, wrists) for _, image, wrists, _ in self.window]
        for box, key in starts:
            outcome = follow(frames[:3], box, key)
            self.results.append((time, outcome))
            if self.recovery:
                from .reacquire import recover
                result, _ = recover(frames, box, key, baseline=outcome)
                self.recovered.append((time, result))
            # Paired exploratory comparison only. Never alter primary outcomes.
            if outcome == "too_small":
                outcome = follow(frames[:3], box, key, min_side=2)
            self.sensitivity.append((time, outcome))
        self.window.popleft()

    def finish(self):
        while self.window:
            self._resolve()

    def counts(self, start=-np.inf, end=np.inf, *, sensitivity=False):
        rows = self.sensitivity if sensitivity else self.results
        return dict(Counter(result for t, result in rows if start <= t <= end))
