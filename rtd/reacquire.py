"""Conservative patch reacquisition for the offline shelf audit."""
import cv2
import numpy as np

from .shelf_motion import background_shift, follow


def recover(frames, box, key, *, baseline=None):
    """Return (outcome, confirmed positions). Offsets use the original image grid.

    Call with consecutive 10 Hz samples. Only retry a weak match, never a
    confident contradiction. Keep the initial patch immutable through the gap.
    """
    if baseline is None:
        baseline = follow(frames[:3], box, key)
    if baseline != "lost_patch":
        return baseline, []
    first, wrists = frames[0]
    if key not in wrists:
        return "lost_wrist", []
    x, y, r, b = np.rint(box).astype(int)
    patch = first[y:b, x:r]
    left, top = max(x-24, 0), max(y-24, 0)
    gap = 0
    confirmed = []
    last = None
    for i, (image, current) in enumerate(frames[1:6], 1):
        if key not in current:
            return "lost_wrist", []
        wrist = current[key]
        if any(np.linalg.norm(wrist - point) <= 8 for k, point in current.items() if k != key):
            return "competing_wrist", []
        area = image[top:b+24, left:r+24]
        scores = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
        _, best, _, (u, v) = cv2.minMaxLoc(scores)
        if best < .80:
            if confirmed:
                return "second_gap", []
            gap += 1
            if gap > 2:
                return "gap_too_long", []
            continue
        scores[max(v-2, 0):v+3, max(u-2, 0):u+3] = -1
        if scores.max() >= best - .08:
            return "ambiguous_patch", []
        if gap and best < .90:
            return "weak_return", []
        if gap:
            # A small changed marking may be hidden by high overall correlation.
            candidate = area[v:v+b-y, u:u+r-x]
            residual = candidate.astype(float) - patch
            residual -= np.median(residual)
            if np.percentile(np.abs(residual), 95) > 48:
                return "appearance_changed", []
        shift = background_shift(first, image, (x, y, r, b))
        if shift is None:
            return "unstable_background", []
        displacement = np.array([left+u-x, top+v-y])
        relative = displacement - shift
        if np.linalg.norm(relative) < 2:
            return "stationary_or_slow", []
        if np.linalg.norm(wrist - wrists[key] - displacement) > 3:
            return "wrist_mismatch", []
        if last is not None and np.dot(last, relative-last) <= 0:
            return "inconsistent_motion", []
        last = relative
        if gap:
            confirmed.append((i, left+u, top+v))
            if len(confirmed) == 2:
                if np.linalg.norm(relative) < 4:
                    return "inconsistent_motion", []
                return "reacquired", confirmed
    return "incomplete_return", []
