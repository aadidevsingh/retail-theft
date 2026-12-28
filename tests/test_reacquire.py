import numpy as np
from rtd.reacquire import recover
from rtd.shelf_motion import follow, MotionAudit
from rtd.products import ProductTracker
from test_products import person, display
import cv2


BOX = [22, 90, 38, 110]


def sample(hidden=(1,), mode=None):
    rng = np.random.default_rng(76)
    bg = rng.integers(0, 140, (200, 200), dtype=np.uint8)
    patch = rng.integers(0, 256, (20, 16), dtype=np.uint8)
    for i in range(6):
        image = bg.copy()
        x = 22 + 4*i
        wrists = {1: np.array([x+8, 100])}
        if i not in hidden:
            image[90:110, x:x+16] = patch
        if mode == "duplicate" and i == 2:
            image[110:130, x:x+16] = patch
        if mode == "crossing" and i == 1:
            wrists[2] = wrists[1] + 2
        if mode == "switch" and i >= 2:
            wrists[2] = wrists.pop(1)
        if mode == "mismatch" and i == 2:
            wrists[1] += 6
        yield image, wrists


def test_one_and_two_missing_samples_with_exact_positions():
    for gap in [(1,), (1, 2), (2,), (2, 3)]:
        frames = list(sample(gap))
        assert follow(frames[:3], BOX, 1) == "lost_patch"
        result, matches = recover(frames, BOX, 1)
        assert result == "reacquired"
        assert matches == [(i, 22+4*i, 90) for i in (gap[-1]+1, gap[-1]+2)]


def test_recovery_rejects_conflicts_and_repeated_or_long_gaps():
    for mode, reason in [("duplicate", "ambiguous_patch"), ("crossing", "competing_wrist"),
                         ("switch", "lost_wrist"), ("mismatch", "wrist_mismatch")]:
        assert recover(list(sample(mode=mode)), BOX, 1) == (reason, [])
    assert recover(list(sample((1, 2, 3))), BOX, 1) == ("gap_too_long", [])
    assert recover(list(sample((1, 3))), BOX, 1) == ("second_gap", [])
    assert recover(list(sample())[:3], BOX, 1) == ("incomplete_return", [])
    assert recover(list(sample(())), BOX, 1) == ("motion_supported", [])


def test_recovery_audit_preserves_baseline_and_flushes_once():
    tracker = ProductTracker(display())
    audit = MotionAudit(recovery=True)
    for i, (frame, _) in enumerate(sample()):
        people = [person(30+i*4)]
        row = {}
        tracker.update(i/10, [[22,90,38,110]] if not i else [], people, trace=row)
        audit.update(i/10, cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR), people, tracker, row)
    audit.finish()
    assert audit.results == [(0, "lost_patch")]
    assert audit.recovered == [(0, "reacquired")]


def test_small_mark_change_despite_high_correlation():
    frames = list(sample())
    patch = frames[2][0][90:110, 30:46]
    patch[:2] = np.where(patch[:2] < 128, patch[:2].astype(int)+65, patch[:2].astype(int)-65)
    assert recover(frames, BOX, 1) == ("appearance_changed", [])
