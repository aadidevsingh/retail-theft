import cv2
import numpy as np

from rtd.shelf_motion import MotionAudit, follow
from rtd.products import ProductTracker
from test_products import display, person


def sequence(item=5, wrist=5, camera=0, duplicate=False):
    rng = np.random.default_rng(15)
    background = rng.integers(0, 150, (200, 200), dtype=np.uint8)
    patch = rng.integers(0, 255, (20, 16), dtype=np.uint8)
    for i in range(3):
        image = np.roll(background, camera*i, axis=1)
        x = 30 + (item + camera)*i
        image[90:110, x-8:x+8] = patch
        if duplicate:
            image[110:130, x-8:x+8] = patch
        yield image, {1: np.array([30 + (wrist + camera)*i, 100])}


def test_motion_real_pixel_shift_and_camera_translation():
    box = [22, 90, 38, 110]
    assert follow(list(sequence()), box, 1) == "motion_supported"
    assert follow(list(sequence(camera=2)), box, 1) == "motion_supported"
    assert follow(list(sequence(item=0, camera=3)), box, 1) == "stationary_or_slow"
    assert follow(list(sequence(item=0)), box, 1) == "stationary_or_slow"


def test_motion_requires_unique_visible_patch_and_same_wrist():
    box = [22, 90, 38, 110]
    assert follow(list(sequence(duplicate=True)), box, 1) == "ambiguous_patch"
    assert follow(list(sequence(wrist=0)), box, 1) == "wrist_mismatch"
    frames = list(sequence())
    frames[1][1].clear()
    assert follow(frames, box, 1) == "lost_wrist"
    assert follow(frames, [22, 90, 24, 110], 1) == "too_small"
    assert follow(frames[:2], box, 1) == "incomplete"


def test_motion_audit_waits_and_counts_each_start_once():
    tracker = ProductTracker(display())
    audit = MotionAudit()
    for i, (image, _) in enumerate(sequence()):
        x = 30 + i*5
        people = [person(x)]
        row = {}
        tracker.update(i/10, [[x-8, 90, x+8, 110]], people, trace=row)
        audit.update(i/10, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), people, tracker, row)
        if i < 2:
            assert not audit.results
    audit.finish()
    assert audit.counts() == {"motion_supported": 1}
    assert not audit.counts(.1, .2)
    assert not audit.window
