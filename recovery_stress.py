"""Paired synthetic recovery checks on clip 028 backgrounds. No video output."""
import argparse
from collections import Counter
import json

import cv2
import numpy as np

from rtd.pose import FrameSource
from rtd.reacquire import recover
from rtd.shelf_motion import follow


def trial(samples, width, index, mode):
    rng = np.random.default_rng((900 if mode in ("interior_swap", "brightness") else 100) + index)
    patch = rng.integers(0, 256, (16, width), dtype=np.uint8)
    other = rng.integers(0, 256, patch.shape, dtype=np.uint8)
    x, y = 90 + (index % 4)*10, 95 + (index % 5)*10
    frames = []
    for i, base in enumerate(samples):
        image = base.copy()
        left = x + 4*i
        wrists = {1: np.array([left, y+8])}
        item = patch.copy()
        if i >= 2 and mode == "different":
            item = other
        if i >= 2 and mode == "lookalike":
            item[:2] = other[:2]
        if i >= 2 and mode == "interior_swap":
            row = 2 + (index * 7) % 11
            item[row:row+2] = other[row:row+2]
        if i >= 2 and mode == "brightness":
            item = np.clip(item.astype(int)+25, 0, 255).astype(np.uint8)
        if i >= 2 and mode == "duplicate":
            image[y+18:y+34, left:left+width] = patch
        if i >= 2 and mode == "switch":
            wrists[2] = wrists.pop(1)
        if mode == "partial":
            if i == 1:
                item[:6] = 128
        elif i == 1 or (i == 2 and mode == "two_missing"):
            item[:] = 128
        image[y:y+16, left:left+width] = item
        ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            raise ValueError("JPEG encoding failed")
        frames.append((cv2.imdecode(encoded, 0), wrists))
    box = [x, y, x+width, y+16]
    baseline = follow(frames[:3], box, 1)
    outcome, matches = recover(frames, box, 1, baseline=baseline)
    if matches and any(abs(u-x-4*i) > 1 or abs(v-y) > 1 for i, u, v in matches):
        outcome = "wrong_position"
    return baseline, outcome


def benchmark(samples):
    report = {}
    for mode in ("partial", "one_missing", "two_missing", "different", "lookalike", "duplicate", "switch",
                 "interior_swap", "brightness"):
        before, after = Counter(), Counter()
        for width in (4, 6, 10, 16):
            for index in range(30):
                a, b = trial(samples[index*3:index*3+5], width, index, mode)
                before[a] += 1
                after[b] += 1
        report[mode] = dict(baseline=dict(before), recovery=dict(after))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    source = FrameSource(args.source, 10)
    if source.size != (320, 240) or abs(source.fps - 10) > .01:
        parser.error("expected the original clip 028")
    samples = []
    for k, _, frame in source:
        if k >= 282:
            break
        if k >= 190:
            samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if len(samples) != 92:
        parser.error("clip too short")
    print(json.dumps(benchmark(samples), indent=2))
