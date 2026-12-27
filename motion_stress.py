"""Controlled synthetic patch and wrist paths on consecutive CCTV backgrounds."""
import argparse
import json
from collections import Counter

import cv2
import numpy as np

from rtd.pose import FrameSource
from rtd.shelf_motion import follow


def stress(backgrounds):
    results = {}
    for width in (3, 4, 6, 10, 16):
        results[str(width)] = {}
        for label, step, wrist in (("moving", 4, 4), ("static", 0, 4), ("wrong_wrist", 4, 0),
                                   ("partial_cover", 4, 4), ("dim_texture", 4, 4)):
            counts = Counter()
            for index, triplet in enumerate(backgrounds):
                rng = np.random.default_rng(100 + index)
                patch = rng.integers(0, 256, (16, width), dtype=np.uint8)
                if label == "dim_texture":
                    patch = 110 + patch // 10
                x, y = 90 + (index % 4)*10, 95 + (index % 5)*10
                frames = []
                for i, base in enumerate(triplet):
                    image = base.copy()
                    left = x + step*i
                    image[y:y+16, left:left+width] = patch
                    if label == "partial_cover" and i == 1:
                        image[y:y+6, left:left+width] = 128
                    # Encode the composite so the patch is also affected by compression.
                    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if not ok:
                        raise ValueError("JPEG encoding failed")
                    frames.append((cv2.imdecode(encoded, 0), {1: np.array([x+wrist*i, y+8])}))
                counts[follow(frames, [x, y, x+width, y+16], 1)] += 1
            results[str(width)][label] = dict(counts)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="original 320 x 240 clip 028")
    args = parser.parse_args()
    src = FrameSource(args.source, 10)
    if src.size != (320, 240):
        parser.error("expected clip 028 at native resolution")
    samples = []
    for k, _, frame in src:
        if k >= 280:
            break
        if k >= 190:
            samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if len(samples) != 90:
        parser.error("clip too short")
    print(json.dumps(stress([samples[i:i+3] for i in range(0, 90, 3)]), indent=2))
