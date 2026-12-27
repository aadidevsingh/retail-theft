"""Compare live and frozen wrist-region motion without writing video or poses."""
import argparse
from collections import Counter
import json

import cv2

from rtd.pose import FrameSource, PoseTracker
from rtd.products import ShelfObserver
from rtd.shelf_motion import MotionAudit
from rtd.zones import Scene


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "weights", "shelf-weights", "shelves"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--reference-frame", type=int, required=True)
    parser.add_argument("--start", type=float, required=True)
    parser.add_argument("--end", type=float, required=True)
    parser.add_argument("--recover", action="store_true", help="test short gaps at 10 Hz")
    args = parser.parse_args()
    if args.start > args.end or args.reference_frame < 0:
        parser.error("invalid interval or reference frame")
    cap = cv2.VideoCapture(args.source)
    try:
        if not cap.set(cv2.CAP_PROP_POS_FRAMES, args.reference_frame):
            parser.error("cannot seek to reference")
        ok, still = cap.read()
        if not ok:
            parser.error("cannot decode reference")
    finally:
        cap.release()
    source = FrameSource(args.source, 10)
    if args.recover and abs(source.fps - 10) > .01:
        parser.error("recovery requires an effective sampling rate of 10 Hz")
    pose = PoseTracker(args.weights, imgsz=416, device="cpu")
    scene = Scene.from_json(args.shelves, source.size)
    if not scene.zones or any(z.role != "watch" or not z.name for z in scene.zones):
        parser.error("use named shelf watch polygons")
    live = ShelfObserver(args.shelf_weights, scene, "cpu", hand_regions=True)
    frozen = ShelfObserver(args.shelf_weights, scene, "cpu", hand_regions=True)
    modes = {"live": (live, MotionAudit(recovery=args.recover)), "frozen": (frozen, MotionAudit(recovery=args.recover))}
    for _, t, frame in source:
        people = pose.update(frame)
        for name, (observer, audit) in modes.items():
            image = frame if name == "live" else still
            trace = {}
            observer.update(t, image, people, trace=trace)
            audit.update(t, image, people, observer.tracker, trace)
    report = dict(reference_frame=args.reference_frame, inclusive_seconds=[args.start, args.end],
                  sample_fps=source.fps)
    for name, (observer, audit) in modes.items():
        audit.finish()
        report[name] = dict(observer=observer.stats, contacts=len(audit.results),
                            outcomes=audit.counts(), interval=audit.counts(args.start, args.end),
                            two_pixel_check=dict(outcomes=audit.counts(sensitivity=True),
                                                 interval=audit.counts(args.start, args.end, sensitivity=True)))
        if args.recover:
            report[name]["recovery"] = dict(
                outcomes=dict(Counter(k for _, k in audit.recovered)),
                interval=dict(Counter(k for t, k in audit.recovered if args.start <= t <= args.end)))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
