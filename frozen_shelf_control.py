"""Negative control for wrist crops. Only pose inference sees live frames."""
import argparse
import json

import cv2

from rtd.pose import FrameSource, PoseTracker
from rtd.products import ShelfObserver
from rtd.zones import Scene
from shelf_audit import summarize


def control(source, pose, observer, still):
    for sample, time_s, frame in source:
        people = pose.update(frame)
        row = {"sample": sample}
        observer.update(time_s, still, people, trace=row)
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--shelf-weights", required=True)
    parser.add_argument("--shelves", required=True)
    parser.add_argument("--reference-frame", type=int, required=True,
                        help="zero-based original video frame showing the aisle")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    args = parser.parse_args()
    cap = cv2.VideoCapture(args.source)
    try:
        if args.reference_frame < 0 or not cap.set(cv2.CAP_PROP_POS_FRAMES, args.reference_frame):
            parser.error("invalid reference frame or video cannot seek")
        ok, still = cap.read()
        if not ok:
            parser.error("could not decode reference frame")
    finally:
        cap.release()
    source = FrameSource(args.source, 10)
    pose = PoseTracker(args.weights, imgsz=416, device=args.device)
    scene = Scene.from_json(args.shelves, source.size)
    observer = ShelfObserver(args.shelf_weights, scene, args.device, hand_regions=True)
    frames = list(control(source, pose, observer, still))
    report = {"reference_frame": args.reference_frame, "full_clip": summarize(frames)}
    if args.start is not None or args.end is not None:
        report["interval"] = summarize(frames, args.start, args.end)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
