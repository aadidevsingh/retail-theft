"""
Step 1: run pose estimation + tracking over labelled videos and save per-video pose tracks.

Expected folder layout:
    data/videos/normal/*.mp4   <- ordinary shopping behaviour
    data/videos/theft/*.mp4    <- clips containing shoplifting / concealment
"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from rtd.pose import FrameSource, PoseTracker

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default="data/videos")
    ap.add_argument("--out", default="data/poses")
    ap.add_argument("--fps", type=float, default=10.0, help="processing frame rate")
    ap.add_argument("--weights", default="yolov8n-pose.pt", help="use yolov8s/m-pose.pt for accuracy")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--min-track-len", type=int, default=16, help="drop very short tracks")
    ap.add_argument("--device", default=None, help="'cpu' or 'cuda:0'")
    ap.add_argument("--held-items", action="store_true",
                    help="also detect item-in-hand and store it (enables item cues in evaluate.py)")
    ap.add_argument("--object-weights", default="yolov8n.pt")
    ap.add_argument("--custom-objects", action="store_true", help="every class of --object-weights is a shop item")
    ap.add_argument("--continuity", action="store_true",
                    help="experimental ByteTrack recovery using lower-confidence detections on active tracks")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tracker = PoseTracker(args.weights, args.imgsz, device=args.device)
    if args.continuity:
        tracker.enable_continuity()
    items = None
    if args.held_items:
        from rtd.objects import HeldItemDetector
        items = HeldItemDetector(args.object_weights, device=args.device, custom_classes=args.custom_objects)

    for cls_name, label in (("normal", 0), ("theft", 1)):
        paths = sorted(p for p in (Path(args.videos) / cls_name).glob("*") if p.suffix.lower() in VIDEO_EXTS)
        print(f"[{cls_name}] {len(paths)} videos")
        for path in paths:
            out_path = out_dir / f"{cls_name}__{path.stem}.npz"
            if out_path.exists():
                continue
            tracker.reset()
            src = FrameSource(path, args.fps)
            tracks = defaultdict(lambda: ([], [], [], []))
            frame_count = 0
            for k, _, frame in src:
                frame_count = k + 1
                dets = tracker.update(frame)
                if items is not None:
                    items.annotate(frame, dets)
                for d in dets:
                    tracks[d.track_id][0].append(d.kpts)
                    tracks[d.track_id][1].append(k)
                    tracks[d.track_id][2].append(d.held if d.held is not None else (np.nan, np.nan))
                    tracks[d.track_id][3].append(d.bag if d.bag is not None else (np.nan, np.nan))
            arrays = {}
            for tid, (kp, fr, hd, bg) in tracks.items():
                if len(kp) >= args.min_track_len:
                    arrays[f"k{tid}"] = np.stack(kp).astype(np.float32)
                    arrays[f"f{tid}"] = np.array(fr, dtype=np.int64)
                    if items is not None:
                        arrays[f"h{tid}"] = np.array(hd, dtype=np.float32)  # (n,2) left/right item-in-hand
                        arrays[f"b{tid}"] = np.array(bg, dtype=np.float32)  # (n,2) left/right hand-at-bag
            np.savez_compressed(out_path, label=label, frame_count=frame_count, fps=src.fps, video=path.stem, frame_wh=np.array(src.size), **arrays)
            print(f"  {path.name}: {sum(k.startswith('k') for k in arrays)} tracks kept")


if __name__ == "__main__":
    main()
