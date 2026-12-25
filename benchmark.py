"""Reproduce the public CCTV pilot. Explicit download only, no footage in reports."""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.request import urlopen
from shutil import copyfileobj

from evaluate import json_metrics, load_videos, match_events, replay, score, validate_videos
from rtd.data import load_annotations
from rtd.monitor import TheftMonitor

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "benchmarks" / "ucf"
BASE = "https://huggingface.co/datasets/mteb/ucf-crime/resolve/main/videos"
WEIGHTS = "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n-pose.pt"
DIGEST = "c6fa93dd1ee4a2c18c900a45c1d864a1c6f7aba75d84f91648a30b7fb641d212"


def verify(path, url, digest, download):
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".part")
        with urlopen(url, timeout=120) as src, temp.open("wb") as dest:
            copyfileobj(src, dest)
        if sha(temp) != digest:
            raise ValueError(f"Unexpected download hash for {path}")
        temp.replace(path)
    if not path.exists() or sha(path) != digest:
        raise ValueError(f"Missing or changed input {path}. Check sources.csv and --download.")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


class DiagnosticMonitor(TheftMonitor):
    """Record times when at least one track could trigger a rules alert."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.eligible_times = []

    def update(self, frame_idx, t_sec, detections):
        result = super().update(frame_idx, t_sec, detections)
        for det in detections:
            track = self.tracks[det.track_id]
            if det.track_id in self.evaluated_ids and len(track.kpts) >= self.min_hist:
                self.eligible_times.append(t_sec)
                break
        return result


def summarize(videos, ann, threshold, *, items=False, reset_gap_s=None, early_check=False):
    monitors = []

    def monitor(fps):
        current = DiagnosticMonitor(fps=fps, use_rules=True, rule_threshold=threshold,
                                    attribute=False, track_cues=False, reset_gap_s=reset_gap_s, early_check=early_check)
        monitors.append(current)
        return current

    results = [(v, replay(v, monitor, use_held=items)) for v in videos]
    details = []
    for (v, alerts), current in zip(results, monitors):
        primary = [a for a in alerts if not a.is_update]
        events = ann.get(v["name"], [])
        matches = match_events(events, primary, 3, 3)
        frames = {int(k) for _, indices, _, _ in v["tracks"].values() for k in indices}
        details.append(dict(video=v["name"], seconds=v["duration"], tracked_frames=len(frames),
                            sampled_frames=round(v["duration"] * v["fps"]),
                            eligible_checks=[sum(a <= t <= b for t in current.eligible_times)
                                             for a, b, _ in events],
                            event_windows_s=events, alert_times_s=[a.time_s for a in primary],
                            matched_indices=[[int(i), int(j)] for i, j in matches],
                            updates=len(alerts) - len(primary)))
    return dict(threshold=threshold, metrics=score(results, ann),
                exact_window_matches=score(results, ann, 0, 0)["caught"], clips=details)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work", type=Path, default=ROOT / "data" / "pilot")
    ap.add_argument("--download", action="store_true", help="fetch missing public inputs after checking usage rights")
    ap.add_argument("--replay", action="store_true", help="reuse existing poses from this protocol")
    ap.add_argument("--compare", action="store_true",
                    help="extract continuity tracks with object flags, replay with and without items")
    ap.add_argument("--out", type=Path, default=Path("pilot.json"))
    ap.add_argument("--early-check", action="store_true",
                    help="rules only: also evaluate at the first eligible observation")
    ap.add_argument("--external", action="store_true", help="six additional UCF clips in a separate cache")
    args = ap.parse_args()
    data_dir = ROOT / "benchmarks" / "products" if args.external else DATA
    if args.external:
        args.work = args.work / "external"
    if args.compare and args.early_check:
        ap.error("Use --early-check separately on the original pose cache")
    videos, poses, weights = args.work / "videos", args.work / "poses", args.work / "yolov8n-pose.pt"
    extra = []
    if args.compare:
        poses = args.work / "continuity"
        objects = args.work / "yolov8n.pt"
        extra = ["--continuity", "--held-items", "--object-weights", str(objects)]
    with (data_dir / "sources.csv").open() as f:
        sources = list(csv.DictReader(f))
    if not args.replay:
        if poses.exists() and any(poses.glob("*.npz")):
            ap.error("Use a fresh work directory or --replay to avoid mixing cached runs")
        verify(weights, WEIGHTS, DIGEST, args.download)
        if args.compare:
            verify(objects, WEIGHTS.replace("-pose.pt", ".pt"),
                   "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36", args.download)
        for row in sources:
            folder, name = row["folder"], row["file"]
            category = "Testing_Normal" if folder == "normal" else "Shoplifting"
            verify(videos / folder / name, f"{BASE}/{category}/{name}", row["sha256"], args.download)
        subprocess.run([sys.executable, str(ROOT / "extract_poses.py"), "--videos", str(videos),
                        "--out", str(poses), "--weights", str(weights), "--device", "cpu",
                        "--fps", "10", "--imgsz", "416", "--min-track-len", "1", *extra], check=True)
    clips = load_videos(poses)
    expected = {(Path(r["file"]).stem, int(r["folder"] == "theft")) for r in sources}
    if {(v["name"], v["label"]) for v in clips} != expected:
        ap.error("Pose set differs from sources.csv")
    # All source files are 30 fps, sampled at indices 0, 3, 6, ...
    counts = {Path(r["file"]).stem: (int(r["frames"]) + 2) // 3 for r in sources}
    for clip in clips:
        if clip["fps"] != 10 or round(clip["duration"] * 10) != counts[clip["name"]]:
            ap.error(f"Unexpected frame count or sampling rate for {clip['name']}")
    ann = load_annotations(data_dir / "events.csv")
    validate_videos(clips, ann)
    if args.compare:
        if any(h is None or b is None for v in clips for _, _, h, b in v["tracks"].values()):
            ap.error("Comparison needs item and bag flags for all tracks")
        report = [dict(variant=name, **summarize(clips, ann, 0.75, **options))
                  for name, options in [
                      ("continuity", {}),
                      ("continuity + items", {"items": True}),
                      ("continuity + gap reset", {"reset_gap_s": 1.2}),
                  ]]
    elif args.early_check:
        report = [dict(variant="First eligible check", **summarize(clips, ann, 0.75, early_check=True))]
    else:
        report = [summarize(clips, ann, t) for t in (0.75, 0.65, 0.85)]
    args.out.write_text(json.dumps(json_metrics(report), allow_nan=False, indent=2) + "\n")
    for row in report:
        m = row["metrics"]
        print(f"{row.get('variant', 'standard')} {row['threshold']:.2f}  {m['caught']}/{m['incidents']} matched, "
              f"{m['false_alerts']} unmatched, {m['false_alerts_normal_footage']} on normal clips")


if __name__ == "__main__":
    main()
