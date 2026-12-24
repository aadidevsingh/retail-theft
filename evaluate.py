"""
Operator-level evaluation: what a store actually cares about.

Replays extracted pose tracks (data/poses/*.npz from extract_poses.py) through the REAL monitor and
reports, per camera-hour of footage:

  * incidents caught (and how many seconds after they started)
  * false alerts per camera-hour, and which behaviour triggered them
  * a threshold sweep, so you can pick the operating point your staff can live with

Ground truth: theft videos listed in the annotations CSV (video,start_s,end_s[,track_id]) have exact
incident windows. Theft videos WITHOUT annotations count as one incident spanning the whole clip
(weak: any alert in them counts as a hit, so recall is optimistic). Normal videos have no incidents,
so every alert on them is a false alert. That makes normal footage from your own cameras the single
most valuable thing to evaluate on: run it and read "false alerts per hour".

Examples
  python evaluate.py --poses data/poses --mode rules --sweep 0.5,0.65,0.75,0.85,0.95
  python evaluate.py --poses data/poses --annotations ann.csv --model models/theft_gbm.joblib --split test
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from rtd.cues import CueConfig
from rtd.data import load_annotations, split_videos
from rtd.monitor import Detection, TheftMonitor
from rtd.zones import Scene


def load_videos(pose_dir):
    videos = []
    for fp in sorted(Path(pose_dir).glob("*.npz")):
        d = np.load(fp, allow_pickle=False)
        tracks = {}
        for key in d.files:
            if key[0] == "k" and key[1:].isdigit():
                tid = key[1:]
                tracks[int(tid)] = (d[key], d[f"f{tid}"], d[f"h{tid}"] if f"h{tid}" in d.files else None,
                                    d[f"b{tid}"] if f"b{tid}" in d.files else None)
        fps = float(d["fps"])
        last = max((t[1][-1] for t in tracks.values()), default=0)
        videos.append({"name": str(d["video"]), "label": int(d["label"]), "fps": fps, "tracks": tracks,
                       "frame_wh": tuple(int(v) for v in d["frame_wh"]) if "frame_wh" in d.files else None,
                       "duration_estimated": "frame_count" not in d,
                       "duration": int(d.get("frame_count", int(last) + 1)) / fps})
    return videos


def replay(video, make_monitor, use_held=True, zones=None):
    """Feed one recorded video through a fresh monitor, frame by frame. Returns all alerts.
    zones: path to a zones.json (needs the frame size stored by extract_poses.py)."""
    mon = make_monitor(video["fps"])
    if zones:
        if not video.get("frame_wh"):
            raise SystemExit(f"{video['name']}: no frame size stored. Re-run extract_poses.py to use --zones.")
        mon.scene = Scene.from_json(zones, video["frame_wh"])
    by_frame = defaultdict(list)
    for tid, (kp, fr, held, bag) in video["tracks"].items():
        for i, f in enumerate(fr):
            k = kp[i]
            box = (float(k[:, 0].min()), float(k[:, 1].min()), float(k[:, 0].max()), float(k[:, 1].max()))
            h = tuple(held[i]) if (use_held and held is not None) else None
            b = tuple(bag[i]) if (use_held and bag is not None) else None
            by_frame[int(f)].append(Detection(tid, box, k, h, b))
    alerts = []
    for f in range(max(by_frame) + 1 if by_frame else 0):
        out, _ = mon.update(f, f / video["fps"], by_frame.get(f, []))
        alerts += out
    return alerts


def incidents_for(video, ann):
    if video["label"] == 0:
        return []
    return list(ann.get(video["name"]) or [(0.0, video["duration"], None)])


def trigger_of(alert):
    """Which behaviour made the alert fire (strongest named cue), for false-alert breakdowns."""
    return max(alert.cues, key=lambda c: c.severity).kind if alert.cues else "model_only"


def validate_videos(videos, ann):
    """Reject incomplete or ambiguous data before publishing event metrics."""
    seen = set()
    for video in videos:
        name, duration = video["name"], video["duration"]
        if name in seen or video["label"] not in (0, 1):
            raise ValueError(f"{name}: duplicate video or invalid label")
        seen.add(name)
        if video.get("duration_estimated") or not np.isfinite(duration) or duration <= 0:
            raise ValueError(f"{name}: missing full duration, re-extract the video")
        events = ann.get(name, [])
        if bool(events) != bool(video["label"]) or len(set(events)) != len(events):
            raise ValueError(f"{name}: missing, conflicting or duplicate timed labels")
        for start, end, track in events:
            if not 0 <= start < end <= duration or (track is not None and track not in video["tracks"]):
                raise ValueError(f"{name}: invalid event bounds or unknown track")


def json_metrics(value):
    """Encode unavailable rates as null for standards-compliant JSON."""
    if isinstance(value, dict):
        return {k: json_metrics(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_metrics(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def match_events(incidents, alerts, before, after):
    """Maximize one-to-one matches, then minimize total distance to onset."""
    from scipy.optimize import linear_sum_assignment

    if not incidents or not alerts:
        return []
    distance = np.full((len(incidents), len(alerts)), np.inf)
    for i, (start, end, track) in enumerate(incidents):
        for j, alert in enumerate(alerts):
            if (track is None or track == alert.track_id) and start - before <= alert.time_s <= end + after:
                distance[i, j] = abs(alert.time_s - start)
    valid = np.isfinite(distance)
    # One invalid edge costs more than every valid edge in an assignment combined.
    penalty = (distance[valid].max(initial=0) + 1) * min(distance.shape)
    rows, cols = linear_sum_assignment(np.where(valid, distance, penalty))
    return [(i, j) for i, j in zip(rows, cols) if valid[i, j]]


def score(results, ann, tol_before=3.0, tol_after=3.0):
    """results: list of (video, alerts). Returns the metrics dict."""
    n_inc = caught = 0
    delays, false_by, false_by_video = [], Counter(), Counter()
    normal_h = total_h = 0.0
    n_false = n_false_normal = 0
    for video, alerts in results:
        total_h += video["duration"] / 3600
        normal_h += video["duration"] / 3600 if video["label"] == 0 else 0
        main = [a for a in alerts if not a.is_update]
        incidents = incidents_for(video, ann)
        n_inc += len(incidents)
        pairs = match_events(incidents, main, tol_before, tol_after)
        caught += len(pairs)
        delays.extend(main[j].time_s - incidents[i][0] for i, j in pairs)
        used = {j for _, j in pairs}
        for j, x in enumerate(main):
            if j not in used:
                n_false += 1
                n_false_normal += video["label"] == 0
                false_by[trigger_of(x)] += 1
                false_by_video[video["name"]] += 1
    return {
        "weak_positive_clips": sum(1 for v, _ in results if v["label"] and not ann.get(v["name"])),
        "main_alerts": caught + n_false,
        "videos": len(results), "footage_hours": total_h, "normal_footage_hours": normal_h,
        "incidents": n_inc, "caught": caught, "recall": caught / n_inc if n_inc else float("nan"),
        "median_delay_s": float(np.median(delays)) if delays else float("nan"),
        "false_alerts": n_false, "false_alerts_per_hour": n_false / total_h if total_h else float("nan"),
        "false_alerts_normal_footage": n_false_normal,
        "false_alerts_per_hour_normal": n_false_normal / normal_h if normal_h else float("nan"),
        "false_by_trigger": dict(false_by.most_common()),
        "worst_videos": false_by_video.most_common(5),
    }


def calibrate_event_threshold(videos, ann, scorer, win, uses_flags, grid=None, max_false_per_hour=1.0,
                              min_consecutive=3, cooldown_s=30.0, tolerance=3.0):
    """
    Pick the model threshold that works for the LIVE monitor, not just for single windows: replay the
    given (validation) videos through the real monitor at each candidate threshold and keep the one
    with the best incident recall whose false alerts stay within `max_false_per_hour`. Among equally
    good thresholds take the middle one (a margin, rather than the edge of the safe range).
    Returns (threshold, table) where table is a list of (threshold, metrics).
    """
    grid = list(grid if grid is not None else np.round(np.arange(0.1, 0.95, 0.1), 2))
    table = []
    for thr in grid:
        make = lambda fps, t=thr: TheftMonitor(scorer, fps=fps, win=win, threshold=t, min_consecutive=min_consecutive,
                                               cooldown_s=cooldown_s, flag_features=uses_flags, attribute=False,
                                               track_cues=False)
        table.append((float(thr), score([(v, replay(v, make)) for v in videos], ann, tolerance, tolerance)))
    ok = [(t, m) for t, m in table if m["false_alerts_per_hour"] <= max_false_per_hour]
    if not ok:  # nothing meets the false-alert budget: take the quietest setting
        quiet = min(m["false_alerts_per_hour"] for _, m in table)
        ok = [(t, m) for t, m in table if m["false_alerts_per_hour"] <= quiet + 1e-9]
    best = max(m["recall"] for _, m in ok)
    tied = sorted(t for t, m in ok if m["recall"] >= best - 1e-9)
    return float(tied[len(tied) // 2]), table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", default="data/poses")
    ap.add_argument("--annotations", default=None)
    ap.add_argument("--mode", choices=["rules", "model", "both"], default=None,
                    help="default: 'both' if --model is given, else 'rules'")
    ap.add_argument("--model", default=None, help="trained model (.joblib/.pt)")
    ap.add_argument("--split", choices=["all", "val", "test"], default=None,
                    help="default: 'test' when a model is used (same split as train.py), else 'all'")
    ap.add_argument("--seed", type=int, default=0, help="must match the seed used in train.py")
    ap.add_argument("--sweep", default=None, help="comma list of thresholds (model: score; rules: risk)")
    ap.add_argument("--threshold", type=float, default=None, help="model threshold (default: stored in the model)")
    ap.add_argument("--rule-threshold", type=float, default=0.75)
    ap.add_argument("--min-consecutive", type=int, default=3)
    ap.add_argument("--cooldown", type=float, default=30.0)
    ap.add_argument("--cue-config", default=None, help="JSON overriding cue thresholds (python -m rtd.cues > cues.json)")
    ap.add_argument("--zones", default=None, help="store layout JSON (see rtd/zones.py); needs poses extracted with this version")
    ap.add_argument("--no-held", action="store_true", help="ignore stored item-in-hand flags (item status unknown)")
    ap.add_argument("--strict", action="store_true", help="require timed labels and full sampled durations")
    ap.add_argument("--tolerance", type=float, default=3.0, help="seconds around an incident that still count as a hit")
    ap.add_argument("--out", default=None, help="write the metrics as JSON")
    ap.add_argument("--early-check", action="store_true",
                    help="rules only: also evaluate at the first eligible observation")
    args = ap.parse_args()

    mode = args.mode or ("both" if args.model else "rules")
    if args.early_check and mode != "rules":
        ap.error("--early-check requires rules-only mode")
    scorer, ck, thr = None, {}, args.threshold if args.threshold is not None else 0.5
    if mode in ("model", "both"):
        if not args.model:
            raise SystemExit("--mode model/both needs --model")
        from rtd.scoring import load_scorer
        scorer, ck = load_scorer(args.model)
        if args.threshold is None:
            thr = ck["threshold"]
    cue_cfg = CueConfig.from_json(args.cue_config) if args.cue_config else None
    ann = load_annotations(args.annotations) if args.annotations else {}

    videos = load_videos(args.poses)
    if not videos:
        raise SystemExit(f"No .npz files in {args.poses}")
    split = args.split or ("test" if scorer is not None else "all")
    if split != "all":
        tr_v, va_v, te_v = split_videos(np.array([v["label"] for v in videos]), seed=args.seed)
        keep = set((va_v if split == "val" else te_v).tolist())
        videos = [v for i, v in enumerate(videos) if i in keep]
    if not videos:
        raise SystemExit("Empty evaluation split")
    if not np.isfinite(args.tolerance) or args.tolerance < 0:
        raise SystemExit("Tolerance must be finite and non-negative")
    if args.strict:
        validate_videos(videos, ann)
    elif any(v["duration_estimated"] for v in videos):
        print("Warning: legacy pose files estimate duration from the last track. Re-extract before reporting rates.")
    has_held = any(t[2] is not None for v in videos for t in v["tracks"].values())
    print(f"mode={mode}  split={split}  videos={len(videos)} "
          f"({sum(v['label'] == 0 for v in videos)} normal, {sum(v['label'] == 1 for v in videos)} theft)  "
          f"item-in-hand flags: {'used' if has_held and not args.no_held else 'not available (item status unknown)'}")

    if scorer is not None and ck.get("uses_flags") and (args.no_held or not has_held):
        print("[WARNING] this model was trained WITH item/bag flags, but none are available here: scores will be unreliable.")

    def run(value=None):
        def make(fps):
            kw = dict(fps=fps, early_check=args.early_check, cooldown_s=args.cooldown, cue_cfg=cue_cfg, attribute=False, track_cues=False,
                      use_rules=mode in ("rules", "both"), rule_threshold=args.rule_threshold)
            if scorer is not None:
                kw.update(scorer=scorer, win=ck["win"], threshold=thr, min_consecutive=args.min_consecutive,
                          flag_features=ck.get("uses_flags", False))
            if value is not None:
                kw["threshold" if mode == "model" else "rule_threshold"] = value
            return TheftMonitor(**kw)
        return score([(v, replay(v, make, not args.no_held, args.zones)) for v in videos], ann, args.tolerance, args.tolerance)

    def row(label, m):
        return (f"{label:>10}  caught {m['caught']:>3}/{m['incidents']:<3} ({100 * m['recall']:5.1f}%)  "
                f"median delay {m['median_delay_s']:5.1f}s   false alerts {m['false_alerts']:>3}  "
                f"= {m['false_alerts_per_hour']:7.1f} per camera-hour")

    if args.sweep:
        vals = [float(x) for x in args.sweep.split(",")]
        print(f"\nsweep of {'threshold' if mode == 'model' else 'rule threshold'}:")
        sweep = {v: run(v) for v in vals}
        for v, m in sweep.items():
            print(row(f"{v:.2f}", m))
        result = {"sweep": sweep}
    else:
        m = run()
        print()
        print(row("result", m))
        print(f"  footage: {m['footage_hours'] * 60:.1f} min total ({m['normal_footage_hours'] * 60:.1f} min normal);  "
              f"false alerts on NORMAL footage: {m['false_alerts_normal_footage']} "
              f"= {m['false_alerts_per_hour_normal']:.1f} per camera-hour")
        if m["false_by_trigger"]:
            print("  false alerts by trigger:", m["false_by_trigger"])
            print("  videos with most false alerts:", m["worst_videos"])
        if m["weak_positive_clips"]:
            print("  note: some annotations missing, so unannotated theft clips count as one whole-clip incident (recall is optimistic)")
        result = m
    if args.out:
        Path(args.out).write_text(json.dumps(json_metrics(result), indent=2, allow_nan=False, default=float))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
