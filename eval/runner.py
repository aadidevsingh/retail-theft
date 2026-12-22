"""Batch runner: run a detector over every clip in a manifest.

The detector is injected as a callable ``detector(clip) -> iterable of
alert mappings`` so the runner stays independent of how detection works
(rules over extracted poses today, live video later) and can be tested
with a synthetic stub. Each alert mapping must carry at least
``time_s`` (seconds into the clip); anything else (track id, score,
cues, headline) is passed through untouched.

Output is JSONL — one line per alert, tagged with the clip id and
label — so later slices (metrics, ground-truth matching, reports) can
consume a run without re-running detection.
"""
import json
from pathlib import Path


def run_manifest(manifest, detector, out_path):
    """Run ``detector`` over ``manifest.clips``, writing alerts JSONL.

    Returns a summary dict: clips run, total alerts, alerts per clip id.
    A detector exception aborts the run (partial JSONL stays on disk,
    clearly incomplete because no summary is returned) rather than
    silently skipping a clip and skewing the metrics.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    per_clip = {}
    with open(out_path, "w", encoding="utf-8") as fh:
        for clip in manifest.clips:
            count = 0
            for alert in detector(clip):
                if not isinstance(alert, dict) or "time_s" not in alert:
                    raise ValueError(
                        f"detector alert for clip '{clip.id}' must be a mapping "
                        f"with 'time_s', got {alert!r}")
                # Tags go last: a detector alert must not spoof its clip.
                fh.write(json.dumps(
                    {**alert, "clip_id": clip.id, "label": clip.label}) + "\n")
                count += 1
            per_clip[clip.id] = count
    return {"clips": len(manifest.clips),
            "alerts": sum(per_clip.values()),
            "alerts_per_clip": per_clip,
            "out": str(out_path)}


def read_alerts(path):
    """Read back an alerts JSONL file written by :func:`run_manifest`."""
    alerts = []
    with open(path, encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                alerts.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {e}") from e
    return alerts
