"""Bring the committed UCF-Crime pilot benchmark into the eval harness.

``benchmark.py`` already ran the detector over 12 UCF-Crime clips
(8 shoplifting, 4 normal) and committed the outcome to
``benchmarks/ucf/results.json`` with clip provenance in
``benchmarks/ucf/sources.csv``. The footage itself is not in this
repository, so this adapter does not re-run inference: it converts
that committed benchmark output into the harness formats (a manifest
plus alert records) so ``eval.metrics`` can summarise it, and it
validates that the two committed files still agree with each other
before any number is derived from them.

Clip paths in the manifest are relative to the pilot work directory
(``benchmark.py --work``, default ``data/pilot``), where the verified
downloads live as ``videos/<folder>/<file>``. Durations are the
sampled seconds recorded in ``results.json`` -- the same durations
the pilot's footage-hours were computed from.

Usage:
    python -m eval.ucf_pilot --threshold 0.75 --out eval/results/ucf-pilot.json
"""
import argparse
import csv
import json
import math
from pathlib import Path

from eval import MANIFEST_VERSION
from eval.manifest import parse_manifest
from eval.metrics import summarize

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "ucf"
_FOLDER_LABELS = {"normal": "normal", "theft": "theft"}


def _read_sources(benchmark_dir):
    path = Path(benchmark_dir) / "sources.csv"
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    sources = {}
    for row in rows:
        folder, filename = row.get("folder"), row.get("file")
        if folder not in _FOLDER_LABELS or not filename:
            raise ValueError(f"{path}: bad source row {row!r}")
        clip_id = Path(filename).stem
        if clip_id in sources:
            raise ValueError(f"{path}: duplicate clip id {clip_id!r}")
        sources[clip_id] = {"folder": folder, "file": filename,
                            "label": _FOLDER_LABELS[folder]}
    if not sources:
        raise ValueError(f"{path}: no clips listed")
    return sources


def _read_threshold_entry(benchmark_dir, threshold):
    path = Path(benchmark_dir) / "results.json"
    entries = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(entries, list):
        raise ValueError(f"{path}: expected a list of threshold entries")
    matches = [e for e in entries
               if isinstance(e, dict) and e.get("threshold") == threshold]
    if len(matches) != 1:
        available = sorted(e.get("threshold") for e in entries
                           if isinstance(e, dict))
        raise ValueError(
            f"{path}: expected exactly one entry for threshold "
            f"{threshold}, found {len(matches)} (available: {available})")
    return matches[0]


def load_pilot(benchmark_dir=DEFAULT_BENCHMARK_DIR, threshold=0.75,
               work_dir="data/pilot"):
    """Return ``(manifest, alerts, benchmark_metrics)`` for one threshold.

    ``alerts`` are harness records (``clip_id``/``label``/``time_s``)
    converted from the benchmark's per-clip ``alert_times_s``.
    Raises ``ValueError`` if ``sources.csv`` and ``results.json``
    disagree about the clip set, a duration is not positive, or an
    alert time falls outside its clip.
    """
    sources = _read_sources(benchmark_dir)
    entry = _read_threshold_entry(benchmark_dir, threshold)
    clips = entry.get("clips")
    if not isinstance(clips, list):
        raise ValueError("results entry: 'clips' must be a list")
    by_id = {}
    for clip in clips:
        video = clip.get("video") if isinstance(clip, dict) else None
        if not video or video in by_id:
            raise ValueError(f"results entry: bad or duplicate clip {video!r}")
        by_id[video] = clip
    if set(by_id) != set(sources):
        raise ValueError(
            "sources.csv and results.json disagree on clips: "
            f"only in sources {sorted(set(sources) - set(by_id))}, "
            f"only in results {sorted(set(by_id) - set(sources))}")

    manifest_clips, alerts = [], []
    for clip_id in sorted(sources):
        source, result = sources[clip_id], by_id[clip_id]
        seconds = result.get("seconds")
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) \
                or not math.isfinite(seconds) or seconds <= 0:
            raise ValueError(f"clip '{clip_id}': seconds must be positive, "
                             f"got {seconds!r}")
        manifest_clips.append({
            "id": clip_id,
            "path": f"videos/{source['folder']}/{source['file']}",
            "label": source["label"],
            "duration_s": float(seconds),
            "source": "UCF-Crime pilot (benchmarks/ucf/sources.csv)",
        })
        for time_s in result.get("alert_times_s") or []:
            if isinstance(time_s, bool) \
                    or not isinstance(time_s, (int, float)) \
                    or not math.isfinite(time_s) \
                    or not 0 <= time_s <= seconds:
                raise ValueError(
                    f"clip '{clip_id}': alert time {time_s!r} outside "
                    f"clip duration {seconds}s")
            alerts.append({"clip_id": clip_id, "label": source["label"],
                           "time_s": float(time_s)})
    manifest = parse_manifest(
        {"version": MANIFEST_VERSION,
         "name": f"UCF-Crime pilot, rule threshold {threshold}",
         "clips": manifest_clips},
        base_dir=work_dir)
    alerts.sort(key=lambda a: (a["clip_id"], a["time_s"]))
    return manifest, alerts, entry.get("metrics") or {}


def pilot_report(benchmark_dir=DEFAULT_BENCHMARK_DIR, threshold=0.75):
    """Harness summary of the pilot at ``threshold``, with provenance.

    The headline rate is alerts per camera-hour across all footage;
    it is not a false-alert rate, because theft-clip alerts include
    matched ones. The normal-label rate is reported separately and,
    on a few minutes of normal footage, says almost nothing -- see
    ``caveats``.
    """
    manifest, alerts, benchmark_metrics = load_pilot(benchmark_dir, threshold)
    summary = summarize(manifest, alerts)
    normal = summary["per_label"].get("normal", {})
    return {
        "name": manifest.name,
        "threshold": threshold,
        "provenance": (
            "Converted by eval/ucf_pilot.py from the committed pilot "
            "benchmark (benchmarks/ucf/results.json + sources.csv), "
            "which replayed YOLOv8n-pose + ByteTrack + behavioural "
            "rules over the clips. This report is not fresh inference "
            "and no footage is in the repository; see docs/PILOT.md "
            "and docs/PROTOCOL.md to reproduce the benchmark run."),
        "clips": [
            {"id": clip.id, "label": clip.label,
             "duration_s": clip.duration_s,
             "path": f"videos/{'normal' if clip.label == 'normal' else 'theft'}"
                     f"/{clip.path.name}"}
            for clip in manifest.clips
        ],
        "alerts": alerts,
        "summary": summary,
        "benchmark_metrics": benchmark_metrics,
        "caveats": [
            "Convenience sample of 12 clips including development "
            "clips 005 and 016; not an estimate for unseen stores.",
            f"Normal footage totals {normal.get('duration_s')} sampled "
            "seconds, so the normal-label alert rate is uninformative "
            "as a false-alerts-per-camera-hour figure.",
            "Alerts per camera-hour across all footage mixes matched "
            "and unmatched alerts on theft clips; matched/unmatched "
            "counts are in benchmark_metrics (3 s tolerance).",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--benchmark-dir", type=Path,
                        default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--threshold", type=float, default=0.75)
    parser.add_argument("--out", type=Path,
                        help="write the report JSON here (default: stdout)")
    args = parser.parse_args(argv)
    text = json.dumps(pilot_report(args.benchmark_dir, args.threshold),
                      indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
