"""First committed ground truth (eval/labels/ucf-shoplifting-005-016.json):
the two development clips, labelled from the pilot timing labels.

These clips were used while tuning, so scores against them are a
sanity check on the harness wiring, not held-out evidence -- the
notes in the label file say so, and these tests keep the file, the
pilot manifest and benchmarks/ucf/events.csv in agreement so the
labels cannot silently drift from their source.
"""
import csv
from pathlib import Path

from eval.ground_truth import load_ground_truth
from eval.precision_recall import score
from eval.ucf_pilot import load_pilot

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "eval" / "labels" / "ucf-shoplifting-005-016.json"
CLIPS = ("Shoplifting005_x264", "Shoplifting016_x264")


def test_labels_load_and_cross_check_against_pilot_manifest():
    manifest, _alerts, _metrics = load_pilot(threshold=0.75)
    ground_truth = load_ground_truth(LABELS, manifest=manifest)
    assert [(w.clip_id, w.start_s, w.end_s) for w in ground_truth.windows] == [
        ("Shoplifting005_x264", 24.0, 31.0),
        ("Shoplifting016_x264", 21.0, 24.0)]
    assert all("not held-out" in (w.note or "")
               for w in ground_truth.windows)


def test_labels_match_events_csv_source_rows():
    with (ROOT / "benchmarks" / "ucf" / "events.csv").open(
            newline="", encoding="utf-8") as fh:
        rows = {(r["video"], float(r["start_s"]), float(r["end_s"]))
                for r in csv.DictReader(fh) if r["video"] in CLIPS}
    ground_truth = load_ground_truth(LABELS)
    assert {(w.clip_id, w.start_s, w.end_s)
            for w in ground_truth.windows} == rows


def test_pilot_alerts_score_one_caught_one_missed():
    # At threshold 0.75 the pilot alerted at 23.0s on 016 (inside its
    # window) and never on 005, the known clean miss. Precision 1.0
    # here rests on a single alert -- counts are asserted alongside
    # the ratios so that stays visible.
    _manifest, alerts, _metrics = load_pilot(threshold=0.75)
    ground_truth = load_ground_truth(LABELS)
    result = score(ground_truth,
                   [a for a in alerts if a["clip_id"] in CLIPS])
    assert (result["tp"], result["fp"], result["fn"]) == (1, 0, 1)
    assert result["precision"] == 1.0
    assert result["recall"] == 0.5
    assert result["per_clip"]["Shoplifting005_x264"]["fn"] == 1
    assert result["per_clip"]["Shoplifting016_x264"]["tp"] == 1
