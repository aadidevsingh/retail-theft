"""
Record what a human reviewer decided about each incident, and see how precise the alerts really are.

    python review.py record INC-1a2b3c4d5e6f7890-001 confirmed --alerts-dir alerts --reviewer sam --note "item in pocket, left without paying"
    python review.py record INC-1a2b3c4d5e6f7890-002 innocent  --alerts-dir alerts --note "own phone, paid at self-checkout"
    python review.py record INC-1a2b3c4d5e6f7890-003 unsure    --alerts-dir alerts
    python review.py list    --alerts-dir alerts     # latest outcome per incident
    python review.py summary --alerts-dir alerts     # counts, precision, suggested --rule-threshold

Outcomes (confirmed / innocent / unsure) are appended to alerts/feedback.jsonl; re-reviewing an incident
appends a new line and the latest one counts. The summary only *suggests* a recalibrated rule threshold
(see rtd/feedback.py for the heuristic): applying it is a human decision. The HTML review page
(make_report.py) shows each incident's outcome when one has been recorded.
"""
import argparse
from pathlib import Path

from rtd.feedback import OUTCOMES, format_summary, latest_outcomes, load_outcomes, record_outcome, summarise


def _path(a) -> Path:
    return Path(a.feedback) if a.feedback else Path(a.alerts_dir) / "feedback.jsonl"


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--alerts-dir", default="alerts", help="folder detect.py wrote alerts.jsonl into")
    common.add_argument("--feedback", default=None, help="feedback JSONL path (default: <alerts-dir>/feedback.jsonl)")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd")
    rec = sub.add_parser("record", parents=[common], help="record a reviewer's outcome for one incident")
    rec.add_argument("incident_id", help="e.g. INC-1a2b3c4d5e6f7890-001 (shown in the alert log and the review page)")
    rec.add_argument("outcome", choices=OUTCOMES)
    rec.add_argument("--reviewer", default="", help="who reviewed it (optional)")
    rec.add_argument("--note", default="", help="what settled it (optional, shown on the review page)")
    sub.add_parser("list", parents=[common], help="latest outcome per incident")
    summ = sub.add_parser("summary", parents=[common], help="counts, precision and a suggested rule threshold")
    summ.add_argument("--threshold", type=float, default=0.75, help="the --rule-threshold you currently run (default 0.75)")
    summ.add_argument("--min-labelled", type=int, default=20,
                      help="labelled outcomes needed before a threshold change is suggested (default 20)")
    a = ap.parse_args()
    if a.cmd is None:
        ap.print_help()
        return
    path = _path(a)
    if a.cmd == "record":
        row = record_outcome(path, a.incident_id, a.outcome, reviewer=a.reviewer, note=a.note)
        print(f"recorded {row['incident_id']}: {row['outcome']}  -> {path}")
        print(format_summary(summarise(load_outcomes(path))))
    elif a.cmd == "list":
        latest = latest_outcomes(load_outcomes(path))
        if not latest:
            print(f"no outcomes recorded yet in {path}")
        for incident_id in sorted(latest):
            r = latest[incident_id]
            extra = "  ".join(x for x in (r.get("reviewer", ""), r.get("note", "")) if x)
            print(f"{incident_id}: {r['outcome']}" + (f"  ({extra})" if extra else ""))
    else:
        print(format_summary(summarise(load_outcomes(path), a.threshold, a.min_labelled)))


if __name__ == "__main__":
    main()
