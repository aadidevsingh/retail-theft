"""
Build a single review page from the alerts detect.py has logged.

    python make_report.py --alerts-dir alerts            # writes alerts/report.html

Reviewer outcomes recorded with review.py (alerts/feedback.jsonl) are shown on each incident.
"""
import argparse

from rtd.report import write_report

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alerts-dir", default="alerts")
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="Alert review")
    ap.add_argument("--feedback", default=None,
                    help="reviewer-outcomes JSONL from review.py (default: <alerts-dir>/feedback.jsonl if present)")
    a = ap.parse_args()
    print("wrote", write_report(a.alerts_dir, a.out, a.title, a.feedback))
