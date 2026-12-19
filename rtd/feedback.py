"""
Reviewer feedback loop: close the loop the README asks for ("record reviewer outcomes").

After reviewing an incident a human records what it actually was:

    confirmed   the alert was right (something really was concealed / taken / ...)
    innocent    the alert was wrong (phone, own bag, paid elsewhere, staff, ...)
    unsure      the footage does not settle it

Outcomes are appended to a JSONL file (default alerts/feedback.jsonl, next to alerts.jsonl), one line per
judgement, so the history is never rewritten: re-reviewing an incident appends a new line and the LATEST
outcome for that incident is the one that counts. Nothing here changes any threshold by itself: it reports
precision and *suggests* a recalibrated --rule-threshold for a human to apply (or not).

Precision = confirmed / (confirmed + innocent). "Unsure" is counted and shown but kept out of the
denominator: it is evidence about the footage, not about the detector.

Suggested-threshold heuristic (deliberately small, bounded, and slow to move):
  * fewer than `min_labelled` (default 20) confirmed+innocent outcomes -> keep the current threshold;
    a handful of reviews is anecdote, not calibration.
  * precision < 0.50  -> raise by 0.10   (most alerts are false alarms: be pickier)
  * precision < 0.70  -> raise by 0.05
  * precision >= 0.90 and at least 20 confirmed -> lower by 0.03, as a trial: reviewers almost always
    agree with the alerts, so there may be borderline cases just under the bar worth catching. Alert
    outcomes alone cannot measure missed thefts, so this step is small and must be watched: if precision
    then falls, the rules above raise the threshold again.
  * otherwise -> keep.
The suggestion is always clamped to [0.50, 0.95] and rounded to 2 decimals.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

OUTCOMES = ("confirmed", "innocent", "unsure")
MIN_THRESHOLD, MAX_THRESHOLD = 0.50, 0.95
DEFAULT_MIN_LABELLED = 20


def _check(incident_id, outcome) -> tuple[str, str]:
    incident_id, outcome = str(incident_id).strip(), str(outcome).strip().lower()
    if not incident_id:
        raise ValueError("incident_id must not be empty (e.g. INC-001)")
    if outcome not in OUTCOMES:
        raise ValueError(f"outcome must be one of {OUTCOMES}, got {outcome!r}")
    return incident_id, outcome


def record_outcome(path, incident_id, outcome, reviewer="", note="", when=None) -> dict:
    """Append one reviewer judgement to the JSONL file at `path` (created, with parents, if needed). Returns the row."""
    incident_id, outcome = _check(incident_id, outcome)
    row = {"incident_id": incident_id, "outcome": outcome, "reviewer": str(reviewer or ""), "note": str(note or ""),
           "recorded_at": when or datetime.now(timezone.utc).isoformat(timespec="seconds")}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")
    return row


def load_outcomes(path) -> list[dict]:
    """Every recorded judgement, oldest first. A missing file simply means nobody has reviewed anything yet."""
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    for n, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            row["incident_id"], row["outcome"] = _check(row.get("incident_id", ""), row.get("outcome", ""))
        except (json.JSONDecodeError, ValueError, AttributeError) as e:
            raise ValueError(f"{path}:{n}: bad feedback line ({e})") from e
        rows.append(row)
    return rows


def latest_outcomes(rows: list[dict]) -> dict[str, dict]:
    """incident_id -> its most recent judgement (a re-review overrides the earlier call, the history stays on disk)."""
    return {r["incident_id"]: r for r in rows}


def suggest_threshold(precision, confirmed: int, labelled: int, current: float = 0.75,
                      min_labelled: int = DEFAULT_MIN_LABELLED) -> tuple[float, str]:
    """(suggested --rule-threshold, why). See the module docstring for the heuristic; it never moves far or fast."""
    if not 0.0 < float(current) < 1.0:
        raise ValueError(f"current threshold must be between 0 and 1, got {current!r}")
    if precision is None or labelled < min_labelled:
        delta, why = 0.0, (f"only {labelled} labelled outcome(s) (confirmed + innocent); "
                           f"review at least {min_labelled} before recalibrating")
    elif precision < 0.50:
        delta, why = 0.10, f"precision {precision:.0%} is low: most alerts are false alarms, so be pickier"
    elif precision < 0.70:
        delta, why = 0.05, f"precision {precision:.0%} is below the healthy band: raise the bar a little"
    elif precision >= 0.90 and confirmed >= 20:
        delta, why = -0.03, (f"precision {precision:.0%} over {confirmed} confirmed incidents: reviewers almost always "
                             "agree, so trial a slightly lower bar for borderline cases and watch precision")
    else:
        delta, why = 0.0, f"precision {precision:.0%} is in the healthy band: keep the threshold"
    suggested = round(min(MAX_THRESHOLD, max(MIN_THRESHOLD, float(current) + delta)), 2)
    if suggested == round(float(current), 2) and delta:
        why += f" (already at the {MIN_THRESHOLD:.2f}-{MAX_THRESHOLD:.2f} bound)"
    return suggested, why


def summarise(rows: list[dict], current_threshold: float = 0.75, min_labelled: int = DEFAULT_MIN_LABELLED) -> dict:
    """Counts (latest outcome per incident), precision, and the suggested threshold with its reasoning."""
    latest = latest_outcomes(rows)
    counts = {o: sum(r["outcome"] == o for r in latest.values()) for o in OUTCOMES}
    labelled = counts["confirmed"] + counts["innocent"]
    precision = counts["confirmed"] / labelled if labelled else None
    suggested, why = suggest_threshold(precision, counts["confirmed"], labelled, current_threshold, min_labelled)
    return {"reviewed": len(latest), "records": len(rows), **counts, "labelled": labelled, "precision": precision,
            "current_threshold": float(current_threshold), "suggested_threshold": suggested,
            "threshold_change": round(suggested - float(current_threshold), 2), "reason": why}


def format_summary(s: dict) -> str:
    """The summary as plain lines for a terminal (review.py)."""
    prec = "n/a (nothing labelled yet)" if s["precision"] is None else \
        f"{s['precision']:.1%}  ({s['confirmed']} confirmed / {s['labelled']} labelled; unsure excluded)"
    lines = [f"Reviewed incidents: {s['reviewed']}  (confirmed {s['confirmed']}, innocent {s['innocent']}, unsure {s['unsure']})",
             f"Precision: {prec}",
             f"Rule threshold: current {s['current_threshold']:.2f} -> suggested {s['suggested_threshold']:.2f}"]
    lines.append(f"Why: {s['reason']}")
    if s["threshold_change"]:
        lines.append(f"To apply it yourself: detect.py --rule-threshold {s['suggested_threshold']:.2f}   "
                     "(nothing is changed automatically)")
    return "\n".join(lines)
