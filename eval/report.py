"""Markdown report from evaluation metrics.

The harness produces two kinds of numbers, and a reader needs both in
one place before judging a run:

- ``eval.metrics.summarize`` -- how noisy the detector was: clips,
  footage duration, alerts and alerts per camera-hour, split by label
- ``eval.precision_recall`` -- how right it was: TP/FP/FN counts with
  precision, recall and F1, overall and per clip

``render_report`` turns either or both into one deterministic
markdown document: a headline table, the per-label alert rates when
a summary is given, and the per-clip score table when scores are
given. Deterministic matters -- the same inputs render byte-for-byte
the same report, so a committed report can be diffed against a fresh
render and any change is a real change in the numbers, not ordering
noise. Per-clip and per-label rows are therefore sorted by name.

Undefined stays visibly undefined. A ``None`` precision (no alerts),
recall (no labelled windows) or alert rate (unknown durations)
renders as ``n/a`` -- never as 0, which would read as a measured
failure, and never as 1, which would read as a measured success.
Counts always sit next to the ratios they produced, because on
pilot-sized samples precision 1.000 from one alert is not precision
1.000 from a hundred.

This module only formats; it computes nothing. If a number is wrong
here it was wrong in the summary or scores it was handed, and the
fix belongs upstream where the evidence is.
"""
import math

_COUNT_FIELDS = ("tp", "fp", "fn")
_RATIO_FIELDS = ("precision", "recall", "f1")


def _cell(value):
    """One markdown table cell: pipes and newlines cannot break it."""
    return str(value).replace("|", "\\|").replace("\r", " ") \
        .replace("\n", " ")


def _count(value, field, where):
    if isinstance(value, bool) or not isinstance(value, int) \
            or value < 0:
        raise ValueError(
            f"{where} '{field}' must be a non-negative int, "
            f"got {value!r}")
    return value


def _number(value, field, where, minimum=None, maximum=None):
    if value is None:
        return None
    if isinstance(value, bool) \
            or not isinstance(value, (int, float)) \
            or not math.isfinite(value) \
            or (minimum is not None and value < minimum) \
            or (maximum is not None and value > maximum):
        raise ValueError(
            f"{where} '{field}' must be a finite number"
            + (f" in [{minimum}, {maximum}]"
               if minimum is not None and maximum is not None else "")
            + f" or None, got {value!r}")
    return float(value)


def _fmt(value, places):
    return "n/a" if value is None else f"{value:.{places}f}"


def _check_scores(scores, where):
    if not isinstance(scores, dict):
        raise ValueError(f"{where} must be a mapping, got {scores!r}")
    checked = {}
    for field in _COUNT_FIELDS:
        checked[field] = _count(scores.get(field), field, where)
    for field in _RATIO_FIELDS:
        if field not in scores:
            raise ValueError(f"{where} is missing '{field}'")
        checked[field] = _number(
            scores[field], field, where, minimum=0.0, maximum=1.0)
    return checked


def _headline_rows(summary, scores):
    rows = []
    if summary is not None:
        if not isinstance(summary, dict):
            raise ValueError(
                f"summary must be a mapping, got {summary!r}")
        rows.append(("Clips", _count(
            summary.get("clips"), "clips", "summary")))
        duration = _number(summary.get("duration_s"), "duration_s",
                           "summary", minimum=0.0)
        rows.append(("Footage duration (s)", _fmt(duration, 1)))
        camera_hours = _number(summary.get("camera_hours"),
                               "camera_hours", "summary", minimum=0.0)
        rows.append(("Camera-hours", _fmt(camera_hours, 4)))
        if "alerts_raw" in summary:
            rows.append(("Alerts (raw)", _count(
                summary["alerts_raw"], "alerts_raw", "summary")))
        rows.append(("Alerts (counted)", _count(
            summary.get("alerts"), "alerts", "summary")))
        cooldown = _number(summary.get("cooldown_s"), "cooldown_s",
                           "summary", minimum=0.0)
        if cooldown:
            rows.append(("Cooldown (s)", _fmt(cooldown, 1)))
        rate = _number(summary.get("alerts_per_camera_hour"),
                       "alerts_per_camera_hour", "summary",
                       minimum=0.0)
        rows.append(("Alerts per camera-hour", _fmt(rate, 2)))
    if scores is not None:
        overall = _check_scores(scores, "scores")
        rows.append(("True positives (TP)", overall["tp"]))
        rows.append(("False positives (FP)", overall["fp"]))
        rows.append(("False negatives (FN)", overall["fn"]))
        for field in _RATIO_FIELDS:
            rows.append((field.capitalize() if field != "f1" else "F1",
                         _fmt(overall[field], 3)))
        tolerance = _number(scores.get("tolerance_s"), "tolerance_s",
                            "scores", minimum=0.0)
        if tolerance is not None:
            rows.append(("Match tolerance (s)", _fmt(tolerance, 1)))
    return rows


def _label_rows(summary):
    per_label = summary.get("per_label")
    if per_label is None:
        return []
    if not isinstance(per_label, dict):
        raise ValueError(
            f"summary 'per_label' must be a mapping, got {per_label!r}")
    rows = []
    for label in sorted(per_label):
        entry = per_label[label]
        where = f"summary per_label[{label!r}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{where} must be a mapping, got {entry!r}")
        duration = _number(entry.get("duration_s"), "duration_s",
                           where, minimum=0.0)
        rate = _number(entry.get("alerts_per_camera_hour"),
                       "alerts_per_camera_hour", where, minimum=0.0)
        rows.append((
            _cell(label),
            _count(entry.get("clips"), "clips", where),
            _fmt(duration, 1),
            _count(entry.get("alerts"), "alerts", where),
            _fmt(rate, 2),
        ))
    return rows


def _clip_rows(scores):
    per_clip = scores.get("per_clip")
    if per_clip is None:
        return []
    if not isinstance(per_clip, dict):
        raise ValueError(
            f"scores 'per_clip' must be a mapping, got {per_clip!r}")
    rows = []
    for clip_id in sorted(per_clip):
        checked = _check_scores(
            per_clip[clip_id], f"scores per_clip[{clip_id!r}]")
        rows.append((
            _cell(clip_id),
            checked["tp"], checked["fp"], checked["fn"],
            _fmt(checked["precision"], 3),
            _fmt(checked["recall"], 3),
            _fmt(checked["f1"], 3),
        ))
    return rows


def render_report(summary=None, scores=None,
                  title="Evaluation report", notes=()):
    """Render one markdown report from metrics and/or scores.

    ``summary`` is an ``eval.metrics.summarize`` result, ``scores``
    an ``eval.precision_recall`` result; at least one is required --
    a report with neither would be a title over nothing. ``notes``
    are caveats printed verbatim under a Notes heading, for the
    limits the numbers cannot state themselves (development clips,
    sample size, provenance). The returned string ends with a
    newline, ready to write to a ``.md`` file as-is.
    """
    if summary is None and scores is None:
        raise ValueError(
            "render_report needs a summary, scores, or both")
    if not isinstance(title, str) or not title.strip() \
            or "\n" in title or "\r" in title:
        raise ValueError(
            f"title must be a non-empty single line, got {title!r}")
    notes = list(notes)
    for note in notes:
        if not isinstance(note, str) or not note.strip():
            raise ValueError(
                f"notes must be non-empty strings, got {note!r}")

    lines = [f"# {title.strip()}", "", "## Headline", "",
             "| Metric | Value |", "| --- | --- |"]
    lines += [f"| {name} | {value} |"
              for name, value in _headline_rows(summary, scores)]

    if summary is not None:
        label_rows = _label_rows(summary)
        if label_rows:
            lines += ["", "## Alerts by label", "",
                      "| Label | Clips | Duration (s) | Alerts | "
                      "Alerts per camera-hour |",
                      "| --- | ---: | ---: | ---: | ---: |"]
            lines += ["| " + " | ".join(str(c) for c in row) + " |"
                      for row in label_rows]

    if scores is not None:
        clip_rows = _clip_rows(scores)
        if clip_rows:
            lines += ["", "## Per-clip scores", "",
                      "| Clip | TP | FP | FN | Precision | Recall | "
                      "F1 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | "
                      "---: |"]
            lines += ["| " + " | ".join(str(c) for c in row) + " |"
                      for row in clip_rows]

    if notes:
        lines += ["", "## Notes", ""]
        lines += [f"- {note.strip()}" for note in notes]

    lines += ["", "n/a means undefined for this run (for example no "
              "alerts, no labelled windows, or unknown durations), "
              "not zero.", ""]
    return "\n".join(lines)
