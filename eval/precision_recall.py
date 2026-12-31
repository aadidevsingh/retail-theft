"""Precision/recall from alert-to-window matching.

``eval.matching`` already splits a run into the three lists these
numbers are made of:

- matched alerts            -> true positives (TP)
- unmatched alerts          -> false positives (FP): reviewer time
  spent on something that was not a labelled incident
- unmatched windows         -> false negatives (FN): labelled
  incidents no alert reached

    precision = TP / (TP + FP)   of the alerts raised, how many were real?
    recall    = TP / (TP + FN)   of the incidents there, how many were caught?
    f1        = harmonic mean of the two

Undefined stays undefined, it does not become 0 or 1: a run that
raised no alerts has no precision (not perfect precision), and a
set with no labelled windows has no recall. Both come back as
``None`` -- the same rule as unknown durations in ``eval.metrics`` --
so a report cannot quietly print a flattering number for a run that
measured nothing. F1 is ``None`` whenever either input is, and 0.0
when both are defined and zero (alerts raised, incidents present,
none of them matched).

Counts are reported alongside the ratios, overall and per clip,
because on pilot-sized samples a ratio alone hides how little it
rests on: precision 1.0 from one alert is not precision 1.0 from
a hundred.
"""
from eval.matching import match_alerts

_MATCH_KEYS = ("matched", "unmatched_alerts", "unmatched_windows")


def _ratio(numerator, denominator):
    return None if denominator == 0 else numerator / denominator


def _scores(tp, fp, fn):
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"tp": tp, "fp": fp, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1}


def _clip_ids(entries, key):
    ids = []
    for entry in entries:
        if not isinstance(entry, dict) \
                or not isinstance(entry.get("clip_id"), str) \
                or not entry["clip_id"].strip():
            raise ValueError(
                f"match result '{key}' entries must carry a clip_id, "
                f"got {entry!r}")
        ids.append(entry["clip_id"])
    return ids


def precision_recall(match_result):
    """Precision/recall/F1 for one ``eval.matching.match_alerts`` result.

    Returns a JSON-serialisable dict with overall ``tp``/``fp``/``fn``
    counts, ``precision``/``recall``/``f1`` (each a float in [0, 1]
    or ``None`` when undefined), the ``tolerance_s`` the matching
    used when the result carries one, and a ``per_clip`` breakdown
    with the same fields for every clip that had an alert or a
    window. Clips with neither do not appear: they contributed no
    evidence either way.
    """
    if not isinstance(match_result, dict):
        raise ValueError(
            f"match result must be a mapping, got {match_result!r}")
    lists = {}
    for key in _MATCH_KEYS:
        entries = match_result.get(key)
        if not isinstance(entries, list):
            raise ValueError(
                f"match result '{key}' must be a list, got {entries!r}")
        lists[key] = _clip_ids(entries, key)

    per_clip_counts = {}
    for key, field in (("matched", "tp"), ("unmatched_alerts", "fp"),
                       ("unmatched_windows", "fn")):
        for clip_id in lists[key]:
            counts = per_clip_counts.setdefault(
                clip_id, {"tp": 0, "fp": 0, "fn": 0})
            counts[field] += 1

    result = _scores(len(lists["matched"]),
                     len(lists["unmatched_alerts"]),
                     len(lists["unmatched_windows"]))
    tolerance_s = match_result.get("tolerance_s")
    if tolerance_s is not None:
        result["tolerance_s"] = tolerance_s
    result["per_clip"] = {
        clip_id: _scores(**per_clip_counts[clip_id])
        for clip_id in sorted(per_clip_counts)}
    return result


def score(ground_truth, alerts, tolerance_s=3.0):
    """Match ``alerts`` to ``ground_truth`` windows and score the run.

    Convenience wrapper: ``precision_recall(match_alerts(...))`` with
    the same arguments and validation as ``eval.matching``.
    """
    return precision_recall(
        match_alerts(ground_truth, alerts, tolerance_s=tolerance_s))
