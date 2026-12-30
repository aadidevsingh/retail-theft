"""Match detector alerts to ground-truth windows, one to one.

An alert counts as a hit only if it lands on the incident it claims
to have seen. Labellers and detectors both disagree about exact
boundaries -- a concealment window may start a second after the hand
moves, an alert may fire a second after it ends -- so matching allows
a tolerance on both sides: an alert at ``t`` matches a window
``[start_s, end_s]`` when ``start_s - tolerance_s <= t <=
end_s + tolerance_s`` (inclusive; the pilot benchmark used 3 s).

Matching is one-to-one and greedy in time order:

- each window takes at most one alert, so a detector re-firing five
  times on one incident gets one hit and four unmatched alerts, not
  five hits (collapse re-fires first with
  ``eval.metrics.collapse_cooldown`` if that is not the intent);
- each alert takes at most one window -- when an alert falls inside
  the tolerance of two windows, it goes to the earliest unmatched
  one, which is the incident it could first have been reacting to;
- alerts on a clip with no windows (every normal clip) are simply
  unmatched, as are windows no alert reached. Those two lists are
  exactly the false alerts and missed incidents precision/recall is
  computed from in the next slice.
"""
import math

from eval.ground_truth import GroundTruth, Window


def _windows_of(ground_truth):
    if isinstance(ground_truth, GroundTruth):
        windows = list(ground_truth.windows)
    else:
        windows = list(ground_truth)
    for window in windows:
        if not isinstance(window, Window):
            raise ValueError(
                f"expected Window objects or a GroundTruth, got {window!r}")
    windows.sort(key=lambda w: (w.clip_id, w.start_s, w.end_s))
    for prev, cur in zip(windows, windows[1:]):
        if cur.clip_id == prev.clip_id and cur.start_s < prev.end_s:
            raise ValueError(
                f"windows on clip '{cur.clip_id}' overlap: "
                f"[{prev.start_s}, {prev.end_s}] and "
                f"[{cur.start_s}, {cur.end_s}]")
    return windows


def _validate_alerts(alerts):
    for alert in alerts:
        if not isinstance(alert, dict) \
                or not isinstance(alert.get("clip_id"), str) \
                or not alert["clip_id"].strip():
            raise ValueError(
                f"alert must be a mapping with a clip_id, got {alert!r}")
        t = alert.get("time_s")
        if isinstance(t, bool) or not isinstance(t, (int, float)) \
                or not math.isfinite(t) or t < 0:
            raise ValueError(
                f"alert for clip '{alert['clip_id']}': time_s must be a "
                f"non-negative number, got {t!r}")


def match_alerts(ground_truth, alerts, tolerance_s=3.0):
    """Pair alerts with ground-truth windows.

    ``ground_truth`` is a :class:`eval.ground_truth.GroundTruth` or an
    iterable of ``Window``; ``alerts`` are runner records (dicts with
    ``clip_id``/``time_s``). Returns a JSON-serialisable dict::

        {"tolerance_s": 3.0,
         "matched": [{"clip_id": ..., "alert_time_s": ...,
                      "window_start_s": ..., "window_end_s": ...,
                      "offset_s": ...}, ...],
         "unmatched_alerts": [{"clip_id": ..., "time_s": ...}, ...],
         "unmatched_windows": [{"clip_id": ..., "start_s": ...,
                                "end_s": ...}, ...]}

    ``offset_s`` is how far outside the window the alert landed:
    negative before ``start_s``, positive after ``end_s``, 0 inside.
    All three lists are sorted by (clip_id, time).
    """
    if isinstance(tolerance_s, bool) \
            or not isinstance(tolerance_s, (int, float)) \
            or not math.isfinite(tolerance_s) or tolerance_s < 0:
        raise ValueError(
            f"tolerance_s must be non-negative, got {tolerance_s!r}")
    tolerance_s = float(tolerance_s)
    windows = _windows_of(ground_truth)
    alerts = list(alerts)
    _validate_alerts(alerts)
    alerts.sort(key=lambda a: (a["clip_id"], float(a["time_s"])))

    by_clip = {}
    for window in windows:
        by_clip.setdefault(window.clip_id, []).append(window)
    taken = set()  # id() of matched windows; windows may compare equal
    matched, unmatched_alerts = [], []
    for alert in alerts:
        clip_id, t = alert["clip_id"], float(alert["time_s"])
        hit = None
        for window in by_clip.get(clip_id, ()):
            if id(window) in taken:
                continue
            if window.start_s - tolerance_s <= t <= window.end_s + tolerance_s:
                hit = window
                break
            if window.start_s - tolerance_s > t:
                break  # later windows on this clip start even later
        if hit is None:
            unmatched_alerts.append({"clip_id": clip_id, "time_s": t})
        else:
            taken.add(id(hit))
            offset = t - hit.start_s if t < hit.start_s else \
                t - hit.end_s if t > hit.end_s else 0.0
            matched.append({
                "clip_id": clip_id,
                "alert_time_s": t,
                "window_start_s": hit.start_s,
                "window_end_s": hit.end_s,
                "offset_s": offset,
            })
    unmatched_windows = [
        {"clip_id": w.clip_id, "start_s": w.start_s, "end_s": w.end_s}
        for w in windows if id(w) not in taken]
    return {
        "tolerance_s": tolerance_s,
        "matched": matched,
        "unmatched_alerts": unmatched_alerts,
        "unmatched_windows": unmatched_windows,
    }
