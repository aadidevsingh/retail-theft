"""Alert-rate metrics: how noisy is the detector per camera-hour?

Raw alert counts mean little on their own — 10 alerts over 10 minutes
of footage is a very different product from 10 alerts over 10 hours.
This module turns a manifest (which clips, how long) plus the runner's
alerts JSONL into rates an operator can judge:

- ``alerts_per_camera_hour`` — the headline noise number
- a per-label split, so false alerts on ``normal`` footage are visible
  separately from alerts on ``theft`` footage
- optional cooldown collapsing: a detector that re-fires every second
  on the same incident should count once per cooldown window, the way
  an operator reviewing alerts would experience it

Unknown durations yield ``None`` rates rather than a partial total
that silently understates camera-hours (same rule as
``Manifest.total_duration_s``).
"""
import math


def alerts_per_camera_hour(alert_count, total_duration_s):
    """Alerts per hour of footage, or None if the duration is unknown.

    A zero or negative duration is a data bug, not "no footage", so it
    raises instead of returning a rate that would divide by ~zero.
    """
    if isinstance(alert_count, bool) or not isinstance(alert_count, int) \
            or alert_count < 0:
        raise ValueError(f"alert_count must be a non-negative int, got {alert_count!r}")
    if total_duration_s is None:
        return None
    if isinstance(total_duration_s, bool) \
            or not isinstance(total_duration_s, (int, float)) \
            or not math.isfinite(total_duration_s) or total_duration_s <= 0:
        raise ValueError(
            f"total_duration_s must be positive, got {total_duration_s!r}")
    return alert_count / (total_duration_s / 3600.0)


def _validate_alerts(manifest, alerts):
    known = {clip.id for clip in manifest.clips}
    for alert in alerts:
        if not isinstance(alert, dict) or alert.get("clip_id") not in known:
            raise ValueError(
                f"alert references unknown clip {alert.get('clip_id')!r} "
                f"(manifest has {sorted(known)})" if isinstance(alert, dict)
                else f"alert must be a mapping, got {alert!r}")
        t = alert.get("time_s")
        if isinstance(t, bool) or not isinstance(t, (int, float)) \
                or not math.isfinite(t) or t < 0:
            raise ValueError(
                f"alert for clip '{alert['clip_id']}': time_s must be a "
                f"non-negative number, got {t!r}")


def collapse_cooldown(alerts, cooldown_s):
    """Drop alerts that re-fire within ``cooldown_s`` of the last kept
    alert on the same clip. Input order is not trusted; output is
    sorted by (clip_id, time_s). A cooldown of 0 keeps everything
    (except exact-duplicate timestamps on a clip, which collapse to
    one — two alerts at the same instant are one operator event).
    """
    if isinstance(cooldown_s, bool) or not isinstance(cooldown_s, (int, float)) \
            or not math.isfinite(cooldown_s) or cooldown_s < 0:
        raise ValueError(f"cooldown_s must be non-negative, got {cooldown_s!r}")
    kept, last_kept_at = [], {}
    for alert in sorted(alerts, key=lambda a: (a["clip_id"], a["time_s"])):
        clip_id, t = alert["clip_id"], float(alert["time_s"])
        if clip_id in last_kept_at and t - last_kept_at[clip_id] <= cooldown_s:
            continue
        kept.append(alert)
        last_kept_at[clip_id] = t
    return kept


def summarize(manifest, alerts, cooldown_s=0.0):
    """Headline metrics for one eval run.

    ``alerts`` are runner records (dicts with ``clip_id``/``time_s``).
    Rates use the cooldown-collapsed count — what an operator would
    actually be paged for — with the raw count kept alongside.
    """
    alerts = list(alerts)
    _validate_alerts(manifest, alerts)
    kept = collapse_cooldown(alerts, cooldown_s)

    per_clip = {clip.id: 0 for clip in manifest.clips}
    for alert in kept:
        per_clip[alert["clip_id"]] += 1

    per_label = {}
    for label in sorted({clip.label for clip in manifest.clips}):
        clips = [c for c in manifest.clips if c.label == label]
        duration = None if any(c.duration_s is None for c in clips) \
            else sum(c.duration_s for c in clips)
        count = sum(per_clip[c.id] for c in clips)
        per_label[label] = {
            "clips": len(clips),
            "duration_s": duration,
            "alerts": count,
            "alerts_per_camera_hour": alerts_per_camera_hour(count, duration),
        }

    total_duration = manifest.total_duration_s
    return {
        "clips": len(manifest.clips),
        "duration_s": total_duration,
        "camera_hours": None if total_duration is None else total_duration / 3600.0,
        "cooldown_s": float(cooldown_s),
        "alerts_raw": len(alerts),
        "alerts": len(kept),
        "alerts_per_camera_hour": alerts_per_camera_hour(len(kept), total_duration),
        "alerts_per_clip": per_clip,
        "per_label": per_label,
    }
