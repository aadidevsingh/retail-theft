"""Break false alerts down by cue family.

A false-alert count says how much reviewer time was wasted; it does
not say what to fix. This module answers the second question: which
kinds of evidence were present when the detector alerted on something
that was not a labelled incident?

Cues are grouped into the same evidence families ``rtd.cues`` uses
for risk scoring, because that grouping is the project's own claim
about independence:

- ``hand_to_body`` -- hand in pocket / at waist / hidden / in bag,
  plus the repeated-visits summary derived from those same visits.
  One family, not five: counting them separately would repeat the
  double-counting the corroboration gate was built to remove.
- ``context`` -- stood still, lingering in a watch zone. Ordinary
  browsing looks like this.
- ``corroborator`` -- scanning, crouching, rapid grabs, StoreScan
  unusualness, standing close, item handoffs: the independent
  evidence meant to back a hand-to-body story.
- ``item`` -- item picked / retrieved / seen concealed: primary
  evidence from the object detector, not pose alone.
- ``zone`` -- left without checkout, entered restricted area.
- ``other`` -- a cue kind this module does not know. Kept visible
  under its own kind rather than silently dropped, so a new cue
  showing up in false alerts is noticed.
- ``unknown`` -- the alert carried no cue information at all (older
  alert records, or a trigger name only). Also kept visible: a
  breakdown that quietly omitted these would flatter whichever
  family happened to be recorded.

Input is the false alerts themselves: runner records (dicts with
``clip_id``/``time_s``) that matching left unmatched, or every alert
on a normal clip. Each alert may carry ``cues`` (a list of cue-kind
strings, or mappings with a ``kind``) and/or a single ``trigger``
string, as the pilot benchmark recorded. An alert counts once per
family present, however many cues of that family it carries, and
once per distinct cue kind. Counts are reported overall, per family,
per cue kind and per clip, sorted deterministically; shares are of
the false-alert total and are ``None`` when there are no false
alerts -- undefined stays undefined, as everywhere in this harness.
"""
import math

FAMILIES = {
    "hand_to_body": frozenset({
        "hand_in_pocket", "hand_at_waist", "hand_hidden",
        "hand_in_bag", "repeated_hand_to_body"}),
    "context": frozenset({"stood_still", "lingering_watch"}),
    "corroborator": frozenset({
        "scanning", "crouching", "rapid_grabs", "unusual_for_store",
        "stood_close_to_other", "item_handoff_given",
        "item_handoff_received"}),
    "item": frozenset({
        "item_picked", "item_retrieved", "item_concealed_pocket",
        "item_concealed_waist", "item_concealed_hidden",
        "item_concealed_bag"}),
    "zone": frozenset({"left_without_checkout", "entered_restricted"}),
}

_KIND_TO_FAMILY = {kind: family
                   for family, kinds in FAMILIES.items()
                   for kind in kinds}


def cue_family(kind):
    """Evidence family for one cue kind; unknown kinds are 'other'."""
    if not isinstance(kind, str) or not kind.strip():
        raise ValueError(f"cue kind must be a non-empty string, got {kind!r}")
    return _KIND_TO_FAMILY.get(kind.strip(), "other")


def _alert_cue_kinds(alert):
    kinds = []
    cues = alert.get("cues")
    if cues is not None:
        if not isinstance(cues, (list, tuple)):
            raise ValueError(
                f"alert for clip '{alert['clip_id']}': cues must be a "
                f"list, got {cues!r}")
        for cue in cues:
            kind = cue.get("kind") if isinstance(cue, dict) else cue
            if not isinstance(kind, str) or not kind.strip():
                raise ValueError(
                    f"alert for clip '{alert['clip_id']}': cue kind "
                    f"must be a non-empty string, got {cue!r}")
            kinds.append(kind.strip())
    trigger = alert.get("trigger")
    if trigger is not None:
        if not isinstance(trigger, str) or not trigger.strip():
            raise ValueError(
                f"alert for clip '{alert['clip_id']}': trigger must "
                f"be a non-empty string, got {trigger!r}")
        kinds.append(trigger.strip())
    return kinds


def false_alert_breakdown(false_alerts):
    """Count false alerts by cue family, cue kind and clip.

    Returns a JSON-serialisable dict::

        {"false_alerts": N,
         "by_family": {family: {"alerts": n, "share": n/N or None}},
         "by_cue": {kind: n},
         "by_clip": {clip_id: n}}

    ``by_family`` always carries every known family plus ``other``
    and ``unknown`` (zero when absent), so reports line up across
    runs. ``by_cue`` and ``by_clip`` only carry what occurred.
    """
    alerts = list(false_alerts)
    family_counts = {family: 0 for family in FAMILIES}
    family_counts["other"] = 0
    family_counts["unknown"] = 0
    cue_counts = {}
    clip_counts = {}
    for alert in alerts:
        if not isinstance(alert, dict) \
                or not isinstance(alert.get("clip_id"), str) \
                or not alert["clip_id"].strip():
            raise ValueError(
                f"false alert must be a mapping with a clip_id, "
                f"got {alert!r}")
        t = alert.get("time_s")
        if t is not None and (isinstance(t, bool)
                              or not isinstance(t, (int, float))
                              or not math.isfinite(t) or t < 0):
            raise ValueError(
                f"false alert for clip '{alert['clip_id']}': time_s "
                f"must be a non-negative number, got {t!r}")
        clip_counts[alert["clip_id"]] = \
            clip_counts.get(alert["clip_id"], 0) + 1
        kinds = _alert_cue_kinds(alert)
        if not kinds:
            family_counts["unknown"] += 1
            continue
        for kind in set(kinds):
            cue_counts[kind] = cue_counts.get(kind, 0) + 1
        for family in {cue_family(kind) for kind in kinds}:
            family_counts[family] += 1
    total = len(alerts)
    return {
        "false_alerts": total,
        "by_family": {
            family: {
                "alerts": count,
                "share": None if total == 0 else count / total,
            }
            for family, count in sorted(family_counts.items())},
        "by_cue": dict(sorted(cue_counts.items())),
        "by_clip": dict(sorted(clip_counts.items())),
    }
