"""
Help the human reviewer judge an alert instead of just trusting it.

  confidence       high / medium / low: how much independent evidence backs the alert
  considerations   innocent explanations to rule out, tied to the behaviours actually seen

Confidence is about EVIDENCE, not about guilt. "High" means several different signals agree and the
item/zone information needed to interpret them was available; it never means "this person stole".
"""
from __future__ import annotations

from .cues import CORROBORATOR_KINDS, Cue

BENIGN = {
    "item_concealed_pocket": "Small items (or a phone/wallet the detector took for a product) can look like this; check the clip for what the hand held.",
    "item_concealed_waist": "May be tucking in a shirt, adjusting clothing or putting away personal items.",
    "item_concealed_bag": "May be putting a product they already paid for, or their own belongings, into their bag.",
    "item_concealed_hidden": "The hand may just have been hidden behind the body; the item may have been put down out of view.",
    "hand_in_pocket": "May be checking a phone, wallet or keys.",
    "hand_at_waist": "May be adjusting clothing.",
    "hand_in_bag": "May be using their own bag.",
    "hand_hidden": "The hand may be blocked from the camera by the body or a shelf.",
    "scanning": "May be looking for a companion, a product or a member of staff.",
    "stood_still": "May be reading a label, comparing products or on a phone call.",
    "crouching": "May be reaching a low shelf or tying a shoe.",
    "repeated_hand_to_body": "May be fidgeting or searching for something in their own pockets.",
    "rapid_grabs": "Some shoppers pick several items quickly (produce, multipacks, a prepared list).",
    "left_without_checkout": "May have paid at a till or self-checkout the zone map does not cover, or be returning an item.",
    "entered_restricted": "May be a staff member or a customer looking for a toilet or the exit.",
    "lingering_watch": "May be comparing prices or waiting for a companion.",
    "item_handoff_received": "May be a family member or friend handing over a product to hold.",
    "item_handoff_given": "May be a family member or friend handing over a product to hold.",
    "stood_close_to_other": "May simply be a companion standing beside them.",
    "unusual_for_store": "Unusual is not the same as wrong: some people simply take longer, are lost, or take a different route.",
}
# Independent evidence only: stood-still and repeated hand-to-body are context / the same
# hand movements restated, so they no longer count as corroboration (see rtd/cues.py).
CORROBORATING = CORROBORATOR_KINDS | {"left_without_checkout", "entered_restricted"}


LEVELS = ("low", "medium", "high")


def priority_of(shown: list[Cue], confidence: str, zone_roles: list[str]) -> str:
    """
    P1  look NOW: the person is at (or has just reached) the exit with an item and there is real evidence.
    P2  review soon: a concealment or other serious behaviour with medium/high confidence.
    P3  low confidence / for information.
    """
    urgent = "exit" in zone_roles or any(c.kind == "left_without_checkout" for c in shown)
    if urgent and confidence in ("high", "medium"):
        return "P1"
    return "P2" if confidence in ("high", "medium") else "P3"


def assess(cues: list[Cue], item_detector_on: bool, model_flagged: bool = False, visibility: float = 1.0) -> tuple[str, list[str]]:
    """-> (confidence, considerations). visibility: share of the last few seconds the body was clearly in view."""
    shown = [c for c in cues if c.severity >= 0.3 or c.kind.startswith("item_")]
    kinds = {c.kind for c in shown}
    completed = [c for c in shown if c.kind.startswith("item_concealed") and not c.ongoing]
    strong = {c.kind for c in shown if c.severity >= 0.7}
    corroboration = kinds & CORROBORATING

    if completed and corroboration:
        confidence = "high"
    elif len(strong) >= 2:
        confidence = "high"
    elif strong or (len(kinds) >= 3 and sum(c.severity for c in shown) >= 1.2):
        confidence = "medium"
    else:
        confidence = "low"

    notes: list[str] = []
    if visibility < 0.6:  # a partly hidden person is easy to misread: be less sure
        confidence = LEVELS[max(LEVELS.index(confidence) - 1, 0)]
        notes.append(f"The person was clearly in view for only {visibility * 100:.0f}% of the last few seconds, so a behaviour may be misread.")
    if not shown:
        notes.append("The model flagged a movement pattern it cannot name. Watch the clip closely before concluding anything.")
    for c in sorted(shown, key=lambda c: -c.severity):
        text = BENIGN.get(c.kind)
        if text and text not in notes:
            notes.append(text)
    if not item_detector_on:
        notes.append("The item detector was off, so what was (or was not) in the hand is unknown.")
    if any(c.ongoing for c in shown):
        notes.append("The concealment was still in progress when this alert fired; an update follows if it finishes.")
    return confidence, notes[:6]
