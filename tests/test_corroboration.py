"""Hand-to-pocket over-triggering: weak evidence needs independent corroboration.

Regression tests for the real-footage finding (UCF-Crime Shoplifting005) where a man with
hands in coat pockets, plus an innocent shopper, raised six alerts in 49 s because the
individual hand cues, their "repeated" summary and standing still were stacked as if they
were independent evidence.
"""
from _util import *  # noqa
from rtd.cues import Cue, explain, risk_score

THR = 0.75   # default --rule-threshold


def C(kind, sev, t0=0.0, t1=2.0):
    return Cue(kind, kind.replace("_", " "), t0, t1, sev)


def _coat_pockets():
    """The subtle-clip pattern: hands in/out of pockets repeatedly, standing still, lingering."""
    return [C("hand_in_pocket", 0.40, 0, 3), C("hand_at_waist", 0.50, 1, 4),
            C("hand_hidden", 0.40, 2, 5), C("repeated_hand_to_body", 0.50, 0, 6),
            C("stood_still", 0.30, 0, 6), C("lingering_watch", 0.35, 0, 6)]


def test_pocket_only_shopper_does_not_alert():
    assert risk_score(_coat_pockets(), now=6.0) <= 0.65 < THR


def test_repeated_pocket_visits_do_not_stack_or_re_escalate():
    cues = _coat_pockets()
    assert risk_score(cues * 5, now=6.0) == risk_score(cues, now=6.0)   # same evidence, counted once


def test_weak_evidence_decays_when_nothing_new_happens():
    cues = _coat_pockets()
    fresh = risk_score(cues, now=6.0)
    stale = risk_score(cues, now=96.0)
    assert stale < fresh - 0.15


def test_pocket_plus_crouch_still_alerts_and_says_why():
    cues = _coat_pockets() + [C("crouching", 0.40, 4, 6)]
    assert risk_score(cues, now=6.0) >= THR
    _, lines = explain(cues)
    assert any("Corroborated by:" in line and "crouching" in line for line in lines)


def test_pocket_plus_scanning_alerts():
    cues = [C("hand_in_pocket", 0.40), C("repeated_hand_to_body", 0.50), C("scanning", 0.50)]
    assert risk_score(cues, now=2.0) >= THR


def test_pick_then_pocket_alerts_but_a_stale_pick_does_not():
    picked = C("item_picked", 0.10, 0, 2)
    pocket = [C("hand_in_pocket", 0.40, 5, 7), C("repeated_hand_to_body", 0.50, 5, 8)]
    assert risk_score([picked] + pocket, now=8.0) >= THR
    _, lines = explain([picked] + pocket)
    assert any("picked up shortly before" in line for line in lines)
    stale = [C("item_picked", 0.10, 0, 2), C("hand_in_pocket", 0.40, 60, 62),
             C("repeated_hand_to_body", 0.50, 60, 63), C("stood_still", 0.30, 60, 63)]
    assert risk_score(stale, now=63.0) < THR


def test_innocent_browsing_does_not_alert():
    # Picks an item up, stands still reading the label, lingers at the shelf, looks around.
    cues = [C("item_picked", 0.10, 0, 3), C("stood_still", 0.30, 0, 8),
            C("lingering_watch", 0.35, 0, 8), C("scanning", 0.50, 2, 6)]
    assert risk_score(cues, now=8.0) < THR


def test_primary_concealment_still_alerts_alone():
    assert risk_score([C("item_concealed_pocket", 0.90)], now=2.0) >= THR
    assert risk_score([C("left_without_checkout", 0.85)], now=2.0) >= THR


def test_store_scan_unusualness_corroborates():
    cues = _coat_pockets() + [C("unusual_for_store", 0.45, 0, 6)]
    assert risk_score(cues, now=6.0) >= THR
