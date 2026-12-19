"""
Scenario library: short simulated stories in a small store, each with an EXPECTED outcome.

Why: a single accuracy number hides what a system does and does not understand. Here every situation
is spelled out: thefts the system should catch, harmless look-alikes it should leave alone, and
documented limitations (things it WILL miss, or get wrong). `scenarios.py run` prints the matrix;
the test-suite fails if behaviour drifts from what is documented here.

expect:
  alert              the target person must raise an alert whose story contains `must_kinds`
  no_alert           nobody may raise an alert
  limitation_miss    a real concealment the system is KNOWN to miss (documented; must stay quiet)
  limitation_false   a harmless situation the system is KNOWN to flag (documented; must alert)

All people are synthetic skeletons (see rtd/synth.py). Item-in-hand / hand-at-bag flags stand in for an
object detector. Results show the logic works, not how accurate it is on real footage.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .monitor import Detection, TheftMonitor
from .synth import FPS, synth_track
from .zones import Scene

FRAME = (1280, 720)
SC = 55  # torso length in pixels for everyone in the store scenes

# A small store, in normalised image coordinates (feet positions are what is tested against zones).
STORE = {
    "zones": [
        {"name": "Premium shelves", "role": "watch", "polygon": [[0.06, 0.52], [0.36, 0.52], [0.36, 0.82], [0.06, 0.82]]},
        {"name": "Tills", "role": "checkout", "polygon": [[0.50, 0.62], [0.74, 0.62], [0.74, 0.92], [0.50, 0.92]]},
        {"name": "Door", "role": "exit", "polygon": [[0.86, 0.45], [1.00, 0.45], [1.00, 0.95], [0.86, 0.95]]},
        {"name": "Stockroom", "role": "restricted", "polygon": [[0.40, 0.28], [0.60, 0.28], [0.60, 0.46], [0.40, 0.46]]},
        {"name": "Staff door", "role": "staff_area", "polygon": [[0.00, 0.42], [0.10, 0.42], [0.10, 0.75], [0.00, 0.75]]},
    ],
    "rules": {},
}

Track = tuple  # (keypoints (n,17,3), item flags (n,2), bag flags (n,2))


def person(kind="normal", n=150, seed=0, **kw) -> Track:
    """One scripted person. All the walking / event options of synth_track apply."""
    kw.setdefault("scale", SC)
    kw.setdefault("forced", [])
    kw.setdefault("carry_bag", False)   # nobody carries a bag unless the scenario says so
    return synth_track(kind, n, np.random.default_rng(seed), with_bag=True, **kw)


@dataclass
class Scenario:
    name: str
    title: str
    story: str
    build: Callable[[], dict]               # -> {track_id: Track}
    expect: str
    target: int | None = 1                  # who must alert (expect == "alert")
    must_kinds: tuple = ()                  # cue kinds the alert story must contain
    quiet: tuple = ()                       # people who must NOT alert even when someone else does
    zones: bool = False
    rules: dict = field(default_factory=dict)
    detector: bool = True                   # False: item detector is off (item flags unknown)
    note: str = ""                          # for limitations: why
    roles: dict = field(default_factory=dict)   # {track_id: 'staff'} etc., only used to dress people when rendering


# --------------------------------------------------------------------------- scenario builders
SHELF, DOOR, TILL = (300, 500), (1180, 540), (780, 560)
AT_SHELF = dict(path=[(150, 520), SHELF, (301, 500)], stops=[(14, 400)])  # walks to the shelf, then stands there


def _theft(style, seg=(60, 92), n=150, seed=3, **kw):
    return {1: person("theft", n, seed, seg=seg, style=style, **AT_SHELF, **kw)}


def _walkout():
    ev = [("reach", 30, 42), ("carry", 33, 400)]
    return {1: person("normal", 175, 4, path=[(150, 520), SHELF, DOOR], stops=[(20, 60)], forced=ev)}


def _paid():
    ev = [("reach", 30, 42), ("carry", 33, 125)]            # item put down on the counter at ~12 s
    return {1: person("normal", 215, 5, path=[(150, 520), SHELF, TILL, DOOR], stops=[(20, 55), (80, 150)], forced=ev)}


def _conceal_then_exit():
    return {1: person("theft", 215, 3, seg=(60, 92), style="pocket_item",
                      path=[(150, 520), SHELF, (301, 500), DOOR], stops=[(14, 130)])}


def _handoff():
    # A holds an item, passes it to B (standing right beside), B pockets it. A never conceals anything.
    a = person("normal", 150, 11, path=[(300, 500), (301, 500)], stops=[(0, 400)], side=1, forced=[("carry", 20, 80)])
    b = person("normal", 150, 12, path=[(352, 500), (353, 500)], stops=[(0, 400)], side=-1,
               forced=[("carry", 80, 96), ("pocket", 95, 117)])
    return {1: a, 2: b}


def _shielding():
    thief = person("theft", 150, 3, seg=(60, 92), style="pocket_item", path=[(352, 500), (353, 500)], stops=[(0, 400)])
    friend = person("normal", 150, 13, path=[(300, 500), (301, 500)], stops=[(0, 400)])
    return {2: thief, 1: friend}


def _restricted():
    return {1: person("normal", 130, 6, path=[(150, 520), (640, 322)], forced=[])}


def _loiter():
    looks = [("look", a, a + 18) for a in range(30, 230, 45)]
    return {1: person("normal", 240, 7, path=[(150, 520), (260, 500), (261, 500)], stops=[(10, 400)], forced=looks)}


def _restock(staff_first=True):
    # Restocking from a trolley/apron: crouching to low shelves, grabbing items, hands to the waist and back, standing still.
    ev = [("crouch", 30, 55), ("reach", 62, 72), ("reach", 80, 90), ("reach", 98, 108),
          ("conceal", 72, 80), ("conceal", 90, 98), ("conceal", 108, 116),
          ("crouch", 120, 150), ("look", 60, 118)]
    path = [(60, 450), (62, 450), SHELF, (301, 500)] if staff_first else [(150, 520), SHELF, (301, 500)]
    stops = [(0, 30)] if staff_first else [(14, 400)]
    return {1: person("normal", 170, 8, path=path, stops=stops, forced=ev)}


def _browsing():
    ev = [("look", 30, 58), ("look", 80, 100), ("chest", 60, 75)]
    return {1: person("normal", 150, 9, path=[(150, 520), SHELF, (301, 500)], stops=[(14, 400)], forced=ev)}


def _fist():
    kp, held, bag = _theft("pocket_item")[1]
    held = np.where(np.isnan(held), np.nan, 0.0)           # detector never sees the item in the closed hand
    return {1: (kp, held, bag)}


def _snatch():
    return {1: person("normal", 150, 10, path=[(150, 520), SHELF, (301, 500)], stops=[(14, 400)],
                      forced=[("reach", 40, 52), ("carry", 43, 63), ("pocket", 61, 65)])}  # a flick: in and out in about a quarter second


def _occluded():
    kp, held, bag = _theft("pocket_item")[1]
    kp = kp.copy()
    kp[:, 11:17, 2] = 0.05                                 # hips, knees, ankles hidden behind a shelf
    return {1: (kp, held, bag)}


# --------------------------------------------------------------------------- crowds
def appear(track, start, total):
    """Place one person into a longer timeline: absent (NaN keypoints) before `start` and after their own story ends."""
    kp, held, bag = track
    end = min(total, start + len(kp))
    KP = np.full((total, 17, 3), np.nan, np.float32)
    H, B = np.full((total, 2), np.nan), np.full((total, 2), np.nan)
    KP[start:end], H[start:end], B[start:end] = kp[:end - start], held[:end - start], bag[:end - start]
    return KP, H, B


def _plan(points, dwell, scale, speed=0.2):
    """When a person walking along `points` (foot positions) arrives at each point and for how long they stand there."""
    f, stops, arrive = 0, [], [0]
    for i in range(1, len(points)):
        f += int(np.ceil(np.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]) / (speed * scale)))
        arrive.append(f)
        if i in dwell:
            stops.append((f, f + dwell[i]))
            f += dwell[i]
    return stops, arrive, f + 1


def _shopper(seed, start, total, buys=True, phone=False, carry_bag=False, shelf_x=None, row=None, till_x=None, till_wait=None):
    """An ordinary customer: walks in, browses a shelf (looking around), maybe buys (stands at the tills), walks out."""
    r = np.random.default_rng(seed)
    y = float(row if row is not None else r.uniform(480, 620))
    scale = 44 + 18 * (y - 450) / 200                      # further from the camera => smaller
    pts = [(30.0, y), (float(shelf_x if shelf_x is not None else r.uniform(150, 440)), y - 10)]
    dwell = {1: int(r.integers(45, 80))}
    if buys:
        pts.append((float(till_x if till_x is not None else r.uniform(700, 900)), 575.0))
        dwell[2] = int(till_wait if till_wait is not None else r.integers(35, 55))
    pts.append((1180.0, float(r.uniform(520, 600))))
    stops, arrive, n_local = _plan(pts, dwell, scale)
    s1 = stops[0][0]
    ev = [("look", s1 + 5, s1 + 22)]
    if buys:  # carries the item until they have paid
        ev += [("reach", s1 + 25, s1 + 36), ("carry", s1 + 28, stops[1][1] - 8)]
    if phone and not buys:  # checking a phone = a hand in a pocket; real detectors ignore phones, so no item flag
        ev += [("pocket", s1 + 40, s1 + 52)]
    tr = person("normal", n_local, seed, path=pts, stops=stops, scale=scale, forced=ev, carry_bag=carry_bag)
    return appear(tr, start, total)


def _staff_member(start, total, seed=8):
    return appear(_restock(True)[1], start, total)


def _crowd_thief(start, total, seed=3, style="pocket_item"):
    """Browses a premium shelf among others, pockets an item, and walks straight out without paying."""
    pts = [(30.0, 520.0), (260.0, 500.0), (1180.0, 545.0)]
    stops, arrive, n_local = _plan(pts, {1: 130}, SC)
    a = arrive[1] + 30
    tr = person("theft", n_local, seed, seg=(a, a + 32), style=style, path=pts, stops=stops)
    return appear(tr, start, total)


def _odd_one(start, total, seed=14):
    """Wanders, scans the aisle, drifts into the stockroom, then leaves without buying anything."""
    pts = [(30.0, 540.0), (210.0, 520.0), (430.0, 600.0), (640.0, 322.0), (1180.0, 560.0)]
    stops, arrive, n_local = _plan(pts, {1: 50, 2: 45, 3: 50}, SC)
    ev = [("look", stops[0][0] + 5, stops[0][0] + 30), ("look", stops[1][0] + 5, stops[1][0] + 28),
          ("look", stops[2][0] + 3, stops[2][0] + 25), ("crouch", stops[1][0] + 28, stops[1][0] + 42)]
    tr = person("normal", n_local, seed, path=pts, stops=stops, forced=ev)
    return appear(tr, start, total)


def _background_crowd(total, skip=()):
    """Everyone else in the store: shoppers, a couple, a phone user, a bag carrier, two at the tills, one staff member."""
    people = {
        1: _shopper(101, 0, total), 2: _shopper(102, 70, total, carry_bag=False),
        3: _shopper(103, 40, total, shelf_x=330, row=540), 4: _shopper(104, 43, total, shelf_x=392, row=548),   # a couple
        5: _shopper(105, 20, total, buys=False, phone=True, shelf_x=430, row=600),
        6: _staff_member(10, total), 8: _shopper(108, 90, total, buys=False, carry_bag=True),
        9: _shopper(109, 120, total, till_x=720), 10: _shopper(110, 128, total, till_x=780),
    }
    return {k: v for k, v in people.items() if k not in skip}


def _busy_theft():
    total = 440
    return {**_background_crowd(total), 7: _crowd_thief(30, total)}


def _busy_weird():
    total = 440
    return {**_background_crowd(total), 7: _odd_one(30, total)}


def _busy_queue():
    total = 460
    q = {i + 1: _shopper(200 + i, 15 * i, total, shelf_x=200 + 40 * i, row=520 + 12 * i, till_x=660 + 48 * i,
                         till_wait=150 - 10 * i) for i in range(6)}   # all six inside the till zone, 48 px apart
    return q


def _hash(name):
    return sum(map(ord, name))


SCENARIOS: list[Scenario] = [
    # ---- concealment ------------------------------------------------------------------------
    Scenario("pocket_theft", "Item into pocket, hand comes out empty",
             "Grabs an item at the shelf, looks around, puts it in a pocket. The hand comes out with nothing.",
             lambda: _theft("pocket_item"), "alert", must_kinds=("item_concealed_pocket", "scanning")),
    Scenario("waistband_theft", "Item tucked into waistband / jacket",
             "Holds an item, then slides the hand inside the jacket / waistband and hides it.",
             lambda: _theft("conceal"), "alert", must_kinds=("item_concealed_waist",)),
    Scenario("bag_theft", "Item dropped into a bag",
             "Grabs an item and puts it into a bag hanging at their side.",
             lambda: _theft("bag_item", seed=8), "alert", must_kinds=("item_concealed_bag",)),
    Scenario("sweep_theft", "Sweeping several items into a bag",
             "Grabs four items in quick succession, dropping each into a bag.",
             lambda: _theft("sweep_bag", seg=(50, 110), n=190, seed=5), "alert", must_kinds=("item_concealed_bag", "scanning")),
    # ---- store layout -----------------------------------------------------------------------
    Scenario("walkout", "Walks out holding an unpaid item",
             "Picks up an item and carries it straight to the door without stopping at the tills.",
             _walkout, "alert", zones=True, must_kinds=("left_without_checkout",)),
    Scenario("conceal_then_exit", "Hides an item, then leaves without paying",
             "Pockets an item at the shelf (first alert), then walks out of the door. The exit raises an escalation.",
             _conceal_then_exit, "alert", zones=True, must_kinds=("item_concealed_pocket", "left_without_checkout")),
    Scenario("restricted_entry", "Walks into the stockroom",
             "Wanders into the restricted area behind the shelves.",
             _restricted, "alert", zones=True, must_kinds=("entered_restricted",)),
    Scenario("loiter_premium", "Lingers at the premium shelf, scanning",
             "Stands at the high-value shelf for a long time, repeatedly looking around.",
             _loiter, "alert", zones=True, rules={"watch_dwell_s": 15}, must_kinds=("lingering_watch", "scanning")),
    # ---- groups -----------------------------------------------------------------------------
    Scenario("handoff_accomplice", "Hands an item to a companion who pockets it",
             "Person 1 holds an item and passes it to person 2 standing beside them. Person 2 puts it in a pocket.",
             _handoff, "alert", target=2, quiet=(1,), must_kinds=("item_concealed_pocket", "item_handoff_received")),
    Scenario("shielded_concealment", "Concealment with a person standing right beside",
             "Person 2 pockets an item while person 1 stands close beside them.",
             _shielding, "alert", target=2, quiet=(1,), must_kinds=("item_concealed_pocket", "stood_close_to_other")),
    # ---- a busy store: one person among many ------------------------------------------------
    Scenario("busy_store_theft", "A thief among ten shoppers",
             "Ten people share the store: shoppers, a couple browsing right beside the thief, a phone user, someone carrying a "
             "bag, two at the tills and a staff member restocking. One person pockets an item and walks out without paying.",
             _busy_theft, "alert", target=7, quiet=("*",), zones=True, roles={6: "staff"},
             must_kinds=("item_concealed_pocket", "left_without_checkout")),
    Scenario("busy_store_odd_one", "One odd person in a busy store",
             "Nine ordinary people, and one who wanders, scans the aisle, crouches by the shelves and slips into the stockroom.",
             _busy_weird, "alert", target=7, quiet=("*",), zones=True, roles={6: "staff"}, must_kinds=("entered_restricted",)),
    Scenario("busy_store_queue", "A long queue at the tills",
             "Six customers queue shoulder to shoulder, holding items and checking phones, then pay and leave. Nobody does anything wrong.",
             _busy_queue, "no_alert", zones=True),
    # ---- harmless look-alikes (must NOT alert) -----------------------------------------------
    Scenario("phone_from_pocket", "Takes a phone out of a pocket",
             "Hand goes into the pocket and comes out holding a phone: the item comes OUT, not in.",
             lambda: {1: person("normal", 120, 2, path=[(150, 520), SHELF, (301, 500)], stops=[(14, 400)], forced=[("phone", 48, 60)])},
             "no_alert"),
    Scenario("carrying_own_bag", "Just carrying a bag",
             "One hand rests on a bag strap the whole time.",
             lambda: {1: person("normal", 150, 21, carry_bag=True, path=[(150, 520), SHELF, (301, 500)], stops=[(14, 400)])},
             "no_alert"),
    Scenario("browsing_comparing", "Browsing, looking around, comparing",
             "Looks left and right a lot, stands at the shelf, holds a hand against the chest to read a label.",
             _browsing, "no_alert"),
    Scenario("paid_at_till", "Picks an item, pays at the till, leaves",
             "Carries an item to the tills, stands there a few seconds, puts it down, then walks out.",
             _paid, "no_alert", zones=True),
    Scenario("staff_restocking", "Staff member restocking shelves",
             "Comes through the staff door, then crouches, grabs items and moves a hand to the waist repeatedly. Muted as staff.",
             lambda: _restock(True), "no_alert", zones=True),
    # ---- documented limitations ---------------------------------------------------------------
    Scenario("lim_item_in_fist", "LIMITATION: small item hidden in a closed fist",
             "Same as the pocket theft, but the item is too small for the detector to ever see in the hand.",
             _fist, "limitation_miss",
             note="With no visible item before or after, a hand in a pocket is low risk. Pose alone cannot tell."),
    Scenario("lim_fast_snatch", "LIMITATION: very fast snatch",
             "The hand dips into the pocket and out again in under half a second.",
             _snatch, "limitation_miss", note="Hand-in-zone visits shorter than 0.5 s are ignored (min_zone_s) to cut noise."),
    Scenario("lim_shelf_occlusion", "LIMITATION: legs and hips hidden behind a shelf",
             "A pocket theft while the lower body is hidden, so the pose cannot be anchored.",
             _occluded, "limitation_miss", note="Cues need shoulders and hips; without them the person cannot be analysed."),
    Scenario("lim_no_item_detector", "LIMITATION: walkout with the item detector off",
             "Picks up an item and walks out, but nothing tells the system an item is in the hand.",
             _walkout, "limitation_miss", zones=True, detector=False,
             note="'Leaving with an unpaid item' needs the item signal. Pose alone cannot see products."),
    Scenario("lim_restock_unmuted", "LIMITATION: staff restocking with no staff zone configured",
             "Same restocking, but the store never defined a staff area, so nobody is recognised as staff.",
             lambda: _restock(False), "limitation_false", zones=True,
             note="Restocking (crouching, repeated grabs, standing still) resembles a sweep. Define a staff_area zone."),
]
BY_NAME = {s.name: s for s in SCENARIOS}


# --------------------------------------------------------------------------- running
@dataclass
class Result:
    scenario: Scenario
    alerts: list
    staff_ids: set
    verdict: str          # PASS | FAIL | LIMITATION (behaved exactly as documented)
    detail: str


def make_monitor(sc: Scenario, **kw) -> TheftMonitor:
    scene = None
    if sc.zones:
        d = {**STORE, "rules": {**STORE["rules"], **sc.rules}}
        scene = Scene.from_dict(d, FRAME)
    return TheftMonitor(fps=FPS, use_rules=True, scene=scene, cooldown_s=30, **kw)


def stream(sc: Scenario, tracks: dict, monitor: TheftMonitor | None = None):
    """Yield (frame, time, detections, alerts) as the scenario plays through the monitor."""
    mon = monitor or make_monitor(sc)
    n = min(len(t[0]) for t in tracks.values())
    for f in range(n):
        dets = []
        for tid, (kp, held, bag) in tracks.items():
            k = kp[f]
            if np.isnan(k).all():  # not in the store at this moment
                continue
            dets.append(Detection(tid, (float(k[:, 0].min()), float(k[:, 1].min()), float(k[:, 0].max()), float(k[:, 1].max())),
                                  k, tuple(held[f]) if sc.detector else None, tuple(bag[f]) if sc.detector else None))
        alerts, _ = mon.update(f, f / FPS, dets)
        yield f, f / FPS, dets, alerts
    stream.last_monitor = mon


def judge(sc: Scenario, alerts: list) -> tuple[str, str]:
    by = {}
    for a in alerts:
        by.setdefault(a.track_id, []).append(a)
    kinds = lambda tid: {c.kind for a in by.get(tid, []) for c in a.cues}
    main = lambda tid: [a for a in by.get(tid, []) if not a.is_update]
    if sc.expect == "alert":
        if not main(sc.target):
            return "FAIL", f"expected an alert on person {sc.target}, got none"
        missing = [k for k in sc.must_kinds if k not in kinds(sc.target)]
        if missing:
            return "FAIL", f"alert story is missing {missing} (has {sorted(kinds(sc.target))})"
        quiet = [t for t in by if t != sc.target] if "*" in sc.quiet else sc.quiet
        extra = [t for t in quiet if main(t)]
        if extra:
            return "FAIL", f"person(s) {extra} should not have alerted"
        first = min(main(sc.target), key=lambda a: a.time_s)
        return "PASS", f"alert at {first.time_s:.1f}s, {first.confidence} confidence: {first.headline}"
    if sc.expect == "no_alert":
        if any(not a.is_update for a in alerts):
            a = next(a for a in alerts if not a.is_update)
            return "FAIL", f"unexpected alert on person {a.track_id} at {a.time_s:.1f}s: {a.headline}"
        return "PASS", "stayed quiet"
    if sc.expect == "limitation_miss":
        if any(not a.is_update for a in alerts):
            return "FAIL", "documented as a miss, but it alerted now: update the documentation"
        return "LIMITATION", "missed, as documented"
    if sc.expect == "limitation_false":
        if not any(not a.is_update for a in alerts):
            return "FAIL", "documented as a false alarm, but it stayed quiet now: update the documentation"
        return "LIMITATION", "false alarm, as documented"
    raise ValueError(sc.expect)


def run_scenario(sc: Scenario, monitor: TheftMonitor | None = None) -> Result:
    tracks = sc.build()
    alerts, mon = [], monitor or make_monitor(sc)
    for _, _, _, al in stream(sc, tracks, mon):
        alerts += al
    verdict, detail = judge(sc, alerts)
    return Result(sc, alerts, set(mon.staff_ids), verdict, detail)
