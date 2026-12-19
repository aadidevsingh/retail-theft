import numpy as np

from _util import *  # noqa
from rtd.scenarios import FRAME, STORE
from rtd.zones import Scene, ZoneTracker

DOOR_IN, DOOR_OUT = (1180, 540), (900, 540)        # foot positions inside / outside the exit zone
TILL_IN, SHELF, STAFF_IN, STOCK_IN = (780, 560), (300, 500), (60, 450), (640, 322)


def scene(**rules):
    return Scene.from_dict({**STORE, "rules": rules}, FRAME)


def walk(tr, pts, t0=0.0, dt=0.1, item=False):
    t = t0
    for p in pts:
        tr.update(t, p, item)
        t += dt
    return t


def kinds(tr, now):
    return [c.kind for c in tr.current_events(now)]


def test_walking_out_with_an_item_and_no_checkout_is_flagged():
    tr = ZoneTracker(scene())
    t = walk(tr, [SHELF] * 30, item=True)
    t = walk(tr, [DOOR_OUT] * 5 + [DOOR_IN] * 5, t0=t, item=True)
    ev = tr.current_events(t)
    assert [c.kind for c in ev] == ["left_without_checkout"] and "holding an item" in ev[0].text


def test_no_item_no_cue():
    tr = ZoneTracker(scene())
    t = walk(tr, [SHELF] * 30)
    walk(tr, [DOOR_OUT] * 3 + [DOOR_IN] * 5, t0=t)
    assert not kinds(tr, 10)


def test_a_single_detector_flicker_is_not_holding_an_item():
    tr = ZoneTracker(scene())
    for i in range(30):
        tr.update(i * 0.1, SHELF, item_now=(i in (10, 20)))          # two isolated flickers
    walk(tr, [DOOR_IN] * 5, t0=3.0)
    assert not kinds(tr, 4)


def test_standing_at_the_tills_counts_as_paying_but_walking_past_does_not():
    paid = ZoneTracker(scene())
    t = walk(paid, [TILL_IN] * 50, item=True)                        # 5 s at the till
    walk(paid, [DOOR_IN] * 5, t0=t, item=True)
    assert not kinds(paid, t + 1)
    passed = ZoneTracker(scene())
    t = walk(passed, [SHELF] * 10 + [TILL_IN] * 8, item=True)       # 0.8 s: just walking through
    t = walk(passed, [DOOR_IN] * 5, t0=t, item=True)
    assert kinds(passed, t) == ["left_without_checkout"]


def test_a_hidden_item_still_counts_at_the_exit():
    tr = ZoneTracker(scene())
    t = walk(tr, [SHELF] * 30)
    tr.note_concealment(2.5)                                         # the pose cues saw an item vanish earlier
    walk(tr, [DOOR_IN] * 5, t0=t)
    ev = tr.current_events(t + 1)
    assert [c.kind for c in ev] == ["left_without_checkout"] and "after hiding an item" in ev[0].text


def test_people_who_spend_time_in_a_staff_area_are_treated_as_staff():
    tr = ZoneTracker(scene())
    t = walk(tr, [STAFF_IN] * 30)                                    # 3 s behind the staff door
    assert tr.staff
    walk(tr, [DOOR_IN] * 5, t0=t, item=True)
    assert not kinds(tr, t + 1)                                       # and no zone alerts for them
    brief = ZoneTracker(scene())
    walk(brief, [STAFF_IN] * 8)                                      # under 2 s: a customer who opened the wrong door
    assert not brief.staff


def test_restricted_area_entry_is_reported_once_per_visit():
    tr = ZoneTracker(scene(reenter_s=30))
    t = walk(tr, [STOCK_IN] * 5)
    t = walk(tr, [SHELF] * 5 + [STOCK_IN] * 5, t0=t)                 # steps out and straight back in
    assert kinds(tr, t).count("entered_restricted") == 1
    t = walk(tr, [SHELF] * 5, t0=t + 40)
    t = walk(tr, [STOCK_IN] * 5, t0=t)                               # much later: a new visit
    assert len([c for c in tr.events if c.kind == "entered_restricted"]) == 2


def test_lingering_at_a_watch_zone_fires_once_and_resets_when_leaving():
    tr = ZoneTracker(scene(watch_dwell_s=10))
    t = walk(tr, [SHELF] * 150)
    assert [c.kind for c in tr.events] == ["lingering_watch"]
    t = walk(tr, [DOOR_OUT] * 5, t0=t)
    walk(tr, [SHELF] * 150, t0=t + 40)                               # a fresh visit
    assert len([c for c in tr.events if c.kind == "lingering_watch"]) == 2


def test_zone_events_expire_from_the_story():
    tr = ZoneTracker(scene(event_ttl_s=20))
    t = walk(tr, [STOCK_IN] * 5)
    assert kinds(tr, t) == ["entered_restricted"] and kinds(tr, t + 25) == []


def test_scene_validation_and_roundtrip():
    good = {"zones": [{"name": "d", "role": "exit", "polygon": [[0.8, 0.4], [1, 0.4], [1, 0.9]]}]}
    assert Scene.from_dict(Scene.from_dict(good, FRAME).to_dict(), FRAME).zones[0].role == "exit"
    bad = [
        {"zones": [{"name": "x", "role": "vault", "polygon": [[0, 0], [1, 0], [1, 1]]}]},          # unknown role
        {"zones": [{"name": "x", "role": "exit", "polygon": [[0, 0], [1, 0]]}]},                    # too few points
        {"zones": [{"name": "x", "role": "exit", "polygon": [[0, 0], [100, 0], [100, 100]]}]},      # not normalised
        {"zones": [], "rules": {"watch_dwel_s": 5}},                                                # typo in a rule
    ]
    for d in bad:
        try:
            Scene.from_dict(d, FRAME)
            raise AssertionError(f"should reject {d}")
        except ValueError:
            pass


def test_zone_lookup_and_drawing():
    sc = scene()
    assert [z.name for z in sc.zones_at(*DOOR_IN)] == ["Door"] and not sc.zones_at(5, 5)
    img = np.zeros((360, 640, 3), np.uint8)                          # half-size frame: polygons scale with it
    sc.draw(img)
    assert img.any()
