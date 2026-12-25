from pathlib import Path
from types import SimpleNamespace

import numpy as np
from rtd.products import ProductTracker, associate
from rtd.zones import Scene
from rtd.report import build_html, group_incidents


def display():
    return Scene.from_dict({"zones": [{"role": "watch", "name": "A", "polygon":
                            [[0, 0], [.25, 0], [.25, 1], [0, 1]]}]}, (200, 200))


def person(x, tid=1):
    k = np.zeros((17, 3))
    k[5:7] = (90, 50, .9)
    k[11:13] = (90, 100, .9)
    k[9] = (x, 100, .9)
    return SimpleNamespace(kpts=k, track_id=tid)


def simulate(mode="normal"):
    tr = ProductTracker(display())
    events = []
    for i, x in enumerate([30, 40, 50, 60, 70, 80, 90, 90, 90, 90, 90]):
        if mode == "missing" and i in (1, 2, 3):
            continue
        wrist = 50 if mode == "still" else x
        people = [person(wrist, 2 if mode == "switch" and i >= 2 else 1)]
        if mode == "crowd":
            people.append(person(wrist, 2))
        if mode == "hidden":
            people[0].kpts[9, 2] = .1
        if mode == "own":
            x = max(60, x)
        events += tr.update(i / 10, [[x-8, 90, x+8, 110]], people,
                            [[x-10, 90, x+10, 110]] if mode == "phone" else [])
    return events


def test_moving_item_keeps_identity_to_waist():
    events = simulate()
    assert [e['kind'] for e in events] == ['shelf_departure', 'product_near_waist']
    assert events[0]['product_id'] == events[1]['product_id']
    assert all(e['track_id'] == 1 and e['side'] == 'left' for e in events)


def test_ambiguous_and_personal_items_are_excluded():
    for mode in ["missing", "switch", "crowd", "hidden", "own", "phone", "still"]:
        assert not simulate(mode), mode


def test_assignment_is_one_to_one_and_gated():
    boxes = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
    assert set(associate(boxes, boxes[::-1])) == {(0, 1), (1, 0)}
    assert not associate(boxes, boxes + 100)


def test_review_escapes_and_deduplicates_product_events():
    events = simulate()
    events[0]['shelf'] = '<script>'
    row = dict(track_id=1, incident_id='INC-1', product_observations=events, video_time_s=1,
               source='rules', headline='Check', priority='P2', confidence='low')
    page = build_html(group_incidents([row, row]), Path('.'))
    assert page.count('moved from shelf') == 1 and '&lt;script&gt;' in page


def test_trace_does_not_change_events_and_balances():
    from shelf_audit import summarize
    frames, events = [], []
    tracker = ProductTracker(display())
    for i, x in enumerate([30, 40, 50, 60, 70, 80, 90, 90, 90, 90, 90]):
        row = {"sample": i}
        events.extend(tracker.update(i/10, [[x-8, 90, x+8, 110]], [person(x)], trace=row))
        frames.append(row)
    def stable(rows):
        return [{k: v for k, v in e.items() if k != "product_id"} for e in rows]
    assert stable(events) == stable(simulate())
    audit = summarize(frames)
    assert audit["boxes"] == sum(audit["outcomes"].values()) == 11
    assert audit["tracks_starting_shelf_contact"] == 1
    assert audit["outcomes"]["product_near_waist"] == 1
    assert not audit["interrupted_shelf_contacts"]
    assert summarize(frames, 0.1, 0.2)["samples"] == 2


def test_trace_distinguishes_rejection_causes():
    box = [22, 90, 38, 110]
    hidden = person(30)
    hidden.kpts[9, 2] = 0
    for people, boxes, veto, expected in [
        ([hidden], [box], [], "no_usable_wrist"),
        ([person(120)], [box], [], "too_far"),
        ([person(30)], [[5, 50, 55, 150]], [], "oversize"),
        ([person(30), person(30, 2)], [box], [], "multiple_wrists"),
        ([person(30)], [box, box], [], "ambiguous_boxes"),
        ([person(30)], [box], [box], "personal_veto"),
    ]:
        trace = {}
        assert not ProductTracker(display()).update(0, boxes, people, veto, trace=trace)
        assert all(r["result"] == expected for r in trace["proposals"])
        assert len(trace["proposals"]) == len(boxes)


def test_trace_expiry_and_invalid_boxes():
    from shelf_audit import summarize
    tracker = ProductTracker(display())
    a, b = {"sample": 0}, {"sample": 1}
    tracker.update(0, [[22, 90, 38, 110], [0, 0, np.nan, 1]], [person(30)], trace=a)
    tracker.update(.5, [], [], trace=b)
    audit = summarize([a, b])
    assert audit["boxes"] == 2 and audit["invalid"] == 1
    assert audit["interrupted_shelf_contacts"] == {"expired": 1}
    assert audit["inference_frames"] == 1
