from types import SimpleNamespace

import numpy as np
from rtd.products import ProductTracker, associate
from rtd.zones import Scene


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
