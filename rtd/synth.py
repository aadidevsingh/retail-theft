"""
Synthetic people: a small generator of fake skeleton tracks (plus the item-in-hand / hand-at-bag flags an
object detector would give) used for the self-test, the demos, the scenario library and the tests.

It is deliberately simple. It exists to exercise the code and to illustrate behaviours; numbers measured on
it say nothing about real-world accuracy.
"""
from pathlib import Path

import numpy as np

from .features import L_ELB, L_WRI, R_ELB, R_WRI

FPS = 10.0
STYLES = ["conceal", "pocket_item", "bag_item"]  # theft styles the generator can produce
TEMPLATE = np.array([  # COCO-17, torso length = 1, hip centre at origin, y points down
    [0, -1.45], [-.08, -1.5], [.08, -1.5], [-.15, -1.45], [.15, -1.45],
    [-.4, -1], [.4, -1], [-.5, -.5], [.5, -.5], [-.55, -.05], [.55, -.05],
    [-.25, 0], [.25, 0], [-.25, 1], [.25, 1], [-.25, 2], [.25, 2],
])


def _bump(t, a, b, ramp=3.0):
    return np.clip(np.minimum((t - a) / ramp, (b - t) / ramp), 0.0, 1.0)


def synth_track(kind, n, rng, seg=None, style="conceal", forced=None, with_held=False, with_bag=False,
                path=None, stops=None, scale=None, side=None, walk_speed=0.2, carry_bag=None):
    """
    Fake (n,17,3) pixel keypoints for one person.
      kind   'normal' | 'theft' (theft needs seg=(start,end) frames)
      style  theft only: 'conceal'     item in hand, then hand to waistband/jacket, hides it
                         'pocket_item' picks item at shelf, hand into pocket, hand comes out EMPTY
                         'bag_item'    picks item at shelf, hand into a BAG at the side, comes out empty
      forced list of (event, start, end) harmless events at exact frames, for demos.
             events: reach (picks an item) | pocket (empty hand) | phone (takes phone out) | chest | look
      with_held  also return (n,2) "item in hand" flags (left,right); NaN = unknown/hidden.
      path    optional list of FOOT waypoints (x, y pixels) the person walks along at `walk_speed` torso-lengths per
              frame, so zones in a store layout can be tested. stops=[(a, b), ...] frames spent standing still.
      carry_bag  force (True) / forbid (False) the harmless "hand resting on a carried bag" behaviour.
      scale   torso length in pixels; side  -1 (left hand) / +1 (right hand) is the hand used for events.
              Events also include: carry (holds an item the whole time), crouch (bends over / squats),
              fall (collapses to the floor and stays there until the event ends).
              theft style 'sweep_bag' grabs four items in quick succession (18 frames apart) and drops each into a bag.
      with_bag   (implies with_held) return (kp, held, bag) where bag = (n,2) "hand is at a detected bag" flags.
                 Normal people sometimes just CARRY a bag (hand on the strap the whole time).
    """
    t = np.arange(n, dtype=float)
    scale0, side0 = rng.uniform(60, 140), rng.choice([-1, 1])   # always drawn, so seeds stay reproducible
    scale, side = scale or scale0, side or side0
    speed = np.full(n, rng.uniform(0.05, 0.22))
    w = {k: np.zeros(n) for k in ("conceal", "pocket", "reach", "chest", "look", "bag", "crouch", "fall")}
    carrying = (kind == "normal" and rng.random() < 0.3) if carry_bag is None else (kind == "normal" and bool(carry_bag))  # hand rests on a bag strap the whole time
    item = np.zeros(n)  # is the active hand holding an item?

    def event(ev, a, b):
        nonlocal speed
        a, b = max(int(a), 0), min(int(b), n)
        key = "pocket" if ev == "phone" else ev
        if key in w:
            w[key] = np.maximum(w[key], _bump(t, a, b))
        if ev == "reach":
            speed = speed * (1 - 0.9 * _bump(t, a, b))
            item[a + 3:min(b + 15, n)] = 1          # picked something up, carries it off
        if ev == "phone":
            item[b - 2:min(b + 8, n)] = 1           # phone in hand after it comes out
        if ev == "carry":
            item[a:b] = 1                            # holds an item the whole time (e.g. walking to the till)

    if kind == "theft":
        a, b = seg
        w["look"] = _bump(t, a - 6, b + 6)
        speed = speed * (1 - 0.9 * w["look"])
        if style == "sweep_bag":                    # grab, drop in the bag, grab again... four times in ~6 s
            item[:] = 0
            for j in range(4):
                s0 = a + 18 * j
                w["reach"] = np.maximum(w["reach"], _bump(t, s0, s0 + 8))
                item[s0 + 3:s0 + 10] = 1
                w["bag"] = np.maximum(w["bag"], _bump(t, s0 + 7, s0 + 18))
            speed = speed * (1 - 0.9 * w["reach"])
        elif style in ("pocket_item", "bag_item"):
            event("reach", a - 2, a + 10)
            item[:] = 0
            item[max(a + 2, 0):a + 13] = 1          # item in hand, vanishes into the pocket / bag
            w["bag" if style == "bag_item" else "pocket"] = np.maximum(
                w["bag" if style == "bag_item" else "pocket"], _bump(t, a + 9, b))
        else:
            w["conceal"] = _bump(t, a, b)
            item[max(a - 8, 0):a + 3] = 1
    if forced:
        for ev, a, b in forced:
            event(ev, a, b)
    else:
        for _ in range(rng.integers(1, 4)):  # ordinary behaviour, incl. hard negatives
            ev = rng.choice(["reach", "pocket", "phone", "chest", "look"])
            dur = int({"reach": rng.integers(8, 16), "pocket": rng.integers(5, 10), "phone": rng.integers(5, 10),
                       "chest": rng.integers(10, 22), "look": rng.integers(10, 24)}[ev])
            a = int(rng.integers(0, max(1, n - dur)))
            event(ev, a, a + dur)

    root_px = None
    if path is not None:
        pts = np.asarray(path, float) - [0.0, 2.0 * scale]          # foot -> hip centre
        speed = np.full(n, walk_speed) * (1 - 0.9 * w["look"] * 0) * (1 - 0.9 * w["reach"])
        for a_, b_ in (stops or []):
            speed[max(int(a_), 0):min(int(b_), n)] = 0.0
        seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        cum = np.r_[0.0, np.cumsum(seg_len)]
        dist = np.minimum(np.cumsum(speed) * scale, cum[-1])
        root_px = np.stack([np.interp(dist, cum, pts[:, 0]), np.interp(dist, cum, pts[:, 1])], 1)
        speed = np.r_[0.0, np.linalg.norm(np.diff(root_px, axis=0), axis=1)] / scale   # actual torso-lengths/frame

    P = np.tile(TEMPLATE, (n, 1, 1))
    moving = np.clip(speed / 0.2, 0, 1)
    sw = 0.15 * moving * np.sin(rng.uniform(0, 6.28) + 2 * np.pi * t / 10)
    P[:, 9, 1] += sw; P[:, 10, 1] -= sw; P[:, L_ELB, 1] += sw / 2; P[:, R_ELB, 1] -= sw / 2
    P[:, 15, 0] += 0.12 * moving * np.sin(2 * np.pi * t / 10); P[:, 16, 0] -= 0.12 * moving * np.sin(2 * np.pi * t / 10)

    wr, el = (L_WRI, L_ELB) if side < 0 else (R_WRI, R_ELB)

    def blend(idx, target, wt):
        P[:, idx] = (1 - wt[:, None]) * P[:, idx] + wt[:, None] * np.asarray(target)

    blend(wr, [side * .18, -.25], w["conceal"]); blend(el, [side * .45, -.45], w["conceal"])
    blend(wr, [side * .28, .05], w["pocket"]);   blend(el, [side * .48, -.40], w["pocket"])
    blend(wr, [side * .45, -1.15], w["reach"]);  blend(el, [side * .50, -.80], w["reach"])
    blend(wr, [side * .12, -.65], w["chest"]);   blend(el, [side * .35, -.45], w["chest"])
    blend(wr, [side * .50, .35], w["bag"]);      blend(el, [side * .50, -.30], w["bag"])   # hand down at a bag
    P[:, 0:11, 0] += 0.65 * w["crouch"][:, None]        # bend forward: upper body leans away from the hips...
    P[:, 0:11, 1] += 0.30 * w["crouch"][:, None]        # ...and drops
    yaw = 0.3 * np.sin(2 * np.pi * t / 14 + rng.uniform(0, 6.28)) * w["look"]
    P[:, 0:5, 0] += yaw[:, None]
    P[:, 0, 1] += 0.1 * w["conceal"]
    P += rng.normal(0, 0.02, P.shape)

    if root_px is not None:
        xy = root_px[:, None, :] + P * scale
    else:
        root = np.stack([rng.choice([-1, 1]) * np.cumsum(speed) * scale, np.zeros(n)], 1)
        xy = rng.uniform(150, 900, 2) * [1, 0.5] + root[:, None, :] + P * scale
    if w["fall"].any():  # a fall: the whole body rotates about the hips until the person is lying on the floor
        ang = w["fall"] * 1.45 * (1.0 if side > 0 else -1.0)
        c = xy[:, [11, 12]].mean(1)
        rel = xy - c[:, None, :]
        ca, sa = np.cos(ang)[:, None], np.sin(ang)[:, None]
        xy = np.stack([c[:, None, 0] + rel[..., 0] * ca - rel[..., 1] * sa,
                       c[:, None, 1] + rel[..., 0] * sa + rel[..., 1] * ca], -1)
    conf = rng.uniform(0.6, 1.0, (n, 17))
    hide = ((w["conceal"] > 0.7) | (w["pocket"] > 0.7) | (w["bag"] > 0.7)) & (rng.random(n) < 0.4)  # hand hidden in pocket/jacket/bag
    conf[hide, wr] = 0.15
    conf[:, 13:17] = np.where(rng.random((n, 4)) < 0.1, 0.1, conf[:, 13:17])  # legs flicker
    kp = np.concatenate([xy, conf[..., None]], -1).astype(np.float32)
    if not (with_held or with_bag):
        return kp

    held = np.zeros((n, 2))
    held[:, 0 if side < 0 else 1] = item
    held = np.where(rng.random((n, 2)) < 0.04, 1 - held, held)   # detector mistakes
    held[rng.random((n, 2)) < 0.08] = np.nan                     # detector gave no answer
    held[hide, 0 if side < 0 else 1] = np.nan                    # hidden hand: unknown
    if not with_bag:
        return kp, held
    bag = np.zeros((n, 2))
    bag[:, 0 if side < 0 else 1] = 1.0 if carrying else (w["bag"] > 0.5).astype(float)
    bag = np.where(rng.random((n, 2)) < 0.03, 1 - bag, bag)      # detector mistakes
    bag[rng.random((n, 2)) < 0.08] = np.nan
    bag[hide, 0 if side < 0 else 1] = np.nan                     # hand hidden inside the bag: unknown
    return kp, held, bag


def make_synthetic(out_dir, n_normal=40, n_theft=40, seed=0):
    rng = np.random.default_rng(seed)
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    rows = ["video,start_s,end_s,track_id"]

    def save(name, label, tracks):  # tracks: {tid: (keypoints, item_flags, bag_flags)}
        arrs = {}
        for tid, (kp, held, bag) in tracks.items():
            arrs[f"k{tid}"], arrs[f"f{tid}"] = kp, np.arange(len(kp), dtype=np.int64)
            arrs[f"h{tid}"], arrs[f"b{tid}"] = held.astype(np.float32), bag.astype(np.float32)
        np.savez_compressed(out_dir / f"{name}.npz", label=label, fps=FPS, video=name, frame_wh=np.array([1280, 720]), **arrs)

    for i in range(n_normal):
        n = int(rng.integers(100, 170))
        save(f"normal_{i:03d}", 0, {j + 1: synth_track("normal", n, rng, with_bag=True) for j in range(int(rng.integers(1, 3)))})
    for i in range(n_theft):
        n, a = int(rng.integers(120, 170)), int(rng.integers(40, 70))
        b = a + int(rng.integers(24, 37))
        name, style = f"theft_{i:03d}", STYLES[i % len(STYLES)]
        save(name, 1, {1: synth_track("theft", n, rng, (a, b), style=style, with_bag=True),
                       2: synth_track("normal", n, rng, with_bag=True)})
        start = a if style == "conceal" else a + 9   # label the moment of concealment itself
        rows.append(f"{name},{start / FPS},{b / FPS},1")  # only track 1 is the thief
    ann = out_dir.parent / "synthetic_annotations.csv"
    ann.write_text("\n".join(rows) + "\n")
    return ann


