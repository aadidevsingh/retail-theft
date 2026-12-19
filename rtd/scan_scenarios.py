"""
Scenarios for StoreScan: a NORMAL DAY to learn from, held-out normal days to check for false findings, and
anomalies to inject into a busy store. All synthetic people (rtd/synth.py); the point is to show the logic.

  normal_day(seed, n_people, total)   ordinary shoppers with natural variation (speed, dwell, route, buying)
  ANOMALIES                           name -> (builder(start, total), kinds that must be found)
  learn_profile(tracks)               learn a StoreProfile from tracks (no theft labels, nothing but normal movement)
  scan_tracks(tracks, profile)        run the scanner over tracks, return it (findings in .history)
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .monitor import Detection
from .scenarios import FRAME, STORE, _plan, appear, person
from .storescan import ScanConfig, StoreProfile, StoreScanner
from .synth import FPS
from .zones import Scene

SCENE = Scene.from_dict({**STORE, "rules": {}}, FRAME)
SC = 55


def normal_shopper(seed: int, start: int, total: int):
    """One ordinary customer with natural variation: walking speed, how long they browse, where, whether they buy."""
    r = np.random.default_rng(seed)
    y = float(r.uniform(470, 620))
    scale = 44 + 18 * (y - 450) / 200
    walk = float(r.uniform(0.15, 0.26))
    n_stops = int(r.choice([1, 2, 3], p=[0.5, 0.35, 0.15]))
    xs = np.sort(r.uniform(120, 560, n_stops))
    pts = [(30.0, float(np.clip(y, 565, 640)))] + [(float(x), float(np.clip(y + r.uniform(-25, 25), 550, 640))) for x in xs]   # enters below the staff door
    dwell = {i + 1: int(np.clip(r.lognormal(np.log(70), 0.45), 25, 260)) for i in range(n_stops)}
    buys = r.random() < 0.65
    if buys:
        pts.append((float(r.uniform(680, 900)), 575.0))
        dwell[len(pts) - 1] = int(np.clip(r.lognormal(np.log(45), 0.35), 20, 140))
    pts.append((1180.0, float(r.uniform(520, 600))))
    stops, arrive, n_local = _plan(pts, dwell, scale, speed=walk)
    s1 = stops[0][0]
    ev = [("look", s1 + 5, s1 + 22)]
    if buys and stops[0][1] - s1 > 40:
        ev += [("reach", s1 + 25, s1 + 36), ("carry", s1 + 28, stops[-1][1] - 8)]
    tr = person("normal", n_local, seed, path=pts, stops=stops, scale=scale, forced=ev, walk_speed=walk)
    return appear(tr, start, total)


def normal_day(seed: int, n_people: int = 90, total: int = 6000) -> dict:
    """A day of ordinary shoppers arriving at random times."""
    r = np.random.default_rng(seed)
    return {i + 1: normal_shopper(seed * 1000 + i, int(r.integers(0, total - 300)), total) for i in range(n_people)}


# ------------------------------------------------------------------------------------------------ anomalies
def _walker(pts, dwell, total, start, seed, events=(), walk=0.2, scale=SC):
    stops, _, n_local = _plan(pts, dwell, scale, speed=walk)
    ev = list(events(stops)) if callable(events) else list(events)
    tr = person("normal", n_local, seed, path=pts, stops=stops, scale=scale, forced=ev, walk_speed=walk)
    return appear(tr, start, total)


def loiterer(start, total, seed=11):
    """Walks in, then stands in an open aisle doing nothing in particular for 45 seconds."""
    pts = [(30.0, 600.0), (400.0, 640.0), (1180.0, 580.0)]
    return _walker(pts, {1: 450}, total, start, seed,
                   events=lambda st: [("look", st[0][0] + 20, st[0][0] + 40), ("look", st[0][0] + 200, st[0][0] + 225)])


def pacer(start, total, seed=12):
    """Walks back and forth along the same stretch of floor, over and over."""
    pts = [(30.0, 620.0)] + [(float(x), 620.0) for x in (260, 620, 260, 620, 260, 620, 260, 620, 260, 620)] + [(1180.0, 580.0)]
    return _walker(pts, {}, total, start, seed)


def runner(start, total, seed=13):
    """Runs across the store and back."""
    pts = [(30.0, 560.0), (1180.0, 560.0), (40.0, 620.0), (1180.0, 600.0)]
    return _walker(pts, {}, total, start, seed, walk=0.7)


def wrong_way(start, total, seed=14):
    """Walks the whole store against the way customers normally flow (right to left)."""
    return _walker([(1180.0, 560.0), (30.0, 560.0)], {}, total, start, seed)


def collapse(start, total, seed=15):
    """Walks in, falls to the floor, and does not get up."""
    pts = [(30.0, 600.0), (560.0, 640.0)]
    stops, arrive, n_local = _plan(pts, {}, SC)
    a = arrive[1] + 25
    tr = person("normal", a + 300, seed, path=pts, stops=[(a - 2, a + 400)], forced=[("fall", a, a + 400)])
    return appear(tr, start, total)


def casing(start, total, seed=16):
    """Spends minutes circling the store, going back to the premium shelves again and again, never buying."""
    shelf = (260.0, 500.0)
    loop = [shelf, (600.0, 630.0), shelf, (800.0, 640.0), shelf, (500.0, 650.0)]
    pts = [(30.0, 540.0)] + loop * 3 + [(1180.0, 560.0)]
    return _walker(pts, {i: 25 for i, p in enumerate(pts) if p == shelf}, total, start, seed, walk=0.11)


def odd_route(start, total, seed=17):
    """Browses a shelf, then drifts into the stockroom, then leaves: a route no ordinary customer takes."""
    pts = [(30.0, 540.0), (260.0, 500.0), (640.0, 322.0), (1180.0, 560.0)]
    return _walker(pts, {1: 70, 2: 50}, total, start, seed)


def crowd_gathers(start, total, seed=18, n=7):
    """Seven people converge on one spot and stand shoulder to shoulder."""
    out = {}
    for i in range(n):
        pts = [(30.0, 600.0 + 4 * i), (300.0 + 46 * i, 650.0), (1180.0, 600.0)]
        out[i] = _walker(pts, {1: 260}, total, start + 6 * i, seed + i)
    return out


# name -> (builder, kinds of which at least one must be found)
ANOMALIES = {
    "loitering": (loiterer, {"loitering"}),
    "pacing": (pacer, {"pacing"}),
    "running": (runner, {"running"}),
    "wrong_way": (wrong_way, {"against_flow"}),
    "person_down": (collapse, {"person_down"}),
    "casing": (casing, {"revisiting", "long_stay"}),
    "odd_route": (odd_route, {"rare_route"}),
    "crowd": (crowd_gathers, {"crowd_hotspot", "stationary_cluster"}),
}


# ------------------------------------------------------------------------------------------------ running the scanner
def detections_at(tracks: dict, f: int):
    dets = []
    for tid, (kp, held, bag) in tracks.items():
        k = kp[f]
        if np.isnan(k).any():
            continue
        dets.append(Detection(tid, (float(k[:, 0].min()), float(k[:, 1].min()), float(k[:, 0].max()), float(k[:, 1].max())), k))
    return dets


def scan_tracks(tracks: dict, profile: StoreProfile | None, cfg: ScanConfig | None = None, ignore=(), on_frame=None) -> StoreScanner:
    """Replay recorded tracks through a scanner (learning if profile is None). Returns the scanner."""
    sc = StoreScanner(profile, scene=SCENE, frame_size=FRAME, cfg=cfg)
    n = min(len(t[0]) for t in tracks.values())
    for f in range(n):
        new = sc.update(f, f / FPS, detections_at(tracks, f), ignore=ignore)
        if on_frame is not None:
            on_frame(f, sc, new)
    sc.flush()
    return sc


def learn_profile(tracks: dict) -> StoreProfile:
    return scan_tracks(tracks, None).build_profile()


@lru_cache(maxsize=2)
def baseline_profile(n_people: int = 270, seed: int = 1, total: int = 18000) -> StoreProfile:
    """A profile learned from 30 minutes of a synthetic normal day (cached: learning is the slow part)."""
    return learn_profile(normal_day(seed, n_people, total))
