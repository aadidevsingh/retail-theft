"""Shared helpers for the tests."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rtd.monitor import Detection, TheftMonitor  # noqa: E402
from selftest import FPS, synth_track  # noqa: E402,F401


def times(n):
    return np.arange(n) / FPS


def run_monitor(tracks, n=None, **kw):
    """tracks: {tid: (kpts, held, bag)}. Streams them through a fresh monitor; returns all alerts."""
    n = n or min(len(v[0]) for v in tracks.values())
    kw.setdefault("cooldown_s", 30)
    mon = TheftMonitor(fps=FPS, **kw)
    out = []
    for f in range(n):
        dets = []
        for tid, (kp, held, bag) in tracks.items():
            k = kp[f]
            dets.append(Detection(tid, (k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), k,
                                  None if held is None else tuple(held[f]), None if bag is None else tuple(bag[f])))
        alerts, _ = mon.update(f, f / FPS, dets)
        out += alerts
    return out


def play(tracks, **kw):
    """Like run_monitor, but returns (monitor, alerts) so tests can inspect the monitor's state afterwards."""
    n = min(len(v[0]) for v in tracks.values())
    kw.setdefault("cooldown_s", 30)
    mon = TheftMonitor(fps=FPS, **kw)
    out = []
    for f in range(n):
        dets = []
        for tid, (kp, held, bag) in tracks.items():
            k = kp[f]
            dets.append(Detection(tid, (k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), k,
                                  None if held is None else tuple(held[f]), None if bag is None else tuple(bag[f])))
        out += mon.update(f, f / FPS, dets)[0]
    return mon, out
