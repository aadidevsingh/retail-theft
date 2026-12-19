"""
Store-layout awareness. Tell the system where things are and it can notice what no pose model can:

  exit        "reached the exit holding an item without visiting checkout"   (walk-out, the classic)
  checkout    standing here for a few seconds counts as having paid / scanned
  restricted  "entered a restricted area" (stockroom, back office)
  watch       "spent 45s at a high-value shelf"
  staff_area  anyone who spends a few seconds here is treated as STAFF: their alerts are muted
              (restocking looks a lot like shoplifting to a pose model)

zones.json (polygons in NORMALISED 0-1 image coordinates, so it works at any resolution):

    {"zones": [
        {"name": "Tills",     "role": "checkout",   "polygon": [[0.55, 0.60], [0.80, 0.60], [0.80, 0.90], [0.55, 0.90]]},
        {"name": "Door",      "role": "exit",       "polygon": [[0.86, 0.40], [1.00, 0.40], [1.00, 0.95], [0.86, 0.95]]},
        {"name": "Stockroom", "role": "restricted", "polygon": [[0.45, 0.00], [0.60, 0.00], [0.60, 0.20], [0.45, 0.20]]}],
     "rules": {"watch_dwell_s": 30}}

A person's position is the bottom-centre of their box (their feet). Zones are a heuristic: they cannot know
about a second till, self-checkout or a scanner app, so every zone cue comes with "innocent explanations".
"""
from __future__ import annotations

import json
from collections import deque
from dataclasses import asdict, dataclass, fields

import cv2
import numpy as np

from .cues import SEVERITY, Cue

ROLES = ("checkout", "exit", "restricted", "watch", "staff_area")
ROLE_COLOUR = {"checkout": (90, 190, 80), "exit": (50, 160, 235), "restricted": (70, 70, 230),
               "watch": (200, 90, 200), "staff_area": (220, 160, 60)}


@dataclass
class ZoneRules:
    item_recent_s: float = 6.0        # an item seen in a hand this recently counts as "holding an item"
    concealed_memory_s: float = 90.0  # an item hidden this recently still counts when reaching the exit
    checkout_memory_s: float = 300.0  # having been at checkout this recently counts as having paid
    checkout_min_s: float = 3.0       # ...if they actually stood there (not just walked past)
    watch_dwell_s: float = 30.0
    staff_min_s: float = 2.0          # time in a staff_area before someone is treated as staff
    reenter_s: float = 30.0           # don't repeat the same zone cue sooner than this
    event_ttl_s: float = 60.0         # how long a zone event stays part of a person's story


@dataclass
class Zone:
    name: str
    role: str
    polygon: np.ndarray  # (N,2) normalised 0-1


class Scene:
    def __init__(self, zones: list[Zone], frame_size: tuple[int, int], rules: ZoneRules | None = None):
        self.zones, self.frame_size, self.rules = zones, tuple(frame_size), rules or ZoneRules()
        W, H = self.frame_size
        self._px = [(z, (z.polygon * [W, H]).astype(np.float32)) for z in zones]

    # ---- loading
    @classmethod
    def from_dict(cls, d: dict, frame_size) -> "Scene":
        zones = []
        for z in d.get("zones", []):
            if z.get("role") not in ROLES:
                raise ValueError(f"zone {z.get('name')!r}: role must be one of {ROLES}, got {z.get('role')!r}")
            poly = np.asarray(z["polygon"], float)
            if poly.ndim != 2 or poly.shape[1] != 2 or len(poly) < 3:
                raise ValueError(f"zone {z['name']!r}: polygon needs at least 3 [x, y] points")
            if poly.min() < 0 or poly.max() > 1:
                raise ValueError(f"zone {z['name']!r}: polygon coordinates must be normalised to 0-1")
            zones.append(Zone(z["name"], z["role"], poly))
        known = {f.name for f in fields(ZoneRules)}
        bad = sorted(set(d.get("rules", {})) - known)
        if bad:
            raise ValueError(f"Unknown zone rules {bad}. Valid: {sorted(known)}")
        return cls(zones, frame_size, ZoneRules(**d.get("rules", {})))

    @classmethod
    def from_json(cls, path, frame_size) -> "Scene":
        with open(path) as f:
            return cls.from_dict(json.load(f), frame_size)

    def to_dict(self) -> dict:
        return {"zones": [{"name": z.name, "role": z.role, "polygon": z.polygon.round(4).tolist()} for z in self.zones],
                "rules": asdict(self.rules)}

    # ---- queries
    def zones_at(self, x: float, y: float) -> list[Zone]:
        return [z for z, poly in self._px if cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0]

    def draw(self, img: np.ndarray, alpha: float = 0.22) -> np.ndarray:
        """Overlay the zones on a frame (for annotated videos / evidence)."""
        h, w = img.shape[:2]
        sx, sy = w / self.frame_size[0], h / self.frame_size[1]
        layer = img.copy()
        for z, poly in self._px:
            p = (poly * [sx, sy]).astype(np.int32)
            cv2.fillPoly(layer, [p], ROLE_COLOUR[z.role])
        img[:] = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
        for z, poly in self._px:
            p = (poly * [sx, sy]).astype(np.int32)
            cv2.polylines(img, [p], True, ROLE_COLOUR[z.role], 1, cv2.LINE_AA)
            cv2.putText(img, f"{z.name} ({z.role})", (int(p[:, 0].min()) + 4, int(p[:, 1].min()) + 14),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, ROLE_COLOUR[z.role], 1, cv2.LINE_AA)
        return img


class ZoneTracker:
    """Per-person zone state. update() every frame; events become Cues that stay in the person's story for a while."""

    def __init__(self, scene: Scene):
        self.scene, self.r = scene, scene.rules
        self.inside: set[str] = set()
        self.in_since: dict[str, float] = {}
        self.fired: set[str] = set()
        self.last_item = self.concealed = self.last_checkout = -1e9
        self.checkout_dwell = self.staff_time = 0.0
        self.staff = False
        self.events: list[Cue] = []
        self._last_emit: dict[tuple, float] = {}
        self._prev_t: float | None = None
        self._recent_item: deque = deque(maxlen=10)  # a flicker burst must not count as 'holding an item'

    def note_concealment(self, t: float):
        self.concealed = max(self.concealed, t)

    def _emit(self, kind: str, text: str, t: float, key: tuple, sev: float | None = None):
        if t - self._last_emit.get(key, -1e9) < self.r.reenter_s:
            return
        self._last_emit[key] = t
        self.events.append(Cue(kind, text, t, t, SEVERITY[kind] if sev is None else sev))

    def update(self, t: float, foot: tuple[float, float], item_now: bool):
        dt = 0.0 if self._prev_t is None else max(t - self._prev_t, 0.0)
        self._prev_t = t
        self._recent_item.append(bool(item_now))
        if sum(self._recent_item) >= 6:   # a sustained majority of the last second
            self.last_item = t
        now = {z.name: z for z in self.scene.zones_at(*foot)}
        for name, z in now.items():
            if name not in self.inside:
                self.in_since[name] = t
                self._on_enter(z, t)
            dwell = t - self.in_since[name]
            if z.role == "checkout":
                self.checkout_dwell += dt
                if self.checkout_dwell >= self.r.checkout_min_s:
                    self.last_checkout = t
            elif z.role == "staff_area":
                self.staff_time += dt
                self.staff = self.staff or self.staff_time >= self.r.staff_min_s
            elif z.role == "watch" and dwell >= self.r.watch_dwell_s and name not in self.fired:
                self.fired.add(name)
                self._emit("lingering_watch", f"Spent {dwell:.0f}s in {name} (high-value area)", t, ("watch", name))
        for name in self.inside - set(now):  # left a zone
            self.in_since.pop(name, None)
            self.fired.discard(name)
            if self.scene_role(name) == "checkout":
                self.checkout_dwell = 0.0
        self.inside = set(now)

    def scene_role(self, name: str) -> str:
        return next(z.role for z in self.scene.zones if z.name == name)

    def _on_enter(self, z: Zone, t: float):
        if self.staff:
            return
        if z.role == "exit":
            holding = t - self.last_item <= self.r.item_recent_s
            hid = t - self.concealed <= self.r.concealed_memory_s
            paid = t - self.last_checkout <= self.r.checkout_memory_s
            if (holding or hid) and not paid:
                what = "holding an item" if holding else "after hiding an item"
                self._emit("left_without_checkout", f"Reached {z.name} {what} without stopping at checkout", t, ("exit", z.name))
        elif z.role == "restricted":
            self._emit("entered_restricted", f"Entered a restricted area ({z.name})", t, ("restricted", z.name))

    def current_events(self, now: float) -> list[Cue]:
        self.events = [c for c in self.events if now - c.t_end <= self.r.event_ttl_s]
        return list(self.events)
