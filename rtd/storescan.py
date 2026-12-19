"""
StoreScan: a store-wide anomaly radar that learns what NORMAL looks like in YOUR store.

The theft cues elsewhere in this project recognise behaviours somebody wrote a rule for, and the trained model needs
labelled thefts. StoreScan needs neither. It watches ordinary footage (recorded, or a live warm-up) and learns, for
this store: how long people usually stay in each zone and in the store, how they move, which routes they take, how
many people gather where, and which way traffic flows. Then it SWEEPS the whole store, every person, every zone and
the open floor between them, and reports anything that does not fit, explained in plain words:

    "Has been standing still at aisle C4 for 47 s; a typical stop is 6 s and 95% of normal ones end within 14 s"

Findings are sorted into categories:  security (loitering, long stay, casing, pacing, against the flow, odd route,
running)  |  safety (a person lying on the floor)  |  operations (a crowd, a long queue).
"Unusual" is not "wrong". Findings are prompts to look, and a person who is both doing something a theft cue
recognises AND unusual for the store gets a corroborating cue (`unusual_for_store`) in their alert.

The saved profile is only aggregate numbers (distributions, counts, a traffic-flow field): no images, no skeletons,
no identities, so it can be shared and version-controlled.
"""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass

import numpy as np

from .features import L_HIP, L_SHO, R_HIP, R_SHO
from .zones import Scene

GRID = (8, 6)
CATEGORY = {"loitering": "security", "long_stay": "security", "pacing": "security", "running": "security",
            "against_flow": "security", "rare_route": "security", "revisiting": "security", "stationary_cluster": "security",
            "person_down": "safety", "crowd_hotspot": "operations", "queue_long": "operations"}
ROLE_PRIORITY = ("exit", "checkout", "restricted", "staff_area", "watch")


# ------------------------------------------------------------------------------------------------ statistics
@dataclass
class Dist:
    """A positive quantity (seconds, speed...) summarised robustly in log space."""
    n: int = 0
    logmed: float = 0.0
    logsd: float = 0.35
    q50: float = 0.0
    q90: float = 0.0
    q95: float = 0.0
    q99: float = 0.0
    mx: float = 0.0

    @classmethod
    def from_samples(cls, xs, floor_sd: float = 0.35) -> "Dist":
        xs = np.asarray([x for x in xs if x > 0 and np.isfinite(x)], float)
        if xs.size == 0:
            return cls()
        lx = np.log(xs)
        med = float(np.median(lx))
        mad = float(np.median(np.abs(lx - med)) * 1.4826)
        q = np.percentile(xs, [50, 90, 95, 99])
        return cls(int(xs.size), med, max(mad, floor_sd), float(q[0]), float(q[1]), float(q[2]), float(q[3]), float(xs.max()))

    def z(self, x: float) -> float:
        """Robust standard deviations above typical (a floor on the spread stops tiny samples making everything 'unusual')."""
        return (math.log(max(x, 1e-6)) - self.logmed) / self.logsd

    def one_in(self, x: float) -> float:
        """Roughly 1 in this many normal observations is at least this extreme (normal tail in log space)."""
        p = 0.5 * math.erfc(self.z(x) / math.sqrt(2))
        return 1.0 / max(p, 1e-9)


@dataclass
class StoreProfile:
    frame_size: tuple
    grid: tuple
    hours: float
    people: int
    dists: dict
    counts: dict
    transitions: dict
    flow: dict
    scene: dict | None = None
    version: int = 1

    def dist(self, key: str, min_n: int) -> Dist | None:
        d = self.dists.get(key)
        return Dist(**d) if d and d["n"] >= min_n else None

    def count(self, key: str, min_n: int = 20) -> dict | None:
        c = self.counts.get(key)
        return c if c and c["n"] >= min_n else None

    def to_dict(self) -> dict:
        return asdict(self) | {"frame_size": list(self.frame_size), "grid": list(self.grid)}

    def save(self, path) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=1)

    @classmethod
    def load(cls, path) -> "StoreProfile":
        with open(path) as f:
            d = json.load(f)
        d["frame_size"], d["grid"] = tuple(d["frame_size"]), tuple(d["grid"])
        return cls(**d)

    def coverage(self) -> dict:
        """How much evidence the profile rests on: which checks are active, and what is still thin."""
        return {"hours": round(self.hours, 3), "people": self.people,
                "scored_distributions": sorted(k for k, d in self.dists.items() if d["n"] >= 20),
                "thin_distributions": sorted(k for k, d in self.dists.items() if d["n"] < 20)}


class _Builder:
    """Collects raw observations while learning; build() turns them into a StoreProfile."""

    def __init__(self):
        self.samples = defaultdict(list)
        self.counts = defaultdict(list)
        self.trans = defaultdict(lambda: defaultdict(int))
        self.flow = defaultdict(lambda: [0, 0.0, 0.0])
        self.seconds = 0.0
        self.people = 0

    def build(self, frame_size, grid, scene) -> StoreProfile:
        dists = {k: asdict(Dist.from_samples(v)) for k, v in self.samples.items() if len(v) >= 5}
        counts = {k: {"n": len(v), "max": int(max(v)), "q99": float(np.percentile(v, 99)), "mean": float(np.mean(v))}
                  for k, v in self.counts.items() if len(v) >= 5}
        flow = {k: {"n": n, "rx": sx / n, "ry": sy / n, "R": math.hypot(sx, sy) / n} for k, (n, sx, sy) in self.flow.items() if n >= 5}
        return StoreProfile(tuple(frame_size), tuple(grid), self.seconds / 3600.0, self.people, dists, counts,
                            {a: dict(b) for a, b in self.trans.items()}, flow, scene.to_dict() if scene is not None else None)


# ------------------------------------------------------------------------------------------------ geometry
class AreaMap:
    """Every floor position belongs to a named zone, or to a cell of a coarse grid: the whole store is covered."""

    def __init__(self, scene: Scene | None, frame_size, grid=GRID):
        self.scene, self.W, self.H, self.grid = scene, frame_size[0], frame_size[1], grid
        self.roles = {z.name: z.role for z in scene.zones} if scene is not None else {}

    def cell(self, x, y):
        c = min(max(int(x / self.W * self.grid[0]), 0), self.grid[0] - 1)
        r = min(max(int(y / self.H * self.grid[1]), 0), self.grid[1] - 1)
        return c, r

    def cell_name(self, c, r) -> str:
        return f"{chr(ord('A') + c)}{r + 1}"

    def state(self, x, y) -> tuple[str, str]:
        """(state, label): the named zone the position is in, or ('floor', 'aisle C4')."""
        if self.scene is not None:
            inside = self.scene.zones_at(x, y)
            if inside:
                best = min(inside, key=lambda z: ROLE_PRIORITY.index(z.role) if z.role in ROLE_PRIORITY else 99)
                return best.name, best.name
        return "floor", f"aisle {self.cell_name(*self.cell(x, y))}"

    def role(self, state: str) -> str:
        return self.roles.get(state, "floor")


@dataclass
class ScanConfig:
    scan_every_s: float = 1.0
    confirm_scans: int = 2       # a condition must hold this many scans in a row before a finding opens
    grace_s: float = 4.0         # a finding stays open this long after its condition stops
    z_thr: float = 3.5           # how many robust standard deviations beyond typical counts as unusual
    min_support: int = 20        # a distribution needs this many normal observations before it is used
    min_dwell_s: float = 12.0
    min_stay_s: float = 60.0
    pace_window_s: float = 12.0
    min_pace_path: float = 8.0   # body lengths walked in the window before "pacing" can be judged
    min_tort: float = 3.0
    run_z: float = 3.0
    run_ratio: float = 1.4       # ...and at least this multiple of the normal 99th percentile
    flow_conc: float = 0.6       # how consistent traffic must be in a cell for "against the flow" to mean anything
    flow_min_n: int = 30
    flow_speed: float = 0.8      # body lengths per second
    against_s: float = 2.0       # how long someone must keep walking against the flow
    route_p: float = 0.003       # a move seen in under this share of normal movements from that place
    route_min_n: int = 30
    max_ratio: float = 2.0       # with plenty of normal data: this many times the longest ever seen is unusual whatever the fitted spread
    emp_min_n: int = 100
    down_lean: float = 1.1       # torso angle from vertical (radians) that means "lying down"
    down_s: float = 4.0
    still_speed: float = 0.35
    cluster_radius: float = 2.5  # body lengths
    cluster_s: float = 5.0
    min_cluster: int = 3
    min_crowd: int = 4
    track_stale_s: float = 2.0


@dataclass
class Finding:
    id: str
    kind: str
    category: str
    scope: str                   # person | zone | store
    track_id: int | None
    area: str
    score: float                 # 0-1
    text: str
    evidence: dict
    t_start: float
    t_last: float
    pos: tuple
    status: str = "new"          # new | ongoing | resolved

    @property
    def priority(self) -> str:
        return "P1" if self.category == "safety" else "P2" if self.category == "security" and self.score >= 0.8 else "P3"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["priority"] = self.priority
        d["pos"] = [round(float(v), 1) for v in self.pos]
        d["evidence"] = {k: (round(v, 2) if isinstance(v, float) else v) for k, v in self.evidence.items()}
        return d


class _P:
    """What the scanner remembers about one tracked person."""

    def __init__(self, tid, t, body):
        self.tid, self.first, self.last, self.body = tid, t, t, body
        self.foot = (0.0, 0.0)
        self.lean: float | None = None
        self.path: deque = deque()
        self.state: str | None = None
        self.label = ""
        self.since = t
        self.pending: tuple | None = None
        self.entries: Counter = Counter()
        self.lean_since: float | None = None
        self.still_since: float | None = None
        self.against_since: float | None = None
        self.route: tuple | None = None


# ------------------------------------------------------------------------------------------------ the scanner
class StoreScanner:
    """
    Feed it the same per-frame detections as the TheftMonitor (track_id, box, kpts).
      profile=None  -> LEARNING mode: it only observes; call build_profile() when done.
      profile=...   -> SCANNING mode: update() returns the findings that opened this frame; `open` holds all current ones.
    """

    def __init__(self, profile: StoreProfile | None = None, scene: Scene | None = None, frame_size=(1280, 720),
                 cfg: ScanConfig | None = None, builder: _Builder | None = None):
        self.prof, self.cfg = profile, cfg or ScanConfig()
        if profile is not None:
            frame_size = profile.frame_size
            scene = Scene.from_dict(profile.scene, frame_size) if profile.scene else scene
        self.scene, self.frame_size = scene, tuple(frame_size)
        self.grid = profile.grid if profile is not None else GRID
        self.areas = AreaMap(scene, self.frame_size, self.grid)
        # "the most ever seen" is a weak estimate when the baseline is short, so be more conservative until it is long
        self.margin = 0 if profile is None else (2 if profile.hours < 0.25 else 1 if profile.hours < 2.0 else 0)
        self.learning = profile is None
        self.b = (builder or _Builder()) if self.learning else None
        self.tracks: dict[int, _P] = {}
        self.open: dict[tuple, Finding] = {}
        self.resolved: list[Finding] = []
        self.history: list[Finding] = []          # everything that ever opened, in order
        self.heat: dict[tuple, float] = defaultdict(float)
        self._streak: dict[tuple, int] = defaultdict(int)
        self._last_scan = -1e9
        self._n = 0
        self._t0: float | None = None
        self._t1 = 0.0

    # ------------------------------------------------------------------ per frame
    def update(self, frame_idx, t, detections, ignore=()) -> list[Finding]:
        self._t0 = t if self._t0 is None else self._t0
        self._t1 = t
        for d in detections:
            k = np.asarray(d.kpts, float)
            body, lean = self._pose(k)
            p = self.tracks.get(d.track_id)
            if p is None:
                p = self.tracks[d.track_id] = _P(d.track_id, t, body or 40.0)
            self._advance(p, t, ((d.box[0] + d.box[2]) / 2, d.box[3]), body, lean)
        for tid in [i for i, p in self.tracks.items() if t - p.last > self.cfg.track_stale_s]:
            self._end_track(self.tracks.pop(tid))
        if t - self._last_scan >= self.cfg.scan_every_s - 1e-9:
            self._last_scan = t
            return self._scan(t, set(ignore))
        return []

    @staticmethod
    def _pose(k):
        ok = (k[[L_SHO, R_SHO], 2] >= 0.3).all() and (k[[L_HIP, R_HIP], 2] >= 0.3).any()
        if not ok:
            return None, None
        d = k[[L_SHO, R_SHO], :2].mean(0) - k[[L_HIP, R_HIP], :2].mean(0)
        return float(np.hypot(*d)), float(abs(math.atan2(d[0], -d[1])))

    def _advance(self, p: _P, t, foot, body, lean):
        p.last, p.foot = t, foot
        if body:
            p.body = 0.8 * p.body + 0.2 * body
        if lean is not None:
            p.lean = lean if p.lean is None else 0.5 * p.lean + 0.5 * lean
        if not p.path or t - p.path[-1][0] >= 0.25:
            p.path.append((t, foot[0], foot[1]))
        while p.path and t - p.path[0][0] > self.cfg.pace_window_s + 3:
            p.path.popleft()
        state, label = self.areas.state(*foot)
        if p.state is None:
            p.state, p.label, p.since = state, label, t
            if state != "floor":
                p.entries[state] += 1
        elif state != p.state:                                   # debounce: foot jitter at a zone edge is not a visit
            if p.pending is None or p.pending[0] != state:
                p.pending = (state, label, t)
            elif t - p.pending[2] >= 0.8:
                self._switch(p, p.pending[0], p.pending[1], p.pending[2])
                p.pending = None
        else:
            p.pending = None
            p.label = label

    def _switch(self, p: _P, state, label, t_since):
        dwell = t_since - p.since
        if self.learning:
            if dwell >= 0.5:
                self.b.samples[f"dwell:{p.state}"].append(dwell)
            self.b.trans[p.state][state] += 1
        else:
            self._check_route(p, p.state, state, t_since)
        p.state, p.label, p.since = state, label, t_since
        if state != "floor":
            p.entries[state] += 1

    def _end_track(self, p: _P):
        if not self.learning:
            return
        if p.last - p.since >= 0.5 and p.state is not None:
            self.b.samples[f"dwell:{p.state}"].append(p.last - p.since)
        if p.still_since is not None and p.state == "floor" and p.last - p.still_since >= 2.0:
            self.b.samples["still:floor"].append(p.last - p.still_since)
        if p.last - p.first >= 3.0:
            self.b.samples["stay"].append(p.last - p.first)
            self.b.people += 1
            for n in p.entries.values():
                self.b.counts["revisit"].append(n)

    def flush(self):
        """End of footage: close every open track (matters when learning)."""
        for tid in list(self.tracks):
            self._end_track(self.tracks.pop(tid))
        if self.learning and self._t0 is not None:
            self.b.seconds += max(self._t1 - self._t0, 0.0)
            self._t0 = None

    def build_profile(self) -> StoreProfile:
        if not self.learning:
            raise RuntimeError("this scanner already has a profile")
        self.flush()
        return self.b.build(self.frame_size, self.grid, self.scene)

    # ------------------------------------------------------------------ measurements
    def _velocity(self, p: _P, t):
        """(speed in body lengths/s, unit direction) over about the last 1.5 s, or None."""
        ref = next((s for s in p.path if s[0] >= t - 1.5), None)
        if ref is None or t - ref[0] < 0.6 or p.body <= 1:
            return None
        dx, dy = p.foot[0] - ref[1], p.foot[1] - ref[2]
        d = math.hypot(dx, dy)
        return d / p.body / (t - ref[0]), ((dx / d, dy / d) if d > 1e-6 else (0.0, 0.0))

    def _tortuosity(self, p: _P, t):
        pts = [s for s in p.path if s[0] >= t - self.cfg.pace_window_s]
        if len(pts) < 8 or pts[0][0] > t - 0.8 * self.cfg.pace_window_s:
            return None
        arr = np.array([(x, y) for _, x, y in pts])
        L = float(np.linalg.norm(np.diff(arr, axis=0), axis=1).sum()) / p.body
        if L < self.cfg.min_pace_path:
            return None
        return L / max(float(np.linalg.norm(arr[-1] - arr[0])) / p.body, 1.5), L

    def _clusters(self, still: list[_P]):
        """Single-link groups of people standing still close together: [(members, centroid)]."""
        if len(still) < 2:
            return []
        body = float(np.median([p.body for p in still]))
        r = self.cfg.cluster_radius * body
        parent = list(range(len(still)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(len(still)):
            for j in range(i + 1, len(still)):
                if math.dist(still[i].foot, still[j].foot) <= r:
                    parent[find(i)] = find(j)
        groups = defaultdict(list)
        for i, p in enumerate(still):
            groups[find(i)].append(p)
        return [(g, tuple(np.mean([m.foot for m in g], axis=0))) for g in groups.values() if len(g) >= 2]

    def _unusual(self, d: Dist, x: float) -> tuple[bool, float]:
        """
        Is x unusually large against this distribution? Two independent tests, either is enough:
          statistical  robust z-score beyond the threshold AND beyond 1.3x the 95th/99th percentile
          empirical    (only with plenty of normal data) beyond max_ratio x the largest value ever seen
        Returns (unusual, score 0-1).
        """
        z = d.z(x)
        if z >= self.cfg.z_thr and x >= 1.3 * max(d.q95, d.q99):
            return True, (z - self.cfg.z_thr) / 4 + 0.6
        if d.n >= self.cfg.emp_min_n and x >= self.cfg.max_ratio * d.mx:
            return True, min(0.6 + 0.1 * (x / d.mx - self.cfg.max_ratio), 1.0)
        return False, 0.0

    # ------------------------------------------------------------------ the sweep
    def _scan(self, t, ignore) -> list[Finding]:
        cfg = self.cfg
        present = [p for p in self.tracks.values() if p.last >= t - 0.6 and p.tid not in ignore and t - p.first >= 1.0]
        vel = {p.tid: self._velocity(p, t) for p in present}
        for p in present:                                          # how long each person has been standing still
            v = vel[p.tid]
            if v is None:
                continue
            if v[0] < cfg.still_speed:
                p.still_since = p.still_since if p.still_since is not None else t
            else:
                if self.learning and p.still_since is not None and p.state == "floor" and t - p.still_since >= 2.0:
                    self.b.samples["still:floor"].append(t - p.still_since)
                p.still_since = None
        occ = Counter()
        for p in present:
            occ[p.state if p.state != "floor" else f"floor:{self.areas.cell(*p.foot)}"] += 1
        clusters = [(g, c) for g, c in self._clusters([p for p in present if p.still_since is not None and t - p.still_since >= cfg.cluster_s
                                                       and self.areas.role(p.state) != "checkout"])]
        if self.learning:
            self._collect(t, present, vel, occ, clusters)
            return []
        return self._apply(t, self._candidates(t, present, vel, occ, clusters))

    def _collect(self, t, present, vel, occ, clusters):
        for p in present:
            v = vel[p.tid]
            if v is not None and v[0] >= 0.5:
                self.b.samples["speed"].append(v[0])
                c = self.areas.cell(*p.foot)
                f = self.b.flow[f"{c[0]},{c[1]}"]
                f[0] += 1
                f[1] += v[1][0]
                f[2] += v[1][1]
            tt = self._tortuosity(p, t)
            if tt is not None:
                self.b.samples["tort"].append(tt[0])
        for key, n in occ.items():
            self.b.counts["occ:" + ("floor" if key.startswith("floor:") else key)].append(n)
        self.b.counts["cluster"].append(max([len(g) for g, _ in clusters], default=1))

    def _candidates(self, t, present, vel, occ, clusters) -> dict:
        cfg, prof = self.cfg, self.prof
        cand: dict = {}

        def add(kind, scope, tid, area, score, text, evidence, pos):
            cand[(kind, tid if scope == "person" else area)] = (kind, scope, tid, area, float(min(max(score, 0.3), 1.0)), text, evidence, pos)

        zscore = lambda z: (z - cfg.z_thr) / 4 + 0.6
        for p in present:
            v = vel[p.tid]
            # 1. loitering: in a zone, judge the visit; in the open, judge how long they have been standing still
            if p.state == "floor":
                d, dwell = prof.dist("still:floor", cfg.min_support), (t - p.still_since) if p.still_since is not None else 0.0
            else:
                d, dwell = prof.dist(f"dwell:{p.state}", cfg.min_support), t - p.since
            odd, sc_ = self._unusual(d, dwell) if d else (False, 0.0)
            if odd and dwell >= cfg.min_dwell_s:
                add("loitering", "person", p.tid, p.label, sc_,
                    f"Has been {'standing still ' if p.state == 'floor' else ''}at {p.label} for {dwell:.0f} s; a typical "
                    f"{'stop' if p.state == 'floor' else 'visit'} is {d.q50:.0f} s and 95% of normal ones end within {d.q95:.0f} s",
                    {"value": dwell, "typical": d.q50, "q95": d.q95, "z": d.z(dwell), "n": d.n}, p.foot)
            # 2. long stay in the store (casing)
            sd_ = prof.dist("stay", cfg.min_support)
            stay = t - p.first
            odd, sc_ = self._unusual(sd_, stay) if sd_ else (False, 0.0)
            if odd and stay >= cfg.min_stay_s:
                add("long_stay", "person", p.tid, p.label, sc_,
                    f"In the store for {stay / 60:.1f} min; typical is {sd_.q50 / 60:.1f} min and 95% of visitors leave within {sd_.q95 / 60:.1f} min",
                    {"value": stay, "typical": sd_.q50, "q95": sd_.q95, "z": sd_.z(stay), "n": sd_.n}, p.foot)
            # 3. pacing: a lot of walking that goes nowhere
            tt, td = self._tortuosity(p, t), prof.dist("tort", cfg.min_support)
            if tt is not None and td and tt[0] >= cfg.min_tort and td.z(tt[0]) >= cfg.z_thr:
                add("pacing", "person", p.tid, p.label, zscore(td.z(tt[0])),
                    f"Walking back and forth: {tt[1]:.0f} body-lengths covered to get {tt[1] / tt[0]:.0f} anywhere; people normally walk fairly directly",
                    {"value": tt[0], "typical": td.q50, "z": td.z(tt[0]), "n": td.n}, p.foot)
            # 4. running
            spd = prof.dist("speed", cfg.min_support)
            if v is not None and spd and v[0] >= cfg.run_ratio * spd.q99 and spd.z(v[0]) >= cfg.run_z:
                add("running", "person", p.tid, p.label, zscore(spd.z(v[0])),
                    f"Moving at {v[0]:.1f} body-lengths/s; normal walking in this store is about {spd.q50:.1f}",
                    {"value": v[0], "typical": spd.q50, "q99": spd.q99, "z": spd.z(v[0]), "n": spd.n}, p.foot)
            # 5. against the usual flow of traffic
            c = self.areas.cell(*p.foot)
            fl = prof.flow.get(f"{c[0]},{c[1]}")
            against = False
            if fl and fl["n"] >= cfg.flow_min_n and fl["R"] >= cfg.flow_conc and v is not None and v[0] >= cfg.flow_speed:
                mx, my = fl["rx"] / max(fl["R"], 1e-6), fl["ry"] / max(fl["R"], 1e-6)
                against = v[1][0] * mx + v[1][1] * my < -0.5
            p.against_since = (p.against_since if p.against_since is not None else t) if against else None
            if against and t - p.against_since >= cfg.against_s:
                add("against_flow", "person", p.tid, p.label, 0.7,
                    f"Walking against the usual direction of traffic at {p.label} (traffic here goes one way {fl['R'] * 100:.0f}% consistently)",
                    {"consistency": fl["R"], "n": fl["n"]}, p.foot)
            # 6. an unusual route (noticed at the moment of the move, kept for a few seconds)
            if p.route is not None and t - p.route[0] <= 8.0:
                add("rare_route", "person", p.tid, p.label, p.route[3], p.route[1], p.route[2], p.foot)
            # 7. going back to the same zone again and again (casing)
            rc = prof.count("revisit")
            if rc:
                for zone, n in p.entries.items():
                    if n >= max(3, rc["max"] + 1 + self.margin):
                        add("revisiting", "person", p.tid, zone, 0.6 + 0.1 * (n - rc["max"]),
                            f"Has gone to {zone} {n} times; in normal footage nobody goes more than {rc['max']}",
                            {"value": n, "max_normal": rc["max"]}, p.foot)
            # 8. a person on the floor (needs no baseline)
            lying = p.lean is not None and p.lean >= cfg.down_lean and (v is None or v[0] < 0.5)
            p.lean_since = (p.lean_since if p.lean_since is not None else t) if lying else None
            if lying and t - p.lean_since >= cfg.down_s:
                add("person_down", "person", p.tid, p.label, 1.0,
                    f"Appears to be lying on the floor at {p.label} and has not moved for {t - p.lean_since:.0f} s",
                    {"seconds": t - p.lean_since}, p.foot)
        # 9. crowds and queues: more people in one place than the store has ever seen there
        for key, n in occ.items():
            named = not key.startswith("floor:")
            cd = prof.count("occ:" + (key if named else "floor"))
            role = self.areas.role(key) if named else "floor"
            if cd and n > cd["max"] + self.margin and n >= (cfg.min_crowd if not named else 3):
                members = [p for p in present if (p.state if p.state != "floor" else f"floor:{self.areas.cell(*p.foot)}") == key]
                pos = tuple(np.mean([m.foot for m in members], axis=0))
                label = key if named else "aisle " + self.areas.cell_name(*(int(v) for v in key[7:-1].split(",")))
                if role == "checkout":
                    add("queue_long", "zone", None, label, 0.5 + 0.1 * (n - cd["max"]),
                        f"{n} people at {label} at once; the longest queue seen in normal footage was {cd['max']}", {"count": n, "max_normal": cd["max"]}, pos)
                else:
                    add("crowd_hotspot", "zone", None, label, 0.5 + 0.1 * (n - cd["max"]),
                        f"{n} people at {label} at once; the most ever seen there in normal footage is {cd['max']}", {"count": n, "max_normal": cd["max"]}, pos)
        # 10. people standing together: a group that stands close and still for a while
        cl = prof.count("cluster")
        for g, centre in clusters:
            if cl and len(g) >= max(cfg.min_cluster, cl["max"] + 1 + self.margin):
                area = self.areas.state(*centre)[1]
                add("stationary_cluster", "zone", None, area, 0.5 + 0.1 * (len(g) - cl["max"]),
                    f"{len(g)} people standing close together at {area} for {t - min(m.still_since for m in g):.0f} s; the largest normal group is {cl['max']}",
                    {"count": len(g), "max_normal": cl["max"]}, centre)
        return cand

    def _check_route(self, p: _P, a, b, t):
        row = self.prof.transitions.get(a)
        total = sum(row.values()) if row else 0
        if total < self.cfg.route_min_n:
            return
        k = len(self.prof.transitions) + 1
        pr = (row.get(b, 0) + 0.5) / (total + 0.5 * k)
        if pr < self.cfg.route_p:
            p.route = (t, f"Went from {a} to {b}; only {100 * pr:.1f}% of normal movements out of {a} go there",
                       {"from": a, "to": b, "share": pr, "n": total}, min(0.95, 0.6 + 0.1 * (-math.log10(pr) - 2)))

    def _apply(self, t, cand) -> list[Finding]:
        new = []
        for key in list(self._streak):
            if key not in cand:
                self._streak[key] = 0
        for key, (kind, scope, tid, area, score, text, evidence, pos) in cand.items():
            self._streak[key] += 1
            f = self.open.get(key)
            if f is not None:
                f.t_last, f.score, f.text, f.evidence, f.pos, f.status = t, max(f.score, score), text, evidence, pos, "ongoing"
            elif self._streak[key] >= self.cfg.confirm_scans:
                self._n += 1
                f = Finding(f"SCAN-{self._n:03d}", kind, CATEGORY[kind], scope, tid, area, score, text, evidence, t, t, pos)
                self.open[key] = f
                self.history.append(f)
                new.append(f)
        for key in list(self.open):
            if key not in cand and t - self.open[key].t_last > self.cfg.grace_s:
                f = self.open.pop(key)
                f.status = "resolved"
                self.resolved.append(f)
        decay = math.exp(-self.cfg.scan_every_s / 6.0)
        for k in list(self.heat):
            self.heat[k] *= decay
            if self.heat[k] < 0.02:
                del self.heat[k]
        for f in self.open.values():
            c = self.areas.cell(*f.pos)
            self.heat[c] = max(self.heat[c], f.score)
        return new

    # ------------------------------------------------------------------ queries
    def open_for(self, track_id: int) -> list[Finding]:
        return [f for f in self.open.values() if f.track_id == track_id]

    def summary(self) -> dict:
        return dict(Counter(f.kind for f in self.history))
