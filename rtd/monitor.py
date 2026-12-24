"""
Streaming alert logic with EXPLANATIONS.

Two independent detectors can raise an alert for a tracked person:

  * model : a trained classifier scores a sliding window of pose features. The score is
            smoothed and must stay high for several checks in a row.
  * rules : named kinesic cues (rtd/cues.py: hand-to-pocket, item went in and nothing came out,
            looking around, ...) are combined into a risk score. Needs NO training data.

Every alert carries the cues seen in the last few seconds as plain-English lines. For model
alerts each cue also gets a "model weight": how much the model's score drops if that behaviour is
edited out of the window (a model-agnostic ablation). Alerts are for a HUMAN reviewer, never for
automatic action. A per-person cooldown prevents spam.
"""
from __future__ import annotations

from uuid import uuid4
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .assess import assess, priority_of
from .cues import CONTEXT_KINDS, HAND_TO_BODY_KINDS, Cue, CueConfig, explain, extract_cues, risk_score
from .features import L_HIP, L_SHO, R_HIP, R_SHO, window_features
from .groups import GroupConfig, group_cues
from .zones import Scene, ZoneTracker

def _family(kind: str) -> str:
    """One story, not several emergencies: concealment variants, hand-to-body visits (and their
    'repeated' summary), and stillness/lingering context each count as a single family."""
    if kind.startswith("item_concealed"):
        return "item_concealed"
    if kind in HAND_TO_BODY_KINDS:
        return "hand_to_body"
    if kind in CONTEXT_KINDS:
        return "context"
    return kind


NO_CUE_HEADLINE = "Unusual movement pattern flagged by the model (no specific named behaviour identified)"


@dataclass
class Detection:
    track_id: int
    box: tuple[float, float, float, float]        # x1,y1,x2,y2 pixels
    kpts: np.ndarray                               # (17,3) x,y,conf
    held: tuple[float, float] | None = None        # (left, right) item-in-hand flags; NaN unknown; None = no detector
    bag: tuple[float, float] | None = None         # (left, right) hand-at-a-bag flags, same conventions


@dataclass
class Alert:
    track_id: int
    time_s: float
    score: float | None                            # smoothed model score (None in rules-only mode)
    box: tuple[float, float, float, float]
    source: str = "model"                          # model | rules | model+rules
    risk: float = 0.0                              # 0-1 combined cue risk
    cues: list[Cue] = field(default_factory=list)
    headline: str = ""
    explanation: list[str] = field(default_factory=list)
    is_update: bool = False                        # follow-up to an earlier alert on the same person
    confidence: str = ""                           # high / medium / low: how much independent evidence backs it
    considerations: list[str] = field(default_factory=list)  # innocent explanations for the reviewer to rule out
    priority: str = ""                             # P1 look now (leaving with an item) / P2 review soon / P3 for information
    incident_id: str = ""                          # alert, update and escalation about one story share an id
    related: list[int] = field(default_factory=list)   # other people involved (hand-off partner, someone beside them)
    where: list[str] = field(default_factory=list)     # zone names the person is in right now
    summary: str = ""                              # one line for lists and notifications
    visibility: float = 1.0                        # share of the last few seconds the body was clearly in view


class _Track:
    def __init__(self, hist_len: int, scene: Scene | None = None):
        self.t, self.frames, self.kpts, self.held, self.bag = (deque(maxlen=hist_len) for _ in range(5))
        self.since_eval = 0
        self.ema: float | None = None
        self.consec = 0
        self.last_alert = -1e9
        self.last_seen = 0.0
        self.box: tuple = (0, 0, 0, 0)
        self.pending: tuple[float, str | None] | None = None  # start time of an alerted concealment that had not finished yet
        self.zone = ZoneTracker(scene) if scene is not None else None
        self.group_events: list[Cue] = []  # hand-offs / companions, kept for a while as part of the story
        self.alerted_kinds: set[str] = set()  # serious behaviours already reported (so escalations only report NEW ones)
        self.alerted_families: set[str] = set()  # evidence families in the last alert (same story must not re-alert)
        self.last_alert_risk = 0.0
        self.incident = ""  # id of this person's current incident

    def break_history(self):
        """Keep zone history and cooldown, but never infer movement through a long gap."""
        for samples in (self.frames, self.t, self.kpts, self.held, self.bag):
            samples.clear()
        self.since_eval = self.consec = 0
        self.pending = self.ema = None
        self.group_events.clear()

    def push(self, frame_idx, t, kpts, held, bag=None):
        self.frames.append(frame_idx)
        self.t.append(t)
        self.kpts.append(kpts)
        self.held.append(np.full(2, np.nan) if held is None else np.asarray(held, float))
        self.bag.append(np.full(2, np.nan) if bag is None else np.asarray(bag, float))


class TheftMonitor:
    def __init__(
        self,
        scorer: Callable[[np.ndarray], np.ndarray] | None = None,
        fps: float = 10.0,
        win: int = 32,
        threshold: float = 0.5,
        eval_every: int = 4,
        ema_alpha: float = 0.5,
        min_consecutive: int = 3,
        cooldown_s: float = 30.0,
        same_story_s: float = 60.0,   # after an alert, the same evidence families alone don't re-alert for this long
        stale_s: float = 5.0,
        max_span_ratio: float = 1.5,
        use_rules: bool = False,
        rule_threshold: float = 0.75,
        hist_s: float = 10.0,
        min_hist_s: float = 2.5,
        cue_cfg: CueConfig | None = None,
        attribute: bool = True,
        flag_features: bool = True,
        track_cues: bool = True,
        scene: Scene | None = None,
        groups: bool = True,
        group_cfg: GroupConfig | None = None,
        group_ttl_s: float = 30.0,
        group_every_s: float = 0.4,
        scanner=None,
        reset_gap_s: float | None = None,
        early_check: bool = False,
    ):
        self.scorer, self.win, self.threshold, self.fps = scorer, win, threshold, fps
        self.eval_every, self.ema_alpha = eval_every, ema_alpha
        self.min_consecutive, self.cooldown_s = min_consecutive, cooldown_s
        self.same_story_s = same_story_s
        if early_check and (scorer is not None or not use_rules):
            raise ValueError("early_check requires rules-only scoring")
        self.early_check = early_check
        self.reset_gap_s = reset_gap_s
        self.stale_s, self.max_span_ratio = stale_s, max_span_ratio
        self.use_rules, self.rule_threshold = use_rules, rule_threshold
        self.hist_len = max(win, int(hist_s * fps))
        self.min_hist = max(8, int(min_hist_s * fps))
        self.cue_cfg, self.attribute = cue_cfg, attribute
        self.track_cues = track_cues  # False: skip cue extraction unless an alert needs it (faster batch evaluation)
        self.flag_features = flag_features  # False: model was trained pose-only, so don't feed it item/bag flags
        self.scene, self.groups, self.group_cfg, self.group_ttl_s = scene, groups, group_cfg, group_ttl_s
        self._run_id = uuid4().hex[:16]
        self._incident_n = 0
        self.scanner = scanner            # optional StoreScan (rtd/storescan.py): the store-wide anomaly radar
        self.new_findings: list = []      # StoreScan findings that opened during the latest update
        self._last_group, self.group_every_s = -1e9, group_every_s   # cross-person cues last seconds: no need to recompute every frame
        self.staff_ids: set[int] = set()  # people treated as staff (alerts muted); see zones role 'staff_area'
        self.tracks: dict[int, _Track] = {}
        self.current_cues: dict[int, list[Cue]] = {}  # latest cues per track (for on-screen display)
        if scorer is None and not use_rules:
            raise ValueError("Need a scorer (model mode), use_rules=True (rules mode), or both.")

    # ------------------------------------------------------------------ main entry
    def update(self, frame_idx: int, t_sec: float, detections: list[Detection]):
        """Feed one processed frame. Returns (alerts, {track_id: smoothed_model_score_or_risk})."""
        evals: list[tuple[int, _Track]] = []
        for det in detections:
            tr = self.tracks.setdefault(det.track_id, _Track(self.hist_len, self.scene))
            if self.reset_gap_s is not None and tr.t and t_sec - tr.last_seen > self.reset_gap_s:
                tr.break_history()
                self.current_cues.pop(det.track_id, None)
            # Extra check when enough samples first arrive. Keep the normal cadence intact.
            first_ready = self.early_check and len(tr.kpts) == self.min_hist - 1
            tr.push(frame_idx, t_sec, det.kpts, det.held, det.bag)
            tr.last_seen, tr.box = t_sec, det.box
            if tr.zone is not None:  # store-layout events need every frame, not just every check
                item_now = det.held is not None and float(np.nan_to_num(np.asarray(det.held, float), nan=0.0).max()) >= 0.5
                tr.zone.update(t_sec, ((det.box[0] + det.box[2]) / 2, det.box[3]), item_now)
            tr.since_eval += 1
            if tr.since_eval >= self.eval_every or first_ready:
                if tr.since_eval >= self.eval_every:
                    tr.since_eval = 0
                evals.append((det.track_id, tr))

        self.evaluated_ids = {tid for tid, _ in evals}
        self.new_findings = self.scanner.update(frame_idx, t_sec, detections, ignore=self.staff_ids) if self.scanner is not None else []

        # --- model scoring (batched across people) ---
        due: list[tuple[_Track, np.ndarray]] = []
        if self.scorer is not None:
            for _, tr in evals:
                if len(tr.kpts) < self.win:
                    continue
                if tr.frames[-1] - tr.frames[-self.win] + 1 > self.win * self.max_span_ratio:
                    continue  # too many tracking gaps
                extra = (np.concatenate([np.stack(list(tr.held)[-self.win:]), np.stack(list(tr.bag)[-self.win:])], axis=1)
                         if self.flag_features else None)
                feats = window_features(np.stack(list(tr.kpts)[-self.win:]), extra=extra)
                if feats is not None:
                    due.append((tr, feats))
        p_now: dict[int, tuple[float, np.ndarray]] = {}
        if due:
            probs = np.asarray(self.scorer(np.stack([f for _, f in due])), dtype=float)
            for (tr, feats), p in zip(due, probs):
                tr.ema = p if tr.ema is None else self.ema_alpha * p + (1 - self.ema_alpha) * tr.ema
                tr.consec = tr.consec + 1 if tr.ema >= self.threshold else 0
                p_now[id(tr)] = (float(p), feats)

        # --- each person's own cues (pose + objects), then cues BETWEEN people ---
        pose: dict[int, list[Cue]] = {}
        for tid, tr in evals:
            cues: list[Cue] = []
            model_fire = self.scorer is not None and tr.consec >= self.min_consecutive
            need_cues = self.track_cues or self.use_rules or model_fire or tr.pending is not None or tr.zone is not None
            if need_cues and len(tr.kpts) >= self.min_hist:
                held = np.stack(list(tr.held)) if self._has_detector(tr.held) else None
                bag = np.stack(list(tr.bag)) if self._has_detector(tr.bag) else None
                cues = extract_cues(np.stack(list(tr.kpts)), np.asarray(tr.t), held, self.cue_cfg, bag)
            if tr.zone is not None:
                hid = [c.t_end for c in cues if c.kind.startswith("item_concealed")]
                if hid:
                    tr.zone.note_concealment(max(hid))
            pose[tid] = cues
        if self.groups and evals and len(self.tracks) > 1 and t_sec - self._last_group >= self.group_every_s:
            self._last_group = t_sec
            for gtid, extra in group_cues(self.tracks, {**self.current_cues, **pose}, t_sec, self.group_cfg).items():
                gtr = self.tracks[gtid]
                for c in extra:
                    if c.others and all(o in self.staff_ids for o in c.others):
                        continue   # staff nearby are not an accomplice
                    if not any(e.kind == c.kind and abs(e.t_start - c.t_start) < 1.0 for e in gtr.group_events):
                        gtr.group_events.append(c)

        # --- risk and alert decision ---
        alerts: list[Alert] = []
        for tid, tr in evals:
            tr.group_events = [c for c in tr.group_events if t_sec - c.t_end <= self.group_ttl_s]
            cues = pose[tid] + (tr.zone.current_events(t_sec) if tr.zone is not None else []) + list(tr.group_events)
            if self.scanner is not None:   # StoreScan's second opinion: is this person doing something unusual for THIS store?
                cues += [Cue("unusual_for_store", f"Unusual for this store: {f.text}", f.t_start, f.t_last, 0.30 + 0.2 * f.score)
                         for f in self.scanner.open_for(tid) if f.category == "security"]
            cues.sort(key=lambda c: (c.t_start, -c.severity))
            self.current_cues[tid] = cues
            if tr.zone is not None and tr.zone.staff:  # staff restocking looks like shoplifting to a pose model
                self.staff_ids.add(tid)
                continue
            risk = risk_score(cues, now=t_sec)
            model_fire = self.scorer is not None and tr.consec >= self.min_consecutive
            rule_fire = self.use_rules and len(tr.kpts) >= self.min_hist and risk >= self.rule_threshold
            detector_on = self._has_detector(tr.held)
            if tr.pending is not None:  # an earlier alert said "has not come out yet": report how it ended
                done = [c for c in cues if c.kind.startswith("item_concealed") and not c.ongoing
                        and c.side == tr.pending[1] and abs(c.t_start - tr.pending[0]) < 1.0]
                if done:
                    headline, lines = explain(cues)
                    alerts.append(self._make_alert(tid, tr, t_sec, cues, risk, "update", headline, lines,
                                                   is_update=True, detector_on=detector_on, model_fire=model_fire))
                    tr.pending = None
                    tr.alerted_kinds |= {_family(c.kind) for c in done}   # reported: an escalation must not repeat it
                elif t_sec - tr.last_alert > 20:
                    tr.pending = None
            if t_sec - tr.last_alert < self.cooldown_s:  # in cooldown: only a NEW serious event breaks through
                new = [c for c in cues if c.severity >= 0.8 and _family(c.kind) not in tr.alerted_kinds and c.t_end > tr.last_alert]
                if new:
                    _, lines = explain(cues)
                    alerts.append(self._make_alert(tid, tr, t_sec, cues, risk, "escalation", new[0].text, lines,
                                                   is_update=True, detector_on=detector_on, model_fire=model_fire))
                    tr.alerted_kinds |= {_family(c.kind) for c in new}
                continue
            if not (model_fire or rule_fire):
                continue
            if not model_fire and tr.alerted_families and t_sec - tr.last_alert < self.same_story_s:
                # Same story, nothing new: repeated identical pocket visits must not re-alert
                # every cooldown. A new evidence family, or materially higher risk, breaks through.
                families = {_family(c.kind) for c in cues if c.severity >= 0.3}
                if families <= tr.alerted_families and risk <= tr.last_alert_risk + 0.05:
                    continue
            if model_fire and id(tr) in p_now and self.attribute and cues:
                self._attribute(tr, p_now[id(tr)], cues)
            headline, lines = explain(cues)
            alerts.append(self._make_alert(
                tid, tr, t_sec, cues, risk,
                "model+rules" if model_fire and rule_fire else "model" if model_fire else "rules",
                headline or NO_CUE_HEADLINE, lines, is_update=False, detector_on=detector_on, model_fire=model_fire))
            tr.last_alert, tr.consec = t_sec, 0
            tr.alerted_kinds = {_family(c.kind) for c in cues if c.severity >= 0.7}
            tr.alerted_families = {_family(c.kind) for c in cues if c.severity >= 0.3}
            tr.last_alert_risk = risk
            pend = [(c.t_start, c.side) for c in cues if c.kind.startswith("item_concealed") and c.ongoing]
            tr.pending = pend[0] if pend else None

        for tid in [k for k, v in self.tracks.items() if t_sec - v.last_seen > self.stale_s]:
            del self.tracks[tid]
            self.current_cues.pop(tid, None)
        shown = {tid: (tr.ema if tr.ema is not None else risk_score(self.current_cues.get(tid, []), now=t_sec))
                 for tid, tr in self.tracks.items() if tr.ema is not None or tid in self.current_cues}
        return alerts, shown

    # ------------------------------------------------------------------ helpers
    def _visibility(self, tr: _Track, seconds: float = 3.0) -> float:
        """Share of the last few seconds in which the torso (both shoulders, a hip) was clearly in view."""
        k = np.stack(list(tr.kpts)[-max(int(seconds * self.fps), 4):])
        ok = (k[:, [L_SHO, R_SHO], 2] >= 0.3).all(1) & (k[:, [L_HIP, R_HIP], 2] >= 0.3).any(1)
        return float(ok.mean())

    def _make_alert(self, tid, tr, t_sec, cues, risk, source, headline, lines, *, is_update, detector_on, model_fire) -> Alert:
        """The one place alerts are built, so alert / update / escalation always carry the same quality fields."""
        vis = self._visibility(tr)
        conf, notes = assess(cues, detector_on, model_fire, vis)
        where = sorted(tr.zone.inside) if tr.zone is not None else []
        roles = [tr.zone.scene_role(n) for n in where] if tr.zone is not None else []
        hid = any(c.kind.startswith("item_concealed") for c in cues)
        shown = [c for c in cues if c.severity >= 0.3 or (hid and c.kind == "item_picked")]
        if not is_update or not tr.incident:
            self._incident_n += 1
            tr.incident = f"INC-{self._run_id}-{self._incident_n:03d}"
        at = [w for w in where if w not in headline]   # don't repeat a zone the headline already names
        summary = f"Person #{tid}: {headline}" + (f" (at {', '.join(at)})" if at else "")
        return Alert(tid, t_sec, None if tr.ema is None else float(tr.ema), tr.box, source, risk, shown, headline, lines,
                     is_update=is_update, confidence=conf, considerations=notes, priority=priority_of([c for c in shown if c.severity >= 0.3], conf, roles),
                     incident_id=tr.incident, related=sorted({o for c in shown for o in c.others}), where=where,
                     summary=summary, visibility=vis)

    @staticmethod
    def _has_detector(flags) -> bool:
        """True if the object detector ever answered for this person (otherwise status is 'unknown')."""
        return not np.all(np.isnan(np.stack(list(flags))))

    def _attribute(self, tr: _Track, p_feats: tuple[float, np.ndarray], cues: list[Cue]):
        """Model weight per cue = score drop when that behaviour is edited out of the window."""
        p_full, feats = p_feats
        times = np.asarray(list(tr.t)[-self.win:])
        targets, variants = [], []
        for c in [c for c in cues if c.severity >= 0.3][:6]:
            sel = np.flatnonzero((times >= c.t_start - 1e-6) & (times <= c.t_end + 1e-6))
            if sel.size == 0:
                continue
            lo, hi = sel[0], sel[-1]
            a = feats[lo - 1] if lo > 0 else None
            b = feats[hi + 1] if hi + 1 < len(feats) else None
            if a is None and b is None:
                continue  # behaviour fills the entire window: nothing to compare against
            a, b = (b if a is None else a), (a if b is None else b)
            f = feats.copy()
            for j, i in enumerate(sel):  # replace with a straight line between the neighbours
                f[i] = a + (b - a) * (j + 1) / (len(sel) + 1)
            targets.append(c)
            variants.append(f)
        if variants:
            for c, p in zip(targets, np.asarray(self.scorer(np.stack(variants)), dtype=float)):
                c.contribution = p_full - float(p)
