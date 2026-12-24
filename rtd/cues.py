"""
Kinesic cues: turn a few seconds of one person's skeleton history into NAMED, TIMESTAMPED
behaviours a human can read, e.g.

    [7.3-9.1s] Right hand held an item, went into the pocket and came out with no visible item

Cue kinds
---------
item_concealed_{pocket,waist,hidden}  hand held an item, entered a concealment zone, item gone
hand_in_pocket / hand_at_waist / hand_hidden   hand in a concealment zone (item status as known)
item_retrieved      hand came out of a concealment zone holding an item
item_picked         hand picked up an item
scanning            repeated head turns ("looking around")
stood_still         almost motionless for a while
crouching           bent over / crouched
repeated_hand_to_body   hands went to pocket/waist several times in a short period

Important honesty notes
-----------------------
* A skeleton cannot see objects. Anything about *items* needs `held` flags from an object
  detector (rtd/objects.py). Without them, item status is reported as "unknown", and the
  system never claims a hand was "empty".
* "No visible item" means the detector saw none. Closed hands often hide small items, so
  this is evidence for a human to check, not proof.
* Zone thresholds (CueConfig) are sensible defaults for a front-ish camera angle; tune them
  on your own footage. All distances are in "torso lengths" so they scale with the person.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields

import numpy as np

from .features import (L_ANK, L_HIP, L_KNE, L_SHO, L_WRI, NOSE, R_ANK, R_HIP, R_KNE, R_SHO, R_WRI,
                       _angle, _dist, _fill_missing)

SEVERITY = {
    "item_concealed_pocket": 0.90, "item_concealed_waist": 0.90, "item_concealed_hidden": 0.85,
    "item_concealed_bag": 0.75,  # lower: putting things in your own bag is often legitimate
    "hand_in_pocket": 0.40, "hand_at_waist": 0.50, "hand_hidden": 0.40, "hand_in_bag": 0.35,
    "scanning": 0.50, "repeated_hand_to_body": 0.50, "crouching": 0.40, "stood_still": 0.30,
    "item_retrieved": 0.15, "item_picked": 0.10,
    "rapid_grabs": 0.35,
    # store-layout and group cues (rtd/zones.py, rtd/groups.py)
    "left_without_checkout": 0.85, "entered_restricted": 0.80, "lingering_watch": 0.35,
    "item_handoff_given": 0.30, "item_handoff_received": 0.35, "stood_close_to_other": 0.40,
    "unusual_for_store": 0.35,   # StoreScan: this person is doing something unusual for THIS store (rtd/storescan.py)
}
ZONE_NAME = {"pocket": "the pocket", "waist": "the waistband / inside the jacket", "hidden": "a spot out of camera view",
             "bag": "a bag"}

# Evidence families for risk_score. Hand-to-pocket/waist/bag/hidden visits and their
# "repeated" summary are ONE piece of evidence, not several independent ones: the repeated
# cue is derived from the very same visits. Standing still / lingering in a watch zone is
# context (ordinary browsing looks like that), never corroboration on its own. A hand-to-body
# story therefore needs an INDEPENDENT corroborator below (or a primary cue such as an item
# actually seen going in and not coming out) before it can cross the alert threshold.
HAND_TO_BODY_KINDS = {"hand_in_pocket", "hand_at_waist", "hand_hidden", "hand_in_bag", "repeated_hand_to_body"}
CONTEXT_KINDS = {"stood_still", "lingering_watch"}
CORROBORATOR_KINDS = {"scanning", "crouching", "rapid_grabs", "unusual_for_store",
                      "stood_close_to_other", "item_handoff_received", "item_handoff_given"}
WEAK_ONLY_CAP = 0.65        # hand-to-body + context alone can never reach the 0.75 alert bar
WEAK_HALF_LIFE_S = 45.0     # weak (hand/context) evidence fades if nothing new happens
PICK_SEQUENCE_WINDOW_S = 15.0   # picked an item up, then hand to pocket/waist within this long
PICK_SEQUENCE_SEVERITY = 0.50   # the corroborating weight of that sequence


@dataclass
class CueConfig:
    conf_thr: float = 0.3
    # zones, in torso lengths relative to mid-hip (y points down, shoulders at y = -1)
    pocket_lateral: float = 0.20   # |wrist.x - hip.x| below this => hand at the hip line
    pocket_min_y: float = -0.20    # ...and at/below the waist
    pocket_max_dist: float = 0.40
    waist_x: float = 0.38
    waist_y: tuple = (-0.50, 0.15)
    # timing (seconds)
    min_zone_s: float = 0.5
    gap_fill_s: float = 0.3
    item_window_s: float = 1.2     # how far before/after a zone visit we look for a held item
    min_item_s: float = 0.5
    held_thr: float = 0.5
    item_before_frac: float = 0.3  # share of frames before entry that must show an item
    item_after_frac: float = 0.4   # share of frames after exit that must show an item
    # bags (needs the object detector): ignore a hand that was already on the bag (strap/handle)
    max_bag_s: float = 6.0
    bag_lookback_s: float = 3.0   # if the hand was at the bag for >= bag_carry_frac of this long before, it's 'carrying'
    bag_carry_frac: float = 0.5
    # head scanning
    head_turn_amp: float = 0.15
    min_head_turns: int = 3
    head_turn_gap_s: float = 1.5
    # stillness / posture / repetition
    still_speed: float = 0.40      # torso lengths per second
    min_still_s: float = 1.5
    crouch_knee: float = 2.3       # radians (straight leg = pi)
    bend_lean: float = 0.50        # radians from vertical
    min_crouch_s: float = 0.8
    repeat_n: int = 3
    repeat_window_s: float = 8.0
    rapid_grab_n: int = 3          # this many pick-ups...
    rapid_grab_window_s: float = 8.0   # ...within this long counts as grabbing quickly

    @classmethod
    def from_json(cls, path) -> "CueConfig":
        """Load overrides from a JSON file; unspecified settings keep their defaults."""
        with open(path) as f:
            raw = json.load(f)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"Unknown cue settings {unknown}. Valid settings: {sorted(known)}")
        return cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass
class Cue:
    kind: str
    text: str
    t_start: float
    t_end: float
    severity: float
    side: str | None = None
    contribution: float | None = None  # drop in model score if this behaviour is removed
    ongoing: bool = False              # still happening at the end of the history (e.g. hand not out yet)
    others: tuple = ()                 # other people involved (hand-off partner, someone standing close)

    def line(self) -> str:
        s = f"[{self.t_start:.1f}-{self.t_end:.1f}s] {self.text}"
        if self.contribution is not None:
            s += f"  (model weight {self.contribution:+.2f})"
        return s

    def to_dict(self) -> dict:
        return {"kind": self.kind, "text": self.text, "t_start": round(self.t_start, 2),
                "t_end": round(self.t_end, 2), "severity": self.severity, "side": self.side,
                "model_weight": None if self.contribution is None else round(self.contribution, 3),
                "others": list(self.others)}


def _smooth(x, k=5):
    x = np.asarray(x, float)
    if len(x) < k:
        return x
    pad = np.pad(x, [(k // 2, k // 2)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    kern = np.ones(k) / k
    if x.ndim == 1:
        return np.convolve(pad, kern, mode="valid")
    return np.stack([np.convolve(pad[:, i], kern, mode="valid") for i in range(x.shape[1])], 1)


def _runs(mask, max_gap=0):
    """(start, end_inclusive) index runs of True, merging gaps of <= max_gap frames."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    runs, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - p - 1 > max_gap:
            runs.append((s, p))
            s = i
        p = i
    runs.append((s, p))
    return runs


def _ffill(x, limit):
    """Forward-fill NaNs for at most `limit` consecutive frames (a hand hidden inside a bag keeps its last answer)."""
    x, last, gap = np.array(x, float), np.nan, 0
    for i in range(len(x)):
        if np.isnan(x[i]):
            gap += 1
            if gap <= limit:
                x[i] = last
        else:
            last, gap = x[i], 0
    return x


def _despike(x, min_run):
    """
    Drop positive detections that are not sustained (a lone false positive must not be carried forward).
    Unknown (NaN) frames, such as a hand hidden inside a bag, are transparent: they neither break nor extend a run.
    """
    x = np.array(x, float)
    known = np.flatnonzero(~np.isnan(x))
    for s_, e_ in _runs(x[known] >= 0.5, 0):
        if e_ - s_ + 1 < min_run:
            x[known[s_:e_ + 1]] = 0.0
    return x


def _item_state(hs, lo, hi, thr, min_frac):
    """
    Was an item held in hs[lo:hi]? True/False, or None if the detector gave (almost) no answer.
    Uses the FRACTION of answered frames showing an item, because detectors flicker: a single
    stray detection must not turn an empty hand into a "holding" hand, or vice versa.
    """
    seg = hs[max(lo, 0):max(hi, 0)]
    known = seg[~np.isnan(seg)]
    if known.size < 2:
        return None
    positives = np.count_nonzero(known >= thr)
    if positives == 1 and known.size < 4:
        return None  # sparse, conflicting evidence cannot establish possession or disappearance
    return bool(positives / known.size >= min_frac)


def extract_cues(kpts, times, held=None, cfg: CueConfig | None = None, bag=None) -> list[Cue]:
    """
    kpts : (T,17,3) one person's keypoints (x, y, conf), oldest first
    times: (T,) seconds
    held : optional (T,2) per-wrist "holding an item" flags/probabilities (left, right);
           NaN = unknown (hand hidden / detector gave no answer). None = no detector at all.
    bag  : optional (T,2) per-wrist "hand is at a detected bag" flags, same conventions as `held`.
    """
    cfg = cfg or CueConfig()
    kpts, times = np.asarray(kpts, float), np.asarray(times, float)
    T = len(kpts)
    if T < 8:
        return []
    dt = float(np.median(np.diff(times)))
    if not np.isfinite(dt) or dt <= 0:
        dt = 0.1
    has_det = held is not None
    held = np.asarray(held, float) if has_det else np.full((T, 2), np.nan)

    xy, conf = kpts[..., :2], kpts[..., 2]
    valid = (conf >= cfg.conf_thr) & np.isfinite(xy).all(-1)
    sho_ok = valid[:, [L_SHO, R_SHO]].all(1)
    if sho_ok.mean() < 0.3 or valid[:, [L_HIP, R_HIP]].any(1).mean() < 0.3:
        return []
    xy = _fill_missing(xy, valid)
    mid_hip, mid_sho = xy[:, [L_HIP, R_HIP]].mean(1), xy[:, [L_SHO, R_SHO]].mean(1)
    torso = np.maximum(_smooth(_dist(mid_sho, mid_hip)), 1e-3)
    if np.median(torso) < 10:
        return []
    rel = (xy - mid_hip[:, None, :]) / torso[:, None, None]
    sho_c = (rel[:, L_SHO] + rel[:, R_SHO]) / 2
    sho_w = np.maximum(_dist(rel[:, L_SHO], rel[:, R_SHO]), 0.2)

    def dur(s, e):
        return float(times[e] - times[s] + dt)

    cues: list[Cue] = []
    visits: list[tuple[int, int]] = []
    nW = max(2, int(round(cfg.item_window_s / dt)))
    gap = max(1, int(round(cfg.gap_fill_s / dt)))

    for si, (side, wri, hip) in enumerate((("left", L_WRI, L_HIP), ("right", R_WRI, R_HIP))):
        w, h = rel[:, wri], rel[:, hip]
        hidden = ~valid[:, wri] & sho_ok
        pocket = ~hidden & (np.abs(w[:, 0] - h[:, 0]) < cfg.pocket_lateral) & (w[:, 1] > cfg.pocket_min_y) \
            & (_dist(w, h) < cfg.pocket_max_dist)
        waist = ~hidden & ~pocket & (np.abs(w[:, 0]) < cfg.waist_x) \
            & (w[:, 1] >= cfg.waist_y[0]) & (w[:, 1] <= cfg.waist_y[1])
        hs = held[:, si]
        S = side.capitalize()
        bagz = np.zeros(T, bool)
        if bag is not None:
            raw = np.nan_to_num(_ffill(_despike(np.asarray(bag, float)[:, si], max(3, int(round(0.3 / dt)))), nW), nan=0.0) >= 0.5
            nL = max(nW, int(round(cfg.bag_lookback_s / dt)))
            for bs, be in _runs(raw, gap):
                # a hand ALREADY on the bag (strap / handle / worn bag) is not "going into" it. Decide this per
                # bag contact, BEFORE it can merge with a pocket visit by the same hand and swallow it.
                if bs < nW or raw[max(0, bs - nL):bs].mean() >= cfg.bag_carry_frac or dur(bs, be) > cfg.max_bag_s:
                    continue
                bagz[bs:be + 1] = True

        for s, e in _runs(hidden | pocket | waist | bagz, gap):
            if dur(s, e) < cfg.min_zone_s:
                continue
            counts = {"bag": bagz[s:e + 1].sum(), "pocket": (pocket & ~bagz)[s:e + 1].sum(),
                      "waist": (waist & ~bagz)[s:e + 1].sum(), "hidden": (hidden & ~bagz)[s:e + 1].sum()}
            zone = max(counts, key=counts.get)
            visits.append((s, e))
            where = ZONE_NAME[zone]
            before = _item_state(hs, s - nW, s, cfg.held_thr, cfg.item_before_frac)
            ongoing = e >= T - 2
            # A wrist at the waist may still visibly hold the object.
            recent = max(s, T - max(2, round(0.4 / dt)))
            visible_now = ongoing and _item_state(hs, recent, T, cfg.held_thr, cfg.item_after_frac)
            after = None if ongoing else _item_state(hs, e + 1, e + 1 + nW, cfg.held_thr, cfg.item_after_frac)
            t0, t1 = float(times[s]), float(times[e])

            if before and after is False:
                cues.append(Cue(f"item_concealed_{zone}", f"{S} hand held an item, went into {where} and came out "
                                f"with no visible item", t0, t1, SEVERITY[f"item_concealed_{zone}"], side))
            elif before and ongoing and not visible_now:
                cues.append(Cue(f"item_concealed_{zone}", f"{S} hand held an item, went into {where} and has not come "
                                f"out; item status is uncertain", t0, t1, SEVERITY[f"item_concealed_{zone}"] - 0.2, side,
                                ongoing=True))
            elif after and not before and before is not None:
                cues.append(Cue("item_retrieved", f"{S} hand took an item out of {where}", t0, t1,
                                SEVERITY["item_retrieved"], side))
            else:
                kind = {"pocket": "hand_in_pocket", "waist": "hand_at_waist", "hidden": "hand_hidden", "bag": "hand_in_bag"}[zone]
                if before is False and (after is False or ongoing):
                    note, sev = (" (no item visible before or after)" if after is False else " (no item visible before going in)"), 0.15
                elif before and (after or visible_now):
                    note, sev = " (item remains visible)", 0.15
                else:
                    note, sev = " (item status unknown)", SEVERITY[kind]
                what = {"pocket": "in the pocket", "waist": "at the waistband / inside the jacket", "hidden": "out of camera view",
                        "bag": "in a bag"}[zone]
                cues.append(Cue(kind, f"{S} hand {what} for {dur(s, e):.1f}s{note}", t0, t1, sev, side))

        if has_det:  # item pick-ups
            required = max(2, int(np.ceil(cfg.min_item_s / dt - 1e-6)))
            for s, e in _runs(np.nan_to_num(hs, nan=0.0) >= cfg.held_thr, gap):
                if dur(s, e) >= cfg.min_item_s and np.count_nonzero(hs[s:e + 1] >= cfg.held_thr) >= required:
                    cues.append(Cue("item_picked", f"{S} hand picked up an item", float(times[s]), float(times[e]),
                                    SEVERITY["item_picked"], side))

    # repeated hand-to-body movements
    visits.sort()
    for i in range(len(visits) - cfg.repeat_n + 1):
        s, e = visits[i][0], visits[i + cfg.repeat_n - 1][1]
        if times[visits[i + cfg.repeat_n - 1][0]] - times[s] <= cfg.repeat_window_s:
            cues.append(Cue("repeated_hand_to_body", f"Hands went to the pocket/waist {cfg.repeat_n} or more times in "
                            f"{dur(s, e):.0f}s", float(times[s]), float(times[e]), SEVERITY["repeated_hand_to_body"]))
            break

    # grabbing several items quickly (sweeping a shelf)
    picks = sorted(c.t_start for c in cues if c.kind == "item_picked")
    for i in range(len(picks) - cfg.rapid_grab_n + 1):
        if picks[i + cfg.rapid_grab_n - 1] - picks[i] <= cfg.rapid_grab_window_s:
            j = i + cfg.rapid_grab_n
            while j < len(picks) and picks[j] - picks[i] <= cfg.rapid_grab_window_s:
                j += 1
            cues.append(Cue("rapid_grabs", f"Picked up {j - i} items within {picks[j - 1] - picks[i]:.0f}s",
                            picks[i], picks[j - 1], SEVERITY["rapid_grabs"]))
            break

    # head scanning: repeated left/right head turns
    off = _smooth((rel[:, NOSE, 0] - sho_c[:, 0]) / sho_w, 3)
    state, cur, flips = np.zeros(T, int), 0, []
    for i, x in enumerate(off):
        new = 1 if x > cfg.head_turn_amp else -1 if x < -cfg.head_turn_amp else cur
        if cur != 0 and new != cur:
            flips.append(i)
        cur, state[i] = new, new
    cluster: list[int] = []
    for i in flips + [None]:
        if cluster and (i is None or times[i] - times[cluster[-1]] > cfg.head_turn_gap_s):
            if len(cluster) >= cfg.min_head_turns:
                cues.append(Cue("scanning", f"Looked around {len(cluster)} times in "
                                f"{times[cluster[-1]] - times[cluster[0]]:.1f}s", float(times[cluster[0]]),
                                float(times[cluster[-1]]), SEVERITY["scanning"]))
            cluster = []
        if i is not None:
            cluster.append(i)

    # stillness
    root = _smooth(mid_hip / torso[:, None], 5)
    k = max(2, int(round(0.5 / dt)))
    speed = np.zeros(T)
    speed[k:] = np.linalg.norm(root[k:] - root[:-k], axis=1) / (k * dt)
    speed[:k] = speed[k] if T > k else 0
    for s, e in _runs(speed < cfg.still_speed, gap):
        if dur(s, e) >= cfg.min_still_s:
            cues.append(Cue("stood_still", f"Stood almost still for {dur(s, e):.1f}s", float(times[s]), float(times[e]),
                            SEVERITY["stood_still"]))

    # crouching / bending
    legs_ok = valid[:, [L_KNE, R_KNE, L_ANK, R_ANK]].all(1)
    knee = (_angle(rel[:, L_HIP], rel[:, L_KNE], rel[:, L_ANK]) + _angle(rel[:, R_HIP], rel[:, R_KNE], rel[:, R_ANK])) / 2
    lean = np.abs(np.arctan2(sho_c[:, 0], -sho_c[:, 1]))
    for s, e in _runs((legs_ok & (knee < cfg.crouch_knee)) | (lean > cfg.bend_lean), gap):
        if dur(s, e) >= cfg.min_crouch_s:
            cues.append(Cue("crouching", f"Crouched / bent over for {dur(s, e):.1f}s", float(times[s]), float(times[e]),
                            SEVERITY["crouching"]))

    return sorted(cues, key=lambda c: (c.t_start, -c.severity))


def _picked_then_hand_to_body(cues: list[Cue]) -> bool:
    """
    The shelf-interaction sequence: an item was seen picked up, then (within the window) a hand
    went to the pocket/waist/bag with the item's fate unknown. That sequence corroborates the
    hand-to-body cue in a way repeated pocket visits alone do not. If the item was actually
    seen going in and not coming out, item_concealed_* already says so more strongly.
    """
    if any(c.kind.startswith("item_concealed") for c in cues):
        return False
    picks = [c for c in cues if c.kind == "item_picked"]
    hands = [c for c in cues if c.kind in HAND_TO_BODY_KINDS and c.kind != "repeated_hand_to_body"
             and c.severity >= 0.3]
    return any(p.side == h.side and p.t_start <= h.t_start and p.t_end >= h.t_start - PICK_SEQUENCE_WINDOW_S
               and p.t_start < h.t_end for p in picks for h in hands)


def corroborators(cues: list[Cue]) -> list[str]:
    """Human-readable independent evidence backing a hand-to-body story (for alert text)."""
    labels = {"scanning": "looking around repeatedly", "crouching": "crouching / bending over",
              "rapid_grabs": "picking up several items quickly",
              "unusual_for_store": "unusual for this store (StoreScan)",
              "stood_close_to_other": "another person standing close beside them",
              "item_handoff_received": "receiving an item from another person",
              "item_handoff_given": "handing an item to another person"}
    out = [labels[c.kind] for c in cues if c.kind in CORROBORATOR_KINDS]
    if _picked_then_hand_to_body(cues):
        out.append("an item picked up shortly before the hand went to the pocket/waist")
    return sorted(set(out))


def risk_score(cues: list[Cue], now: float | None = None) -> float:
    """
    Combine cues into 0-1 risk, counting each piece of evidence once.

    Noisy-OR over evidence FAMILIES, not raw cue kinds:
      * hand-to-body visits + their "repeated" summary = one family, strongest member only
        (they are the same hand movements described twice);
      * stood-still / lingering = context, strongest member only, and it can amplify a
        corroborated story but never corroborate one by itself;
      * every other kind (concealment, scanning, crouching, zone/group/StoreScan cues)
        counts once at its strongest severity.
    Hand-to-body + context with NO independent corroborator (see CORROBORATOR_KINDS, the
    pick-then-pocket sequence, or a primary cue of severity >= 0.7) is capped at
    WEAK_ONLY_CAP, below the alert threshold: hands in coat pockets while browsing is
    ordinary behaviour, however often it repeats. Weak evidence also decays with age
    (half-life WEAK_HALF_LIFE_S) when `now` is given, so old pocket visits cannot keep
    risk saturated after the person has moved on.
    """
    def effective(c: Cue) -> float:
        if now is None or c.kind not in HAND_TO_BODY_KINDS | CONTEXT_KINDS:
            return c.severity
        age = max(0.0, now - c.t_end)
        return c.severity * 0.5 ** (age / WEAK_HALF_LIFE_S)

    hand = max((effective(c) for c in cues if c.kind in HAND_TO_BODY_KINDS), default=0.0)
    context = max((effective(c) for c in cues if c.kind in CONTEXT_KINDS), default=0.0)
    others: dict[str, float] = {}
    for c in cues:
        if c.kind in HAND_TO_BODY_KINDS | CONTEXT_KINDS or c.kind in ("item_picked", "item_retrieved"):
            continue
        others[c.kind] = max(others.get(c.kind, 0.0), c.severity)

    sequence = _picked_then_hand_to_body(cues)
    corroborated = (sequence or any(k in CORROBORATOR_KINDS for k in others)
                    or any(s >= 0.7 for s in others.values()))
    parts = list(others.values())
    if sequence:
        parts.append(PICK_SEQUENCE_SEVERITY)
    if hand > 0:
        parts.append(hand)
    if context > 0 and (corroborated or hand == 0):
        parts.append(context)
    p = 1.0
    for s in parts:
        p *= 1.0 - min(max(s, 0.0), 1.0)
    risk = 1.0 - p
    if hand > 0 and not corroborated:
        risk = min(risk, WEAK_ONLY_CAP)
    return risk


def explain(cues: list[Cue]) -> tuple[str, list[str]]:
    """(headline, bullet lines) for the cues worth showing a human reviewer."""
    story = [c for c in cues if c.severity >= 0.3]
    if any(c.kind.startswith("item_concealed") for c in cues):
        story += [c for c in cues if c.kind == "item_picked" and not any(r.kind == "rapid_grabs" for r in cues)]
    story.sort(key=lambda c: c.t_start)
    if not story:
        return "", []
    lines = [c.line() for c in story]
    if any(c.kind in HAND_TO_BODY_KINDS for c in cues):
        backed = corroborators(cues)
        if backed:   # say what lifted this above "hands in pockets", so the reviewer can judge it
            lines.append("Corroborated by: " + "; ".join(backed) + ".")
    return max(story, key=lambda c: c.severity).text, lines


if __name__ == "__main__":  # python -m rtd.cues > cue_config.json   (edit, then pass --cue-config)
    print(CueConfig().to_json())
