"""
Group behaviour: cues that only exist BETWEEN people.

  item_handoff_given / _received   one person's hand stops holding an item at the moment another person's
                                   hand (wrist within reach) starts holding one
  stood_close_to_other             someone stood right beside a person while they concealed an item
                                   ("possible shielding")

Both are weak on their own (families hand each other products all day, companions stand together), so they
carry low severity. Their value is the story: "Received an item from #3, then put it in the pocket, with #3
standing right next to them". They are never an alert by themselves.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .cues import SEVERITY, Cue
from .features import L_HIP, L_SHO, L_WRI, R_HIP, R_SHO, R_WRI


@dataclass
class GroupConfig:
    window_s: float = 8.0         # how far back to look for a hand-off
    side_s: float = 0.4           # item state is judged on this long before / after the moment
    handoff_dist: float = 1.2     # wrists within this many torso lengths
    close_dist: float = 2.0       # "right next to": hip centres within this many torso lengths
    close_min_frac: float = 0.5   # share of the concealment during which the other person was close
    still_max: float = 1.0        # ...and the other person moved less than this many torso lengths (standing, not walking past)
    min_common_frames: int = 12


def _aligned(ta, tb, n):
    """Frames both people were seen in (last n): arrays of keypoints and item flags for each."""
    ia = {f: i for i, f in enumerate(ta.frames)}
    ib = {f: i for i, f in enumerate(tb.frames)}
    common = sorted(set(ia) & set(ib))[-n:]
    if not common:
        return None
    ka, kb, ha, hb, tt = list(ta.kpts), list(tb.kpts), list(ta.held), list(tb.held), list(ta.t)
    sel = lambda lst, idx, m: np.stack([lst[idx[f]] for f in common]) if m else None
    return (sel(ka, ia, 1), sel(kb, ib, 1), sel(ha, ia, 1), sel(hb, ib, 1),
            np.array([tt[ia[f]] for f in common], float))


def _window_states(h, half, thr=0.5, min_frac=0.5):
    """
    For every moment tau, was an item held in the `half` frames BEFORE it and in the `half` frames AFTER it?
    Returns (taus, before, after) with 1 = yes, 0 = no, -1 = unknown. Uses cumulative sums, so it costs one pass
    instead of one numpy call per moment (the naive version made crowds run at real-time speed on a laptop).
    """
    h = np.asarray(h, float)
    known = ~np.isnan(h)
    pos = known & (np.nan_to_num(h) >= thr)
    ck, cp = np.r_[0, np.cumsum(known)], np.r_[0, np.cumsum(pos)]
    taus = np.arange(half, len(h) - half)

    def state(lo, hi):
        kn, ps = ck[hi] - ck[lo], cp[hi] - cp[lo]
        out = np.full(len(lo), -1)
        ok = kn >= 2
        out[ok] = (ps[ok] / kn[ok] >= min_frac).astype(int)
        return out

    return taus, state(taus - half, taus), state(taus, taus + half)


def _torso(k):
    return np.linalg.norm(k[:, [L_SHO, R_SHO], :2].mean(1) - k[:, [L_HIP, R_HIP], :2].mean(1), axis=1)


def group_cues(tracks: dict, own_cues: dict, now: float, cfg: GroupConfig | None = None) -> dict[int, list[Cue]]:
    """
    tracks:   {track_id: _Track}-like objects with deques .frames .kpts .held .t and .last_seen
    own_cues: {track_id: [Cue]} each person's own (pose) cues, used to find concealments
    Returns {track_id: [extra cues]}.
    """
    cfg = cfg or GroupConfig()
    out: dict[int, list[Cue]] = defaultdict(list)
    ids = [i for i, tr in tracks.items() if now - tr.last_seen < 1e-6 and len(tr.kpts) >= cfg.min_common_frames]
    for x, a in enumerate(ids):
        for b in ids[x + 1:]:
            ta, tb = tracks[a], tracks[b]
            ha_, hb_ = ta.kpts[-1][[L_HIP, R_HIP], :2].mean(0), tb.kpts[-1][[L_HIP, R_HIP], :2].mean(0)
            la_ = np.linalg.norm(ta.kpts[-1][[L_SHO, R_SHO], :2].mean(0) - ha_)
            if np.linalg.norm(ha_ - hb_) > 8 * max(la_, 1.0):   # nowhere near each other right now: skip (crowded scenes)
                continue
            dt = float(np.median(np.diff(list(ta.t)))) if len(ta.t) > 1 else 0.1
            n = int(cfg.window_s / max(dt, 1e-3))
            al = _aligned(ta, tb, n)
            if al is None or len(al[4]) < cfg.min_common_frames:
                continue
            ka, kb, ha, hb, times = al
            h = max(2, int(round(cfg.side_s / max(dt, 1e-3))))

            # --- item handoff (either direction): the giver's hand stops holding an item at the moment
            #     the taker's hand (within reach) starts holding one
            for giver, taker, kg, kt, hg, ht in ((a, b, ka, kb, ha, hb), (b, a, kb, ka, hb, ha)):
                found = False
                torso_g = _torso(kg)
                for hand_g in (0, 1):
                    if not (np.nan_to_num(hg[:, hand_g]) >= 0.5).any():
                        continue                                   # never held anything: cannot be giving
                    taus, g_before, g_after = _window_states(hg[:, hand_g], h)
                    for hand_t in (0, 1):
                        if not (np.nan_to_num(ht[:, hand_t]) >= 0.5).any():
                            continue
                        _, t_before, t_after = _window_states(ht[:, hand_t], h)
                        for i in np.flatnonzero((g_before == 1) & (g_after == 0) & (t_before == 0) & (t_after == 1)):
                            tau = int(taus[i])
                            wg = kg[tau, (L_WRI, R_WRI)[hand_g], :2]
                            wt = kt[tau, (L_WRI, R_WRI)[hand_t], :2]
                            if np.linalg.norm(wg - wt) / max(torso_g[tau], 1e-3) <= cfg.handoff_dist:
                                out[giver].append(Cue("item_handoff_given", f"Handed an item to person #{taker}",
                                                      float(times[tau]), float(times[tau]), SEVERITY["item_handoff_given"], others=(taker,)))
                                out[taker].append(Cue("item_handoff_received", f"Received an item from person #{giver}",
                                                      float(times[tau]), float(times[tau]), SEVERITY["item_handoff_received"], others=(giver,)))
                                found = True
                                break
                        if found:
                            break
                    if found:
                        break

            # --- someone right beside a person while they conceal an item
            for me, other, km, ko in ((a, b, ka, kb), (b, a, kb, ka)):
                hip_m = km[:, [L_HIP, R_HIP], :2].mean(1)
                hip_o = ko[:, [L_HIP, R_HIP], :2].mean(1)
                close = np.linalg.norm(hip_m - hip_o, axis=1) / np.maximum(_torso(km), 1e-3) <= cfg.close_dist
                for c in own_cues.get(me, []):
                    if not c.kind.startswith("item_concealed"):
                        continue
                    sel = (times >= c.t_start - 1e-6) & (times <= c.t_end + 1e-6)
                    if sel.sum() < 2:
                        continue
                    steps = np.linalg.norm(np.diff(hip_o[sel], axis=0), axis=1)       # how far the other person travelled
                    standing = steps.sum() / max(float(np.median(_torso(km))), 1e-3) <= cfg.still_max
                    if close[sel].mean() >= cfg.close_min_frac and standing:
                        out[me].append(Cue("stood_close_to_other",
                                           f"Person #{other} stood right next to them while they concealed an item (possible shielding)",
                                           c.t_start, c.t_end, SEVERITY["stood_close_to_other"], others=(other,)))
                        break
    return out
