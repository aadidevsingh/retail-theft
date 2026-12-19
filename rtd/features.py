"""
Pose -> behaviour features.

Input is a short window of COCO-17 keypoints for ONE tracked person, shape (T, 17, 3)
with (x_pixels, y_pixels, confidence).  Output is a (T, FEATURE_DIM) float32 array.

Design notes
------------
* Everything is expressed relative to the person's own body (centred on mid-hip, scaled by
  torso length), so the model is invariant to where the person is in the frame and how far
  they are from the camera.
* The model only ever sees skeleton geometry.  It never sees faces, skin, clothing, or
  any appearance data, which keeps it away from identity / demographic cues by design.
"""
from __future__ import annotations

import numpy as np

# COCO-17 keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNE, R_KNE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16

# Swapping left/right keypoints (used for mirror augmentation)
FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]

EPS = 1e-6
FEATURE_DIM = 34 + 2 + 4 + 15 + 4  # = 59  (last 4: item-in-hand L/R, hand-at-bag L/R)


def flip_keypoints(kpts: np.ndarray) -> np.ndarray:
    """Mirror a (T,17,3) window horizontally (swap L/R joints, negate x)."""
    out = kpts[:, FLIP_IDX].copy()
    out[..., 0] = -out[..., 0]
    return out


def flip_extra(extra: np.ndarray) -> np.ndarray:
    """Mirror the (T,4) [held_L, held_R, bag_L, bag_R] flags: swap left/right."""
    return extra[:, [1, 0, 3, 2]].copy()


def _fill_missing(xy: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill low-confidence keypoints: forward-fill, back-fill, then per-frame mean."""
    T = xy.shape[0]
    out = np.where(valid[..., None], xy, np.nan)
    for t in range(1, T):
        miss = np.isnan(out[t, :, 0])
        out[t, miss] = out[t - 1, miss]
    for t in range(T - 2, -1, -1):
        miss = np.isnan(out[t, :, 0])
        out[t, miss] = out[t + 1, miss]
    miss = np.isnan(out[..., 0])  # joints never seen in this window
    if miss.any():
        seen = np.where(miss[..., None], np.nan, out)
        frame_mean = np.nanmean(seen, axis=1)  # (T,2)
        t_idx, k_idx = np.where(miss)
        out[t_idx, k_idx] = frame_mean[t_idx]
    return out


def _dist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a - b, axis=-1)


def _angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Angle (radians) at joint b formed by a-b-c."""
    v1, v2 = a - b, c - b
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + EPS)
    return np.arccos(np.clip(cos, -1.0, 1.0))


def window_features(
    kpts: np.ndarray,
    conf_thr: float = 0.3,
    min_anchor_frac: float = 0.5,
    min_torso_px: float = 10.0,
    extra: np.ndarray | None = None,
) -> np.ndarray | None:
    """
    Convert a (T,17,3) keypoint window to (T, FEATURE_DIM) features.
    Returns None if the pose is too unreliable (shoulders/hips mostly unseen, or person tiny).

    extra: optional (T,4) object-detector flags [item_in_hand_L, item_in_hand_R, hand_at_bag_L,
           hand_at_bag_R] (1 yes / 0 no / NaN unknown). Without a detector they are all "unknown"
           (0.5), so pose-only setups simply get four constant columns.
    """
    kpts = np.asarray(kpts, dtype=np.float64)
    T = kpts.shape[0]
    xy, conf = kpts[..., :2], kpts[..., 2]
    valid = (conf >= conf_thr) & np.isfinite(xy).all(-1)

    anchor_ok = valid[:, [L_SHO, R_SHO]].all(1) & valid[:, [L_HIP, R_HIP]].any(1)
    if anchor_ok.mean() < min_anchor_frac:
        return None

    xy = _fill_missing(xy, valid)
    mid_hip = xy[:, [L_HIP, R_HIP]].mean(1)
    mid_sho = xy[:, [L_SHO, R_SHO]].mean(1)
    scale = float(np.median(_dist(mid_sho, mid_hip)))  # torso length in pixels
    if scale < min_torso_px:
        return None

    rel = (xy - mid_hip[:, None, :]) / scale  # (T,17,2) body-relative coordinates
    sho_c = (rel[:, L_SHO] + rel[:, R_SHO]) / 2
    zero = np.zeros_like(sho_c)

    # --- motion ---
    root = mid_hip / scale
    root_vel = np.diff(root, axis=0, prepend=root[:1])  # walking speed / direction
    wrists = rel[:, [L_WRI, R_WRI]].reshape(T, 4)
    wrist_vel = np.diff(wrists, axis=0, prepend=wrists[:1])  # hand motion relative to body

    # --- hand-to-body relations (concealment cues: pockets, waistband, jacket, bag) ---
    lw, rw = rel[:, L_WRI], rel[:, R_WRI]
    lh, rh = rel[:, L_HIP], rel[:, R_HIP]
    sho_w = np.maximum(_dist(rel[:, L_SHO], rel[:, R_SHO]), 0.2)

    vec = sho_c  # mid-hip is the origin, so this is the torso vector
    lean = np.abs(np.arctan2(vec[:, 0], -vec[:, 1]))  # torso lean from vertical
    knee = (
        _angle(rel[:, L_HIP], rel[:, L_KNE], rel[:, L_ANK])
        + _angle(rel[:, R_HIP], rel[:, R_KNE], rel[:, R_ANK])
    ) / 2  # small when crouching / squatting
    nose_off = (rel[:, NOSE] - sho_c) / sho_w[:, None]  # head turn / look-down proxy

    scalars = np.stack(
        [
            _dist(lw, zero), _dist(rw, zero),          # wrist -> waist centre
            _dist(lw, lh), _dist(rw, rh),              # wrist -> same-side hip (pocket)
            _dist(lw, sho_c), _dist(rw, sho_c),        # wrist -> chest (jacket)
            _dist(lw, rw),                             # hands together
            _angle(rel[:, L_SHO], rel[:, L_ELB], lw),  # elbow angles
            _angle(rel[:, R_SHO], rel[:, R_ELB], rw),
            lean,
            knee,
            nose_off[:, 0], nose_off[:, 1],
            conf[:, L_WRI], conf[:, R_WRI],            # hands disappearing from view
        ],
        axis=1,
    )

    flags = np.full((T, 4), 0.5) if extra is None else np.nan_to_num(np.asarray(extra, float), nan=0.5)
    if flags.shape != (T, 4):
        raise ValueError(f"extra must have shape ({T}, 4), got {flags.shape}")
    feats = np.concatenate([rel.reshape(T, 34), root_vel, wrist_vel, scalars, np.clip(flags, 0, 1)], axis=1)
    assert feats.shape[1] == FEATURE_DIM, feats.shape
    return np.clip(feats, -6.0, 6.0).astype(np.float32)
