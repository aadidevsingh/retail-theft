"""
Dataset construction from extracted pose tracks.

Pose file format (one .npz per video, written by extract_poses.py):
    label  : 0 (normal) or 1 (theft video)
    fps    : effective processing fps
    video  : video stem (used to look up annotations)
    k{id}  : (n,17,3) keypoints for track `id`
    f{id}  : (n,)     processed-frame index of each row
    h{id}  : (n,2)    optional item-in-hand flags (left,right)   [extract_poses.py --held-items]
    b{id}  : (n,2)    optional hand-at-bag flags (left,right)
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .features import FEATURE_DIM, flip_extra, flip_keypoints, window_features


def load_annotations(csv_path: str | Path) -> dict[str, list[tuple[float, float, int | None]]]:
    """
    CSV with header `video,start_s,end_s[,track_id]`: when theft actually happens.
    Without `track_id`, EVERYONE visible in that interval is labelled positive, so add it
    for busy scenes (bystanders would otherwise be labelled as thieves).
    """
    out: dict[str, list[tuple[float, float, int | None]]] = {}
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            trk = (row.get("track_id") or "").strip()
            out.setdefault(Path(row["video"]).stem, []).append(
                (float(row["start_s"]), float(row["end_s"]), int(trk) if trk else None)
            )
    return out


def window_ranges(frame_idx: np.ndarray, win: int, stride: int, max_span_ratio: float = 1.5):
    """Yield (start, end) row ranges, skipping windows with big tracking gaps."""
    n = len(frame_idx)
    for s in range(0, n - win + 1, stride):
        e = s + win
        if frame_idx[e - 1] - frame_idx[s] + 1 <= win * max_span_ratio:
            yield s, e


def window_label(video_label: int, t0: float, t1: float, intervals, track_id: int) -> int:
    if video_label == 0:
        return 0
    if not intervals:  # clip-level (weak) label: every window of a theft video is positive
        return 1
    overlap = sum(max(0.0, min(t1, b) - max(t0, a))
                  for a, b, trk in intervals if trk is None or trk == track_id)
    return int(overlap / max(t1 - t0, 1e-6) >= 0.5)


@dataclass
class WindowDataset:
    X: np.ndarray            # (N, win, FEATURE_DIM) float32
    y: np.ndarray            # (N,) int64
    group: np.ndarray        # (N,) video index
    aug: np.ndarray          # (N,) 1 if mirrored copy
    video_names: list[str]
    video_labels: np.ndarray  # (V,)

    def save(self, path):
        np.savez_compressed(
            path, X=self.X, y=self.y, group=self.group, aug=self.aug,
            video_names=np.array(self.video_names), video_labels=self.video_labels,
        )

    @staticmethod
    def load(path) -> "WindowDataset":
        d = np.load(path, allow_pickle=False)
        return WindowDataset(d["X"], d["y"], d["group"], d["aug"],
                             [str(v) for v in d["video_names"]], d["video_labels"])


def build_dataset(pose_dir, win=32, stride=8, annotations=None, flip=True, conf_thr=0.3) -> WindowDataset:
    files = sorted(Path(pose_dir).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz pose files in {pose_dir}")
    X, y, g, a, names, vlabels = [], [], [], [], [], []
    for vid, fp in enumerate(files):
        d = np.load(fp, allow_pickle=False)
        label, fps, stem = int(d["label"]), float(d["fps"]), str(d["video"])
        intervals = (annotations or {}).get(stem)
        names.append(stem)
        vlabels.append(label)
        for key in [k for k in d.files if k.startswith("k")]:
            tid = key[1:]
            kp, fr = d[key], d[f"f{tid}"]
            nan2 = np.full((len(kp), 2), np.nan)
            extras = np.concatenate([d[f"h{tid}"] if f"h{tid}" in d.files else nan2,
                                     d[f"b{tid}"] if f"b{tid}" in d.files else nan2], axis=1)
            for s, e in window_ranges(fr, win, stride):
                t0, t1 = fr[s] / fps, (fr[e - 1] + 1) / fps
                lab = window_label(label, t0, t1, intervals, int(tid))
                variants = [(kp[s:e], extras[s:e], 0)] + (
                    [(flip_keypoints(kp[s:e]), flip_extra(extras[s:e]), 1)] if flip else [])
                for w, ex, is_aug in variants:
                    f = window_features(w, conf_thr=conf_thr, extra=ex)
                    if f is None:
                        continue
                    X.append(f); y.append(lab); g.append(vid); a.append(is_aug)
    if not X:
        raise RuntimeError("No usable windows. Check pose extraction / confidence thresholds.")
    return WindowDataset(
        np.stack(X).astype(np.float32), np.array(y, np.int64), np.array(g, np.int64),
        np.array(a, np.int64), names, np.array(vlabels, np.int64),
    )


def split_videos(video_labels: np.ndarray, val=0.15, test=0.15, seed=0):
    """
    Split BY VIDEO (never by window - overlapping windows of one video would leak between
    train and test and inflate every metric). Stratified on the video-level label.
    Returns three arrays of video indices: train, val, test.
    """
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for c in np.unique(video_labels):
        idx = rng.permutation(np.where(video_labels == c)[0])
        n_te = max(1, int(round(len(idx) * test))) if len(idx) >= 3 else 0
        n_va = max(1, int(round(len(idx) * val))) if len(idx) >= 3 else 0
        te += list(idx[:n_te]); va += list(idx[n_te:n_te + n_va]); tr += list(idx[n_te + n_va:])
    return np.array(tr), np.array(va), np.array(te)
