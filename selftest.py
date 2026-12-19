"""
End-to-end plumbing check using SYNTHETIC skeleton data (no videos, no GPU, no downloads).

It generates fake people (walking, reaching for shelves, pocketing a phone, looking around,
and "concealing": stopping, scanning, hand to waist, hand hidden), writes them in the same
.npz format as extract_poses.py, then runs the real feature / dataset / split / monitor code.

This verifies the pipeline works. It says NOTHING about real-world accuracy - that depends
entirely on training with real footage.

    python selftest.py                # fast check with a scikit-learn classifier
    python selftest.py --torch        # additionally trains the real GRU via train.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np

from rtd.data import build_dataset, load_annotations, split_videos
from rtd.gbm import fit_gbm, gbm_scorer, summarize  # noqa: F401  (summarize re-exported)
from rtd.features import FEATURE_DIM, L_ELB, L_WRI, R_ELB, R_WRI, window_features
from rtd.metrics import pick_threshold, report
from rtd.monitor import Detection, TheftMonitor

from rtd.synth import FPS, STYLES, TEMPLATE, make_synthetic, synth_track, _bump  # noqa: F401  (re-exported)


def stream_alerts(scorer, thr, kind, rng, win=32, use_rules=False, with_held=False, style="conceal"):
    """with_held=True also supplies item-in-hand AND hand-at-bag flags, as the object detector would."""
    """Feed a fresh synthetic video through the TheftMonitor; return all alerts raised."""
    n = int(rng.integers(130, 170))
    mk = lambda *a, **k: synth_track(*a, with_bag=with_held, **k)
    if kind == "theft":
        a = int(rng.integers(40, 70))
        tracks = {1: mk("theft", n, rng, (a, a + int(rng.integers(24, 37))), style=style), 2: mk("normal", n, rng)}
    else:
        tracks = {1: mk("normal", n, rng), 2: mk("normal", n, rng)}
    mon = TheftMonitor(scorer, fps=FPS, win=win, threshold=thr, cooldown_s=30, use_rules=use_rules)
    out = []
    for f in range(n):
        dets = []
        for tid, tr in tracks.items():
            k, h, bg = tr if with_held else (tr, None, None)
            k = k[f]
            dets.append(Detection(tid, (k[:, 0].min(), k[:, 1].min(), k[:, 0].max(), k[:, 1].max()), k,
                                  None if h is None else tuple(h[f]), None if bg is None else tuple(bg[f])))
        alerts, _ = mon.update(f, f / FPS, dets)
        out += alerts
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="data/synthetic_poses")
    ap.add_argument("--torch", action="store_true", help="also train the real GRU on the synthetic data")
    args = ap.parse_args()

    ann_path = make_synthetic(args.dir)
    print(f"[1/6] wrote synthetic pose files to {args.dir}")

    # sanity: features should be well-formed
    kp = synth_track("normal", 64, np.random.default_rng(1))
    f = window_features(kp[:32]); assert f is not None and f.shape == (32, FEATURE_DIM) and np.isfinite(f).all()

    ds = build_dataset(args.dir, 32, 8, load_annotations(ann_path), flip=True)
    tr_v, va_v, te_v = split_videos(ds.video_labels)
    tr = np.isin(ds.group, tr_v)
    va = np.isin(ds.group, va_v) & (ds.aug == 0)
    te = np.isin(ds.group, te_v) & (ds.aug == 0)
    print(f"[2/6] {len(ds.X)} windows ({int(ds.y.sum())} positive) from {len(ds.video_names)} videos; "
          f"split by video {len(tr_v)}/{len(va_v)}/{len(te_v)}")
    assert not (set(ds.group[tr]) & set(ds.group[te])), "video leakage between train and test!"

    scorer = gbm_scorer(fit_gbm(ds.X[tr], ds.y[tr]))
    thr = pick_threshold(ds.y[va], scorer(ds.X[va]), 0.8)
    print("[3/6] window-level results (sklearn stand-in, held-out videos):")
    report("      val ", ds.y[va], scorer(ds.X[va]), thr)
    report("      test", ds.y[te], scorer(ds.X[te]), thr)

    rng = np.random.default_rng(123)
    N = 30
    thief_caught = bystander_flagged = false_alert_videos = 0
    for _ in range(N):
        hit = {a.track_id for a in stream_alerts(scorer, thr, "theft", rng, style=STYLES[_ % len(STYLES)], with_held=True)}
        thief_caught += 1 in hit; bystander_flagged += 2 in hit
    for _ in range(N):
        false_alert_videos += bool(stream_alerts(scorer, thr, "normal", rng, with_held=True))
    print(f"[4/6] streaming monitor on {N} new theft + {N} new normal videos:")
    print(f"      thief alerted in {thief_caught}/{N} theft videos | bystander wrongly alerted in {bystander_flagged}/{N}"
          f" | any alert in {false_alert_videos}/{N} normal videos")

    # --- [5/6] explained alerts: model + rules, with item-in-hand signal ---
    rng = np.random.default_rng(321)
    n_ok = n_text = 0
    example = None
    for i in range(N):
        al = [a for a in stream_alerts(scorer, thr, "theft", rng, use_rules=True, with_held=True,
                                       style=STYLES[i % len(STYLES)]) if a.track_id == 1]
        if al:
            n_ok += 1
            if any(c.kind.startswith("item_concealed") for c in al[0].cues):
                n_text += 1
                example = example or al[0]
    print(f"[5/6] explained alerts (model + rules + item-in-hand) on {N} new theft videos:")
    print(f"      thief alerted {n_ok}/{N}; alert text names 'item concealed' {n_text}/{N}")
    if example:
        print(f"      example -> {example.source} alert at t={example.time_s:.1f}s  score={example.score:.2f}  risk={example.risk:.2f}")
        print(f"      headline: {example.headline}")
        for line in example.explanation:
            print(f"        {line}")

    # --- [6/6] rules-only mode: NO trained model at all ---
    rng = np.random.default_rng(654)
    caught = sum(any(a.track_id == 1 for a in stream_alerts(None, 0, "theft", rng, use_rules=True, with_held=True,
                                                            style=STYLES[i % len(STYLES)])) for i in range(N))
    false_v = sum(bool(stream_alerts(None, 0, "normal", rng, use_rules=True, with_held=True)) for _ in range(N))
    print(f"[6/6] rules-only (no model): thief alerted {caught}/{N} | any alert on {false_v}/{N} normal videos")

    if args.torch:
        print("\nTraining the real GRU on the synthetic data via train.py ...")
        subprocess.check_call([sys.executable, "train.py", "--poses", args.dir, "--annotations", str(ann_path),
                               "--backend", "gru", "--out", "models/synthetic_demo.pt", "--epochs", "15"])


if __name__ == "__main__":
    main()
