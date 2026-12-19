"""
Step 2: build windowed features from pose tracks, train the temporal classifier, pick an alert
threshold on validation videos, and report held-out test metrics.

Backends
  --backend gbm   gradient boosting on window statistics. No PyTorch needed; fast; strong with
                  small datasets.  Saves models/theft_gbm.joblib
  --backend gru   Bi-GRU + attention (PyTorch). Worth trying with lots of footage. Saves models/theft_gru.pt
  --backend auto  (default) gru if PyTorch is installed, otherwise gbm
"""
import argparse
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

import evaluate
from rtd.data import build_dataset, load_annotations, split_videos
from rtd.gbm import fit_gbm, gbm_scorer, save_gbm
from rtd.metrics import pick_threshold, report


def flags_present(X):
    """Did the training data include real item-in-hand / hand-at-bag flags (vs. all 'unknown' = 0.5)?"""
    return bool(np.any(np.abs(X[..., -4:] - 0.5) > 1e-6))


def train_gbm(Xtr, ytr, Xva, yva, win, fps, args):
    clf = fit_gbm(Xtr, ytr, args.seed)
    scorer = gbm_scorer(clf)
    saver = lambda path, thr, metrics: save_gbm(path, clf, thr, win, fps, metrics, flags_present(Xtr))
    return scorer, saver


def train_gru(Xtr, ytr, Xva, yva, win, fps, args):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    from rtd.model import TheftGRU, save_checkpoint

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    F = Xtr.shape[-1]
    mean, std = Xtr.reshape(-1, F).mean(0), Xtr.reshape(-1, F).std(0) + 1e-6
    norm = lambda X: ((X - mean) / std).astype(np.float32)

    def predict_norm(model, Xn, bs=512):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(0, len(Xn), bs):
                out.append(torch.sigmoid(model(torch.from_numpy(Xn[i:i + bs]).to(device))).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)

    torch.manual_seed(args.seed)
    model = TheftGRU(F, args.hidden, args.layers).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    pos_w = torch.tensor(float(min((ytr == 0).sum() / max((ytr == 1).sum(), 1), 10.0)), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    loader = DataLoader(TensorDataset(torch.from_numpy(norm(Xtr)), torch.from_numpy(ytr.astype(np.float32))),
                        batch_size=args.batch, shuffle=True)
    Xva_n = norm(Xva)

    best_ap, best_state, bad = -1.0, None, 0
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            xb = xb + 0.02 * torch.randn_like(xb)  # light input-noise augmentation
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * len(xb)
        sched.step()
        ap = average_precision_score(yva, predict_norm(model, Xva_n)) if yva.min() != yva.max() else 0.0
        print(f"epoch {ep:3d}  loss={total / len(Xtr):.4f}  val PR-AUC={ap:.3f}")
        if ap > best_ap:
            best_ap, bad = ap, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                print("early stopping")
                break
    model.load_state_dict(best_state)
    scorer = lambda X: predict_norm(model, norm(X))
    saver = lambda path, thr, metrics: save_checkpoint(path, model, mean, std, thr, win, fps,
                                                       args.hidden, args.layers, metrics, flags_present(Xtr))
    return scorer, saver


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--poses", default="data/poses")
    ap.add_argument("--annotations", default=None, help="optional CSV: video,start_s,end_s[,track_id] of real theft moments")
    ap.add_argument("--backend", choices=["auto", "gbm", "gru"], default="auto")
    ap.add_argument("--out", default=None, help="default: models/theft_gbm.joblib or models/theft_gru.pt")
    ap.add_argument("--win", type=int, default=32, help="window length in processed frames")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--target-precision", type=float, default=0.80,
                    help="alert threshold is chosen to reach this precision on validation videos")
    ap.add_argument("--calibrate", choices=["event", "window"], default="event",
                    help="event: choose the threshold by replaying validation videos through the real monitor "
                         "(recommended); window: precision target on single windows (stricter, misses more incidents)")
    ap.add_argument("--max-false-per-hour", type=float, default=1.0,
                    help="event calibration: false alerts per camera-hour allowed on the validation footage")
    ap.add_argument("--seed", type=int, default=0)
    g = ap.add_argument_group("GRU only")
    g.add_argument("--epochs", type=int, default=40)
    g.add_argument("--patience", type=int, default=8)
    g.add_argument("--batch", type=int, default=128)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--hidden", type=int, default=96)
    g.add_argument("--layers", type=int, default=2)
    g.add_argument("--device", default=None, help="'cpu' or 'cuda:0' (default: cuda if available)")
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        try:
            import torch  # noqa: F401
            backend = "gru"
        except ImportError:
            backend = "gbm"
            print("[info] PyTorch not installed -> using the gradient-boosting backend")
    out = args.out or ("models/theft_gru.pt" if backend == "gru" else "models/theft_gbm.joblib")

    np.random.seed(args.seed)
    ann = load_annotations(args.annotations) if args.annotations else None
    ds = build_dataset(args.poses, args.win, args.stride, ann, flip=True)
    fps = float(np.load(sorted(Path(args.poses).glob("*.npz"))[0])["fps"])
    print(f"{len(ds.video_names)} videos -> {len(ds.X)} windows "
          f"({int(ds.y.sum())} positive), feature dim {ds.X.shape[-1]}")

    tr_v, va_v, te_v = split_videos(ds.video_labels, seed=args.seed)
    tr_m = np.isin(ds.group, tr_v)                       # mirrored copies train only
    va_m = np.isin(ds.group, va_v) & (ds.aug == 0)
    te_m = np.isin(ds.group, te_v) & (ds.aug == 0)
    print(f"videos  train/val/test = {len(tr_v)}/{len(va_v)}/{len(te_v)}   windows = {tr_m.sum()}/{va_m.sum()}/{te_m.sum()}")

    trainer = train_gru if backend == "gru" else train_gbm
    scorer, saver = trainer(ds.X[tr_m], ds.y[tr_m], ds.X[va_m], ds.y[va_m], args.win, fps, args)

    pva = scorer(ds.X[va_m])
    thr = pick_threshold(ds.y[va_m], pva, args.target_precision)
    report("validation", ds.y[va_m], pva, thr)
    if args.calibrate == "event":
        vids = evaluate.load_videos(args.poses)
        val_vids = [vids[i] for i in va_v]
        thr_w = thr
        thr, table = evaluate.calibrate_event_threshold(
            val_vids, ann or {}, scorer, args.win, flags_present(ds.X[tr_m]), max_false_per_hour=args.max_false_per_hour)
        m = dict(table)[thr]
        print(f"event-level calibration on {len(val_vids)} validation videos: threshold {thr_w:.3f} (window) -> {thr:.3f}; "
              f"incidents caught {m['caught']}/{m['incidents']}, false alerts/hour {m['false_alerts_per_hour']:.1f}")
        thr_report = ", ".join(f"{t:.1f}:{mm['caught']}/{mm['incidents']}caught,{mm['false_alerts']}FA" for t, mm in table)
        print(f"  sweep (threshold:caught,false alerts): {thr_report}")
    metrics = {}
    if te_m.any():
        metrics = report("TEST      ", ds.y[te_m], scorer(ds.X[te_m]), thr)

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    saver(out, thr, metrics)
    print(f"saved {out}   (backend: {backend}; item/bag flags {'USED - run detect.py with --held-items' if flags_present(ds.X[tr_m]) else 'not used (pose only)'})")


if __name__ == "__main__":
    main()
