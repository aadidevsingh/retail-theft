"""Metric / threshold helpers (numpy + scikit-learn only)."""
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve


def pick_threshold(y, p, target_precision):
    """Highest-recall threshold that still meets the precision target (else best-F1)."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    ok = np.where(prec >= target_precision)[0]
    if len(ok):
        best = ok[rec[ok] >= rec[ok].max() - 1e-9]  # all thresholds that tie for best recall
        # Take the MIDDLE of that safe plateau (in log-odds, since scores saturate near 0/1).
        # Either extreme is brittle: the loosest lets false alerts in, the strictest sits exactly
        # on the lowest validation positive and misses anything slightly weaker on new data.
        lo, hi = (float(np.clip(v, 1e-6, 1 - 1e-6)) for v in (thr[best].min(), thr[best].max()))
        mid = (np.log(lo / (1 - lo)) + np.log(hi / (1 - hi))) / 2
        return float(1 / (1 + np.exp(-mid)))
    f1 = 2 * prec * rec / (prec + rec + 1e-9)
    return float(thr[np.argmax(f1)])


def report(name, y, p, thr):
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec, rec = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    ap = average_precision_score(y, p) if y.min() != y.max() else float("nan")
    print(f"{name}: PR-AUC={ap:.3f}  precision={prec:.3f}  recall={rec:.3f}  "
          f"(TP={tp} FP={fp} FN={fn} TN={tn}) @ threshold {thr:.3f}")
    return {"pr_auc": float(ap), "precision": float(prec), "recall": float(rec)}
