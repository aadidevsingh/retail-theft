"""
Gradient-boosting backend: trains in seconds on a CPU, needs no PyTorch, and is often the better
choice with small datasets (hundreds of clips). The GRU (rtd/model.py) is the option to try once
you have a lot of footage.

A window of pose features (T, F) is summarised into per-feature statistics over time
(mean, std, min, max, average absolute change) and fed to a HistGradientBoostingClassifier.

SECURITY: checkpoints are joblib/pickle files. Only load models you trained yourself.
"""
from __future__ import annotations

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def summarize(W: np.ndarray) -> np.ndarray:
    """(B, T, F) -> (B, 5F) temporal statistics."""
    W = np.asarray(W, dtype=np.float32)
    motion = np.abs(np.diff(W, axis=1)).mean(1)
    return np.concatenate([W.mean(1), W.std(1), W.min(1), W.max(1), motion], axis=1)


def fit_gbm(X: np.ndarray, y: np.ndarray, seed: int = 0) -> HistGradientBoostingClassifier:
    clf = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=40, l2_regularization=5.0,
        class_weight="balanced", early_stopping=False, random_state=seed)
    return clf.fit(summarize(X), y)


def gbm_scorer(clf):
    return lambda W: clf.predict_proba(summarize(W))[:, 1]


def save_gbm(path, clf, threshold, win, fps, metrics=None, uses_flags=False):
    joblib.dump({"kind": "gbm", "clf": clf, "threshold": float(threshold), "win": int(win),
                 "fps": float(fps), "metrics": metrics or {}, "uses_flags": bool(uses_flags)}, path)


def load_gbm_scorer(path):
    ck = joblib.load(path)
    return gbm_scorer(ck["clf"]), ck
