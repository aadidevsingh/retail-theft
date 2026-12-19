"""One loader for every trained model type: .pt (PyTorch GRU) or .joblib (gradient boosting)."""
from __future__ import annotations


def load_scorer(path, device: str = "cpu"):
    """Returns (scorer, checkpoint_dict). scorer maps (B, win, F) feature windows -> (B,) probabilities."""
    if str(path).endswith(".pt"):
        from .model import load_scorer as load_torch  # lazy: only needs torch for .pt files
        return load_torch(path, device)
    from .gbm import load_gbm_scorer
    return load_gbm_scorer(path)
