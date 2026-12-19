"""PyTorch temporal classifier and checkpoint helpers."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class TheftGRU(nn.Module):
    """Bi-GRU over a window of pose features with attention pooling -> one logit."""

    def __init__(self, in_dim: int, hidden: int = 96, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout)
        )
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout if layers > 1 else 0.0)
        self.attn = nn.Linear(2 * hidden, 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, T, F)
        h, _ = self.gru(self.proj(x))                      # (B, T, 2H)
        w = torch.softmax(self.attn(h), dim=1)             # (B, T, 1)
        return self.head((w * h).sum(dim=1)).squeeze(-1)   # (B,)


def save_checkpoint(path, model, mean, std, threshold, win, fps, hidden, layers, metrics=None, uses_flags=False):
    torch.save(
        {
            "state_dict": model.state_dict(), "in_dim": int(mean.shape[0]), "hidden": hidden,
            "layers": layers, "mean": mean, "std": std, "threshold": float(threshold),
            "win": int(win), "fps": float(fps), "metrics": metrics or {}, "uses_flags": bool(uses_flags),
        },
        path,
    )


def load_scorer(path, device: str = "cpu"):
    """Load a checkpoint -> (scorer, ckpt). scorer maps (B,T,F) float array -> (B,) probabilities."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TheftGRU(ckpt["in_dim"], ckpt["hidden"], ckpt["layers"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    mean = np.asarray(ckpt["mean"], dtype=np.float32)
    std = np.asarray(ckpt["std"], dtype=np.float32)

    @torch.no_grad()
    def scorer(windows: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(((windows - mean) / std).astype(np.float32)).to(device)
        return torch.sigmoid(model(x)).cpu().numpy()

    return scorer, ckpt
