"""Small CNN that predicts IFS parameters from a rendered image."""
import torch
import torch.nn as nn


class IFSPredictor(nn.Module):
    """Image (1, H, W) -> 6 * n_maps real-valued parameters.

    Architecture: 4 conv blocks with stride-2 downsampling, then global
    average pool and a small MLP head. ~150k params. Intentionally tiny
    because the dataset we train on is tiny (a few thousand fractals).
    """

    def __init__(self, n_maps: int = 4):
        super().__init__()
        self.n_maps = n_maps
        self.backbone = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 6 * n_maps),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))
