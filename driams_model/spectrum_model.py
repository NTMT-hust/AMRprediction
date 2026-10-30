"""1D convolutional encoder and Barlow Twins objective for binned spectra."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=7, stride=stride, padding=3, bias=False)
        self.norm1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, padding=2, bias=False)
        self.norm2 = nn.BatchNorm1d(out_channels)
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.relu(self.norm1(self.conv1(x)), inplace=True)
        x = self.norm2(self.conv2(x))
        return F.relu(x + residual, inplace=True)


class DRIAMSResNetEncoder(nn.Module):
    """Encode [batch, 1, bins] spectra into embeddings and projection vectors."""

    def __init__(self, embedding_dim: int = 512, projection_dim: int = 512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=15, stride=4, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.blocks = nn.Sequential(
            ResidualBlock1D(64, 64),
            ResidualBlock1D(64, 128, stride=2),
            ResidualBlock1D(128, 256, stride=2),
            ResidualBlock1D(256, 512, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.embedding = nn.Linear(512, embedding_dim)
        self.projector = nn.Sequential(
            nn.Linear(embedding_dim, projection_dim),
            nn.BatchNorm1d(projection_dim),
            nn.ReLU(inplace=True),
            nn.Linear(projection_dim, projection_dim),
        )

    def encode(self, spectra: torch.Tensor) -> torch.Tensor:
        x = self.blocks(self.stem(spectra))
        return self.embedding(self.pool(x).squeeze(-1))

    def forward(self, spectra: torch.Tensor):
        embedding = self.encode(spectra)
        return embedding, self.projector(embedding)


def barlow_twins_loss(
    z_a: torch.Tensor, z_b: torch.Tensor, lambd: float | None = None
) -> torch.Tensor:
    """Cross-correlation loss; inputs must contain at least two examples."""
    if z_a.shape != z_b.shape or z_a.ndim != 2:
        raise ValueError("Barlow Twins inputs must be equal-shaped [batch, features] tensors.")
    if z_a.shape[0] < 2:
        raise ValueError("Barlow Twins requires a batch of at least two examples.")
    if z_a.shape[1] < 2:
        raise ValueError("Barlow Twins requires at least two projection dimensions.")
    # The spectroscopy paper balances the total diagonal and off-diagonal
    # contributions with lambda = 1 / (number of latent dimensions - 1).
    if lambd is None:
        lambd = 1.0 / (z_a.shape[1] - 1)
    a = (z_a - z_a.mean(dim=0)) / z_a.std(dim=0, unbiased=False).clamp_min(1e-4)
    b = (z_b - z_b.mean(dim=0)) / z_b.std(dim=0, unbiased=False).clamp_min(1e-4)
    corr = (a.T @ b) / z_a.shape[0]
    diagonal = torch.diagonal(corr)
    on_diag = (diagonal - 1).pow(2).sum()
    off_diag = corr.flatten()[~torch.eye(corr.shape[0], dtype=torch.bool, device=corr.device).flatten()]
    return on_diag + lambd * off_diag.pow(2).sum()
