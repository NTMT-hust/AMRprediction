"""Variational autoencoder for binned DRIAMS spectra."""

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


class DRIAMSVAE(nn.Module):
    """Reconstruct [batch, 1, bins] spectra from a Gaussian latent space."""

    def __init__(
        self,
        input_bins: int = 6000,
        embedding_dim: int = 512,
        input_scale: float | None = None,
    ):
        super().__init__()
        self.input_bins = input_bins
        self.input_scale = float(input_scale if input_scale is not None else input_bins)
        if self.input_scale <= 0:
            raise ValueError("input_scale must be positive")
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
        # Retain coarse m/z positions for spectrum reconstruction.
        self.pool = nn.AdaptiveAvgPool1d(8)
        self.mean = nn.Linear(512 * 8, embedding_dim)
        self.log_variance = nn.Linear(512 * 8, embedding_dim)
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 1024),
            nn.GELU(),
            nn.Linear(1024, input_bins),
        )

    def _features(self, spectra: torch.Tensor) -> torch.Tensor:
        # Scale the chosen per-spectrum normalization to a stable encoder range.
        x = self.blocks(self.stem(spectra * self.input_scale))
        return self.pool(x).flatten(1)

    def encode(self, spectra: torch.Tensor) -> torch.Tensor:
        """Return the posterior mean as a deterministic embedding."""
        return self.mean(self._features(spectra))

    def forward(self, spectra: torch.Tensor, generator: torch.Generator | None = None):
        features = self._features(spectra)
        mean = self.mean(features).float()
        log_variance = self.log_variance(features).float().clamp(-10.0, 10.0)
        noise = torch.randn(mean.shape, device=mean.device, dtype=mean.dtype, generator=generator)
        latent = mean + torch.exp(0.5 * log_variance) * noise
        reconstruction = self.decoder(latent).unsqueeze(1).float() / self.input_scale
        return reconstruction, mean, log_variance


def vae_loss(
    reconstruction,
    spectra,
    mean,
    log_variance,
    kl_weight: float,
    input_scale: float | None = None,
):
    """Mean squared error on scaled bins plus mean KL to a unit Gaussian."""
    scale = float(input_scale if input_scale is not None else spectra.shape[-1])
    residual = (reconstruction - spectra) * scale
    reconstruction_loss = residual.square().mean()
    kl_loss = 0.5 * (mean.square() + log_variance.expm1() - log_variance).mean()
    return reconstruction_loss + kl_weight * kl_loss
