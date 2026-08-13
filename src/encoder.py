"""
The pixels end of the chain: a small CNN that reads a micrograph and emits the
constants of a release ODE.

Deliberately small. The interesting claim in this repo is that gradients reach the
pixels from a systemic endpoint, and a large encoder would make it harder to argue
that anything it recovered came from physics rather than from capacity. It is also
small enough that a full leave-one-formulation-out refit is affordable on a laptop
CPU, which is what makes the validation protocol runnable rather than aspirational.

The forward path is
    image -> conv trunk -> latent z (LATENT_DIM) -> head -> 3 ODE constants
and the latent is the object the linear probes in `probes.py` interrogate. The head
is a small MLP rather than a linear map on purpose: a linear head would cap the
task-relevant content of the latent at three dimensions by construction, which
would make any probe result an artefact of the architecture.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LATENT_DIM = 8
TRUNK_WIDTH = 16
PARAM_FLOOR = 1e-4      # keeps rate constants strictly positive


class PixelsToPlasma(nn.Module):
    """Micrograph -> latent -> release-ODE constants."""

    def __init__(self, latent_dim: int = LATENT_DIM, width: int = TRUNK_WIDTH,
                 grid: int = 64):
        super().__init__()
        w = width
        reduced = grid // 16                     # four stride-2 convolutions
        self.trunk = nn.Sequential(
            nn.Conv2d(1, w, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(w, 2 * w, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(2 * w, 4 * w, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(4 * w, 4 * w, 3, 2, 1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * w * reduced * reduced, 64), nn.ReLU(),
            nn.Linear(64, latent_dim),
        )
        self.head = nn.Sequential(
            nn.Linear(latent_dim, 16), nn.ReLU(),
            nn.Linear(16, 3),
        )
        self.latent_dim = latent_dim

    def latent(self, x: torch.Tensor) -> torch.Tensor:
        """The representation the probes read. No activation, no normalisation."""
        return self.trunk(x)

    def params_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        """(B, 3) = (k_matrix, k_burst, burst logit). The two rate constants are
        forced positive with softplus; the burst logit is left raw because
        `release.release_rate_rk4` squashes it."""
        raw = self.head(z)
        k = F.softplus(raw[:, :2]) + PARAM_FLOOR
        return torch.cat([k, raw[:, 2:3]], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.params_from_latent(self.latent(x))


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def parameter_breakdown(model: nn.Module) -> dict:
    return {name: int(p.numel()) for name, p in model.named_parameters()}


if __name__ == "__main__":
    m = PixelsToPlasma()
    print(f"encoder parameters: {parameter_count(m):,}")
    x = torch.zeros(2, 1, 64, 64)
    print("latent shape:", tuple(m.latent(x).shape))
    print("param shape :", tuple(m(x).shape))
