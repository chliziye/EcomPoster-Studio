"""Composite drift-free training loss: Flow Matching + Masked Fidelity + Sobel Edge Lock."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LossWeights:
    flow_matching: float = 1.0
    product_mask_fm: float = 2.0
    text_mask_fm: float = 1.5
    product_edge_sobel: float = 0.3


class CompositeRenderLoss(nn.Module):
    """Region-aware Flow Matching loss preserving product geometry and Chinese glyph sharpness."""

    def __init__(self, weights: LossWeights) -> None:
        super().__init__()
        self.w = weights
        sobel_x = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]])
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def _sobel_mag(self, x: torch.Tensor) -> torch.Tensor:
        # Collapse channels to intensity magnitude for fast, ROCm-safe gradient edge map
        gray = x.float().mean(dim=1, keepdim=True)
        gx = F.conv2d(gray, self.sobel_x.to(device=x.device, dtype=torch.float32), padding=1)
        gy = F.conv2d(gray, self.sobel_y.to(device=x.device, dtype=torch.float32), padding=1)
        return torch.sqrt(gx * gx + gy * gy + 1e-6)

    def forward(
        self,
        pred_v: torch.Tensor,
        target_v: torch.Tensor,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        clean_latents: torch.Tensor,
        product_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute total loss and per-factor diagnostics.

        Args:
            pred_v, target_v, noisy_latents, clean_latents: [B, C, H_l, W_l]
            timesteps: [B] in [0, 1] (Flow Matching: x_t = (1-t)*x_0 + t*eps, v = eps - x_0)
            product_mask, text_mask: optional [B, 1, H_l, W_l] in [0, 1]
        """
        sq_err = (pred_v.float() - target_v.float()).pow(2)
        loss_fm = sq_err.mean()
        total = self.w.flow_matching * loss_fm
        metrics: Dict[str, torch.Tensor] = {"loss_fm": loss_fm}

        if product_mask is not None and self.w.product_mask_fm > 0:
            pm = product_mask.float()
            denom = pm.sum() * sq_err.shape[1] + 1e-6
            loss_prod = (sq_err * pm).sum() / denom
            total = total + self.w.product_mask_fm * loss_prod
            metrics["loss_prod_fm"] = loss_prod

        if text_mask is not None and self.w.text_mask_fm > 0:
            tm = text_mask.float()
            denom = tm.sum() * sq_err.shape[1] + 1e-6
            loss_text = (sq_err * tm).sum() / denom
            total = total + self.w.text_mask_fm * loss_text
            metrics["loss_text_fm"] = loss_text

        if product_mask is not None and self.w.product_edge_sobel > 0:
            # One-step clean estimate: x0_hat = x_t - t * pred_v
            t_view = timesteps.float().view(-1, 1, 1, 1)
            x0_hat = noisy_latents.float() - t_view * pred_v.float()
            edge_pred = self._sobel_mag(x0_hat)
            edge_gt = self._sobel_mag(clean_latents.float())
            pm = product_mask.float()
            loss_edge = ((edge_pred - edge_gt).abs() * pm).sum() / (pm.sum() + 1e-6)
            total = total + self.w.product_edge_sobel * loss_edge
            metrics["loss_prod_edge"] = loss_edge

        metrics["loss_total"] = total
        return metrics
