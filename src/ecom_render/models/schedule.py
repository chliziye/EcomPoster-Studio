"""Innovation 2: Denoising-time condition strength scheduler to prevent proxy leakage."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class ConditionScheduleConfig:
    proxy_cutoff_t: float = 0.35       # Flow-matching t in [0, 1] (1=noise, 0=clean)
    proxy_decay_mode: str = "cosine"   # "hard" | "linear" | "cosine"
    product_ref_always_on: bool = True


class ConditionStrengthScheduler:
    """Controls how strongly structural proxies (glyph/placement) act across denoising timesteps.

    High-noise timesteps (t >= cutoff): strong structural guidance locks layout & typography.
    Low-noise timesteps (t < cutoff): guidance decays so the video/image prior renders realistic
    lighting, glass reflections, contact shadows, and artistic font materials without copying
    raw proxy flat shading.
    """

    def __init__(self, cfg: ConditionScheduleConfig) -> None:
        self.cfg = cfg

    def proxy_weight(self, t: float | torch.Tensor) -> torch.Tensor:
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        cut = float(self.cfg.proxy_cutoff_t)
        if cut <= 0.0:
            return torch.ones_like(t_tensor)

        if self.cfg.proxy_decay_mode == "hard":
            return (t_tensor >= cut).to(torch.float32)

        # Progress within decay band [0, cut]
        ratio = (t_tensor / max(cut, 1e-6)).clamp(0.0, 1.0)
        if self.cfg.proxy_decay_mode == "linear":
            return torch.where(t_tensor >= cut, torch.ones_like(t_tensor), ratio)
        if self.cfg.proxy_decay_mode == "cosine":
            decayed = 0.5 * (1.0 - torch.cos(math.pi * ratio))
            return torch.where(t_tensor >= cut, torch.ones_like(t_tensor), decayed)
        raise ValueError(f"Unknown proxy_decay_mode: {self.cfg.proxy_decay_mode}")

    def product_ref_weight(self, t: float | torch.Tensor) -> torch.Tensor:
        t_tensor = torch.as_tensor(t, dtype=torch.float32)
        if self.cfg.product_ref_always_on:
            return torch.ones_like(t_tensor)
        return self.proxy_weight(t_tensor)
