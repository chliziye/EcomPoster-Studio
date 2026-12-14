"""Innovation 1: Entity-Masked In-Context Attention for drift-free multi-subject binding."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class EntityBindingConfig:
    mode: str = "soft"               # "none" | "hard" | "soft"
    bg_suppression_bias: float = 4.0  # Negative logit bias outside entity mask (soft mode)
    boundary_feather_kernel: int = 5  # Odd kernel size in latent grid for soft shadow transition


class EntityMaskedAttentionBias(nn.Module):
    """Constructs additive attention bias M[q, k] binding target spatial tokens to entity ref tokens.

    Prevents:
      1. Cross-entity attribute/logo swapping when multiple SKUs or models appear together.
      2. Background hallucination of duplicate products outside the placed product region.
      3. Harsh cut-and-paste seams (via soft boundary feathering in 'soft' mode).
    """

    def __init__(self, cfg: EntityBindingConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def _feather_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """Smooth mask edges on the latent grid so shadows & specular reflections blend naturally."""
        k = self.cfg.boundary_feather_kernel
        if k <= 1 or self.cfg.mode != "soft":
            return mask
        pad = k // 2
        # Average pooling acts as a fast, ROCm-native box blur approximation of Gaussian feathering
        return F.avg_pool2d(mask, kernel_size=k, stride=1, padding=pad)

    def build_target_to_ref_bias(
        self,
        entity_masks_latent: List[torch.Tensor],
        ref_token_counts: List[int],
        dtype: torch.dtype = torch.bfloat16,
    ) -> Optional[torch.Tensor]:
        """Build attention bias of shape [B, 1, N_target, sum(ref_token_counts)].

        Args:
            entity_masks_latent: List of E tensors, each [B, 1, H_l, W_l] in [0, 1].
            ref_token_counts: Number of reference tokens per entity (length E).
        """
        if self.cfg.mode == "none" or not entity_masks_latent:
            return None

        assert len(entity_masks_latent) == len(ref_token_counts)
        bias_chunks: List[torch.Tensor] = []

        for mask, n_ref in zip(entity_masks_latent, ref_token_counts):
            b, _, hl, wl = mask.shape
            m = self._feather_mask(mask.float()).clamp(0.0, 1.0)
            m_flat = m.view(b, 1, hl * wl, 1)  # [B, 1, N_target, 1]

            if self.cfg.mode == "hard":
                # 0 inside entity region, -inf outside
                chunk = torch.where(
                    m_flat > 0.05,
                    torch.zeros_like(m_flat),
                    torch.full_like(m_flat, float("-inf")),
                )
            elif self.cfg.mode == "soft":
                # Smooth negative bias outside mask: 0 inside, -bg_suppression_bias in background
                chunk = -(1.0 - m_flat) * self.cfg.bg_suppression_bias
            else:
                raise ValueError(f"Unsupported entity_binding.mode: {self.cfg.mode}")

            bias_chunks.append(chunk.expand(b, 1, hl * wl, n_ref))

        return torch.cat(bias_chunks, dim=-1).to(dtype=dtype)


def apply_entity_bound_sdpa(
    q_target: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    target_to_ref_bias: Optional[torch.Tensor] = None,
    ref_offset: int = 0,
) -> torch.Tensor:
    """ROCm-native PyTorch SDPA with optional additive entity-binding bias on reference keys.

    Shapes:
        q_target: [B, H, N_q, D]
        k_all, v_all: [B, H, N_k, D]
        target_to_ref_bias: [B, 1, N_q, N_ref] placed starting at key index `ref_offset`
    """
    attn_mask: Optional[torch.Tensor] = None
    if target_to_ref_bias is not None:
        b, _, nq, _ = q_target.shape
        nk = k_all.shape[2]
        n_ref = target_to_ref_bias.shape[-1]
        attn_mask = torch.zeros((b, 1, nq, nk), device=q_target.device, dtype=q_target.dtype)
        attn_mask[:, :, :, ref_offset : ref_offset + n_ref] = target_to_ref_bias.to(
            device=q_target.device, dtype=q_target.dtype
        )
    return F.scaled_dot_product_attention(q_target, k_all, v_all, attn_mask=attn_mask)
