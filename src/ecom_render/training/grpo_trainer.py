"""Stage 3: Verifiable-Reward GRPO Post-Training (RLVR) tailored for 192GB MI308X."""

from __future__ import annotations

import argparse
from typing import Any, Dict, Tuple

import torch

from ecom_render.utils import configure_rocm_environment, get_device_summary, load_config


def compute_grpo_advantages(rewards: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Group-relative advantage normalization: rewards shape [num_prompts, group_size]."""
    mean = rewards.mean(dim=-1, keepdim=True)
    std = rewards.std(dim=-1, keepdim=True, unbiased=False)
    return (rewards - mean) / (std + eps)


def grpo_clipped_objective(
    logp_new: torch.Tensor,
    logp_old: torch.Tensor,
    logp_ref: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float = 0.2,
    kl_beta: float = 0.02,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Standard GRPO surrogate loss with KL penalty against the Stage 2 reference policy."""
    ratio = torch.exp(logp_new - logp_old)
    unclipped = ratio * advantages
    clipped = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    surr = torch.minimum(unclipped, clipped).mean()

    # Unbiased approximate KL(pi_new || pi_ref) >= 0
    kl_div = (torch.exp(logp_ref - logp_new) - (logp_ref - logp_new) - 1.0).mean()
    loss = -surr + kl_beta * kl_div
    return loss, {
        "grpo_loss": float(loss.item()),
        "surrogate": float(surr.item()),
        "kl_div": float(kl_div.item()),
        "mean_ratio": float(ratio.mean().item()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender Stage 3 GRPO Trainer")
    parser.add_argument("--config", required=True, help="Path to GRPO YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Verify GRPO advantage & loss on MI308X")
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = configure_rocm_environment()
    print(f"[EcomGRPOTrainer] Config={cfg['experiment']['name']} | Device={get_device_summary()}")

    if args.dry_run:
        p = int(cfg["grpo"]["prompts_per_step"])
        g = int(cfg["grpo"]["group_size"])
        rewards = torch.rand((p, g), device=device)
        adv = compute_grpo_advantages(rewards)
        logp_old = torch.randn((p, g), device=device)
        logp_ref = logp_old + 0.05 * torch.randn_like(logp_old)
        logp_new = (logp_old + 0.02 * torch.randn_like(logp_old)).requires_grad_(True)
        loss, stats = grpo_clipped_objective(
            logp_new,
            logp_old,
            logp_ref,
            adv,
            clip_eps=float(cfg["grpo"]["clip_eps"]),
            kl_beta=float(cfg["grpo"]["kl_beta"]),
        )
        loss.backward()
        print(f"[EcomGRPOTrainer] Dry-run OK: {stats} | grad_norm={float(logp_new.grad.norm().item()):.4f}")


if __name__ == "__main__":
    main()
