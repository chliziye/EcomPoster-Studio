"""Lightweight, dependency-free PyTorch LoRA injector for ZImageTransformer2DModel (Route 2 Harmonization).

Injects rank-r LoRA strictly into `layers.<idx>.attention.{to_q,to_k,to_v,to_out.0}` while keeping
shared ControlNet submodules (noise_refiner, context_refiner, embedders) 100% untouched.
Keeps LoRA A/B master weights in fp32 and casts cleanly to activation dtype during forward.
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Dict, List, Tuple

from safetensors.torch import load_file, save_file
import torch
import torch.nn as nn
import torch.nn.functional as F


TARGET_PATTERN = re.compile(r"^layers\.\d+\.attention\.(to_q|to_k|to_v|to_out\.0)$")


class Route2LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with fp32 LoRA low-rank residual (scale = alpha / r)."""

    def __init__(self, base_linear: nn.Linear, rank: int = 32, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scale = self.alpha / float(max(1, rank))
        self.enabled = True

        dev = base_linear.weight.device
        self.lora_a = nn.Parameter(torch.empty((rank, base_linear.in_features), device=dev, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base_linear.out_features, rank), device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        # Compute LoRA delta in matching dtype with exact scale
        xa = F.linear(x, self.lora_a.to(dtype=x.dtype))
        delta = F.linear(xa, self.lora_b.to(dtype=x.dtype))
        return out + delta * self.scale


def inject_route2_lora(
    transformer: nn.Module,
    rank: int = 32,
    alpha: float = 32.0,
) -> List[nn.Parameter]:
    """Replace matching transformer.layers attention nn.Linear modules with Route2LoRALinear."""
    replaced = 0
    trainable: List[nn.Parameter] = []
    targets: List[Tuple[str, nn.Linear]] = []
    for name, mod in transformer.named_modules():
        if isinstance(mod, nn.Linear) and TARGET_PATTERN.match(name):
            targets.append((name, mod))

    for full_name, linear_mod in targets:
        parts = full_name.split(".")
        parent = transformer
        for part in parts[:-1]:
            parent = getattr(parent, part)
        attr = parts[-1]
        wrapped = Route2LoRALinear(linear_mod, rank=rank, alpha=alpha)
        if isinstance(parent, (nn.ModuleList, nn.Sequential)):
            parent[int(attr)] = wrapped
        else:
            setattr(parent, attr, wrapped)
        trainable.extend([wrapped.lora_a, wrapped.lora_b])
        replaced += 1

    if replaced == 0:
        raise RuntimeError("inject_route2_lora matched 0 attention linear layers!")
    return trainable


def save_route2_lora(transformer: nn.Module, save_dir: str | Path, rank: int = 32, alpha: float = 32.0) -> Path:
    """Save compact bf16 LoRA A/B weights + JSON config."""
    import json

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sd: Dict[str, torch.Tensor] = {}
    for name, mod in transformer.named_modules():
        if isinstance(mod, Route2LoRALinear):
            sd[f"{name}.lora_a"] = mod.lora_a.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            sd[f"{name}.lora_b"] = mod.lora_b.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    save_file(sd, str(out_dir / "route2_lora.safetensors"))
    (out_dir / "lora_config.json").write_text(
        json.dumps({"rank": rank, "alpha": alpha, "num_tensors": len(sd)}, indent=2), encoding="utf-8"
    )
    return out_dir


def load_route2_lora(transformer: nn.Module, load_dir: str | Path, scale_mult: float = 1.0) -> int:
    """Inject Route2LoRALinear wrappers and load trained weights from save_dir."""
    import json

    d = Path(load_dir)
    cfg = json.loads((d / "lora_config.json").read_text(encoding="utf-8"))
    inject_route2_lora(transformer, rank=int(cfg["rank"]), alpha=float(cfg["alpha"]) * scale_mult)
    sd = load_file(str(d / "route2_lora.safetensors"))
    loaded = 0
    for name, mod in transformer.named_modules():
        if isinstance(mod, Route2LoRALinear):
            ka, kb = f"{name}.lora_a", f"{name}.lora_b"
            if ka in sd and kb in sd:
                with torch.no_grad():
                    mod.lora_a.copy_(sd[ka].to(device=mod.lora_a.device, dtype=mod.lora_a.dtype))
                    mod.lora_b.copy_(sd[kb].to(device=mod.lora_b.device, dtype=mod.lora_b.dtype))
                loaded += 1
    if loaded == 0:
        raise RuntimeError(f"load_route2_lora loaded 0 modules from {load_dir}")
    return loaded
