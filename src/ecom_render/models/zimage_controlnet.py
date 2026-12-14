"""Native diffusers 0.41+ ZImageControlNetModel utilities for Route 1 pixel-aligned typography."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn


SHARED_TRANSFORMER_ATTRS = (
    "t_scale",
    "t_embedder",
    "all_x_embedder",
    "cap_embedder",
    "rope_embedder",
    "noise_refiner",
    "context_refiner",
    "x_pad_token",
    "cap_pad_token",
)

OWN_CONTROLNET_SUBMODULES = (
    "control_layers",
    "control_all_x_embedder",
    "control_noise_refiner",
)


def build_zimage_controlnet(
    transformer: nn.Module,
    control_layers_places: Sequence[int] = (0, 5, 10, 15, 20, 25),
    copy_from_transformer: bool = True,
    dtype: torch.dtype = torch.bfloat16,
    device: Optional[torch.device] = None,
) -> nn.Module:
    """Create a ZImageControlNetModel initialized from pretrained Z-Image transformer blocks.

    Key properties:
      1. Pretrained weights from transformer.all_x_embedder, transformer.noise_refiner, and
         transformer.layers[i] are copied into the control branch for rapid typography convergence.
      2. Zero-initialized before_proj (block 0) and after_proj (every control block) stay exact
         zero at step 0 so pretrained Z-Image aesthetics are 100% preserved initially.
      3. Shared transformer modules attached via from_transformer() are frozen; ONLY the three
         ControlNet-owned submodules (control_layers, control_all_x_embedder, control_noise_refiner)
         have requires_grad=True.
    """
    from diffusers import ZImageControlNetModel

    cfg = transformer.config
    places = list(control_layers_places)
    assert 0 in places, "control_layers_places must contain layer 0"

    controlnet = ZImageControlNetModel(
        control_layers_places=places,
        control_refiner_layers_places=None,
        control_in_dim=int(getattr(cfg, "in_channels", 16)),
        add_control_noise_refiner=None,
        all_patch_size=tuple(getattr(cfg, "all_patch_size", (2,))),
        all_f_patch_size=tuple(getattr(cfg, "all_f_patch_size", (1,))),
        dim=int(getattr(cfg, "dim", 3840)),
        n_refiner_layers=int(getattr(cfg, "n_refiner_layers", 2)),
        n_heads=int(getattr(cfg, "n_heads", 30)),
        n_kv_heads=int(getattr(cfg, "n_kv_heads", 30)),
        norm_eps=float(getattr(cfg, "norm_eps", 1e-5)),
        qk_norm=bool(getattr(cfg, "qk_norm", True)),
    )

    if copy_from_transformer:
        with torch.no_grad():
            # 1. Copy patch embedder
            controlnet.control_all_x_embedder.load_state_dict(transformer.all_x_embedder.state_dict(), strict=True)
            # 2. Copy noise refiner blocks
            controlnet.control_noise_refiner.load_state_dict(transformer.noise_refiner.state_dict(), strict=True)
            # 3. Copy matching main DiT layers while keeping before_proj / after_proj zero-initialized
            for idx, layer_place in enumerate(places):
                src_sd = transformer.layers[layer_place].state_dict()
                missing, unexpected = controlnet.control_layers[idx].load_state_dict(src_sd, strict=False)
                # Verify only before_proj / after_proj were missing (expected zero-init layers)
                bad_missing = [k for k in missing if not (k.startswith("before_proj.") or k.startswith("after_proj."))]
                if bad_missing:
                    raise RuntimeError(f"Unexpected missing keys copying layer {layer_place}: {bad_missing}")
                if unexpected:
                    raise RuntimeError(f"Unexpected extra keys copying layer {layer_place}: {unexpected}")
                # Initialize before_proj to 0.5*I (avoiding 0x0 double-zero bottleneck!) while keeping
                # after_proj strictly ZERO so step-0 residual added to frozen backbone is still exact 0.0!
                blk = controlnet.control_layers[idx]
                if hasattr(blk, "before_proj"):
                    nn.init.eye_(blk.before_proj.weight)
                    blk.before_proj.weight.mul_(0.5)
                    nn.init.zeros_(blk.before_proj.bias)
                nn.init.zeros_(blk.after_proj.weight)
                nn.init.zeros_(blk.after_proj.bias)

    target_device = device or next(transformer.parameters()).device
    # Keep ControlNet-owned trainable weights in fp32 (master weights) when dtype=torch.float32
    # while transformer + shared modules stay bf16 under autocast(bfloat16) for zero AdamW underflow!
    controlnet.to(device=target_device, dtype=dtype)

    # Bind shared transformer embeddings / refiners (read-only, frozen)
    ZImageControlNetModel.from_transformer(controlnet, transformer)

    # Workaround diffusers 0.41 ZImageControlNetModel missing default gradient_checkpointing attr
    if not hasattr(controlnet, "gradient_checkpointing"):
        controlnet.gradient_checkpointing = False

    # Enforce strict freeze on shared modules and trainable-only on ControlNet's own modules
    controlnet.requires_grad_(False)
    for name in OWN_CONTROLNET_SUBMODULES:
        mod = getattr(controlnet, name, None)
        if mod is not None:
            mod.requires_grad_(True)

    return controlnet


def get_controlnet_trainable_params(controlnet: nn.Module) -> List[nn.Parameter]:
    """Return strictly the ControlNet-owned trainable parameters (excluding shared transformer refs)."""
    params: List[nn.Parameter] = []
    seen = set()
    for name in OWN_CONTROLNET_SUBMODULES:
        mod = getattr(controlnet, name, None)
        if mod is None:
            continue
        for p in mod.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                params.append(p)
    return params


def save_zimage_controlnet_clean(
    controlnet: nn.Module,
    transformer: nn.Module,
    save_dir: str | Path,
    save_dtype: torch.dtype = torch.bfloat16,
) -> Path:
    """Save ONLY ControlNet-owned weights in compact bf16 without mutating live fp32 master weights."""
    from diffusers import ZImageControlNetModel
    from safetensors.torch import save_file

    out_dir = Path(save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Temporarily detach shared transformer modules so config & state_dict reflect ONLY ControlNet
    for attr in SHARED_TRANSFORMER_ATTRS:
        setattr(controlnet, attr, None)
    try:
        controlnet.save_config(str(out_dir))
        bf16_sd = {
            k: v.detach().to(device="cpu", dtype=save_dtype).contiguous()
            for k, v in controlnet.state_dict().items()
        }
        save_file(bf16_sd, str(out_dir / "diffusion_pytorch_model.safetensors"))
    finally:
        ZImageControlNetModel.from_transformer(controlnet, transformer)

    return out_dir


def load_zimage_controlnet_pipeline(
    base_model_path: str | Path,
    controlnet_path: str | Path,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
):
    """Load a clean diffusers ZImageControlNetPipeline from base Z-Image + trained ControlNet checkpoint."""
    from diffusers import ZImageControlNetModel, ZImageControlNetPipeline

    controlnet = ZImageControlNetModel.from_pretrained(str(controlnet_path), torch_dtype=dtype)
    pipe = ZImageControlNetPipeline.from_pretrained(
        str(base_model_path),
        controlnet=controlnet,
        torch_dtype=dtype,
    )
    ZImageControlNetModel.from_transformer(pipe.controlnet, pipe.transformer)
    pipe.to(device)
    from ecom_render.models.dual_scale_glyph import load_dual_scale_encoder
    pipe.dual_scale_encoder = load_dual_scale_encoder(controlnet_path, device=device, dtype=dtype)
    if pipe.dual_scale_encoder is not None:
        pipe.dual_scale_encoder.eval()
    return pipe
