"""MI308X / ROCm 6.4 runtime utilities and safe SDPA configuration."""

from __future__ import annotations

import os
from typing import Any, Dict

import torch


def configure_rocm_environment(enable_aotriton_experimental: bool = True) -> torch.device:
    """Configure PyTorch runtime settings optimized for AMD Instinct MI308X (gfx942)."""
    if enable_aotriton_experimental:
        os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
    # Prefer native PyTorch SDPA (Flash / Mem-Efficient / Math) without CUDA-only extensions
    if hasattr(torch.backends, "cuda"):
        try:
            torch.backends.cuda.enable_flash_sdp(True)
            torch.backends.cuda.enable_mem_efficient_sdp(True)
            torch.backends.cuda.enable_math_sdp(True)
        except Exception:
            pass

    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("cpu")


def get_device_summary() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "torch_version": torch.__version__,
        "hip_version": getattr(torch.version, "hip", None),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["device_name"] = props.name
        info["vram_gib"] = round(props.total_memory / (1024**3), 2)
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
    return info
