"""4-Dimension Evaluation Metrics including Counterfactual Leakage Rate L_g (Eq. 8 of arXiv:2612.02428)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from PIL import Image


def _mean_bg_rgb(image: Image.Image, product_mask: np.ndarray, text_mask: np.ndarray) -> np.ndarray:
    arr = np.array(image.convert("RGB"), dtype=np.float32)
    bg = (product_mask < 0.2) & (text_mask < 0.2)
    if bg.sum() < 16:
        return arr.mean(axis=(0, 1))
    return arr[bg].mean(axis=0)


def compute_counterfactual_leakage_rate(
    outputs_c: List[Image.Image],
    color_c: Tuple[int, int, int],
    color_c_prime: Tuple[int, int, int],
    product_masks: List[np.ndarray],
    text_masks: List[np.ndarray],
) -> float:
    """Compute Counterfactual Leakage Rate L_g:
        L_g = Pr[ d(Phi(Y), g(C)) < d(Phi(Y), g(C')) ]
    Ideal unbiased renderer: L_g ~= 0.50 (ignores incidental proxy color).
    Severe leakage:          L_g -> 1.00 (copies proxy color into generated scene).
    """
    assert len(outputs_c) == len(product_masks) == len(text_masks)
    if not outputs_c:
        return 0.5

    vc = np.array(color_c, dtype=np.float32)
    vp = np.array(color_c_prime, dtype=np.float32)
    leaked = 0
    for img, pm, tm in zip(outputs_c, product_masks, text_masks):
        phi = _mean_bg_rgb(img, pm, tm)
        if np.linalg.norm(phi - vc) < np.linalg.norm(phi - vp):
            leaked += 1
    return float(leaked / len(outputs_c))


def compute_strict_pass_rate(
    case_metrics: List[Dict[str, float]],
    ocr_ned_min: float = 0.95,
    product_ssim_min: float = 0.85,
    max_shift_px: float = 3.0,
) -> float:
    """Fraction of samples simultaneously satisfying typography, fidelity, and zero-drift bounds."""
    if not case_metrics:
        return 0.0
    passed = sum(
        1
        for m in case_metrics
        if m.get("ocr_ned", 0.0) >= ocr_ned_min
        and m.get("product_ssim", 0.0) >= product_ssim_min
        and m.get("shift_px", 999.0) <= max_shift_px
    )
    return float(passed / len(case_metrics))
