"""Product subject fidelity & pixel-drift scorer inside product_mask."""

from __future__ import annotations

from typing import Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def masked_ssim(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray) -> float:
    """Compute structural similarity restricted strictly to the placed product mask."""
    valid = mask > 0.5
    if valid.sum() < 16:
        return 1.0
    a = img_a.astype(np.float32)[valid] / 255.0
    b = img_b.astype(np.float32)[valid] / 255.0
    mu_a, mu_b = a.mean(), b.mean()
    var_a = ((a - mu_a) ** 2).mean()
    var_b = ((b - mu_b) ** 2).mean()
    cov_ab = ((a - mu_a) * (b - mu_b)).mean()
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / ((mu_a**2 + mu_b**2 + c1) * (var_a + var_b + c2))
    return float(np.clip(ssim, 0.0, 1.0))


def estimate_pixel_shift(img_a: np.ndarray, img_b: np.ndarray, mask: np.ndarray) -> float:
    """Estimate sub-pixel translational drift (in pixels) via phase correlation inside the product box."""
    ys, xs = np.where(mask > 0.5)
    if len(xs) < 16:
        return 0.0
    y1, y2, x1, x2 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    if (y2 - y1) < 16 or (x2 - x1) < 16:
        return 0.0
    ga = cv2.cvtColor(img_a[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(img_b[y1:y2, x1:x2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    return float(np.hypot(dx, dy))


class ProductFidelityScorer:
    """Measures product logo/geometry preservation and edit-drift inside product_mask."""

    def score(
        self,
        rendered_image: Image.Image,
        placed_reference_canvas: Image.Image,
        product_mask: np.ndarray,
    ) -> Tuple[float, Dict[str, float]]:
        arr_r = np.array(rendered_image.convert("RGB"))
        arr_p = np.array(placed_reference_canvas.convert("RGB").resize(rendered_image.size, Image.BICUBIC))
        if product_mask.shape[:2] != arr_r.shape[:2]:
            mask = cv2.resize(product_mask.astype(np.float32), (arr_r.shape[1], arr_r.shape[0]))
        else:
            mask = product_mask.astype(np.float32)

        ssim_val = masked_ssim(arr_r, arr_p, mask)
        shift_px = estimate_pixel_shift(arr_r, arr_p, mask)
        shift_score = float(np.exp(-shift_px / 8.0))
        combined = 0.7 * ssim_val + 0.3 * shift_score
        return combined, {
            "product_ssim": ssim_val,
            "shift_px": shift_px,
            "fidelity_score": combined,
        }
