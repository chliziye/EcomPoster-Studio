"""Composite verifiable reward module uniting OCR, product fidelity, and anti-leakage."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from ecom_render.data.schema import TextBoxSpec
from .fidelity_reward import ProductFidelityScorer
from .ocr_reward import OCRRewardScorer


@dataclass
class RewardWeights:
    ocr_weight: float = 0.40
    product_fidelity_weight: float = 0.35
    layout_adherence_weight: float = 0.15
    anti_leakage_weight: float = 0.10


class CompositeVerifiableReward:
    """Computes zero-human-label verifiable reward for Stage 3 GRPO and inference QC."""

    def __init__(self, weights: RewardWeights, ocr_backend: str = "rapidocr") -> None:
        self.w = weights
        self.ocr_scorer = OCRRewardScorer(backend=ocr_backend)
        self.fidelity_scorer = ProductFidelityScorer()

    @staticmethod
    def _anti_leakage_bg_score(
        rendered_image: Image.Image,
        proxy_bg_rgb: Tuple[int, int, int],
        product_mask: np.ndarray,
        text_mask: np.ndarray,
    ) -> float:
        """Penalize rendered backgrounds that literally copy the raw flat proxy background color."""
        arr = np.array(rendered_image.convert("RGB"), dtype=np.float32)
        bg_region = (product_mask < 0.2) & (text_mask < 0.2)
        if bg_region.sum() < 16:
            return 1.0
        bg_pixels = arr[bg_region]
        target_bg = np.array(proxy_bg_rgb, dtype=np.float32)
        mean_dist = float(np.linalg.norm(bg_pixels - target_bg, axis=-1).mean())
        # Distance >= 45 in RGB space implies the model synthesized a genuine scene rather than copying flat gray
        return float(np.clip(mean_dist / 45.0, 0.0, 1.0))

    def score(
        self,
        rendered_image: Image.Image,
        placed_reference_canvas: Image.Image,
        product_mask: np.ndarray,
        text_mask: np.ndarray,
        text_boxes: List[TextBoxSpec],
        proxy_bg_rgb: Tuple[int, int, int] = (128, 128, 128),
        override_ocr_preds: Optional[Dict[str, str]] = None,
    ) -> Tuple[float, Dict[str, float]]:
        ocr_score, per_box = self.ocr_scorer.score(rendered_image, text_boxes, override_preds=override_ocr_preds)
        fid_score, fid_details = self.fidelity_scorer.score(rendered_image, placed_reference_canvas, product_mask)
        anti_leak = self._anti_leakage_bg_score(rendered_image, proxy_bg_rgb, product_mask, text_mask)
        layout_score = 1.0 - min(1.0, fid_details["shift_px"] / 20.0)

        total = (
            self.w.ocr_weight * ocr_score
            + self.w.product_fidelity_weight * fid_score
            + self.w.layout_adherence_weight * layout_score
            + self.w.anti_leakage_weight * anti_leak
        )
        details: Dict[str, float] = {
            "total_reward": float(total),
            "ocr_ned": float(ocr_score),
            "product_ssim": float(fid_details["product_ssim"]),
            "shift_px": float(fid_details["shift_px"]),
            "layout_score": float(layout_score),
            "anti_leakage_score": float(anti_leak),
            "num_failed_text_boxes": float(sum(1 for v in per_box.values() if v < 0.95)),
        }
        return float(total), details
