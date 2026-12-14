"""Production e-commerce inference loop: Plan -> Compile Proxy -> Render -> QC -> Local Inpaint."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional

from PIL import Image

from ecom_render.data.proxy_builder import CompiledProxy, ProxyBuilder
from ecom_render.data.schema import LayoutSpec
from ecom_render.rewards import CompositeVerifiableReward, RewardWeights


@dataclass
class RenderResult:
    image: Image.Image
    proxy: CompiledProxy
    qc_metrics: Dict[str, float]
    passed_strict_qc: bool
    repair_rounds: int


class EcomRenderPipeline:
    """Closed-loop production pipeline with automated OCR & product-fidelity self-healing."""

    def __init__(
        self,
        render_fn: Callable[[str, CompiledProxy, Dict[str, Image.Image]], Image.Image],
        inpaint_box_fn: Optional[Callable[[Image.Image, CompiledProxy, List[str]], Image.Image]] = None,
        ocr_backend: str = "rapidocr",
        ocr_threshold: float = 0.95,
        ssim_threshold: float = 0.85,
        max_repair_rounds: int = 2,
    ) -> None:
        self.render_fn = render_fn
        self.inpaint_box_fn = inpaint_box_fn
        self.proxy_builder = ProxyBuilder(enable_anti_leakage_aug=False)
        self.rewarder = CompositeVerifiableReward(RewardWeights(), ocr_backend=ocr_backend)
        self.ocr_threshold = ocr_threshold
        self.ssim_threshold = ssim_threshold
        self.max_repair_rounds = max_repair_rounds

    def generate(
        self,
        prompt: str,
        layout: LayoutSpec,
        product_images: Optional[Dict[str, Image.Image]] = None,
        override_ocr_preds: Optional[Dict[str, str]] = None,
    ) -> RenderResult:
        compiled = self.proxy_builder.compile(layout, product_images=product_images)
        img = self.render_fn(prompt, compiled, product_images or {})

        repair_rounds = 0
        while True:
            _, metrics = self.rewarder.score(
                rendered_image=img,
                placed_reference_canvas=compiled.placement_canvas,
                product_mask=compiled.product_mask,
                text_mask=compiled.text_mask,
                text_boxes=layout.text_boxes,
                override_ocr_preds=override_ocr_preds,
            )
            passed = (metrics["ocr_ned"] >= self.ocr_threshold) and (metrics["product_ssim"] >= self.ssim_threshold)
            if passed or repair_rounds >= self.max_repair_rounds or self.inpaint_box_fn is None:
                return RenderResult(
                    image=img,
                    proxy=compiled,
                    qc_metrics=metrics,
                    passed_strict_qc=passed,
                    repair_rounds=repair_rounds,
                )
            failed_ids = [tb.box_id for tb in layout.text_boxes]
            img = self.inpaint_box_fn(img, compiled, failed_ids)
            repair_rounds += 1
