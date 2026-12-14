"""Upstream e-commerce layout planner: converts product + copy into deterministic LayoutSpec."""

from __future__ import annotations

from typing import List, Optional, Tuple

from ecom_render.data.schema import EntityBox, LayoutSpec, TextBoxSpec


class EcomLayoutPlanner:
    """Generates non-overlapping commercial poster layouts (rule templates; extensible to MLLM)."""

    TEMPLATES = {
        "hero_center": {
            "product": (0.22, 0.32, 0.78, 0.88),
            "headline": (0.08, 0.06, 0.92, 0.18),
            "subtitle": (0.14, 0.19, 0.86, 0.26),
            "price": (0.28, 0.89, 0.72, 0.97),
        },
        "left_product_right_copy": {
            "product": (0.06, 0.18, 0.50, 0.86),
            "headline": (0.54, 0.22, 0.94, 0.38),
            "subtitle": (0.54, 0.42, 0.94, 0.54),
            "price": (0.56, 0.62, 0.92, 0.76),
        },
    }

    def plan(
        self,
        product_id: str,
        headline: str,
        subtitle: Optional[str] = None,
        price_text: Optional[str] = None,
        product_ref_path: Optional[str] = None,
        template: str = "hero_center",
        canvas_size: Tuple[int, int] = (1024, 1024),
        brand_hex_colors: Optional[List[str]] = None,
    ) -> LayoutSpec:
        tpl = self.TEMPLATES.get(template, self.TEMPLATES["hero_center"])
        entities = [
            EntityBox(
                entity_id=product_id,
                role="product",
                bbox=tpl["product"],
                ref_image_path=product_ref_path,
                preserve_pixels=True,
                z_order=2,
            )
        ]
        text_boxes: List[TextBoxSpec] = [
            TextBoxSpec(box_id="headline", text=headline, bbox=tpl["headline"], role="headline", align="center")
        ]
        if subtitle:
            text_boxes.append(
                TextBoxSpec(box_id="subtitle", text=subtitle, bbox=tpl["subtitle"], role="subtitle", align="center")
            )
        if price_text:
            text_boxes.append(
                TextBoxSpec(box_id="price", text=price_text, bbox=tpl["price"], role="price", align="center")
            )
        return LayoutSpec(
            canvas_size=canvas_size,
            entities=entities,
            text_boxes=text_boxes,
            brand_hex_colors=brand_hex_colors or [],
        )
