"""Unified data schema for E-Commerce Generative Rendering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple


BBoxNorm = Tuple[float, float, float, float]  # (x1, y1, x2, y2) normalized in [0, 1]


@dataclass
class EntityBox:
    """Spatial placement and identity binding of a product, model, or prop."""

    entity_id: str
    role: str  # "product" | "accessory" | "logo" | "model"
    bbox: BBoxNorm
    ref_image_path: Optional[str] = None
    preserve_pixels: bool = True
    z_order: int = 1


@dataclass
class TextBoxSpec:
    """Precise Chinese/English typography region specification."""

    box_id: str
    text: str
    bbox: BBoxNorm
    role: str = "headline"  # "headline" | "subtitle" | "price" | "badge"
    align: str = "center"  # "left" | "center" | "right"
    font_size_ratio: Optional[float] = None
    color_hint: Optional[str] = None  # Soft semantic hint, e.g. "metallic gold"


@dataclass
class LayoutSpec:
    """Complete upstream deterministic layout contract."""

    canvas_size: Tuple[int, int] = (1024, 1024)  # (width, height)
    entities: List[EntityBox] = field(default_factory=list)
    text_boxes: List[TextBoxSpec] = field(default_factory=list)
    brand_hex_colors: List[str] = field(default_factory=list)


@dataclass
class EcomRenderSample:
    """One paired training/evaluation sample for EcomGenRender."""

    sample_id: str
    prompt: str
    layout: LayoutSpec
    target_image_path: Optional[str] = None
    source_dataset: str = "custom"
    meta: Dict[str, Any] = field(default_factory=dict)
