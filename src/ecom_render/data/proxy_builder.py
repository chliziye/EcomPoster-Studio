"""Upstream structural proxy compiler (Placement Canvas + Glyph Canvas + Anti-Leakage Aug)."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .schema import LayoutSpec


@dataclass
class CompiledProxy:
    """Compiled frame-aligned conditioning tensors passed into the generative renderer."""

    placement_canvas: Image.Image      # RGB proxy showing product silhouette/placement
    glyph_canvas: Image.Image          # RGB/grayscale crisp Chinese typography proxy
    product_mask: np.ndarray           # float32 [H, W] in [0, 1]
    text_mask: np.ndarray              # float32 [H, W] in [0, 1]
    entity_masks: Dict[str, np.ndarray]  # entity_id -> float32 [H, W]


class ProxyBuilder:
    """Compiles deterministic upstream e-commerce LayoutSpec into spatial proxy maps."""

    def __init__(
        self,
        font_paths: Optional[List[str]] = None,
        enable_anti_leakage_aug: bool = False,
        color_jitter_prob: float = 0.7,
        stroke_jitter_px: int = 1,
        seed: Optional[int] = None,
        consistent_dark_bg: bool = False,
    ) -> None:
        from ecom_render.utils.paths import default_zh_font_candidates

        self.font_paths = font_paths or [
            *default_zh_font_candidates(),
            "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        self.enable_anti_leakage_aug = enable_anti_leakage_aug
        self.color_jitter_prob = color_jitter_prob
        self.stroke_jitter_px = stroke_jitter_px
        self.consistent_dark_bg = consistent_dark_bg
        self._rng = random.Random(seed)
        self._resolved_font = self._find_font()

    def _find_font(self) -> Optional[str]:
        for fp in self.font_paths:
            if Path(fp).exists():
                return fp
        return None

    def _load_font(self, px_size: int) -> ImageFont.ImageFont:
        px_size = max(12, px_size)
        if self._resolved_font:
            try:
                return ImageFont.truetype(self._resolved_font, size=px_size)
            except Exception:
                pass
        return ImageFont.load_default()

    @staticmethod
    def _norm_to_px(bbox: Tuple[float, float, float, float], w: int, h: int) -> Tuple[int, int, int, int]:
        x1 = int(np.clip(bbox[0], 0.0, 1.0) * w)
        y1 = int(np.clip(bbox[1], 0.0, 1.0) * h)
        x2 = int(np.clip(bbox[2], 0.0, 1.0) * w)
        y2 = int(np.clip(bbox[3], 0.0, 1.0) * h)
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)

    def _sample_proxy_colors(self, override_bg: Optional[Tuple[int, int, int]] = None) -> Tuple[Tuple[int, int, int], Tuple[int, int, int]]:
        """Decorrelate proxy background/foreground colors during training to prevent color leakage."""
        if override_bg is not None:
            # Counterfactual probe mode: force a specific background color
            fg = (245, 245, 245) if sum(override_bg) < 380 else (20, 20, 20)
            return override_bg, fg
        if self.consistent_dark_bg:
            # ControlNet mode: ALWAYS crisp bright glyphs on dark canvas (never flip sign/polarity!)
            # Optional gentle dark-background jitter [0..45] decorrelates exact bg level without cancelling gradients.
            if self.enable_anti_leakage_aug and self._rng.random() < self.color_jitter_prob:
                bg_v = self._rng.randint(0, 42)
                bg = (
                    int(np.clip(bg_v + self._rng.randint(-8, 8), 0, 55)),
                    int(np.clip(bg_v + self._rng.randint(-8, 8), 0, 55)),
                    int(np.clip(bg_v + self._rng.randint(-8, 8), 0, 55)),
                )
                fg_v = self._rng.randint(230, 255)
                return bg, (fg_v, fg_v, fg_v)
            return (0, 0, 0), (255, 255, 255)
        if self.enable_anti_leakage_aug and self._rng.random() < self.color_jitter_prob:
            bg_val = self._rng.randint(15, 235)
            fg_val = 245 if bg_val < 128 else 15
            tint = (
                int(np.clip(bg_val + self._rng.randint(-20, 20), 0, 255)),
                int(np.clip(bg_val + self._rng.randint(-20, 20), 0, 255)),
                int(np.clip(bg_val + self._rng.randint(-20, 20), 0, 255)),
            )
            return tint, (fg_val, fg_val, fg_val)
        return (128, 128, 128), (245, 245, 245)

    def compile(
        self,
        layout: LayoutSpec,
        product_images: Optional[Dict[str, Image.Image]] = None,
        override_proxy_bg: Optional[Tuple[int, int, int]] = None,
    ) -> CompiledProxy:
        """Build placement proxy, glyph canvas, and entity masks."""
        w, h = layout.canvas_size
        bg_color, fg_color = self._sample_proxy_colors(override_bg=override_proxy_bg)

        placement = Image.new("RGB", (w, h), bg_color)
        glyph = Image.new("RGB", (w, h), bg_color)
        draw_p = ImageDraw.Draw(placement)
        draw_g = ImageDraw.Draw(glyph)

        product_mask = np.zeros((h, w), dtype=np.float32)
        text_mask = np.zeros((h, w), dtype=np.float32)
        entity_masks: Dict[str, np.ndarray] = {}

        # 1. Compile entity placement regions
        for ent in sorted(layout.entities, key=lambda e: e.z_order):
            x1, y1, x2, y2 = self._norm_to_px(ent.bbox, w, h)
            emask = np.zeros((h, w), dtype=np.float32)
            ref_img = (product_images or {}).get(ent.entity_id)
            if ref_img is not None:
                resized = ref_img.convert("RGBA").resize((x2 - x1, y2 - y1), Image.BICUBIC)
                alpha = np.array(resized.getchannel("A"), dtype=np.float32) / 255.0
                if alpha.max() > 0.05 and alpha.min() < 0.95:
                    emask[y1:y2, x1:x2] = alpha
                    placement.paste(resized.convert("RGB"), (x1, y1), resized.getchannel("A"))
                else:
                    emask[y1:y2, x1:x2] = 1.0
                    placement.paste(resized.convert("RGB"), (x1, y1))
            else:
                emask[y1:y2, x1:x2] = 1.0
                draw_p.rectangle([x1, y1, x2, y2], fill=(200, 200, 200), outline=fg_color, width=2)

            entity_masks[ent.entity_id] = emask
            if ent.role == "product":
                product_mask = np.maximum(product_mask, emask)

        # 2. Compile Chinese/English typography glyph canvas (supports horizontal + native vertical text)
        for tb in layout.text_boxes:
            x1, y1, x2, y2 = self._norm_to_px(tb.bbox, w, h)
            bw, bh = max(1, x2 - x1), max(1, y2 - y1)
            text_mask[y1:y2, x1:x2] = 1.0
            if not tb.text:
                continue

            stroke_w = self._rng.randint(0, self.stroke_jitter_px) if self.enable_anti_leakage_aug else 0
            is_vertical = (tb.role == "vertical") or (bh > bw * 1.35 and len(tb.text) >= 2)

            if is_vertical:
                # Native vertical column rendering (top-to-bottom per character, fitted tightly to box)
                n_chars = len(tb.text)
                char_h_target = max(10, int((bh * 0.92) / max(1, n_chars)))
                font_px = min(int(bw * 0.90), char_h_target)
                font = self._load_font(max(10, font_px))
                step_y = bh / max(1, n_chars)
                for ci, ch in enumerate(tb.text):
                    cb = draw_g.textbbox((0, 0), ch, font=font)
                    cw, ch_h = cb[2] - cb[0], cb[3] - cb[1]
                    cx = x1 + (bw - cw) // 2 - cb[0]
                    cy = int(y1 + ci * step_y + (step_y - ch_h) / 2.0) - cb[1]
                    draw_g.text((cx, cy), ch, fill=fg_color, font=font, stroke_width=stroke_w)
            else:
                # Fit horizontal font size precisely via binary search so glyph fills ~88% of target box
                lo, hi = 10, max(12, int(bh * 1.15))
                best_size = lo
                while lo <= hi:
                    mid = (lo + hi) // 2
                    f_try = self._load_font(mid)
                    bb = draw_g.textbbox((0, 0), tb.text, font=f_try)
                    tw, th = bb[2] - bb[0], bb[3] - bb[1]
                    if tw <= bw * 0.96 and th <= bh * 0.94:
                        best_size = mid
                        lo = mid + 1
                    else:
                        hi = mid - 1
                font = self._load_font(best_size)
                bb = draw_g.textbbox((0, 0), tb.text, font=font)
                tw, th = bb[2] - bb[0], bb[3] - bb[1]
                if tb.align == "left":
                    tx = x1 + 2 - bb[0]
                elif tb.align == "right":
                    tx = x2 - tw - 2 - bb[0]
                else:
                    tx = x1 + (bw - tw) // 2 - bb[0]
                ty = y1 + (bh - th) // 2 - bb[1]
                draw_g.text((tx, ty), tb.text, fill=fg_color, font=font, stroke_width=stroke_w)

        return CompiledProxy(
            placement_canvas=placement,
            glyph_canvas=glyph,
            product_mask=product_mask,
            text_mask=text_mask,
            entity_masks=entity_masks,
        )
