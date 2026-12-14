"""High-precision e-commerce product foreground alpha matting using briaai/RMBG-1.4."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F


@dataclass
class ProductCutoutResult:
    alpha: np.ndarray                         # float32 [H, W] in [0, 1]
    rgba_crop: Image.Image                    # tightly cropped RGBA product cutout
    bbox_norm: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]
    area_ratio: float                         # foreground area / full image area
    main_cc_ratio: float                      # fraction of fg pixels in largest connected component
    passed_quality: bool


class RMBGProductMatter:
    """GPU-accelerated briaai/RMBG-1.4 foreground product extractor for Route 2."""

    def __init__(
        self,
        model_dir: Optional[str | Path] = None,
        device: Optional[torch.device] = None,
        infer_size: int = 1024,
    ) -> None:
        import importlib.util
        import sys
        import types

        from ecom_render.utils.paths import default_model_path

        model_dir = Path(model_dir) if model_dir is not None else Path(default_model_path("briaai/RMBG-1.4"))
        pkg_name = "_bria_rmbg14_pkg"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(model_dir)]
            sys.modules[pkg_name] = pkg
            for mod_file in ("MyConfig", "briarmbg"):
                spec = importlib.util.spec_from_file_location(f"{pkg_name}.{mod_file}", str(model_dir / f"{mod_file}.py"))
                mod = importlib.util.module_from_spec(spec)
                sys.modules[f"{pkg_name}.{mod_file}"] = mod
                spec.loader.exec_module(mod)
        BriaRMBG = sys.modules[f"{pkg_name}.briarmbg"].BriaRMBG

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.infer_size = infer_size
        self.model = BriaRMBG()
        sd = torch.load(str(model_dir / "model.pth"), map_location="cpu", weights_only=True)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(self.device).eval()

    @torch.no_grad()
    def extract_alpha(self, image: Image.Image) -> np.ndarray:
        """Predict clean float32 [H, W] alpha matte in [0, 1]."""
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size
        arr = np.array(rgb, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(self.device)
        t = F.interpolate(t, size=(self.infer_size, self.infer_size), mode="bilinear", align_corners=False)
        t = t - 0.5  # Official RMBG-1.4 normalization: (x/255 - 0.5) / 1.0

        outs = self.model(t)
        pred = outs[0][0]  # [1, 1, S, S]
        pred = F.interpolate(pred, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        ma, mi = pred.max(), pred.min()
        alpha = ((pred - mi) / (ma - mi + 1e-6)).squeeze().clamp(0.0, 1.0).cpu().numpy().astype(np.float32)
        return alpha

    def extract_cutout(
        self,
        image: Image.Image,
        exclude_text_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
        min_area: float = 0.06,
        max_area: float = 0.65,
        min_cc_ratio: float = 0.68,
    ) -> ProductCutoutResult:
        """Extract clean product RGBA cutout, removing any text-box overlap and tiny noise islands."""
        rgb = image.convert("RGB")
        w, h = rgb.size
        alpha = self.extract_alpha(rgb)

        # Suppress any text overlay regions (for extracting clean products from existing posters)
        if exclude_text_bboxes:
            for bx1, by1, bx2, by2 in exclude_text_bboxes:
                px1 = max(0, int(bx1 * w) - 4)
                py1 = max(0, int(by1 * h) - 4)
                px2 = min(w, int(bx2 * w) + 4)
                py2 = min(h, int(by2 * h) + 4)
                alpha[py1:py2, px1:px2] = 0.0

        # Connected-component cleanup to keep the dominant product silhouette
        bin_mask = (alpha > 0.45).astype(np.uint8)
        total_fg = int(bin_mask.sum())
        if total_fg < 64:
            empty = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            return ProductCutoutResult(alpha=np.zeros((h, w), dtype=np.float32), rgba_crop=empty, bbox_norm=(0, 0, 0, 0), area_ratio=0.0, main_cc_ratio=0.0, passed_quality=False)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_mask, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]
        best_idx = int(np.argmax(areas)) + 1
        main_area = int(areas[best_idx - 1])
        main_cc_ratio = float(main_area / max(1, total_fg))

        # Keep main component + any secondary component >= 12% of main (e.g., pair of shoes / bottle + cap)
        keep = np.zeros_like(bin_mask)
        for li in range(1, num_labels):
            if stats[li, cv2.CC_STAT_AREA] >= max(64, int(0.12 * main_area)):
                keep[labels == li] = 1
        # Dilate keep mask slightly by 3px to preserve smooth soft-alpha boundary
        keep_soft = cv2.dilate(keep, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
        alpha_clean = (alpha * keep_soft.astype(np.float32)).clip(0.0, 1.0)
        # Clean faint background haze below 0.08
        alpha_clean = np.where(alpha_clean < 0.08, 0.0, alpha_clean).astype(np.float32)

        ys, xs = np.where(alpha_clean > 0.35)
        if len(xs) < 64:
            empty = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            return ProductCutoutResult(alpha=alpha_clean, rgba_crop=empty, bbox_norm=(0, 0, 0, 0), area_ratio=0.0, main_cc_ratio=0.0, passed_quality=False)

        x1, y1 = max(0, int(xs.min()) - 2), max(0, int(ys.min()) - 2)
        x2, y2 = min(w, int(xs.max()) + 3), min(h, int(ys.max()) + 3)
        area_ratio = float((alpha_clean > 0.45).mean())
        bbox_norm = (
            round(x1 / max(1, w), 4),
            round(y1 / max(1, h), 4),
            round(x2 / max(1, w), 4),
            round(y2 / max(1, h), 4),
        )

        rgb_arr = np.array(rgb, dtype=np.uint8)
        a_u8 = (alpha_clean * 255.0).clip(0, 255).astype(np.uint8)
        rgba_full = np.dstack([rgb_arr, a_u8])
        rgba_crop = Image.fromarray(rgba_full[y1:y2, x1:x2], mode="RGBA")

        passed = (min_area <= area_ratio <= max_area) and (main_cc_ratio >= min_cc_ratio) and ((x2 - x1) >= 64) and ((y2 - y1) >= 64)
        return ProductCutoutResult(
            alpha=alpha_clean,
            rgba_crop=rgba_crop,
            bbox_norm=bbox_norm,
            area_ratio=round(area_ratio, 4),
            main_cc_ratio=round(main_cc_ratio, 4),
            passed_quality=bool(passed),
        )
