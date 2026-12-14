"""Dual-Horizon Commercial Evaluation Metrics for Route 2 (Legacy Strict Pass + W1 Category-Aware & Structural Metrics)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ecom_render.data import HighRecallEcomOCR, TextBoxSpec
from ecom_render.eval.benchmark_utils import evaluate_generated_image
from ecom_render.rewards.fidelity_reward import estimate_pixel_shift, masked_ssim


def wilson_ci_95(k: float, n: int) -> Tuple[float, float]:
    """95% Wilson score confidence interval for binary pass rate k/n."""
    if n <= 0:
        return (0.0, 0.0)
    z = 1.959964
    p = max(0.0, min(1.0, k / n))
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def structural_gradient_ssim(img_a: np.ndarray, img_b: np.ndarray, alpha: np.ndarray) -> float:
    """Lighting-invariant gradient-domain SSIM inside product alpha (does NOT penalize valid relighting!)."""
    ga = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gb = cv2.cvtColor(img_b, cv2.COLOR_RGB2GRAY).astype(np.float32)
    mag_a = np.sqrt(cv2.Sobel(ga, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(ga, cv2.CV_32F, 0, 1, ksize=3) ** 2 + 1e-6)
    mag_b = np.sqrt(cv2.Sobel(gb, cv2.CV_32F, 1, 0, ksize=3) ** 2 + cv2.Sobel(gb, cv2.CV_32F, 0, 1, ksize=3) ** 2 + 1e-6)
    scale = max(45.0, float(np.percentile(mag_b[alpha > 0.5], 99)) if (alpha > 0.5).sum() > 20 else 100.0)
    na = np.clip(mag_a / scale * 255.0, 0, 255).astype(np.uint8)
    nb = np.clip(mag_b / scale * 255.0, 0, 255).astype(np.uint8)
    return float(masked_ssim(np.stack([na] * 3, axis=-1), np.stack([nb] * 3, axis=-1), alpha))


def place_product_on_canvas(
    product_rgba: Image.Image,
    canvas_size: Tuple[int, int],
    target_bbox: Tuple[float, float, float, float],
    bg_color: Tuple[int, int, int] = (128, 128, 128),
) -> Tuple[Image.Image, np.ndarray, Tuple[int, int, int, int]]:
    """Place RGBA product preserving exact aspect ratio inside target_bbox; returns (RGB canvas, float32 alpha, px_bbox)."""
    cw, ch = canvas_size
    bx1 = int(np.clip(target_bbox[0], 0.0, 1.0) * cw)
    by1 = int(np.clip(target_bbox[1], 0.0, 1.0) * ch)
    bx2 = max(bx1 + 16, int(np.clip(target_bbox[2], 0.0, 1.0) * cw))
    by2 = max(by1 + 16, int(np.clip(target_bbox[3], 0.0, 1.0) * ch))
    box_w, box_h = bx2 - bx1, by2 - by1

    rgba = product_rgba.convert("RGBA")
    pw, ph = rgba.size
    scale = min(box_w / max(1, pw), box_h / max(1, ph))
    nw = max(16, int(round(pw * scale)))
    nh = max(16, int(round(ph * scale)))
    resized = rgba.resize((nw, nh), Image.LANCZOS)

    px1 = bx1 + (box_w - nw) // 2
    py1 = by2 - nh
    px2 = min(cw, px1 + nw)
    py2 = min(ch, py1 + nh)
    if px1 < 0:
        px1 = 0
        px2 = min(cw, nw)
    if py1 < 0:
        py1 = 0
        py2 = min(ch, nh)
    resized = resized.resize((px2 - px1, py2 - py1), Image.LANCZOS)

    canvas = Image.new("RGB", (cw, ch), bg_color)
    canvas.paste(resized.convert("RGB"), (px1, py1), resized.getchannel("A"))
    alpha_full = np.zeros((ch, cw), dtype=np.float32)
    alpha_full[py1:py2, px1:px2] = np.array(resized.getchannel("A"), dtype=np.float32) / 255.0
    return canvas, alpha_full, (px1, py1, px2, py2)


def compute_harmonization_metrics(
    rendered: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
) -> Dict[str, float]:
    """Measure real-world visual integration: legacy shadow, tight 2% contact-band AO, rim seam, LAB delta."""
    arr = np.array(rendered.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if alpha_mask.shape != (h, w):
        alpha = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        alpha = alpha_mask.astype(np.float32)

    gray = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32)
    bin_m = (alpha > 0.5).astype(np.uint8)
    k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

    # 1. Rim Seam Ratio
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy + 1e-6)
    dil5 = cv2.dilate(bin_m, k5)
    ero5 = cv2.erode(bin_m, k5)
    ring_edge = (dil5 > 0) & (ero5 == 0)
    ring_near = ((cv2.dilate(bin_m, k15) > 0) & (dil5 == 0)) | ((ero5 > 0) & (cv2.erode(bin_m, k15) == 0))
    edge_grad = float(gmag[ring_edge].mean()) if ring_edge.sum() >= 16 else 0.0
    near_grad = float(gmag[ring_near].mean()) if ring_near.sum() >= 16 else 1.0
    rim_seam_ratio = float(edge_grad / max(8.0, near_grad))

    # 2. Legacy Grounded Contact Shadow Score (kept bit-identical for historical comparability!)
    x1, y1, x2, y2 = px_bbox
    pw, ph = max(1, x2 - x1), max(1, y2 - y1)
    sh_x1 = max(0, x1 + int(0.08 * pw))
    sh_x2 = min(w, x2 - int(0.08 * pw))
    sh_y1 = max(0, y2 - int(0.02 * ph))
    sh_y2 = min(h, y2 + max(12, int(0.09 * ph)))

    under_mask = np.zeros((h, w), dtype=bool)
    under_mask[sh_y1:sh_y2, sh_x1:sh_x2] = True
    under_mask &= (alpha < 0.20)

    ref_band = np.zeros((h, w), dtype=bool)
    rb_y1 = max(0, y2 - int(0.05 * ph))
    rb_y2 = min(h, y2 + max(24, int(0.18 * ph)))
    ref_band[rb_y1:rb_y2, :] = True
    ref_band &= (~under_mask) & (alpha < 0.15)
    if under_mask.sum() >= 32 and ref_band.sum() >= 64:
        under_lum = float(gray[under_mask].mean())
        ref_lum = float(gray[ref_band].mean())
        shadow_grounding = float((ref_lum - under_lum) / max(35.0, ref_lum))
    else:
        shadow_grounding = 0.0

    # 2b. Tight 2.5% Contact-Band AO Shadow (GLM-5.4 metric: directly under actual bottom contact pixels!)
    cb_top = max(y1, y2 - max(8, int(0.04 * ph)))
    contact_src = np.zeros((h, w), dtype=np.uint8)
    contact_src[cb_top:y2, x1:x2] = bin_m[cb_top:y2, x1:x2]
    k_cb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, max(11, int(0.03 * h) | 1)))
    cb_zone = (cv2.dilate(contact_src, k_cb) > 0) & (alpha < 0.20)
    cb_zone[: max(0, y2 - 4), :] = False
    cb_zone[min(h, y2 + max(16, int(0.03 * h))) :, :] = False
    if cb_zone.sum() >= 20 and ref_band.sum() >= 64:
        cb_lum = float(gray[cb_zone].mean())
        ref_lum2 = float(gray[ref_band & (~cb_zone)].mean()) if (ref_band & (~cb_zone)).sum() >= 32 else float(gray[ref_band].mean())
        contact_band_shadow = float((ref_lum2 - cb_lum) / max(35.0, ref_lum2))
    else:
        contact_band_shadow = shadow_grounding

    # 3. Color/Lighting Harmony: LAB (a*, b*) chroma-temp distance
    lab = cv2.cvtColor(arr.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    prod_outer = (bin_m > 0) & (cv2.erode(bin_m, k15) == 0)
    bg_near = (cv2.dilate(bin_m, k31) > 0) & (cv2.dilate(bin_m, k5) == 0)
    if prod_outer.sum() >= 32 and bg_near.sum() >= 32:
        ab_prod = lab[prod_outer][:, 1:3].mean(axis=0)
        ab_bg = lab[bg_near][:, 1:3].mean(axis=0)
        color_harmony_delta = float(np.linalg.norm(ab_prod - ab_bg))
    else:
        color_harmony_delta = 0.0

    return {
        "rim_seam_ratio": round(rim_seam_ratio, 3),
        "shadow_grounding": round(shadow_grounding, 4),
        "contact_band_shadow": round(contact_band_shadow, 4),
        "color_harmony_delta": round(color_harmony_delta, 2),
    }


class Route2CommercialEvaluator:
    """Evaluates Route 2 posters on BOTH Legacy Strict Pass and W1 Category-Aware Commercial Pass."""

    def __init__(
        self,
        dino_dir: Optional[str | Path] = None,
        device: Optional[torch.device] = None,
        ocr: Optional[HighRecallEcomOCR] = None,
    ) -> None:
        from transformers import AutoImageProcessor, AutoModel
        import lpips

        from ecom_render.utils.paths import default_model_path

        resolved_dino = Path(dino_dir) if dino_dir is not None else Path(default_model_path("facebook/dinov2-base"))
        dino_src = str(resolved_dino) if resolved_dino.exists() else (str(dino_dir) if dino_dir is not None else "facebook/dinov2-base")
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.dino_proc = AutoImageProcessor.from_pretrained(dino_src)
        self.dino = AutoModel.from_pretrained(dino_src).to(self.device).eval()
        self.lpips_fn = lpips.LPIPS(net="alex").to(self.device).eval()
        self.ocr = ocr or HighRecallEcomOCR(min_conf=0.60, multiscale=True, intra_op_num_threads=2, inter_op_num_threads=1)

    @torch.no_grad()
    def _dino_embed(self, img: Image.Image) -> torch.Tensor:
        inp = self.dino_proc(images=img.convert("RGB"), return_tensors="pt").to(self.device)
        feat = self.dino(**inp).last_hidden_state[:, 0].float()
        return F.normalize(feat, dim=-1)

    @torch.no_grad()
    def _crop_masked_gray(self, img: Image.Image, alpha: np.ndarray, px_bbox: Tuple[int, int, int, int]) -> Image.Image:
        x1, y1, x2, y2 = px_bbox
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        h, w = arr.shape[:2]
        if alpha.shape != (h, w):
            a = cv2.resize(alpha.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            a = alpha
        crop_rgb = arr[y1:y2, x1:x2]
        crop_a = a[y1:y2, x1:x2, None]
        comp = crop_rgb * crop_a + 128.0 * (1.0 - crop_a)
        return Image.fromarray(comp.clip(0, 255).astype(np.uint8), mode="RGB")

    @torch.no_grad()
    def evaluate(
        self,
        rendered_img: Image.Image,
        placed_ref_canvas: Image.Image,
        alpha_mask: np.ndarray,
        px_bbox: Tuple[int, int, int, int],
        text_boxes: List[TextBoxSpec],
        support_type: str = "tabletop",
        native_cutout_ocr_boxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Dict[str, Any]:
        w, h = rendered_img.size
        ref_canvas = placed_ref_canvas.convert("RGB").resize((w, h), Image.BICUBIC)
        if alpha_mask.shape != (h, w):
            alpha = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            alpha = alpha_mask.astype(np.float32)

        arr_r = np.array(rendered_img.convert("RGB"))
        arr_p = np.array(ref_canvas)
        prod_ssim = masked_ssim(arr_r, arr_p, alpha)
        grad_ssim = structural_gradient_ssim(arr_r, arr_p, alpha)
        shift_px = estimate_pixel_shift(arr_r, arr_p, alpha)

        crop_r = self._crop_masked_gray(rendered_img, alpha, px_bbox)
        crop_p = self._crop_masked_gray(ref_canvas, alpha, px_bbox)
        emb_r = self._dino_embed(crop_r)
        emb_p = self._dino_embed(crop_p)
        dinov2_sim = float((emb_r * emb_p).sum().item())

        tr = torch.from_numpy(np.array(crop_r.resize((256, 256), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        tp = torch.from_numpy(np.array(crop_p.resize((256, 256), Image.BICUBIC), dtype=np.float32) / 127.5 - 1.0).permute(2, 0, 1).unsqueeze(0).to(self.device)
        prod_lpips = float(self.lpips_fn(tr, tp).item())

        harm = compute_harmonization_metrics(rendered_img, alpha, px_bbox)
        ocr_m = evaluate_generated_image(rendered_img, text_boxes, self.ocr)

        # Legacy Strict Pass (100% unchanged for historical apples-to-apples tracking!)
        strict_pass = (
            ocr_m["inbox_ned"] >= 0.92
            and ocr_m["extra_boxes"] == 0
            and prod_ssim >= 0.88
            and dinov2_sim >= 0.92
            and shift_px <= 2.0
            and harm["shadow_grounding"] >= 0.03
        )

        # Map registered native packaging OCR boxes (cutout-local [0..1]) into current canvas coords via px_bbox
        px1, py1, px2, py2 = px_bbox
        pw_c, ph_c = max(1, px2 - px1), max(1, py2 - py1)
        native_canvas_boxes: List[Tuple[float, float, float, float]] = []
        if native_cutout_ocr_boxes:
            for nb in native_cutout_ocr_boxes:
                cx1, cy1, cx2, cy2 = float(nb[0]), float(nb[1]), float(nb[2]), float(nb[3])
                native_canvas_boxes.append((
                    (px1 + cx1 * pw_c) / max(1, w),
                    (py1 + cy1 * ph_c) / max(1, h),
                    (px1 + cx2 * pw_c) / max(1, w),
                    (py1 + cy2 * ph_c) / max(1, h),
                ))

        # Count TRUE background hallucination extra boxes (exclude intended poster boxes AND verified native packaging text!)
        full_dets = self.ocr.extract(rendered_img, gt_boxes=None, strict_mode=False).boxes
        bg_halluc_extra = 0
        native_pkg_exempted = 0
        for db in full_dets:
            dx1, dy1, dx2, dy2 = db.bbox
            d_area = max(1e-6, (dx2 - dx1) * (dy2 - dy1))
            max_cover = 0.0
            for tb in text_boxes:
                ix1, iy1 = max(dx1, tb.bbox[0]), max(dy1, tb.bbox[1])
                ix2, iy2 = min(dx2, tb.bbox[2]), min(dy2, tb.bbox[3])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                max_cover = max(max_cover, inter / d_area)
            if max_cover >= 0.45:
                continue
            # Check if this detection is genuine pre-existing packaging brand text inside the real product alpha
            is_native_pkg = False
            if native_canvas_boxes:
                d_px1, d_py1 = max(0, int(dx1 * w)), max(0, int(dy1 * h))
                d_px2, d_py2 = min(w, max(d_px1 + 1, int(dx2 * w))), min(h, max(d_py1 + 1, int(dy2 * h)))
                alpha_in_det = float((alpha[d_py1:d_py2, d_px1:d_px2] > 0.35).mean())
                if alpha_in_det >= 0.30:
                    for nb in native_canvas_boxes:
                        ix1, iy1 = max(dx1, nb[0]), max(dy1, nb[1])
                        ix2, iy2 = min(dx2, nb[2]), min(dy2, nb[3])
                        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                        if (inter / d_area) >= 0.45:
                            is_native_pkg = True
                            break
            if is_native_pkg:
                native_pkg_exempted += 1
            else:
                bg_halluc_extra += 1

        # W1 Category-Aware Commercial Pass (structural grad_ssim + true bg halluc==0 + grounded shadow for non-hanging!)
        shadow_ok = True if support_type == "hanging" else (
            harm["shadow_grounding"] >= 0.03 or harm["contact_band_shadow"] >= 0.04
        )
        cat_pass = (
            ocr_m["inbox_ned"] >= 0.92
            and bg_halluc_extra == 0
            and grad_ssim >= 0.80
            and prod_ssim >= 0.85
            and dinov2_sim >= 0.92
            and shift_px <= 2.0
            and harm["rim_seam_ratio"] <= 2.8
            and shadow_ok
        )

        out = {
            "support_type": support_type,
            "product_ssim": round(prod_ssim, 4),
            "grad_ssim": round(grad_ssim, 4),
            "dinov2_sim": round(dinov2_sim, 4),
            "product_lpips": round(prod_lpips, 4),
            "shift_px": round(shift_px, 2),
            "shadow_grounding": harm["shadow_grounding"],
            "contact_band_shadow": harm["contact_band_shadow"],
            "rim_seam_ratio": harm["rim_seam_ratio"],
            "color_harmony_delta": harm["color_harmony_delta"],
            "bg_halluc_extra": int(bg_halluc_extra),
            "native_pkg_exempted": int(native_pkg_exempted),
            "strict_pass": 1.0 if strict_pass else 0.0,
            "category_aware_pass": 1.0 if cat_pass else 0.0,
        }
        out.update(ocr_m)
        return out


def summarize_route2_metrics(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {}
    keys = [
        "strict_pass",
        "category_aware_pass",
        "inbox_ned",
        "box_exact_hit_90",
        "matched_box_iou",
        "extra_boxes",
        "bg_halluc_extra",
        "garbage_boxes",
        "product_ssim",
        "grad_ssim",
        "dinov2_sim",
        "product_lpips",
        "shift_px",
        "shadow_grounding",
        "contact_band_shadow",
        "rim_seam_ratio",
        "color_harmony_delta",
        "sharpness",
    ]
    n = len(rows)
    out: Dict[str, Any] = {"count": n}
    for k in keys:
        vals = [r[k] for r in rows if k in r]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
    if "strict_pass" in out:
        out["strict_pass_ci95"] = list(wilson_ci_95(sum(r["strict_pass"] for r in rows), n))
    if "category_aware_pass" in out:
        out["category_aware_pass_ci95"] = list(wilson_ci_95(sum(r.get("category_aware_pass", 0.0) for r in rows), n))
    return out
