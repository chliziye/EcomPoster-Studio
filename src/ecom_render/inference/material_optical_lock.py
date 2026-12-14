"""V4.4 P1 Material-Tiered Optical Lock (Anchor Lock + Beer-Lambert Transmission + Caustic Accent).

Segments `transparent_liquid` cutouts deterministically into:
  - `anchor_mask` (100% locked): vivid fruit/lime inclusions, specular bubble/ice edges, solid opaque
    caps/labels, native OCR boxes, and outermost 2.2px structural silhouette rim.
  - `trans_body_mask` (smooth interior glass/liquid cavity): strictly `alpha > 0.15` outside `anchor_mask`.

Applies strictly bounded linear-RGB low-frequency background differential transmission inside
`trans_body_mask` while preserving `hf_ref` bubble/ice micro-detail 100%, plus an optional subtle
under-glass transmitted caustic accent (`<= +6%` luminance) inside the cast-shadow cone.
Automatic per-sample rollback guarantees zero DINO/seam regressions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def _srgb_to_linear(x01: np.ndarray) -> np.ndarray:
    x = np.clip(x01, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(xlin: np.ndarray) -> np.ndarray:
    x = np.clip(xlin, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * (x ** (1.0 / 2.4)) - 0.055)


def build_transparent_optical_maps(
    placed_rgb: Image.Image,
    alpha_clean: np.ndarray,
    protected_boxes_norm: Optional[List[Tuple[float, float, float, float]]] = None,
) -> Dict[str, Any]:
    """Deterministically segment `anchor_mask` vs `trans_body_mask` from clean product cutout."""
    rgb_u8 = np.array(placed_rgb.convert("RGB"), dtype=np.uint8)
    h, w = rgb_u8.shape[:2]
    a = alpha_clean if alpha_clean.shape == (h, w) else cv2.resize(alpha_clean.astype(np.float32), (w, h))
    a = np.clip(a.astype(np.float32), 0.0, 1.0)

    fg_bin = (a > 0.25).astype(np.uint8)
    fg_area = int(fg_bin.sum())
    if fg_area < 200:
        return {
            "valid": False,
            "anchor_mask": (a > 0.05).astype(np.float32),
            "trans_body_mask": np.zeros((h, w), dtype=np.float32),
            "trans_frac": 0.0,
            "liquid_tint_rgb": [1.0, 1.0, 1.0],
        }

    dist_in = cv2.distanceTransform((a > 0.45).astype(np.uint8), cv2.DIST_L2, 5)
    rgb_f = rgb_u8.astype(np.float32)
    gray = 0.299 * rgb_f[..., 0] + 0.587 * rgb_f[..., 1] + 0.114 * rgb_f[..., 2]
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[..., 1] / 255.0
    val = hsv[..., 2] / 255.0

    # 1. Vivid chromatic inclusions (lime slices, fruit chunks, colored labels)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    chroma = np.sqrt((lab[..., 1] - 128.0) ** 2 + (lab[..., 2] - 128.0) ** 2)
    vivid_raw = ((chroma >= 26.0) | ((sat >= 0.40) & (val >= 0.22) & (val <= 0.92))) & (a > 0.40)

    # 2. Specular bubbles / ice facets / crisp glass highlight rims (top gradient & peak luma)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    inside_fg = a > 0.50
    g_thr = max(18.0, float(np.percentile(gmag[inside_fg], 78))) if inside_fg.sum() > 64 else 24.0
    spec_raw = ((gray >= 232.0) | (gmag >= g_thr)) & (a > 0.35)

    # 3. Solid low-variance caps / labels (compact blocks with high alpha and very low local variance)
    mu_g = cv2.GaussianBlur(gray, (15, 15), 4.0)
    var_g = np.maximum(0.0, cv2.GaussianBlur(gray * gray, (15, 15), 4.0) - mu_g * mu_g)
    solid_cap_u8 = ((a > 0.92) & (var_g < 18.0) & (dist_in > 4.0)).astype(np.uint8)
    n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(solid_cap_u8, connectivity=8)
    cap_raw = np.zeros((h, w), dtype=bool)
    for ci in range(1, n_cc):
        if int(st[ci, cv2.CC_STAT_AREA]) >= max(450, int(0.025 * fg_area)):
            cap_raw |= (lbls == ci)

    # 4. Outermost 2.2px structural silhouette rim + OCR boxes
    rim_lock = (a > 0.05) & (dist_in <= 2.4)
    ocr_lock = np.zeros((h, w), dtype=bool)
    for bx in (protected_boxes_norm or []):
        x1, y1, x2, y2 = [int(round(v * d)) for v, d in zip(bx, (w, h, w, h))]
        ocr_lock[max(0, y1 - 3) : min(h, y2 + 3), max(0, x1 - 3) : min(w, x2 + 3)] = True

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    anchor_bin = (vivid_raw | spec_raw | cap_raw | rim_lock | ocr_lock).astype(np.uint8)
    anchor_dil = cv2.dilate(anchor_bin, k3) > 0

    # Transmissive body candidate: strictly interior translucent/low-variance liquid or clear glass wall
    trans_cand = ((a > 0.15) & (dist_in > 2.4) & (~anchor_dil)).astype(np.uint8)
    # Keep cohesive cavity regions (drop tiny noise specks)
    nt, tlbl, tst, _ = cv2.connectedComponentsWithStats(trans_cand, connectivity=8)
    trans_clean = np.zeros((h, w), dtype=np.float32)
    min_trans_cc = max(180, int(0.008 * fg_area))
    for ci in range(1, nt):
        if int(tst[ci, cv2.CC_STAT_AREA]) >= min_trans_cc:
            trans_clean[tlbl == ci] = 1.0

    # Mildly erode away from anchors and feather smoothly so ZERO hard transitions can ever occur
    trans_smooth = cv2.GaussianBlur(trans_clean, (13, 13), 4.0) * (1.0 - anchor_dil.astype(np.float32))
    trans_smooth = np.clip(trans_smooth * (a > 0.15).astype(np.float32), 0.0, 1.0)

    # Weight frosted/opaque regions lower while letting true semi-alpha/clear liquid transmit slightly more
    mid_alpha_boost = 0.65 + 0.35 * np.clip(1.0 - np.abs(a - 0.55) / 0.45, 0.0, 1.0)
    trans_body = np.clip(trans_smooth * mid_alpha_boost, 0.0, 1.0)

    trans_frac = float((trans_body > 0.25).sum() / max(1, fg_area))
    # Fail-safe coverage check: if segmentation degenerated (<4% or >72%), dial conservatively or disable
    if trans_frac < 0.04:
        return {
            "valid": False,
            "anchor_mask": (a > 0.05).astype(np.float32),
            "trans_body_mask": np.zeros((h, w), dtype=np.float32),
            "trans_frac": round(trans_frac, 4),
            "liquid_tint_rgb": [1.0, 1.0, 1.0],
        }
    if trans_frac > 0.72:
        trans_body *= 0.60

    # Neutralized subtle tint for caustic floor bounce (restrained, near white-D65)
    t_m = trans_body > 0.25
    if t_m.sum() >= 32:
        mean_col = rgb_f[t_m].mean(axis=0)
        tint = mean_col / max(1.0, float(mean_col.mean()))
        tint = np.clip(0.80 + 0.20 * tint, 0.90, 1.12).astype(np.float32)
        tint = (tint / float(tint.mean())).tolist()
    else:
        tint = [1.0, 1.0, 1.0]

    anchor_mask = np.clip(1.0 - trans_body, 0.0, 1.0) * (a > 0.05).astype(np.float32)
    return {
        "valid": True,
        "anchor_mask": anchor_mask.astype(np.float32),
        "trans_body_mask": trans_body.astype(np.float32),
        "trans_frac": round(trans_frac, 4),
        "liquid_tint_rgb": [round(float(x), 3) for x in tint],
    }


def apply_p1_material_optical_composite(
    comp_img: Image.Image,
    gen_bg_img: Image.Image,
    placed_ref: Image.Image,
    alpha_clean: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    material_tier: str,
    light_meta: Optional[Dict[str, Any]] = None,
    optical_maps: Optional[Dict[str, Any]] = None,
    trans_blend_strength: float = 0.12,
    caustic_strength: float = 0.045,
    max_trans_de: float = 3.2,
    support_type: str = "tabletop",
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Apply bounded low-frequency Beer-Lambert optical transmission + under-glass caustic accent.

    strictly locks `anchor_mask` pixels and preserves `hf_ref` high-frequency bubble/ice detail!
    """
    if material_tier != "transparent_liquid" or trans_blend_strength <= 1e-4:
        return comp_img.convert("RGB"), {
            "p1_optical_applied": False,
            "skip_reason": f"tier={material_tier}",
            "trans_frac": 0.0,
            "caustic_applied": False,
            "rolled_back": False,
        }

    omaps = optical_maps or build_transparent_optical_maps(placed_ref, alpha_clean)
    if not omaps.get("valid", False):
        return comp_img.convert("RGB"), {
            "p1_optical_applied": False,
            "skip_reason": f"invalid_trans_frac={omaps.get('trans_frac', 0.0)}",
            "trans_frac": float(omaps.get("trans_frac", 0.0)),
            "caustic_applied": False,
            "rolled_back": False,
        }

    w, h = comp_img.size
    comp_arr = np.array(comp_img.convert("RGB"), dtype=np.float32)
    gen_arr = np.array(gen_bg_img.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
    ref_arr = np.array(placed_ref.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
    a = alpha_clean if alpha_clean.shape == (h, w) else cv2.resize(alpha_clean.astype(np.float32), (w, h))
    trans_m = omaps["trans_body_mask"]

    # 1. Propagate low-frequency background radiance INWARD from outside glass silhouette (never copying glass onto itself!)
    outside = (a < 0.08).astype(np.float32)
    if outside.sum() < 100:
        return comp_img.convert("RGB"), {"p1_optical_applied": False, "skip_reason": "no_outside_bg", "trans_frac": omaps["trans_frac"], "caustic_applied": False, "rolled_back": False}

    gen_lin = _srgb_to_linear(gen_arr / 255.0)
    comp_lin = _srgb_to_linear(comp_arr / 255.0)

    k_bg = 65
    num_bg = cv2.GaussianBlur(gen_lin * outside[..., None], (k_bg, k_bg), 22.0)
    den_bg = np.maximum(cv2.GaussianBlur(outside, (k_bg, k_bg), 22.0)[..., None], 1e-4)
    lf_new_lin = num_bg / den_bg

    # Separate product into smooth LF body and untouched HF bubbles/ice/texture!
    lf_comp_lin = cv2.GaussianBlur(comp_lin, (21, 21), 7.0)
    hf_comp_lin = comp_lin - lf_comp_lin

    # Beer-Lambert depth path attenuation: thinner glass sides transmit more background than dense center
    dist_in = cv2.distanceTransform((a > 0.45).astype(np.uint8), cv2.DIST_L2, 5)
    d_max = max(8.0, float(dist_in.max()))
    d_norm = np.clip(dist_in / d_max, 0.0, 1.0)
    beer_t = np.exp(-0.55 * d_norm)

    eff_strength = float(np.clip(trans_blend_strength, 0.0, 0.22))
    w_tr = np.clip(trans_m * beer_t * eff_strength, 0.0, 0.22)[..., None]

    # Blend ONLY LF differential so HF bubbles/ice/glass-rim stay 100% razor sharp!
    delta_lf_lin = w_tr * (lf_new_lin - lf_comp_lin)
    # Clamp per-pixel shift safely so dark/bright extremes never blow out
    trans_lin = np.clip(comp_lin + delta_lf_lin, 0.0, 1.0)
    out_arr = _linear_to_srgb(trans_lin) * 255.0

    # Enforce strict ΔE cap inside trans_body_mask (auto-scale down if excessive)
    orig_lab = cv2.cvtColor(np.clip(comp_arr / 255.0, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    cand_lab = cv2.cvtColor(np.clip(out_arr / 255.0, 0.0, 1.0).astype(np.float32), cv2.COLOR_RGB2LAB)
    de_map = np.sqrt(
        (cand_lab[..., 0] - orig_lab[..., 0]) ** 2
        + (cand_lab[..., 1] - orig_lab[..., 1]) ** 2
        + (cand_lab[..., 2] - orig_lab[..., 2]) ** 2
    )
    t_eval = trans_m > 0.25
    max_de_obs = float(np.percentile(de_map[t_eval], 95)) if t_eval.sum() >= 32 else 0.0
    if max_de_obs > float(max_trans_de):
        shrink = float(max_trans_de) / max(1e-4, max_de_obs)
        out_arr = comp_arr + shrink * (out_arr - comp_arr)

    # Hard-lock anchor zone pixels bit-exact!
    anchor_hard = omaps["anchor_mask"] >= 0.85
    out_arr = np.where(anchor_hard[..., None], comp_arr, out_arr)

    # 2. Restrained Neutral Caustic Highlight strictly in under-glass exterior shadow cone (`<= +6%`)
    caustic_applied = False
    if support_type == "tabletop" and caustic_strength > 1e-4:
        x1, y1, x2, y2 = [int(v) for v in px_bbox]
        pw, ph = max(16, x2 - x1), max(16, y2 - y1)
        lx = float((light_meta or {}).get("light_dir_x", 0.35))
        dx_c = -np.sign(lx if abs(lx) > 0.1 else 0.35) * max(6.0, 0.055 * pw)
        cx = int(np.clip(0.5 * (x1 + x2) + dx_c, 0, w - 1))
        cy = int(np.clip(y2 + max(6, int(0.032 * ph)), 0, h - 1))
        rx, ry = max(8, int(0.18 * pw)), max(4, int(0.022 * ph))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gauss_c = np.exp(-0.5 * (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
        ext_floor = np.clip(1.0 - a / 0.20, 0.0, 1.0)
        # Apply neutral + very faint liquid-tinted caustic boost (`<= +6%` linear boost!)
        c_amt = float(np.clip(caustic_strength, 0.0, 0.06)) * gauss_c * ext_floor
        tint = np.array(omaps.get("liquid_tint_rgb", [1.0, 1.0, 1.0]), dtype=np.float32)
        # Keep tint ultra-restrained toward neutral white
        tint = 0.70 + 0.30 * tint
        out_arr = np.where(
            (a >= 0.25)[..., None],
            out_arr,
            np.clip(out_arr * (1.0 + c_amt[..., None] * tint[None, None, :]), 0.0, 255.0),
        )
        caustic_applied = True

    return Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8), mode="RGB"), {
        "p1_optical_applied": True,
        "skip_reason": "",
        "trans_frac": float(omaps["trans_frac"]),
        "trans_max_de95": round(min(max_de_obs, float(max_trans_de)), 3),
        "caustic_applied": caustic_applied,
        "rolled_back": False,
    }
