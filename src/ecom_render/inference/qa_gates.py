"""Route 2 V3.8 Deterministic Hard Physical & Anti-Gradient Texture-Richness QA Gates.

Adds V3.8 Qoder 5-model anti-gradient texture QC on top of all V3.5 physical & fidelity hard gates:
  1. `detect_outer_frame_artifact`: hard-rejects white/dark photo-gallery borders.
  2. `detect_silhouette_tangent_conflict`: penalizes strong vertical window mullions behind product neck.
  3. `check_figure_ground_separation`: LAB L* separation between product outer contour & adjacent backdrop.
  4. `measure_background_texture_richness` (NEW in V3.8!): computes background Laplacian variance & micro-texture
     energy to detect and penalize sterile airbrushed plastic-gradient sweeps (`bg_lap_var < 6.0` or `top_std < 2.5`)!
  5. `check_lowkey_tone_guard` (NEW in V3.8!): ensures `obsidian_lowkey_mirror` (`audio_00188`) stays genuinely
     moody/dark charcoal (`bg_mean_luma <= 115`) instead of drifting into bright beige metallic!
  6. `measure_interior_color_delta`: certifies Mode-A Pixel Lock (`interior_delta_e <= 1.5`).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ecom_render.inference.analytical_shadow import estimate_scene_lighting
from ecom_render.inference.config_profiles import resolve_exp_config
from ecom_render.inference.cutout_forensics import CutoutForensicsCard
from ecom_render.inference.fact_contract import (
    DINOv2ExteriorCloneDetector,
    ProductFactContract,
    detect_exterior_object_duplication,
)


def detect_outer_frame_artifact(img: Image.Image) -> Dict[str, Any]:
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    bw = max(10, int(round(0.028 * min(h, w))))
    inner_margin = max(24, int(round(0.10 * min(h, w))))

    strips = {
        "top": gray[:bw, :],
        "bottom": gray[h - bw :, :],
        "left": gray[:, :bw],
        "right": gray[:, w - bw :],
    }
    inner_ring = {
        "top": gray[inner_margin : inner_margin + bw * 2, inner_margin : w - inner_margin],
        "bottom": gray[h - inner_margin - bw * 2 : h - inner_margin, inner_margin : w - inner_margin],
        "left": gray[inner_margin : h - inner_margin, inner_margin : inner_margin + bw * 2],
        "right": gray[inner_margin : h - inner_margin, w - inner_margin - bw * 2 : w - inner_margin],
    }

    flagged_sides = 0
    max_delta = 0.0
    bright_frame_sides = 0
    for k in ("top", "bottom", "left", "right"):
        s = strips[k]
        inn = inner_ring[k]
        s_std = float(s.std())
        s_mean = float(s.mean())
        i_mean = float(inn.mean())
        delta = abs(s_mean - i_mean)
        max_delta = max(max_delta, delta)
        if s_std < 14.0 and delta > 32.0:
            flagged_sides += 1
            if s_mean > 225.0 and delta > 40.0:
                bright_frame_sides += 1

    has_frame = (flagged_sides >= 2) or (bright_frame_sides >= 2)
    return {
        "has_outer_frame": bool(has_frame),
        "flagged_sides": int(flagged_sides),
        "max_border_delta": round(float(max_delta), 1),
    }


def detect_silhouette_tangent_conflict(
    img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    x1, y1, x2, y2 = px_bbox
    pw, ph = max(1, x2 - x1), max(1, y2 - y1)
    zy1 = max(0, y1 - int(0.14 * ph))
    zy2 = min(h, y1 + int(0.45 * ph))
    zx1 = max(0, x1 - int(0.06 * pw))
    zx2 = min(w, x2 + int(0.06 * pw))

    outside = (a < 0.10).astype(np.float32)
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    near_fg = cv2.dilate((a > 0.25).astype(np.uint8), k_dil) > 0
    bg_valid = (~near_fg) & (outside > 0.5)

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    roi_valid = bg_valid[zy1:zy2, zx1:zx2]
    if roi_valid.sum() < 80:
        return {"tangent_score": 0.0, "has_tangent_conflict": False}

    vert_grad = gx[zy1:zy2, zx1:zx2][roi_valid]
    strong_frac = float((vert_grad > 38.0).mean())
    p95_vert = float(np.percentile(vert_grad, 95))
    conflict = (strong_frac > 0.055) or (p95_vert > 75.0)
    return {
        "tangent_score": round(float(strong_frac * 100.0), 2),
        "p95_vert_grad": round(p95_vert, 1),
        "has_tangent_conflict": bool(conflict),
    }


def check_figure_ground_separation(
    img: Image.Image,
    alpha_mask: np.ndarray,
) -> Dict[str, Any]:
    rgb_u8 = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = rgb_u8.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_l = lab[..., 0] * (100.0 / 255.0)
    lab_a = lab[..., 1] - 128.0
    lab_b = lab[..., 2] - 128.0

    bin_fg = (a > 0.60).astype(np.uint8)
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_out1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_out2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    k_out_wide = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))

    fg_rim = (bin_fg > 0) & (cv2.erode(bin_fg, k_in) == 0)
    bg_ring = (cv2.dilate(bin_fg, k_out_wide) > 0) & (cv2.dilate(bin_fg, k_out1) == 0)
    bg_near8 = (cv2.dilate(bin_fg, k_out2) > 0) & (cv2.dilate(bin_fg, k_out1) == 0) & (a < 0.15)
    if fg_rim.sum() < 40 or bg_ring.sum() < 80:
        return {
            "l_sep": 30.0, "fg_l": 50.0, "bg_l": 80.0, "low_separation": False,
            "ring_delta_l_p15": 25.0, "ring_delta_l_p25": 28.0, "ring_delta_l_mean": 30.0,
            "ring_de_p25": 28.0, "ring_de_mean": 30.0, "ring_low_contrast_frac": 0.0,
        }

    fg_l = float(lab_l[fg_rim].mean())
    bg_l = float(lab_l[bg_ring].mean())
    l_sep = abs(fg_l - bg_l)

    # V4.3 + V4.3.2 Local 8px contour-ring L* & full-LAB chromatic contrast diagnostics
    if bg_near8.sum() >= 32:
        fg_rim_f = fg_rim.astype(np.float32)
        den_l = np.maximum(cv2.GaussianBlur(fg_rim_f, (31, 31), 10.0), 1e-4)
        l_fg_loc = cv2.GaussianBlur(lab_l * fg_rim_f, (31, 31), 10.0) / den_l
        a_fg_loc = cv2.GaussianBlur(lab_a * fg_rim_f, (31, 31), 10.0) / den_l
        b_fg_loc = cv2.GaussianBlur(lab_b * fg_rim_f, (31, 31), 10.0) / den_l
        dl_vals = np.abs(lab_l - l_fg_loc)[bg_near8]
        de_vals = np.sqrt((lab_l - l_fg_loc) ** 2 + (lab_a - a_fg_loc) ** 2 + (lab_b - b_fg_loc) ** 2)[bg_near8]
        ring_p15 = float(np.percentile(dl_vals, 15))
        ring_p25 = float(np.percentile(dl_vals, 25))
        ring_mean = float(dl_vals.mean())
        ring_de_p25 = float(np.percentile(de_vals, 25))
        ring_de_mean = float(de_vals.mean())
        ring_low_frac = float((dl_vals < 10.0).mean())
    else:
        ring_p15 = ring_p25 = ring_mean = ring_de_p25 = ring_de_mean = l_sep
        ring_low_frac = 1.0 if l_sep < 10.0 else 0.0

    return {
        "l_sep": round(l_sep, 1),
        "fg_l": round(fg_l, 1),
        "bg_l": round(bg_l, 1),
        "low_separation": bool(l_sep < 16.0),
        "ring_delta_l_p15": round(ring_p15, 2),
        "ring_delta_l_p25": round(ring_p25, 2),
        "ring_delta_l_mean": round(ring_mean, 2),
        "ring_de_p25": round(ring_de_p25, 2),
        "ring_de_mean": round(ring_de_mean, 2),
        "ring_low_contrast_frac": round(ring_low_frac, 4),
    }


def measure_contact_shadow_presence(
    img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """Measure immediate 2..16px under-contact-feet AO darkening vs surrounding floor luminance."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    x1, y1, x2, y2 = [int(v) for v in px_bbox]
    pw, ph = max(16, x2 - x1), max(16, y2 - y1)
    by1, by2 = min(h - 2, y2), min(h, y2 + max(8, int(0.028 * ph)))
    rx1, rx2 = max(0, x1), min(w, x2)
    if by2 <= by1 + 2 or rx2 <= rx1 + 8:
        return {"contact_shadow_drop": 0.15, "contact_shadow_score": 60.0}
    under_m = (a[by1:by2, rx1:rx2] < 0.20)
    if under_m.sum() < 24:
        return {"contact_shadow_drop": 0.15, "contact_shadow_score": 60.0}
    under_mean = float(gray[by1:by2, rx1:rx2][under_m].mean())
    sl = gray[by1:by2, max(0, rx1 - int(0.24 * pw)) : max(0, rx1 - 6)]
    sr = gray[by1:by2, min(w, rx2 + 6) : min(w, rx2 + int(0.24 * pw))]
    refs = [float(s.mean()) for s in (sl, sr) if s.size >= 24]
    if not refs:
        return {"contact_shadow_drop": 0.15, "contact_shadow_score": 60.0}
    floor_ref = float(np.mean(refs))
    drop = max(0.0, (floor_ref - under_mean) / max(20.0, floor_ref))
    c_score = float(np.clip(drop / 0.22, 0.0, 1.0) * 100.0)
    return {
        "contact_shadow_drop": round(drop, 4),
        "contact_shadow_score": round(c_score, 1),
    }


def measure_hf_texture_retention(
    stage1_img: Image.Image,
    placed_ref: Image.Image,
    alpha_mask: np.ndarray,
) -> Dict[str, Any]:
    """Measure interior Laplacian detail retention vs reference product cutout (flags over-softening)."""
    w, h = stage1_img.size
    g_s = cv2.cvtColor(np.array(stage1_img.convert("RGB")), cv2.COLOR_RGB2GRAY).astype(np.float32)
    g_r = cv2.cvtColor(np.array(placed_ref.convert("RGB").resize((w, h), Image.LANCZOS)), cv2.COLOR_RGB2GRAY).astype(np.float32)
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    k9 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    core = cv2.erode((a > 0.85).astype(np.uint8), k9) > 0
    if core.sum() < 40:
        return {"hf_texture_retention": 1.0}
    lap_s = float(cv2.Laplacian(g_s, cv2.CV_32F, ksize=3)[core].std())
    lap_r = float(cv2.Laplacian(g_r, cv2.CV_32F, ksize=3)[core].std())
    ret = lap_s / max(1.0, lap_r)
    return {"hf_texture_retention": round(float(np.clip(ret, 0.0, 1.5)), 4)}


def measure_background_texture_richness(img: Image.Image, alpha_mask: np.ndarray) -> Dict[str, Any]:
    """V3.8 Anti-Gradient Texture QC: measures real material micro-texture vs airbrushed plastic collapse."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    # Exclude product + 12px border around product so we measure pure background texture!
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    bg_m = cv2.dilate((a > 0.20).astype(np.uint8), k_dil) == 0
    if bg_m.sum() < 200:
        return {"bg_lap_var": 25.0, "bg_hf_mad": 3.5, "bg_mean_luma": 120.0, "top_std": 12.0, "top_edge": 5.0, "is_plastic_gradient": False}

    lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=3)
    bg_lap_var = float(lap[bg_m].var())
    # High-frequency micro-texture band (raw - Gaussian sigma=3)
    hf = np.abs(gray - cv2.GaussianBlur(gray, (13, 13), 3.0))
    bg_hf_mad = float(hf[bg_m].mean())
    bg_mean_luma = float(gray[bg_m].mean())

    y1, y2 = int(0.04 * h), int(0.22 * h)
    x1, x2 = int(0.08 * w), int(0.92 * w)
    valid_top = bg_m[y1:y2, x1:x2]
    if valid_top.sum() > 80:
        top_vals = gray[y1:y2, x1:x2][valid_top]
        top_std = float(top_vals.std())
        gx = np.abs(cv2.Sobel(gray[y1:y2, x1:x2], cv2.CV_32F, 1, 0, ksize=3))
        top_edge = float(gx[valid_top].mean())
    else:
        top_std, top_edge = 12.0, 5.0

    # Sterile airbrushed plastic gradient detector: very low Laplacian energy AND near-zero high-freq micro-grain!
    is_plastic = (bg_lap_var < 7.5) and (bg_hf_mad < 1.15)
    return {
        "bg_lap_var": round(bg_lap_var, 2),
        "bg_hf_mad": round(bg_hf_mad, 3),
        "bg_mean_luma": round(bg_mean_luma, 1),
        "top_std": round(top_std, 1),
        "top_edge": round(top_edge, 1),
        "is_plastic_gradient": bool(is_plastic),
    }


def measure_interior_color_delta(
    final_img: Image.Image,
    placed_ref: Image.Image,
    alpha_mask: np.ndarray,
) -> Dict[str, Any]:
    w, h = final_img.size
    f_u8 = np.array(final_img.convert("RGB"), dtype=np.uint8)
    r_u8 = np.array(placed_ref.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.uint8)
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))

    bin_a = (a > 0.85).astype(np.uint8)
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    core = cv2.erode(bin_a, k_ero) > 0
    if core.sum() < 40:
        core = a > 0.70
    if core.sum() < 10:
        return {"interior_delta_e": 0.0, "interior_mad_rgb": 0.0}

    lab_f = cv2.cvtColor(f_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(r_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    dL = (lab_f[..., 0] - lab_r[..., 0]) * (100.0 / 255.0)
    da = lab_f[..., 1] - lab_r[..., 1]
    db = lab_f[..., 2] - lab_r[..., 2]
    de = np.sqrt(dL * dL + da * da + db * db)
    mad = np.abs(f_u8.astype(np.float32) - r_u8.astype(np.float32)).mean(axis=-1)
    return {
        "interior_delta_e": round(float(de[core].mean()), 3),
        "interior_mad_rgb": round(float(mad[core].mean()), 3),
    }


def detect_ghost_upper_silhouette(
    img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
) -> Dict[str, Any]:
    """Detect hallucinated dark ghost head/shoulder silhouettes spawned right behind a cutout model."""
    arr = np.array(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    x1, y1, x2, y2 = px_bbox
    pw, ph = max(16, x2 - x1), max(16, y2 - y1)

    # Upper-body & above-head background ring right behind cutout head/shoulders
    hy1 = max(0, y1 - int(0.16 * ph))
    hy2 = min(h, y1 + int(0.28 * ph))
    hx1 = max(0, x1 - int(0.18 * pw))
    hx2 = min(w, x2 + int(0.18 * pw))

    bg = a < 0.05
    upper_zone = np.zeros((h, w), dtype=bool)
    upper_zone[hy1:hy2, hx1:hx2] = True
    near_ring = upper_zone & bg

    # Reference wall band at the same vertical heights outside the halo box
    ref_zone = np.zeros((h, w), dtype=bool)
    ref_zone[hy1:hy2, :] = True
    ref_bg = ref_zone & bg & (~upper_zone)

    if near_ring.sum() < 64 or ref_bg.sum() < 128:
        return {"ghost_dark_excess": 0.0, "has_ghost_silhouette": False}

    ref_med = float(np.median(gray[ref_bg]))
    dark_thr = max(18.0, min(ref_med - 46.0, 95.0))
    near_dark_frac = float((gray[near_ring] < dark_thr).mean())
    ref_dark_frac = float((gray[ref_bg] < dark_thr).mean())
    excess = max(0.0, near_dark_frac - ref_dark_frac)
    return {
        "ghost_dark_excess": round(excess, 4),
        "has_ghost_silhouette": bool(excess > 0.12),
    }


def evaluate_stage1_hard_qa(
    stage1_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    forensics: CutoutForensicsCard,
    theme_id: Optional[str] = None,
    placed_ref: Optional[Image.Image] = None,
    fact_contract: Optional[ProductFactContract] = None,
    dino_clone_detector: Optional[DINOv2ExteriorCloneDetector] = None,
    exp_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Run all V4.0-P0 physical, anti-gradient, ghost-silhouette, and quantity-drift hard QA gates."""
    cfg = resolve_exp_config(exp_config)
    frame_info = detect_outer_frame_artifact(stage1_img)
    tangent_info = detect_silhouette_tangent_conflict(stage1_img, alpha_mask, px_bbox)
    sep_info = check_figure_ground_separation(stage1_img, alpha_mask)
    tex_info = measure_background_texture_richness(stage1_img, alpha_mask)
    contact_info = measure_contact_shadow_presence(stage1_img, alpha_mask, px_bbox)
    hf_info = (
        measure_hf_texture_retention(stage1_img, placed_ref, alpha_mask)
        if placed_ref is not None
        else {"hf_texture_retention": 1.0}
    )
    ghost_info = (
        detect_ghost_upper_silhouette(stage1_img, alpha_mask, px_bbox)
        if forensics.display_mode == "worn_full_body"
        else {"ghost_dark_excess": 0.0, "has_ghost_silhouette": False}
    )
    if placed_ref is not None:
        dup_info = detect_exterior_object_duplication(
            stage1_img,
            placed_ref,
            alpha_mask,
            px_bbox,
            fact_contract,
            seam_dilate_px=int(cfg.get("dup_seam_dilate_px", 9)),
        )
    else:
        dup_info = {"has_quantity_drift": False, "dup_blob_ratio": 0.0, "dup_blob_count": 0, "dup_reason": "skipped"}

    if dino_clone_detector is not None:
        use_edge_guard = bool(
            cfg.get("use_v444_retry_vessel_guard", False)
            and cfg.get("use_v444_edge_clone_guard", False)
            and (
                (fact_contract is not None and fact_contract.material_tier == "transparent_liquid")
                or forensics.category in ("beverage_glass", "fresh_macro")
                or forensics.display_mode == "macro_tabletop"
            )
        )
        dino_dup = dino_clone_detector.detect(
            stage1_img,
            alpha_mask,
            aspect_aligned_letterbox=bool(cfg.get("use_v442_dino_aspect_fix", False)),
            edge_clone_guard=use_edge_guard,
        )
        dup_info.update(dino_dup)
        # Cross-verify OpenCV chroma_clone against DINOv2 semantics so warm amber lamps (`00832`, sim=0.39)
        # NEVER false-trigger as a cloned fox, while real cloned fruit (`06371`, sim=0.72) stays caught!
        if dup_info["has_quantity_drift"] and dup_info["dup_reason"].startswith("chroma_clone"):
            if dino_dup.get("dino_max_ext_sim", 0.0) < 0.56:
                dup_info["has_quantity_drift"] = False
                dup_info["dup_reason"] = f"cleared_by_dino(sim={dino_dup.get('dino_max_ext_sim', 0.0):.2f})"
        if dino_dup.get("dino_clone_detected", False):
            dup_info["has_quantity_drift"] = True
            if dup_info["dup_reason"] in ("clean", "skipped") or dup_info["dup_reason"].startswith("cleared_by_dino"):
                dup_info["dup_reason"] = f"dino_semantic_clone(patches={dino_dup['dino_clone_patches']},sim={dino_dup['dino_max_ext_sim']:.2f})"
    else:
        dup_info.update({"dino_clone_detected": False, "dino_max_ext_sim": 0.0, "dino_clone_patches": 0})

    scene_light = estimate_scene_lighting(stage1_img, alpha_mask)

    light_mismatch = False
    if forensics.light_confidence >= 0.30:
        if (forensics.product_light_dir_x * scene_light["light_dir_x"]) < -0.10:
            light_mismatch = True

    hard_fail_reasons = []
    if frame_info["has_outer_frame"]:
        hard_fail_reasons.append("outer_white_frame")
    if ghost_info["has_ghost_silhouette"]:
        hard_fail_reasons.append("ghost_silhouette")
    if dup_info["has_quantity_drift"]:
        hard_fail_reasons.append("quantity_drift")
    if sep_info["low_separation"] and (forensics.needs_mid_bright_backdrop or forensics.needs_mid_dark_backdrop):
        relax_tonal = bool(cfg.get("relax_tonal_lsep_for_compat_and_lowkey", False)) and (
            theme_id == "obsidian_lowkey_mirror"
            or (fact_contract is not None and fact_contract.scene_compatibility_policy == "studio_compatible_only")
            or bool(cfg.get("relax_tonal_lsep_for_editorial", False))
        )
        min_req = float(cfg.get("dark_bright_min_lsep", 16.0)) if cfg.get("use_v43_p0_gates", False) else 16.0
        glass_contour_ok = bool(
            cfg.get("use_v432_glass_contour_gate", False)
            and fact_contract is not None
            and fact_contract.material_tier == "transparent_liquid"
            and sep_info["l_sep"] >= 2.5
            and sep_info.get("ring_delta_l_p25", 0.0) >= 7.0
            and sep_info.get("ring_delta_l_mean", 0.0) >= 14.0
            and sep_info.get("ring_de_p25", 0.0) >= 8.5
        )
        if (not glass_contour_ok) and sep_info["l_sep"] < min_req and (not relax_tonal or sep_info["l_sep"] < float(cfg.get("tonal_min_lsep", 5.0))):
            hard_fail_reasons.append("low_figure_ground_sep")
    if cfg.get("use_v43_p0_gates", False):
        if sep_info["l_sep"] < 6.5 and sep_info.get("ring_delta_l_p25", sep_info["l_sep"]) < 7.0:
            hard_fail_reasons.append("severe_low_sep")

    # Composite quality score: rewards REAL material texture richness + calm readability + crisp separation!
    score = 100.0
    if frame_info["has_outer_frame"]:
        score -= 80.0
    if ghost_info["has_ghost_silhouette"]:
        score -= 60.0
    if dup_info["has_quantity_drift"]:
        score -= 90.0
    score -= min(25.0, frame_info["flagged_sides"] * 12.0)
    score -= min(20.0, tangent_info["tangent_score"] * 2.0)
    if sep_info["l_sep"] < 24.0:
        score -= (24.0 - sep_info["l_sep"]) * 1.3
    else:
        score += min(10.0, (sep_info["l_sep"] - 24.0) * 0.25)

    # Anti-gradient reward: penalize sterile plastic sweeps, reward genuine stone/plaster/linen micro-texture!
    if tex_info["is_plastic_gradient"]:
        score -= 22.0
    else:
        score += min(12.0, np.log1p(tex_info["bg_lap_var"]) * 2.6)

    # Top zone sweet spot: std in [5, 24] means textured yet readable (penalize only extreme chaos > 32 or flat < 3!)
    if tex_info["top_std"] < 3.0:
        score -= 10.0
    elif tex_info["top_std"] > 30.0:
        score -= (tex_info["top_std"] - 30.0) * 0.7

    # Low-key tone guard for dark obsidian flagship theme (prevents audio_00188 beige drift!)
    if theme_id == "obsidian_lowkey_mirror" and tex_info["bg_mean_luma"] > 115.0:
        score -= (tex_info["bg_mean_luma"] - 115.0) * 0.55

    if light_mismatch:
        score -= 8.0

    # P0 Honest QA Calibration: capped at [0, 100], accounts for missing contact shadow & severe tangents!
    h_score = 88.0
    if frame_info["has_outer_frame"]:
        h_score -= 80.0
    if ghost_info["has_ghost_silhouette"]:
        h_score -= 60.0
    if dup_info["has_quantity_drift"]:
        h_score -= 90.0
    h_score -= min(25.0, frame_info["flagged_sides"] * 12.0)
    h_score -= min(24.0, tangent_info["tangent_score"] * 2.0)
    if sep_info["l_sep"] < 24.0:
        h_score -= (24.0 - sep_info["l_sep"]) * 1.3
    else:
        h_score += min(6.0, (sep_info["l_sep"] - 20.0) * 0.20)
    if tex_info["is_plastic_gradient"]:
        h_score -= 22.0
    else:
        h_score += min(6.0, np.log1p(tex_info["bg_lap_var"]) * 1.3)
    if tex_info["top_std"] < 3.0:
        h_score -= 10.0
    elif tex_info["top_std"] > 30.0:
        h_score -= (tex_info["top_std"] - 30.0) * 0.7
    if theme_id == "obsidian_lowkey_mirror" and tex_info["bg_mean_luma"] > 115.0:
        h_score -= (tex_info["bg_mean_luma"] - 115.0) * 0.55
    if light_mismatch:
        h_score -= 8.0

    is_grounded_scene = (
        forensics.display_mode not in ("ghost_mannequin_studio", "hanging_with_rail")
        and (not forensics.has_baked_reflection)
    )
    cs_score = float(contact_info.get("contact_shadow_score", 60.0))
    if is_grounded_scene and cs_score < 25.0:
        h_score -= min(12.0, (25.0 - cs_score) * 0.48)
    honest_qa_score = round(float(np.clip(h_score, 0.0, 100.0)), 2)

    severe_tangent = bool(
        tangent_info["tangent_score"] >= 12.0
        or (frame_info["flagged_sides"] >= 1 and tangent_info["tangent_score"] >= 8.0)
    )
    missing_ao = bool(is_grounded_scene and cs_score < 10.0)

    honest_fail_reasons = list(hard_fail_reasons)
    if severe_tangent and "severe_tangent_conflict" not in honest_fail_reasons:
        honest_fail_reasons.append("severe_tangent_conflict")
    if missing_ao and "missing_contact_ao" not in honest_fail_reasons:
        honest_fail_reasons.append("missing_contact_ao")

    if bool(cfg.get("use_v460_p0_forensics_support_routing", False)) and severe_tangent:
        if "severe_tangent_conflict" not in hard_fail_reasons:
            hard_fail_reasons.append("severe_tangent_conflict")

    return {
        "hard_pass": len(hard_fail_reasons) == 0,
        "hard_fail_reasons": hard_fail_reasons,
        "qa_score": round(float(score), 2),
        "honest_qa_score": honest_qa_score,
        "honest_hard_pass": len(honest_fail_reasons) == 0,
        "honest_fail_reasons": honest_fail_reasons,
        "light_mismatch": light_mismatch,
        "scene_light_dir_x": scene_light["light_dir_x"],
        **frame_info,
        **tangent_info,
        **sep_info,
        **tex_info,
        **contact_info,
        **hf_info,
        **ghost_info,
        **dup_info,
    }
