"""V4.0-P0 Multi-Scale Alpha Color Decontamination & White-Studio Halo Remover.

Eliminates bright white-studio matting halos baked into wispy hair (`04497`), fluffy fur (`00832`),
feathers, foliage, and semi-transparent product edges WITHOUT touching solid interior pixels!

Two-stage physics pipeline:
  1. `detect_alpha_halo`: measures soft-alpha width, fringe-vs-interior luminance excess, and white-studio
     fringe contamination so solid opaque products (including white puffer jackets) never false-trigger.
  2. `decontaminate_alpha_halo`:
       - Builds a strictly uncontaminated interior foreground pigment seed (eroded inward + white-fringe filtered).
       - Cascades 3-scale normalized Gaussian foreground color propagation (`sigma = 2.5, 6.0, 14.0`).
       - Applies closed-form studio-white unmixing + localized pigment replacement ONLY on bright-halo boundary pixels.
       - Gently trims pale white-mist low-alpha tails (`a < 0.65` with high brightness excess) while preserving
         dark fine hair/fur strands.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def _cascaded_fg_propagate(rgb: np.ndarray, seed_mask: np.ndarray) -> np.ndarray:
    """Propagate clean interior foreground RGB outward via 3-scale normalized convolution (fine -> coarse)."""
    seed = seed_mask.astype(np.float32)[..., None]
    out = rgb.copy()
    filled = seed_mask.copy()

    for sigma in (2.5, 6.5, 16.0):
        k = int(max(5, round(sigma * 4.5)) | 1)
        w_cur = filled.astype(np.float32)[..., None]
        num = cv2.GaussianBlur(out * w_cur, (k, k), sigma)
        den = cv2.GaussianBlur(w_cur, (k, k), sigma)
        if den.ndim == 2:
            den = den[..., None]
        valid = den[..., 0] > 1e-3
        prop = np.where(den > 1e-3, num / np.maximum(den, 1e-3), out)
        # Only update pixels not yet filled by finer scale
        upd = (~filled) & valid
        out[upd] = prop[upd]
        filled = filled | valid
    return out


def detect_alpha_halo(
    placed_rgb: Image.Image | np.ndarray,
    alpha_mask: np.ndarray,
) -> Dict[str, Any]:
    """Quantify white/gray studio matting halo on semi-transparent and outer contour pixels."""
    rgb = np.array(placed_rgb.convert("RGB"), dtype=np.float32) if isinstance(placed_rgb, Image.Image) else placed_rgb.astype(np.float32)
    h, w = rgb.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    a = np.clip(a.astype(np.float32), 0.0, 1.0)

    fg_any = a > 0.04
    fg_area = int(fg_any.sum())
    if fg_area < 80:
        return {
            "has_white_halo": False,
            "halo_luma_excess": 0.0,
            "soft_edge_ratio": 0.0,
            "fringe_white_excess": 0.0,
            "halo_width_px": 0.0,
            "inner_luma_mean": 128.0,
        }

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0

    bin_a = (a > 0.50).astype(np.uint8)
    dist_in = cv2.distanceTransform(bin_a, cv2.DIST_L2, 5)

    soft_band = (a > 0.04) & (a < 0.94)
    soft_edge_ratio = float(soft_band.sum() / max(1, fg_area))

    # Fringe: semi-transparent zone + outermost 4px inside alpha>0.5
    fringe = ((a > 0.08) & (a < 0.93)) | ((a >= 0.50) & (dist_in <= 4.0))
    inner = (a >= 0.95) & (dist_in >= 5.0) & (dist_in <= 26.0)
    if inner.sum() < 60:
        inner = (a >= 0.90) & (dist_in >= 3.0)
    if fringe.sum() < 20 or inner.sum() < 40:
        return {
            "has_white_halo": False,
            "halo_luma_excess": 0.0,
            "soft_edge_ratio": round(soft_edge_ratio, 4),
            "fringe_white_excess": 0.0,
            "halo_width_px": 0.0,
            "inner_luma_mean": float(gray[a > 0.5].mean()) if (a > 0.5).any() else 128.0,
        }

    # Local interior reference color via cascaded propagation from eroded solid core!
    # Catches localized dark-hair/fur white-studio halos even when the rest of the cutout is a bright dress!
    seed_local = (a >= 0.95) & (dist_in >= 5.0)
    if seed_local.sum() < 40:
        seed_local = (a >= 0.90) & (dist_in >= 3.0)
    if seed_local.sum() >= 30:
        local_ref = _cascaded_fg_propagate(rgb, seed_local)
        local_ref_gray = 0.299 * local_ref[..., 0] + 0.587 * local_ref[..., 1] + 0.114 * local_ref[..., 2]
        local_diff = gray - local_ref_gray
        local_halo_px = (local_diff > 18.0) & (sat < 0.30) & (gray > 115.0)
        fringe_local_halo_frac = float(local_halo_px[fringe].mean())
        local_halo_p85 = float(np.percentile(local_diff[fringe], 85))
    else:
        local_halo_px = np.zeros_like(fringe)
        fringe_local_halo_frac = 0.0
        local_halo_p85 = 0.0

    inner_luma_mean = float(gray[inner].mean())
    inner_luma_p80 = float(np.percentile(gray[inner], 80))
    fringe_luma_p75 = float(np.percentile(gray[fringe], 75))
    halo_luma_excess = max(float(fringe_luma_p75 - inner_luma_mean), local_halo_p85)

    # Low-saturation bright studio pixels in fringe vs interior (prevents false positive on pure white garments!)
    white_px = ((gray > max(195.0, inner_luma_p80 + 18.0)) & (sat < 0.24)) | local_halo_px
    fringe_white_frac = float(white_px[fringe].mean())
    inner_white_frac = float(white_px[inner].mean())
    fringe_white_excess = max(0.0, fringe_white_frac - inner_white_frac)

    # Estimate bright halo penetration depth in pixels (0..10px)
    halo_width_px = 0.0
    for r in range(1, 11):
        ring_r = (a >= 0.45) & (dist_in >= (r - 1)) & (dist_in < r)
        if ring_r.sum() >= 15 and float(white_px[ring_r].mean()) > (inner_white_frac + 0.07):
            halo_width_px = float(r)
        elif r >= 2:
            break
    if soft_band.sum() > 0:
        soft_white = float(white_px[soft_band].mean())
        if soft_white > inner_white_frac + 0.08:
            perim = max(1.0, float(((a > 0.45) & (dist_in <= 1.5)).sum()))
            halo_width_px = max(halo_width_px, min(12.0, float(soft_band.sum()) / perim))

    has_white_halo = bool(
        inner_luma_mean < 215.0
        and (
            (fringe_local_halo_frac >= 0.09 and local_halo_p85 >= 20.0)
            or (halo_luma_excess > 16.0 and fringe_white_excess > 0.05)
            or (soft_edge_ratio > 0.035 and fringe_local_halo_frac >= 0.05)
            or (halo_width_px >= 2.0 and fringe_white_excess > 0.06)
        )
    )
    return {
        "has_white_halo": has_white_halo,
        "halo_luma_excess": round(halo_luma_excess, 2),
        "soft_edge_ratio": round(soft_edge_ratio, 4),
        "fringe_white_excess": round(fringe_white_excess, 4),
        "halo_width_px": round(halo_width_px, 2),
        "inner_luma_mean": round(inner_luma_mean, 1),
    }


def decontaminate_alpha_halo(
    placed_rgb: Image.Image | np.ndarray,
    alpha_mask: np.ndarray,
    force: bool = False,
    tighten_mist_alpha: bool = True,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Remove white/gray studio fringe on hair/fur/soft alpha edges while keeping solid interiors bit-exact.

    Returns:
      (clean_rgb_f32 [H,W,3], clean_alpha_f32 [H,W], telemetry_dict)
    """
    rgb = np.array(placed_rgb.convert("RGB"), dtype=np.float32) if isinstance(placed_rgb, Image.Image) else placed_rgb.astype(np.float32).copy()
    h, w = rgb.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    a = np.clip(a.astype(np.float32), 0.0, 1.0)

    before = detect_alpha_halo(rgb, a)
    fg_any = a > 0.04
    if fg_any.sum() < 80:
        return rgb, a, {"applied_strong": False, "before": before, "after": before}

    bin_a = (a > 0.50).astype(np.uint8)
    dist_in = cv2.distanceTransform(bin_a, cv2.DIST_L2, 5)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float32) / 255.0

    strong = bool(force or before["has_white_halo"])

    if not strong:
        # Lightweight standard decontamination ONLY on semi-transparent border (`a < 0.88`) — zero interior change!
        seed = (a >= 0.90) & (dist_in >= 1.5)
        if seed.sum() < 40:
            seed = a >= 0.85
        if seed.sum() < 20:
            return rgb, a, {"applied_strong": False, "before": before, "after": before}
        f_prop = _cascaded_fg_propagate(rgb, seed)
        w_solid = np.clip((a - 0.55) / 0.35, 0.0, 1.0)[..., None]
        out_rgb = w_solid * rgb + (1.0 - w_solid) * f_prop
        return np.clip(out_rgb, 0.0, 255.0), a, {"applied_strong": False, "before": before, "after": before}

    # --- STRONG HALO DECONTAMINATION (hair, fur, backlit fabric, soft studio edges) ---
    inner = (a >= 0.95) & (dist_in >= 4.0)
    if inner.sum() < 50:
        inner = (a >= 0.90) & (dist_in >= 2.0)
    inner_p85 = float(np.percentile(gray[inner], 85)) if inner.sum() >= 30 else 180.0

    # Strict uncontaminated foreground pigment seed (erodes inward past white hair/fur contamination!)
    erode_r = 4.5 if before["halo_width_px"] >= 3.0 else 3.0
    is_white_contam = (gray > max(200.0, inner_p85 + 18.0)) & (sat < 0.24)
    seed = (a >= 0.96) & (dist_in >= erode_r) & (~is_white_contam)
    if seed.sum() < 40:
        seed = (a >= 0.92) & (dist_in >= 2.0) & (~is_white_contam)
    if seed.sum() < 20:
        seed = a >= 0.90

    # 1. Propagate clean hair/fur/skin foreground color smoothly across entire transition & outer rim
    f_prop = _cascaded_fg_propagate(rgb, seed)
    prop_gray = 0.299 * f_prop[..., 0] + 0.587 * f_prop[..., 1] + 0.114 * f_prop[..., 2]

    # 2. Closed-form studio-white unmixing on translucent pixels
    fringe_bright = (a > 0.06) & (a < 0.92) & (gray > prop_gray + 15.0)
    bg_est = float(np.percentile(gray[fringe_bright], 90)) if fringe_bright.sum() >= 30 else 240.0
    bg_est = float(np.clip(bg_est, 210.0, 252.0))
    f_unmix = np.clip((rgb - (1.0 - a[..., None]) * bg_est) / np.maximum(a[..., None], 0.35), 0.0, 255.0)

    # 3. Localized replacement weight:
    #    - 100% clean extrapolated foreground on low alpha (`a < 0.55`)
    #    - Inside `0.55 <= a <= 0.99` and outermost `8px`, ONLY replace pixels that are suspiciously brighter
    #      and less saturated than their own local true interior color (`gray > prop_gray + 10`)!
    #    -> Solid product interior (`dist_in > 9px` or non-halo colors) stays 100% BIT-EXACT!
    excess = np.clip((gray - prop_gray - 8.0) / 32.0, 0.0, 1.0)
    low_sat_gate = np.clip((0.34 - sat) / 0.18, 0.25, 1.0)
    outer_band = np.clip(1.0 - (dist_in - 2.5) / 6.5, 0.0, 1.0)
    trans_w = 1.0 - np.clip((a - 0.50) / 0.45, 0.0, 1.0)
    fix_w = np.clip(np.maximum(trans_w, outer_band * excess * low_sat_gate), 0.0, 1.0)

    # Blend unmixed + propagated true pigment (heavier weight on propagated pigment at very low alpha!)
    unmix_ratio = np.clip((a - 0.25) / 0.55, 0.0, 0.35)[..., None]
    clean_fg = unmix_ratio * f_unmix + (1.0 - unmix_ratio) * f_prop
    out_rgb = (1.0 - fix_w[..., None]) * rgb + fix_w[..., None] * clean_fg
    out_rgb = np.clip(out_rgb, 0.0, 255.0)

    # 4. Gently suppress ghostly bright-white low-alpha mist tails without trimming dark crisp hair strands!
    out_a = a.copy()
    if tighten_mist_alpha:
        mist_score = np.clip((gray - prop_gray - 16.0) / 36.0, 0.0, 1.0) * np.clip((0.72 - a) / 0.50, 0.0, 1.0)
        a_tight = np.clip((a - 0.06) / 0.94, 0.0, 1.0) ** 1.35
        out_a = (1.0 - mist_score) * a + mist_score * a_tight
        out_a = np.clip(out_a, 0.0, 1.0)

    after = detect_alpha_halo(out_rgb, out_a)
    return out_rgb, out_a, {
        "applied_strong": True,
        "bg_est": round(bg_est, 1),
        "before": before,
        "after": after,
    }


def sanitize_rgba_studio_debris(
    product_rgba: Image.Image,
    display_mode: str,
    category: str = "",
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Remove detached achromatic bright studio softbox/panel artifacts from ghost_mannequin_studio RGBA cutouts.

    Strictly scoped by domain (`ghost_mannequin_studio`), component count (`==2` significant components),
    horizontal non-overlap, upper-left/right border attachment with bottom clearance, low saturation,
    bright overexposed diffuser core (`luma>=240`), uniform core texture, and high convexity/solidity.
    """
    rgba = product_rgba.convert("RGBA")
    arr = np.array(rgba, dtype=np.uint8)
    h, w = arr.shape[:2]
    total_px = max(1, h * w)
    tel: Dict[str, Any] = {
        "applied": False,
        "removed_count": 0,
        "display_mode": str(display_mode),
        "category": str(category),
        "reason": "skip_scope",
        "candidates_inspected": [],
    }
    if display_mode != "ghost_mannequin_studio":
        return rgba, tel

    alpha_bin = (arr[:, :, 3] > 10).astype(np.uint8)
    n_cc, labels, stats, centroids = cv2.connectedComponentsWithStats(alpha_bin, connectivity=8)
    min_sig_area = max(180, int(0.004 * total_px))
    sig_comps = [ci for ci in range(1, n_cc) if int(stats[ci, cv2.CC_STAT_AREA]) >= min_sig_area]
    if len(sig_comps) != 2:
        tel["reason"] = f"sig_comps={len(sig_comps)}"
        return rgba, tel

    sig_comps.sort(key=lambda ci: int(stats[ci, cv2.CC_STAT_AREA]), reverse=True)
    main_ci, cand_ci = sig_comps[0], sig_comps[1]
    mx, my, mw, mh, main_area = [int(v) for v in stats[main_ci]]
    cx, cy, cw, ch, cand_area = [int(v) for v in stats[cand_ci]]
    main_area_frac = float(main_area / total_px)
    area_ratio = float(cand_area / max(1, main_area))

    if main_area_frac < 0.15:
        tel["reason"] = f"small_main({main_area_frac:.3f})"
        return rgba, tel

    # Horizontal separation: candidate centroid strictly outside main bbox span + horizontal overlap <= 10%
    cand_cent_x = float(centroids[cand_ci][0])
    hor_outside = (cand_cent_x < (mx - 0.02 * w)) or (cand_cent_x > (mx + mw + 0.02 * w))
    hor_ov = max(0, min(mx + mw, cx + cw) - max(mx, cx))
    hor_ov_ratio = float(hor_ov / max(1, cw))

    # Upper corner/side border attachment with bottom clearance
    touches_side = (cx <= 8) or ((cx + cw) >= (w - 8))
    upper_pos = (cy <= 16) and ((cy + ch) <= (h - 0.05 * h))

    # Photometric & structural properties on candidate component pixels
    cmask = labels == cand_ci
    rgb_c = arr[cmask, :3].astype(np.float32)
    luma_c = 0.299 * rgb_c[:, 0] + 0.587 * rgb_c[:, 1] + 0.114 * rgb_c[:, 2]
    sat_c = rgb_c.max(axis=1) - rgb_c.min(axis=1)
    mean_sat = float(sat_c.mean()) if sat_c.size else 99.0
    mean_luma = float(luma_c.mean()) if luma_c.size else 0.0
    luma_p75 = float(np.percentile(luma_c, 75)) if luma_c.size else 0.0
    bright240_frac = float((luma_c >= 240.0).mean()) if luma_c.size else 0.0

    # Bright diffuser sheet uniformity (measured on luma>=220 diffuser sheet, ignoring dark softbox housing rim)
    bright_px = luma_c[luma_c >= 220.0]
    if bright_px.size >= 80:
        diffuser_mean_luma = float(bright_px.mean())
        diffuser_std_luma = float(bright_px.std())
    else:
        diffuser_mean_luma = 0.0
        diffuser_std_luma = 999.0

    contours, _ = cv2.findContours(cmask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        convexity = float(cand_area / max(1.0, hull_area))
        _, (rw, rh), _ = cv2.minAreaRect(cnt)
        rect_solidity = float(cand_area / max(1.0, float(rw * rh)))
    else:
        convexity = 0.0
        rect_solidity = 0.0

    cand_stats = {
        "bbox": [cx, cy, cw, ch],
        "main_bbox": [mx, my, mw, mh],
        "area_ratio": round(area_ratio, 4),
        "hor_outside": bool(hor_outside),
        "hor_ov_ratio": round(hor_ov_ratio, 4),
        "touches_side": bool(touches_side),
        "upper_pos": bool(upper_pos),
        "mean_sat": round(mean_sat, 2),
        "mean_luma": round(mean_luma, 1),
        "luma_p75": round(luma_p75, 1),
        "bright240_frac": round(bright240_frac, 4),
        "diffuser_mean_luma": round(diffuser_mean_luma, 1),
        "diffuser_std_luma": round(diffuser_std_luma, 2),
        "convexity": round(convexity, 3),
        "rect_solidity": round(rect_solidity, 3),
    }
    tel["candidates_inspected"].append(cand_stats)

    passed = (
        (0.01 <= area_ratio <= 0.35)
        and hor_outside
        and (hor_ov_ratio <= 0.10)
        and touches_side
        and upper_pos
        and (mean_sat <= 2.5)
        and (luma_p75 >= 225.0)
        and (mean_luma >= 180.0)
        and (bright240_frac >= 0.55)
        and (diffuser_mean_luma >= 242.0)
        and (diffuser_std_luma <= 12.0)
        and (convexity >= 0.90)
        and (rect_solidity >= 0.72)
    )
    if not passed:
        tel["reason"] = "criteria_not_met"
        return rgba, tel

    # Dilate only within detached region outside main component box margin so dark anti-aliased fringe is cleared
    out_arr = arr.copy()
    del_mask = cv2.dilate(cmask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    keep_main = labels == main_ci
    del_mask = del_mask & (~keep_main)
    out_arr[del_mask] = 0

    ys, xs = np.where(out_arr[:, :, 3] > 10)
    if xs.size == 0 or ys.size == 0:
        tel["reason"] = "empty_after_strip"
        return rgba, tel
    pad = 6
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    cropped = out_arr[y0:y1, x0:x1]

    tel["applied"] = True
    tel["removed_count"] = 1
    tel["reason"] = "detached_achromatic_softbox_removed"
    tel["removed_bbox"] = [cx, cy, cw, ch]
    tel["cropped_bbox"] = [x0, y0, x1, y1]
    tel["orig_size"] = [w, h]
    tel["clean_size"] = [int(x1 - x0), int(y1 - y0)]
    return Image.fromarray(cropped, mode="RGBA"), tel

