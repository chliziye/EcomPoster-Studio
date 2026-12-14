"""Route 2 V3.8 Mode-A Pixel-Lock Finish, Directional Rim, Two-Layer Shadow & Hasselblad Optical Film Chain.

Upgrades V3.5 background-only film grading with the Qoder 5-model optical film pipeline (while preserving
100% Mode-A Strict Pixel Lock inside opaque product pixels: `interior_delta_e <= 0.2`, `DINO >= 0.998`):
  1. Asymmetric Photographic Dodge & Burn: off-center radial studio light sculpting toward key-light side
     and subtle `-0.20EV` shadow-corner falloff — creates authentic medium-format lens dimensionality!
  2. True Luminance-Only (YCbCr Y-Channel) Medium-Format Film Grain: midtone-weighted (`sigma ~ 2.4/255`)
     monochrome luminance grain with ZERO cheap RGB color noise!
  3. Delicate Warm Highlight Halation: strictly on high-luminance backdrop peaks (`luma > 0.88`), 5px warm
     red-amber screen bloom at `4.5%` — genuine Kodak/Hasselblad film texture!
  4. Low-Key Tonal Lock (`moody_luxury` / `obsidian_lowkey_mirror`): gently pulls over-bright backdrop areas
     into velvety B&O dark obsidian charcoal without touching the product or mirror highlights!
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ecom_render.inference.alpha_decontam import decontaminate_alpha_halo
from ecom_render.inference.analytical_shadow import (
    apply_clean_banded_freqlock,
    decontaminate_cutout_rgb,
    estimate_scene_lighting,
    synthesize_analytical_shadow,
)


def apply_editorial_relighting(
    gen_img: Image.Image,
    placed_ref: Image.Image,
    alpha_mask: np.ndarray,
    light_meta: Dict[str, Any],
    strict_pixel_lock: bool = True,
    light_wrap_strength: float = 0.09,
    shading_strength: float = 0.0,
    wb_harmony: float = 0.0,
) -> Image.Image:
    """Mode-A Strict Pixel-Lock Compositor + Directional Key-Light-Facing Rim Wrap."""
    w, h = gen_img.size
    gen = np.array(gen_img.convert("RGB"), dtype=np.float32)
    ref_resized = placed_ref.convert("RGB").resize((w, h), Image.LANCZOS)
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)
    a = np.clip(a, 0.0, 1.0)
    fg_m = a > 0.35
    if fg_m.sum() < 50:
        return gen_img.convert("RGB")

    if strict_pixel_lock:
        r_clean, a_clean, _ = decontaminate_alpha_halo(ref_resized, a, force=False, tighten_mist_alpha=True)
        bin_a = (a_clean > 0.50).astype(np.uint8)
        dist_in = cv2.distanceTransform(bin_a, cv2.DIST_L2, 5)
        core_w = np.clip((dist_in - 0.5) / 2.0, 0.0, 1.0)
        alpha_eff = np.where(a_clean > 0.50, np.maximum(core_w, a_clean * 0.96), a_clean)
        alpha_eff = np.clip(alpha_eff, 0.0, 1.0)[..., None]
        out = alpha_eff * r_clean + (1.0 - alpha_eff) * gen
        a = a_clean
    else:
        base_pil = apply_clean_banded_freqlock(
            gen_img, placed_ref, a,
            low_freq_gen_weight=0.35, high_freq_real_weight=0.95,
            sigma_lf=22.0, rim_width_px=4, feather_px=4, max_luma_shift=16.0,
        )
        out = np.array(base_pil, dtype=np.float32)

    # Directional Key-Light-Facing Rim Wrap (ONLY light-facing silhouette normals receive subtle optical bounce!)
    if light_wrap_strength > 1e-4:
        outside = 1.0 - a
        bg_only = gen * outside[..., None]
        bg_blur = cv2.GaussianBlur(bg_only, (19, 19), 5.5)
        den_blur = np.maximum(cv2.GaussianBlur(outside, (19, 19), 5.5)[..., None], 1e-3)
        rim_bg_col = bg_blur / den_blur

        bin_a = (a > 0.45).astype(np.uint8)
        dist_in = cv2.distanceTransform(bin_a, cv2.DIST_L2, 5)
        edge_band = np.exp(-((dist_in / 2.5) ** 2)) * a

        gx = cv2.Sobel(dist_in, cv2.CV_32F, 1, 0, ksize=5)
        gy = cv2.Sobel(dist_in, cv2.CV_32F, 0, 1, ksize=5)
        norm_mag = np.sqrt(gx * gx + gy * gy) + 1e-5
        nx_out = -gx / norm_mag
        ny_out = -gy / norm_mag

        lx = float(light_meta.get("light_dir_x", 0.35))
        l_vec_x = -float(np.sign(lx if abs(lx) > 0.08 else 0.35)) * 0.85
        l_vec_y = -0.52
        l_len = np.sqrt(l_vec_x * l_vec_x + l_vec_y * l_vec_y)
        l_vec_x /= l_len
        l_vec_y /= l_len

        facing = np.clip(nx_out * l_vec_x + ny_out * l_vec_y, 0.0, 1.0) ** 1.4
        rim_luma = (0.299 * rim_bg_col[..., 0] + 0.587 * rim_bg_col[..., 1] + 0.114 * rim_bg_col[..., 2]) / 255.0
        luma_gate = np.clip((rim_luma - 0.25) / 0.65, 0.0, 1.0)
        wrap_w = (light_wrap_strength * edge_band * facing * luma_gate)[..., None]

        screen_col = 255.0 - (255.0 - np.clip(out, 0, 255)) * (255.0 - rim_bg_col) / 255.0
        out = (1.0 - wrap_w) * out + wrap_w * screen_col

    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")


def _measure_existing_floor_shadow(
    bg_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
) -> float:
    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    x1, y1, x2, y2 = px_bbox
    pw, ph = max(1, x2 - x1), max(1, y2 - y1)
    by1, by2 = min(h - 1, y2), min(h, y2 + max(18, int(0.11 * ph)))
    rx1, rx2 = max(0, x1 - int(0.10 * pw)), min(w, x2 + int(0.10 * pw))
    if by2 <= by1 + 2 or rx2 <= rx1 + 4:
        return 0.0
    under = gray[by1:by2, rx1:rx2]
    side_l = gray[by1:by2, max(0, rx1 - int(0.25 * pw)) : rx1]
    side_r = gray[by1:by2, rx2 : min(w, rx2 + int(0.25 * pw))]
    refs = [s.mean() for s in (side_l, side_r) if s.size > 40]
    if not refs or under.size < 40:
        return 0.0
    floor_ref = float(np.mean(refs))
    return float((floor_ref - under.mean()) / max(30.0, floor_ref))


def apply_v43_nearfield_contact_ao(
    bg_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    support_type: str = "tabletop",
    display_mode: Optional[str] = None,
    has_baked_reflection: bool = False,
    light_dir_x: float = 0.35,
) -> Image.Image:
    """V4.3 P0 Per-Column Near-Field Contact Crevice AO strictly outside `alpha >= 0.25`."""
    dm = display_mode or support_type
    if dm in ("ghost_mannequin_studio", "hanging_with_rail") or support_type == "hanging" or has_baked_reflection:
        return bg_img.convert("RGB")

    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    a = np.clip(a.astype(np.float32), 0.0, 1.0)
    # Zero product interior mutation invariant: 0.0 everywhere alpha >= 0.25!
    outside = np.clip(1.0 - a / 0.25, 0.0, 1.0)

    x1, y1, x2, y2 = [int(v) for v in px_bbox]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    pw, ph = max(16, x2 - x1), max(16, y2 - y1)

    y_start = max(y1, y2 - max(16, int(0.14 * ph)))
    crevice = np.zeros((h, w), dtype=np.float32)
    fg_band = (a[y_start:y2, x1:x2] > 0.50)
    for lx in range(x2 - x1):
        ys_col = np.where(fg_band[:, lx])[0]
        if len(ys_col) > 0:
            yc = y_start + int(ys_col[-1])
            cy1, cy2 = min(h - 1, yc + 1), min(h, yc + 4)
            if cy2 > cy1:
                crevice[cy1:cy2, x1 + lx] = 1.0

    if crevice.max() <= 0.0:
        return bg_img.convert("RGB")

    kx = int(max(9, round(0.030 * pw)) | 1)
    ky = int(max(7, round(0.022 * ph)) | 1)
    ao = cv2.GaussianBlur(crevice, (kx, ky), sigmaX=max(2.6, 0.010 * pw), sigmaY=max(2.2, 0.008 * ph))
    if ao.max() > 1e-5:
        ao = ao / float(ao.max())

    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    bg_m = a < 0.15
    bg_luma = float(gray[bg_m].mean()) if bg_m.sum() > 50 else 140.0
    luma_adapt = float(np.clip(bg_luma / 145.0, 0.72, 1.15))

    field = np.clip(ao * (0.44 * luma_adapt) * outside, 0.0, 0.50)
    tint = np.array([0.98, 0.99, 1.02], dtype=np.float32) if abs(light_dir_x) >= 0.0 else np.ones((3,), dtype=np.float32)
    mult = np.clip(1.0 - field[..., None] * tint[None, None, :], 0.42, 1.0)
    out = np.where((a >= 0.25)[..., None], arr, arr * mult)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def compute_tabletop_foot_metrics(
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
) -> Dict[str, float]:
    """Compute bottom-8% and bottom-14% horizontal support occupancy fractions inside px_bbox."""
    a = alpha_mask.astype(np.float32)
    h, w = a.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in px_bbox]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    pw, ph = max(1, x2 - x1), max(1, y2 - y1)
    if x2 <= x1 or y2 <= y1:
        return {"foot8": 1.0, "band14": 1.0}
    crop = a[y1:y2, x1:x2] > 0.25
    b8 = max(1, int(round(0.08 * ph)))
    b14 = max(1, int(round(0.14 * ph)))
    foot8 = float(crop[-b8:, :].any(axis=0).mean())
    band14 = float(crop[-b14:, :].any(axis=0).mean())
    return {"foot8": round(foot8, 4), "band14": round(band14, 4)}


def _build_silhouette_floor_pool(
    a: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    light_dir_x: float = 0.35,
    foot_only_frac: Optional[float] = None,
    sig_up_frac: float = 0.032,
    sig_dn_frac: float = 0.072,
    sx_frac: float = 0.065,
) -> Optional[np.ndarray]:
    """Build normalized smooth elliptical shadow pool projected below `px_bbox` from foreground silhouette."""
    h, w = a.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in px_bbox]
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    pw, ph = max(16, x2 - x1), max(16, y2 - y1)
    if x2 <= x1 + 4 or y2 <= y1 + 4 or y2 >= h - 2:
        return None

    ys = np.arange(y1, y2, dtype=np.float32)
    h_frac = np.clip((float(y2) - ys) / float(ph), 0.0, 1.0)
    if foot_only_frac is not None:
        # Restrict support columns to actual contact feet/base (prevents dress hems/skirts casting wide blankets)
        w_y = np.where(h_frac <= float(foot_only_frac), 1.0 / (1.0 + 1.5 * h_frac), 0.0).astype(np.float32)
    else:
        w_y = 1.0 / (1.0 + 0.9 * h_frac)
    col_raw = (a[y1:y2, x1:x2] * w_y[:, None]).sum(axis=0)
    pos_cols = col_raw[col_raw > 0]
    if pos_cols.size == 0:
        return None
    p95 = float(np.percentile(pos_cols, 95))
    col_norm = np.clip(col_raw / max(1e-4, p95), 0.0, 1.0)
    u = np.linspace(-1.0, 1.0, max(1, x2 - x1), dtype=np.float32)
    taper = np.clip(np.cos(u * np.pi * 0.44), 0.15, 1.0) ** 0.7
    col_w = col_norm * taper

    sigma_1d = max(16.0, 0.08 * pw)
    k_1d = int(max(31, (round(sigma_1d * 4.0) // 2) * 2 + 1))
    col_smooth = cv2.GaussianBlur(col_w.reshape(1, -1), (k_1d, 1), sigmaX=sigma_1d, sigmaY=0.0, borderType=cv2.BORDER_CONSTANT).reshape(-1)
    if col_smooth.max() > 1e-5:
        col_smooth = col_smooth / float(col_smooth.max())

    yy = np.arange(h, dtype=np.float32)
    y_center = float(min(h - 4, y2 + max(8, int(0.024 * ph))))
    sig_up = max(12.0, sig_up_frac * ph)
    sig_dn = max(22.0, sig_dn_frac * ph)
    env_y = np.where(
        yy < y_center,
        np.exp(-0.5 * ((yy - y_center) / sig_up) ** 2),
        np.exp(-0.5 * ((yy - y_center) / sig_dn) ** 2),
    ).astype(np.float32)

    proj = np.zeros((h, w), dtype=np.float32)
    proj[:, x1:x2] = env_y[:, None] * col_smooth[None, :]

    sx2 = max(16.0, sx_frac * pw)
    sy2 = max(9.0, 0.025 * ph)
    kx2 = int(max(19, (round(sx2 * 3.0) // 2) * 2 + 1))
    ky2 = int(max(13, (round(sy2 * 3.0) // 2) * 2 + 1))
    proj = cv2.GaussianBlur(proj, (kx2, ky2), sigmaX=sx2, sigmaY=sy2)
    dx = int(round(float(np.clip(light_dir_x, -1.0, 1.0)) * 0.018 * pw))
    if dx != 0:
        M = np.float32([[1, 0, dx], [0, 1, 0]])
        proj = cv2.warpAffine(proj, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
    if proj.max() > 1e-5:
        proj = proj / float(proj.max())
    return proj


def apply_v450_overhang_ambient_ao(
    bg_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    display_mode: str = "tabletop",
    has_baked_reflection: bool = False,
    existing_diff_shadow: float = 0.0,
    light_dir_x: float = 0.35,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """V4.5.0 Overhead Overhang Ambient Occlusion strictly outside `alpha >= 0.25`.

    Only fires for narrow-foot overhanging tabletop silhouettes (`foot8 < 0.18 and band14 < 0.25`
    and `not has_baked_reflection`). Uses height-weighted column projection onto an asymmetric
    vertical tabletop envelope below `y2` with zero interior mutation (`alpha >= 0.25`).
    """
    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip(a.astype(np.float32), 0.0, 1.0)
    fm = compute_tabletop_foot_metrics(a, px_bbox)
    foot8, band14 = fm["foot8"], fm["band14"]

    if display_mode != "tabletop":
        return bg_img.convert("RGB"), {"applied": False, "reason": f"dm={display_mode}", "foot8": foot8, "band14": band14}
    if has_baked_reflection:
        return bg_img.convert("RGB"), {"applied": False, "reason": "baked_reflection", "foot8": foot8, "band14": band14}
    if not (foot8 < 0.18 and band14 < 0.25):
        return bg_img.convert("RGB"), {"applied": False, "reason": "foot_gate_skip", "foot8": foot8, "band14": band14}

    proj = _build_silhouette_floor_pool(a, px_bbox, light_dir_x=light_dir_x)
    if proj is None:
        return bg_img.convert("RGB"), {"applied": False, "reason": "degenerate_bbox", "foot8": foot8, "band14": band14}

    outside = np.clip(1.0 - a / 0.25, 0.0, 1.0)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    bg_m = a < 0.15
    bg_luma = float(gray[bg_m].mean()) if bg_m.sum() > 50 else 140.0
    luma_adapt = float(np.clip(bg_luma / 170.0, 0.85, 1.05))
    deficit_scale = float(np.clip((0.18 - float(existing_diff_shadow)) / 0.14, 0.25, 1.0))
    peak_atten = float(np.clip(0.23 * luma_adapt * deficit_scale, 0.0, 0.26))

    field = np.clip(proj * peak_atten * outside, 0.0, 0.26)
    tint = np.array([0.97, 0.985, 1.015], dtype=np.float32)
    mult = np.clip(1.0 - field[..., None] * tint[None, None, :], 0.70, 1.0)
    out = np.where((a >= 0.25)[..., None], arr, arr * mult)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB"), {
        "applied": True,
        "reason": "overhang_tabletop_ao",
        "foot8": foot8,
        "band14": band14,
        "peak_atten": round(peak_atten, 4),
        "existing_diff_shadow": round(float(existing_diff_shadow), 4),
    }


def apply_v452_deficit_ambient_ao(
    bg_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    display_mode: str = "tabletop",
    has_baked_reflection: bool = False,
    existing_diff_shadow: float = 0.0,
    light_dir_x: float = 0.35,
    ao_trigger_thresh: float = 42.0,
    skip_bright_underfloor_thresh: float = -1.0,
    use_v464_micro_floor_ao: bool = False,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """V4.5.2/V4.5.3/V4.6.4 Deficit-Gated Ambient Floor Pool (strictly outside `alpha >= 0.25`, 0 interior diff, rDL15 guarded).

    Freezes all well-grounded (`ao_pre >= ao_trigger_thresh`), bright-underfloor fur/cushion cases,
    and wall-hung/ghost SKUs at 0 pixel diff. When `use_v464_micro_floor_ao=True`, allows a tight
    micro-crease contact shadow rescue on `hollow_floor` / `floor_showcase` pedestals when `ao_pre < 15.0`
    and `existing_diff_shadow` is moderately negative (`>= -0.18`).
    """
    if display_mode not in ("tabletop", "macro_tabletop", "hollow_floor", "worn_full_body", "floor_showcase"):
        return bg_img.convert("RGB"), {"applied": False, "reason": f"dm_skip:{display_mode}"}
    if has_baked_reflection:
        return bg_img.convert("RGB"), {"applied": False, "reason": "baked_reflection"}
    is_floor_micro_candidate = bool(
        use_v464_micro_floor_ao
        and display_mode in ("hollow_floor", "floor_showcase")
        and float(existing_diff_shadow) < float(skip_bright_underfloor_thresh)
        and float(existing_diff_shadow) >= -0.18
    )
    if float(existing_diff_shadow) < float(skip_bright_underfloor_thresh) and (not is_floor_micro_candidate):
        return bg_img.convert("RGB"), {"applied": False, "reason": "bright_underfloor_skip"}

    from ecom_render.inference.qa_gates import check_figure_ground_separation, measure_contact_shadow_presence

    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip(a.astype(np.float32), 0.0, 1.0)

    ao_pre = measure_contact_shadow_presence(bg_img, a, px_bbox)
    ao_score_pre = float(ao_pre["contact_shadow_score"])
    if is_floor_micro_candidate and ao_score_pre >= 15.0:
        return bg_img.convert("RGB"), {"applied": False, "reason": "bright_underfloor_skip", "ao_pre": ao_score_pre}
    if ao_score_pre >= ao_trigger_thresh:
        return bg_img.convert("RGB"), {"applied": False, "reason": "ao_already_ok", "ao_pre": ao_score_pre}

    is_floor_thin = display_mode in ("worn_full_body", "hollow_floor", "floor_showcase")
    proj = _build_silhouette_floor_pool(
        a,
        px_bbox,
        light_dir_x=light_dir_x,
        foot_only_frac=0.14 if is_floor_micro_candidate else (0.18 if is_floor_thin else None),
        sig_up_frac=0.018 if is_floor_micro_candidate else (0.024 if is_floor_thin else 0.032),
        sig_dn_frac=0.032 if is_floor_micro_candidate else (0.048 if is_floor_thin else 0.068),
        sx_frac=0.035 if is_floor_micro_candidate else (0.045 if is_floor_thin else 0.065),
    )
    if proj is None:
        return bg_img.convert("RGB"), {"applied": False, "reason": "degenerate_bbox", "ao_pre": ao_score_pre}

    outside = np.clip(1.0 - a / 0.25, 0.0, 1.0)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    bg_m = a < 0.15
    bg_luma = float(gray[bg_m].mean()) if bg_m.sum() > 50 else 140.0
    luma_adapt = float(np.clip(bg_luma / 170.0, 0.85, 1.05))
    deficit_ratio = float(np.clip((58.0 - ao_score_pre) / 58.0, 0.20, 1.0))

    # Tighter ceiling for slim-foot floor scenes and backlit/bright-underfloor tabletops (e.g. fur / sunlit stone)
    if is_floor_micro_candidate:
        cap = 0.11
    elif is_floor_thin:
        cap = 0.14
    elif float(existing_diff_shadow) < -0.03:
        cap = 0.15
    elif display_mode == "macro_tabletop":
        cap = 0.25
    else:
        cap = 0.22
    base_atten = float(np.clip(cap * luma_adapt * deficit_ratio, 0.0, cap))

    rdl15_before = float(check_figure_ground_separation(bg_img, a)["ring_delta_l_p15"])
    tint = np.array([0.97, 0.985, 1.015], dtype=np.float32)

    chosen_img: Optional[Image.Image] = None
    chosen_atten = 0.0
    rdl15_after = rdl15_before
    for mult_try in (1.0, 0.5):
        pk = base_atten * mult_try
        field = np.clip(proj * pk * outside, 0.0, cap)
        mult = np.clip(1.0 - field[..., None] * tint[None, None, :], 0.72, 1.0)
        out_arr = np.where((a >= 0.25)[..., None], arr, arr * mult)
        cand_img = Image.fromarray(out_arr.clip(0, 255).astype(np.uint8), mode="RGB")
        rdl15_cand = float(check_figure_ground_separation(cand_img, a)["ring_delta_l_p15"])
        if rdl15_cand >= rdl15_before - 0.15:
            chosen_img = cand_img
            chosen_atten = pk
            rdl15_after = rdl15_cand
            break

    if chosen_img is None:
        return bg_img.convert("RGB"), {
            "applied": False,
            "reason": "rdl15_rollback",
            "ao_pre": ao_score_pre,
            "rdl15_before": round(rdl15_before, 2),
        }

    ao_post = float(measure_contact_shadow_presence(chosen_img, a, px_bbox)["contact_shadow_score"])
    if ao_post <= ao_score_pre + 1.0:
        return bg_img.convert("RGB"), {
            "applied": False,
            "reason": "no_ao_gain_rollback",
            "ao_pre": ao_score_pre,
            "ao_post": ao_post,
        }
    return chosen_img, {
        "applied": True,
        "reason": f"deficit_ao_{display_mode}",
        "ao_pre": ao_score_pre,
        "ao_post": ao_post,
        "peak_atten": round(chosen_atten, 4),
        "rdl15_before": round(rdl15_before, 2),
        "rdl15_after": round(rdl15_after, 2),
    }


def apply_v43_boundary_separation_guard(
    img: Image.Image,
    alpha_mask: np.ndarray,
    min_ring_dl: float = 14.0,
    max_nudge: float = 0.16,
    display_mode: str = "",
    px_bbox: Optional[Tuple[int, int, int, int]] = None,
    use_v451_norm_contour_sep: bool = False,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """V4.3.1 P0+ Monotonic Contour-Ring L* Contrast Guard strictly outside `alpha >= 0.25` (0 interior ΔE!)."""
    orig_u8 = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = orig_u8.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))
    a = np.clip(a.astype(np.float32), 0.0, 1.0)
    outside = np.clip(1.0 - a / 0.25, 0.0, 1.0)

    lab = cv2.cvtColor(orig_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)

    bin_fg = (a > 0.55).astype(np.uint8)
    if bin_fg.sum() < 50:
        return img.convert("RGB"), {"ring_nudge_frac": 0.0, "ring_dl_before": 30.0, "ring_dl_after": 30.0, "rolled_back": False}

    k_in10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg_rim = ((bin_fg > 0) & (cv2.erode(bin_fg, k_in10) == 0)).astype(np.float32)
    num_l = cv2.GaussianBlur(L * fg_rim, (37, 37), 12.0)
    den_l = np.maximum(cv2.GaussianBlur(fg_rim, (37, 37), 12.0), 1e-4)
    l_fg_local = num_l / den_l

    k_r1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_r2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    k_r3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (69, 69))
    ring_eval = (cv2.dilate(bin_fg, k_r2) > 0) & (cv2.dilate(bin_fg, k_r1) == 0) & (a < 0.15)
    if ring_eval.sum() < 40:
        return img.convert("RGB"), {"ring_nudge_frac": 0.0, "ring_dl_before": 30.0, "ring_dl_after": 30.0, "rolled_back": False}

    dl_local = np.abs(L - l_fg_local)
    dl_before_p15 = float(np.percentile(dl_local[ring_eval], 15))
    dl_before = float(np.percentile(dl_local[ring_eval], 25))
    deficit = np.clip((float(min_ring_dl) - dl_local) / max(4.0, float(min_ring_dl)), 0.0, 1.0)
    nudge_frac = float((deficit[ring_eval] > 0.05).mean())
    if dl_before >= float(min_ring_dl) and nudge_frac < 0.08:
        return img.convert("RGB"), {"ring_nudge_frac": round(nudge_frac, 4), "ring_dl_before": round(dl_before, 2), "ring_dl_after": round(dl_before, 2), "rolled_back": False}

    # V4.3.1 Forensic A Fix: push background AWAY from l_fg_local (L >= l_fg_local -> push brighter, else darker)
    # Never cross l_fg_local; attenuate near L=93 ceiling or L=8 floor to avoid clipping.
    gap_signed = L - l_fg_local
    dir_sign = np.where(gap_signed >= 0.0, 1.0, -1.0).astype(np.float32)
    med_gap = float(np.median(gap_signed[ring_eval]))
    global_sign = 1.0 if med_gap >= 0.0 else -1.0
    dir_sign = np.where(np.abs(gap_signed) < 1.5, global_sign, dir_sign).astype(np.float32)
    headroom = np.where(dir_sign > 0, np.clip((96.0 - L) / 14.0, 0.0, 1.0), np.clip((L - 4.0) / 14.0, 0.0, 1.0))
    if display_mode == "worn_full_body" and px_bbox is not None:
        _, fy1, _, fy2 = [int(v) for v in px_bbox]
        head_cut = max(0, min(h, fy1 + int(0.32 * max(16, fy2 - fy1))))
        if head_cut > 0:
            head_band = np.zeros((h, w), dtype=np.float32)
            head_band[:head_cut, :] = 1.0
            headroom = np.where((head_band > 0.5) & (dir_sign < 0), 0.0, headroom)
    if use_v451_norm_contour_sep:
        bg_valid = (a < 0.25).astype(np.float32)
        raw_field = deficit * dir_sign * headroom * bg_valid
        num_dir = cv2.GaussianBlur(raw_field, (41, 41), 13.0)
        den_dir = np.maximum(cv2.GaussianBlur(bg_valid, (41, 41), 13.0), 0.15)
        smooth_dir = num_dir / den_dir
        dist_px = cv2.distanceTransform((bin_fg == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
        dist_sigma = max(16.0, float(min(h, w)) * 0.0235)
        dist_env = np.exp(-0.5 * (dist_px / dist_sigma) ** 2).astype(np.float32) * outside
        eff_nudge = min(float(max_nudge), 0.125)
        delta_l_field = smooth_dir * dist_env * (eff_nudge * 100.0)
    else:
        ring_env = ((cv2.dilate(bin_fg, k_r3) > 0) & (a < 0.25)).astype(np.float32)
        ring_env = cv2.GaussianBlur(ring_env, (49, 49), 18.0) * outside
        delta_l_field = cv2.GaussianBlur(deficit * dir_sign * headroom * ring_env, (49, 49), 16.0) * (float(max_nudge) * 100.0) * outside

    lab_new = lab.copy()
    lab_new[..., 0] = np.clip(lab[..., 0] + delta_l_field * 2.55, 2.0, 252.0)
    nudged_u8 = cv2.cvtColor(np.clip(lab_new, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    # Bit-exact interior preservation inside alpha >= 0.25!
    final_u8 = np.where((a >= 0.25)[..., None], orig_u8, nudged_u8)

    lab_after = cv2.cvtColor(final_u8, cv2.COLOR_RGB2LAB).astype(np.float32)[..., 0] * (100.0 / 255.0)
    dl_after_map = np.abs(lab_after - l_fg_local)
    dl_after = float(np.percentile(dl_after_map[ring_eval], 25))
    dl_after_p15 = float(np.percentile(dl_after_map[ring_eval], 15))

    # Strict monotonic non-degradation rollback guard!
    p15_tol = 0.05 if use_v451_norm_contour_sep else 0.15
    if dl_after < dl_before - 0.05 or dl_after_p15 < dl_before_p15 - p15_tol:
        return Image.fromarray(orig_u8, mode="RGB"), {
            "ring_nudge_frac": round(nudge_frac, 4),
            "ring_dl_before": round(dl_before, 2),
            "ring_dl_after": round(dl_before, 2),
            "rolled_back": True,
        }

    return Image.fromarray(final_u8, mode="RGB"), {
        "ring_nudge_frac": round(nudge_frac, 4),
        "ring_dl_before": round(dl_before, 2),
        "ring_dl_after": round(dl_after, 2),
        "rolled_back": False,
    }


def apply_v454_p15_contour_polish(
    img: Image.Image,
    alpha_mask: np.ndarray,
    display_mode: str = "",
    px_bbox: Optional[Tuple[int, int, int, int]] = None,
    material_tier: str = "opaque_diffuse",
    trigger_p15: float = 8.0,
    target_dl: float = 12.5,
    max_shift: float = 5.5,
    dist_sigma: float = 14.0,
    border_margin: int = 10,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """V4.5.4 Sign-Consistent Tail-Deficit p15 Contour Polish strictly outside `alpha >= 0.25`.

    Pre-smooths `(L - l_fg_local)` before taking `sign` so adjacent foreground/background polarity
    flips never cancel out, targeting only low-p15 contours (`rDL15 < trigger_p15`) with 0 interior
    mutation, outer border-strip freeze, `worn_full_body` head guard, and triple monotonic rollback.
    """
    if material_tier == "transparent_liquid":
        return img.convert("RGB"), {"applied": False, "reason": "transparent_liquid_skip"}

    from ecom_render.inference.qa_gates import (
        check_figure_ground_separation,
        measure_background_texture_richness,
    )

    orig_u8 = np.array(img.convert("RGB"), dtype=np.uint8)
    h, w = orig_u8.shape[:2]
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    a = np.clip(a.astype(np.float32), 0.0, 1.0)

    sep0 = check_figure_ground_separation(img, a)
    p15_0 = float(sep0["ring_delta_l_p15"])
    p25_0 = float(sep0["ring_delta_l_p25"])
    if p15_0 >= float(trigger_p15):
        return img.convert("RGB"), {"applied": False, "reason": "p15_already_ok", "p15_0": p15_0, "p15_1": p15_0}

    bin_fg = (a > 0.55).astype(np.uint8)
    if bin_fg.sum() < 50:
        return img.convert("RGB"), {"applied": False, "reason": "empty_fg_skip", "p15_0": p15_0, "p15_1": p15_0}

    lap0 = float(measure_background_texture_richness(img, a)["bg_lap_var"])
    outside = np.clip(1.0 - a / 0.25, 0.0, 1.0)
    lab = cv2.cvtColor(orig_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    L = lab[..., 0] * (100.0 / 255.0)

    k_in10 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    fg_rim = ((bin_fg > 0) & (cv2.erode(bin_fg, k_in10) == 0)).astype(np.float32)
    l_fg_local = cv2.GaussianBlur(L * fg_rim, (37, 37), 12.0) / np.maximum(cv2.GaussianBlur(fg_rim, (37, 37), 12.0), 1e-4)

    k_r1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    k_r2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (23, 23))
    ring_eval = (cv2.dilate(bin_fg, k_r2) > 0) & (cv2.dilate(bin_fg, k_r1) == 0) & (a < 0.15)
    if ring_eval.sum() < 40:
        return img.convert("RGB"), {"applied": False, "reason": "empty_ring_skip", "p15_0": p15_0, "p15_1": p15_0}

    bg_valid = (a < 0.25).astype(np.float32)
    gap_raw = (L - l_fg_local) * bg_valid
    gap_sm = cv2.GaussianBlur(gap_raw, (21, 21), 6.0) / np.maximum(cv2.GaussianBlur(bg_valid, (21, 21), 6.0), 0.15)
    med_gap = float(np.median((L - l_fg_local)[ring_eval]))
    g_sign = 1.0 if med_gap >= 0.0 else -1.0
    dir_sign = np.where(np.abs(gap_sm) < 2.0, g_sign, np.where(gap_sm >= 0.0, 1.0, -1.0)).astype(np.float32)

    dl_local = np.abs(L - l_fg_local)
    deficit = np.clip((float(target_dl) - dl_local) / max(4.0, float(target_dl)), 0.0, 1.0) ** 1.3
    headroom = np.where(dir_sign > 0, np.clip((96.0 - L) / 12.0, 0.0, 1.0), np.clip((L - 6.0) / 12.0, 0.0, 1.0))
    if display_mode == "worn_full_body" and px_bbox is not None:
        _, fy1, _, fy2 = [int(v) for v in px_bbox]
        head_cut = max(0, min(h, fy1 + int(0.32 * max(16, fy2 - fy1))))
        if head_cut > 0:
            hb = np.zeros((h, w), dtype=np.float32)
            hb[:head_cut, :] = 1.0
            headroom = np.where((hb > 0.5) & (dir_sign < 0), 0.0, headroom)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d_edge = np.minimum(np.minimum(yy, float(h - 1) - yy), np.minimum(xx, float(w - 1) - xx))
    border_w = np.clip((d_edge - 4.0) / max(1.0, float(border_margin) - 4.0), 0.0, 1.0)

    raw = deficit * dir_sign * headroom * bg_valid
    sm = cv2.GaussianBlur(raw, (25, 25), 7.5) / np.maximum(cv2.GaussianBlur(bg_valid, (25, 25), 7.5), 0.15)
    dist_px = cv2.distanceTransform((bin_fg == 0).astype(np.uint8), cv2.DIST_L2, 5).astype(np.float32)
    dist_env = np.exp(-0.5 * (dist_px / float(dist_sigma)) ** 2).astype(np.float32) * outside * border_w
    dL = np.clip(sm * dist_env * float(max_shift), -float(max_shift), float(max_shift))

    lab_new = lab.copy()
    lab_new[..., 0] = np.clip(lab[..., 0] + dL * 2.55, 2.0, 252.0)
    nudged_u8 = cv2.cvtColor(np.clip(lab_new, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    out_u8 = np.where(((a >= 0.25) | (np.abs(dL) < 0.02))[..., None], orig_u8, nudged_u8)
    out_im = Image.fromarray(out_u8, mode="RGB")

    sep1 = check_figure_ground_separation(out_im, a)
    p15_1 = float(sep1["ring_delta_l_p15"])
    p25_1 = float(sep1["ring_delta_l_p25"])
    lap1 = float(measure_background_texture_richness(out_im, a)["bg_lap_var"])
    lap_ratio = lap1 / max(1e-3, lap0)
    if p15_1 < p15_0 + 0.15 or p25_1 < p25_0 - 0.10 or lap_ratio < 0.95 or lap_ratio > 1.08:
        return Image.fromarray(orig_u8, mode="RGB"), {
            "applied": False,
            "reason": "guard_rollback",
            "p15_0": p15_0,
            "p15_1": p15_1,
            "p25_0": p25_0,
            "p25_1": p25_1,
            "lap_ratio": round(lap_ratio, 4),
        }

    return out_im, {
        "applied": True,
        "reason": "p15_contour_polish",
        "p15_0": p15_0,
        "p15_1": p15_1,
        "p25_0": p25_0,
        "p25_1": p25_1,
        "max_dL": round(float(np.abs(dL).max()), 2),
        "lap_ratio": round(lap_ratio, 4),
    }


def synthesize_smart_editorial_shadow(
    bg_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    support_type: str = "tabletop",
    display_mode: Optional[str] = None,
    has_baked_reflection: bool = False,
    contact_seam_y_frac: float = 1.0,
    forced_light_dir_x: Optional[float] = None,
    use_v43_contact_ao: bool = False,
    light_confidence: float = 0.5,
    use_v432_wall_shadow: bool = False,
    use_v450_overhang_ambient_ao: bool = False,
    use_v452_deficit_ambient_ao: bool = False,
    use_v453_calibrated_deficit_ao: bool = False,
    use_v464_micro_floor_ao: bool = False,
) -> Tuple[Image.Image, Dict[str, Any]]:
    dm = display_mode or support_type
    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)
    a = np.clip(a.astype(np.float32), 0.0, 1.0)
    outside = 1.0 - a
    light_meta = estimate_scene_lighting(bg_img, a)
    if forced_light_dir_x is not None:
        light_meta["light_dir_x"] = round(float(forced_light_dir_x), 3)

    if dm == "ghost_mannequin_studio":
        lx = float(light_meta["light_dir_x"])
        if use_v432_wall_shadow:
            m_near = np.float32([[1, 0, int(round(lx * 10.0))], [0, 1, 8]])
            m_wide = np.float32([[1, 0, int(round(lx * 22.0))], [0, 1, 14]])
            sh_near = cv2.GaussianBlur(cv2.warpAffine(a, m_near, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0), (31, 31), 11.0)
            sh_wide = cv2.GaussianBlur(cv2.warpAffine(a, m_wide, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0), (75, 75), 28.0)
            sh_field = np.clip((sh_near * 0.105 + sh_wide * 0.065) * outside, 0.0, 0.165)
            out = arr * (1.0 - sh_field[..., None])
            light_meta["existing_diff_shadow"] = 0.0
            light_meta["shadow_mode"] = "ghost_wall_depth_v432"
            return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB"), light_meta
        dx = int(round(lx * 18.0))
        dy = 10
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        wall_sh = cv2.GaussianBlur(shifted, (71, 71), 28.0)
        sh_field = np.clip(wall_sh * 0.075 * outside, 0.0, 0.14)
        out = arr * (1.0 - sh_field[..., None])
        light_meta["existing_diff_shadow"] = 0.0
        light_meta["shadow_mode"] = "ghost_wall_depth"
        return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB"), light_meta

    if has_baked_reflection and dm == "tabletop":
        x1, y1, x2, y2 = px_bbox
        ph = max(1, y2 - y1)
        pw = max(1, x2 - x1)
        seam_y = int(round(y1 + ph * np.clip(contact_seam_y_frac, 0.55, 0.90)))
        seam_band = np.zeros((h, w), dtype=np.float32)
        sy1 = max(0, seam_y - 4)
        sy2 = min(h, seam_y + 6)
        rx1 = max(0, x1 - int(0.06 * pw))
        rx2 = min(w, x2 + int(0.06 * pw))
        seam_band[sy1:sy2, rx1:rx2] = 1.0
        seam_sh = cv2.GaussianBlur(seam_band, (25, 11), 6.0) * outside
        sh_field = np.clip(seam_sh * 0.24, 0.0, 0.30)
        out = arr * (1.0 - sh_field[..., None])
        light_meta["existing_diff_shadow"] = 0.0
        light_meta["shadow_mode"] = "mirror_contact_seam"
        return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB"), light_meta

    if dm == "hanging_with_rail" or support_type == "hanging":
        img_out, lm = synthesize_analytical_shadow(
            bg_img, a, px_bbox, support_type="hanging", contact_strength=0.22, cast_strength=0.14
        )
        lm["existing_diff_shadow"] = 0.0
        lm["shadow_mode"] = "hanging_wall"
        return img_out, lm

    existing = _measure_existing_floor_shadow(bg_img, a, px_bbox)
    if existing >= 0.12:
        contact_s, cast_s = 0.46, 0.14
    elif existing >= 0.05:
        contact_s, cast_s = 0.52, 0.22
    else:
        contact_s, cast_s = 0.58, 0.28

    eff_stype = "hollow" if dm in ("hollow_floor", "worn_full_body", "floor_showcase") else "tabletop"
    if use_v43_contact_ao:
        conf_scale = 0.55 + 0.45 * float(np.clip(float(light_confidence) / 0.35, 0.0, 1.0))
        cast_s = round(cast_s * conf_scale, 3)
    img_out, lm = synthesize_analytical_shadow(
        bg_img, a, px_bbox, support_type=eff_stype, contact_strength=contact_s, cast_strength=cast_s
    )
    if use_v43_contact_ao:
        img_out = apply_v43_nearfield_contact_ao(
            img_out, a, px_bbox, support_type=eff_stype, display_mode=dm,
            has_baked_reflection=has_baked_reflection, light_dir_x=float(lm.get("light_dir_x", 0.35)),
        )
    ov_tag = ""
    if use_v450_overhang_ambient_ao:
        img_out, ov_tel = apply_v450_overhang_ambient_ao(
            img_out, a, px_bbox, display_mode=dm,
            has_baked_reflection=has_baked_reflection,
            existing_diff_shadow=existing,
            light_dir_x=float(lm.get("light_dir_x", 0.35)),
        )
        lm["overhang_ao"] = ov_tel
        if ov_tel.get("applied", False):
            ov_tag = "_v450ov"
    if use_v452_deficit_ambient_ao:
        img_out, def_tel = apply_v452_deficit_ambient_ao(
            img_out, a, px_bbox, display_mode=dm,
            has_baked_reflection=has_baked_reflection,
            existing_diff_shadow=existing,
            light_dir_x=float(lm.get("light_dir_x", 0.35)),
        )
        lm["deficit_ao"] = def_tel
        if def_tel.get("applied", False):
            ov_tag += "_v452ao"
    elif use_v453_calibrated_deficit_ao:
        img_out, def_tel = apply_v452_deficit_ambient_ao(
            img_out, a, px_bbox, display_mode=dm,
            has_baked_reflection=has_baked_reflection,
            existing_diff_shadow=existing,
            light_dir_x=float(lm.get("light_dir_x", 0.35)),
            ao_trigger_thresh=30.0,
            skip_bright_underfloor_thresh=-0.06,
            use_v464_micro_floor_ao=use_v464_micro_floor_ao,
        )
        lm["deficit_ao"] = def_tel
        if def_tel.get("applied", False):
            ov_tag += "_v453ao"
    if forced_light_dir_x is not None:
        lm["light_dir_x"] = round(float(forced_light_dir_x), 3)
    lm["existing_diff_shadow"] = round(existing, 4)
    lm["shadow_mode"] = f"grounded_{eff_stype}{'_v43ao' if use_v43_contact_ao else ''}{ov_tag}"
    return img_out, lm


def apply_editorial_film_grade(
    img: Image.Image,
    alpha_mask: np.ndarray,
    grade_preset: str = "warm_editorial",
    strict_pixel_lock: bool = True,
    add_subtle_grain: bool = True,
    light_dir_x: float = 0.35,
    enforce_lowkey: bool = False,
) -> Image.Image:
    """V3.8 Background-Only Hasselblad Optical Film Pipeline (Y-Channel Grain + Halation + Asymmetric Dodge/Burn)."""
    arr = np.array(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w = arr.shape[:2]
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)
    a = np.clip(a, 0.0, 1.0)[..., None]

    graded = arr.copy()

    # Optional Low-Key Tonal Lock for moody dark obsidian flagship (prevents audio_00188 beige wash!)
    if enforce_lowkey:
        bg_luma = float((0.299 * graded[..., 0] + 0.587 * graded[..., 1] + 0.114 * graded[..., 2])[a[..., 0] < 0.15].mean()) if (a[..., 0] < 0.15).any() else 0.4
        if bg_luma > 0.34:
            # Pull bright beige backdrop cleanly down to rich low-key obsidian charcoal & cool slightly
            scale_lk = float(np.clip(0.30 / max(0.25, bg_luma), 0.42, 0.85))
            graded = np.clip(graded * scale_lk, 0.0, 1.0)
            # Subtle cool graphite shift (removes beige warmth!)
            graded[..., 0] *= 0.94
            graded[..., 2] = np.clip(graded[..., 2] * 1.06, 0.0, 1.0)

    # 1. Gentle S-curve with black-shoulder protection
    s_amt = 0.080 if grade_preset == "moody_luxury" else 0.068
    curved = graded - s_amt * np.sin(2.0 * np.pi * graded) / (2.0 * np.pi)
    graded = np.clip(np.maximum(curved, 0.022 + 0.978 * curved), 0.0, 1.0)

    # 2. Split-toning
    luma = (0.299 * graded[..., 0] + 0.587 * graded[..., 1] + 0.114 * graded[..., 2])[..., None]
    hi_w = np.clip((luma - 0.48) / 0.52, 0.0, 1.0)
    lo_w = np.clip((0.52 - luma) / 0.52, 0.0, 1.0)

    if grade_preset == "warm_editorial":
        graded += hi_w * np.array([0.012, 0.006, -0.008], dtype=np.float32)
        graded += lo_w * np.array([0.003, 0.000, -0.005], dtype=np.float32)
    elif grade_preset == "moody_luxury":
        graded += hi_w * np.array([0.006, 0.005, 0.002], dtype=np.float32)
        graded += lo_w * np.array([-0.005, -0.003, 0.006], dtype=np.float32)
    elif grade_preset == "airy_kinfolk":
        graded = np.clip(graded * 1.018 + 0.006, 0.0, 1.0)
        graded += hi_w * np.array([0.006, 0.007, 0.003], dtype=np.float32)
    elif grade_preset == "cool_museum":
        graded += lo_w * np.array([-0.005, -0.001, 0.007], dtype=np.float32)
    elif grade_preset == "celadon_zen":
        graded += hi_w * np.array([0.004, 0.009, 0.005], dtype=np.float32)
        graded += lo_w * np.array([-0.004, 0.004, 0.006], dtype=np.float32)
    graded = np.clip(graded, 0.0, 1.0)

    # 3. Delicate Warm Highlight Halation (strictly on specular/window peaks > 0.88, 4.5% screen!)
    hi_mask = np.clip((luma[..., 0] - 0.88) / 0.12, 0.0, 1.0)
    if float(hi_mask.max()) > 0.05:
        hal_blur = cv2.GaussianBlur(hi_mask, (15, 15), 4.5)[..., None]
        hal_col = np.array([1.0, 0.62, 0.38], dtype=np.float32)[None, None, :] * hal_blur * 0.045
        graded = np.clip(1.0 - (1.0 - graded) * (1.0 - hal_col), 0.0, 1.0)

    # 4. Asymmetric Photographic Dodge & Burn (vignette center shifted slightly toward key-light side!)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx_shift = 0.50 - float(np.clip(light_dir_x, -1.0, 1.0)) * 0.08
    ny = (yy - 0.44 * h) / (0.64 * h)
    nx = (xx - cx_shift * w) / (0.64 * w)
    r2 = np.clip(nx * nx + ny * ny, 0.0, 2.4)
    vig_amt = 0.11 if grade_preset == "moody_luxury" else 0.075
    vig = np.clip(1.0 - vig_amt * (r2 ** 1.35), 0.80, 1.02)[..., None]
    graded = np.clip(graded * vig, 0.0, 1.0)

    # 5. True Luminance-Only (Y-Channel) Organic Film Grain (midtone-weighted, ZERO cheap RGB color noise!)
    if add_subtle_grain:
        rng = np.random.default_rng(2026)
        raw_n = rng.normal(0.0, 0.0095, size=(h, w)).astype(np.float32)
        # Soft ~1.1px organic film grain clump
        grain_y = cv2.GaussianBlur(raw_n, (3, 3), 0.65)[..., None]
        luma_g = (0.299 * graded[..., 0] + 0.587 * graded[..., 1] + 0.114 * graded[..., 2])[..., None]
        # Stronger in mid-shadows, fading smoothly in bright highlights
        weight_y = np.clip(np.sqrt(np.clip(luma_g * (1.0 - luma_g), 0.0, 0.25)) * 2.2, 0.18, 1.0)
        # Apply identically across R/G/B = pure monochrome luminance grain!
        graded = np.clip(graded + grain_y * weight_y, 0.0, 1.0)

    # Mode A Strict Pixel-Lock: 0% grade inside opaque product core, 100% on backdrop!
    if strict_pixel_lock:
        bg_w = np.clip(1.0 - a * 1.15, 0.0, 1.0)
    else:
        bg_w = 1.0 - 0.72 * a

    final = (1.0 - bg_w) * arr + bg_w * graded
    return Image.fromarray(np.clip(final * 255.0, 0, 255).astype(np.uint8), mode="RGB")
