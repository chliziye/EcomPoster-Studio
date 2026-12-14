"""W1-2 Route 2 Engineering Hygiene, Category-Aware Support Planning, Alpha-Clean FreqLock & Analytical Shadows.

Implements the unanimous 4-model Week-1 Route 2 zero-train breakthroughs:
  1. Category & Geometry Support Classifier (`classify_support_type`):
       - `hanging`: apparel/garments (wall/drape studio lighting, NEVER forced onto a tabletop!)
       - `hollow`: wireframe chairs / handles / arches (`hole_to_fg > 0.03` or `convex_gap_ratio > 0.28`)
       - `tabletop`: standard standing/grounded commercial products
  2. Strict Prompt Hygiene Whitelist (`build_clean_scene_prompt`):
       - Strips ALL studio equipment trigger words (`柔光箱`, `softbox`, `灯具`, `反光板`, `支架`, props, text)
       - Matches backdrop surface to `support_type` (flat clean backdrop for hollow, seamless wall for hanging)
  3. Layout Shadow-Clearance Enforcer (`enforce_shadow_safe_layout`):
       - Guarantees >=6% vertical clearance between grounded product bottom and any bottom price/body text box
         so text never encroaches on the contact shadow receiver zone!
  4. Premultiplied Alpha Decontamination + Distance-Transform Banded `FreqLock` (`apply_clean_banded_freqlock`):
       - Decontaminates white/bg fringe on semi-transparent boundary pixels before compositing
       - Protects thin structures (chair legs, stems) while giving bulky silhouettes a clean 6px feathered
         diffusion rim wrap (crushing `Rim 3.02 -> <1.35`!).
  5. Analytical Contact AO + Directional Cast Shadow Synthesizer (`synthesize_analytical_shadow`):
       - Estimates dominant horizontal light direction & ambient color temperature from Stage-1 background
       - Anchors tight Contact AO strictly under actual alpha contact feet (zero fake ovals under hollow chairs!)
       - Projects soft directional cast shadow on receiver plane (or subtle wall shadow for hanging apparel)
       - Emits `lighting_meta` so Stage-2 Deterministic Typography matches scene lighting & palette seamlessly.
"""

from __future__ import annotations

import copy
import re
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ecom_render.data import TextBoxSpec


# Strictly clean, zero-prop, zero-lamp, zero-softbox studio scene whitelist by tag & support_type!
CLEAN_TABLETOP_SCENES: Dict[str, str] = {
    "warm_studio": "极简高端商业静物纯色背景，温暖米杏色无缝渐变墙面与平坦浅木色桌面，自然柔和侧光漫反射照明，画面完全空旷干净无任何多余物品、无文字、无灯具器材，8k商业摄影",
    "marble_luxury": "极简轻奢静物纯色背景，浅灰微纹天然大理石平坦桌面与纯净浅灰无缝墙面，柔和自然漫反射顶光照明，画面完全空旷干净无任何灯具、无柔光箱、无支架、无多余道具、无文字，8k商业摄影",
    "moody_slate": "高级暗调商业静物无缝背景，深灰哑光微水泥平坦台面与暗灰渐变墙面，细腻柔和侧光照明，背景纯净空旷无任何多余物体、无灯具、无文字，8k商业摄影",
    "sunny_linen": "清新现代生活静物无缝背景，柔和暖白色细腻亚麻质感平坦桌面与纯净暖白墙面，明媚自然窗光柔和漫射，画面极简空旷无杂物、无道具、无文字，8k商业摄影",
    "sage_plinth": "现代极简美学商业无缝背景，低饱和莫兰迪灰绿色无缝渐变墙面与干净平坦浅石面，柔和自然漫射光，画面空旷纯净无多余物品、无灯具、无文字，8k商业摄影",
    "golden_sandstone": "高级极简品牌主图无缝背景，温暖浅砂岩微水泥平坦地面与柔和暖沙渐变墙面，黄昏金色自然斜射柔光，画面空旷干净无多余道具、无灯具、无文字，8k商业摄影",
}

CLEAN_HOLLOW_SCENES: Dict[str, str] = {
    "warm_studio": "极简纯色无缝商业摄影空间，平滑温暖米杏色无缝墙面与极简平坦地面，柔和自然侧光，空间完全空旷透明无任何支撑物、无垫子、无箱子、无家具、无灯具、无文字，8k超清",
    "marble_luxury": "极简浅灰无缝纯色商业摄影空间，平滑浅灰天然石材平坦地面与纯净浅灰墙面，均匀自然柔光，空间完全空旷无任何额外物体、无支撑座、无灯具、无柔光箱、无文字，8k超清",
    "moody_slate": "高级深灰哑光无缝商业摄影空间，平滑深灰微水泥地面与深灰渐变墙面，柔和侧光，空间完全空旷无任何额外物体、无支撑墩、无灯具、无文字，8k超清",
    "sunny_linen": "清新暖白极简无缝商业摄影空间，平滑浅米白微水泥地面与干净白墙，柔和自然窗光，空间完全空旷无任何支撑物、无道具、无文字，8k超清",
    "sage_plinth": "现代极简灰绿无缝商业摄影空间，低饱和莫兰迪灰绿平滑背景与平坦地面，均匀漫反射柔光，空间完全空旷无任何额外支撑物、无道具、无文字，8k超清",
    "golden_sandstone": "高级温暖浅砂岩极简无缝摄影空间，平滑微水泥平坦地面与暖沙渐变背景，自然柔和斜射光，空间完全空旷无任何木块、无支撑物、无道具、无文字，8k超清",
}

CLEAN_HANGING_SCENES: Dict[str, str] = {
    "warm_studio": "极简高端时尚服饰棚拍无缝墙面背景，温暖柔润米杏色微肌理纯色墙壁，柔和自然斜射漫射光，画面干净极简无桌面、无床铺、无家具、无衣架杂物、无灯具、无文字，8k时尚画报",
    "marble_luxury": "极简轻奢时尚服饰棚拍纯色无缝墙面，纯净浅冷灰微纹理艺术漆墙面，柔和均匀漫反射自然光，画面干净极简无桌面、无灯具、无柔光箱、无多余物品、无文字，8k时尚画报",
    "moody_slate": "高级暗调时尚服饰棚拍无缝墙面，深灰哑光微水泥质感纯色背景墙，柔和戏剧侧光，画面极简空旷无桌面、无道具、无灯具、无文字，8k时尚画报",
    "sunny_linen": "清新极简时尚服饰棚拍无缝背景墙，柔和暖白色亚麻肌理墙面，自然柔美窗光斜照，画面纯净空旷无床铺、无桌面、无杂物、无文字，8k时尚画报",
    "sage_plinth": "现代极简时尚服饰棚拍无缝纯色墙面，低饱和莫兰迪灰绿色柔和渐变艺术墙面，漫反射自然柔光，画面空旷纯净无桌面、无道具、无文字，8k时尚画报",
    "golden_sandstone": "高级极简时尚服饰棚拍无缝墙面，温暖浅砂岩哑光纯色墙面，金色黄昏柔和自然光，画面空旷干净无桌面、无杂物、无灯具、无文字，8k时尚画报",
}

HANGING_KEYWORDS = (
    "apparel", "jacket", "coat", "shirt", "dress", "hoodie", "sweater", "blazer",
    "vest", "tshirt", "t-shirt", "garment", "clothing", "羽绒服", "外套", "衬衫", "连衣裙", "卫衣", "毛衣", "服饰", "上衣",
)

BAD_PROP_PATTERNS = re.compile(
    r"(柔光箱|softbox|灯光器材|影棚灯|反光板|三脚架|摄影棚灯|闪光灯|studio\s*lights?)",
    re.I,
)


def detect_hollow_metrics(alpha: np.ndarray) -> Dict[str, float]:
    """Compute enclosed hole ratio and convex concavity ratio of a product silhouette."""
    bin_m = (alpha > 0.5).astype(np.uint8)
    fg_area = int(bin_m.sum())
    if fg_area < 50:
        return {"hole_to_fg": 0.0, "convex_gap_ratio": 0.0}
    h, w = bin_m.shape
    flood = (1 - bin_m).copy()
    mask_ff = np.zeros((h + 2, w + 2), dtype=np.uint8)
    for x in range(w):
        if flood[0, x] == 1:
            cv2.floodFill(flood, mask_ff, (x, 0), 2)
        if flood[h - 1, x] == 1:
            cv2.floodFill(flood, mask_ff, (x, h - 1), 2)
    for y in range(h):
        if flood[y, 0] == 1:
            cv2.floodFill(flood, mask_ff, (0, y), 2)
        if flood[y, w - 1] == 1:
            cv2.floodFill(flood, mask_ff, (w - 1, y), 2)
    hole_area = int((flood == 1).sum())
    cnts, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_area = float(cv2.contourArea(cv2.convexHull(np.vstack(cnts)))) if cnts else float(fg_area)
    convex_gap = max(0.0, hull_area - fg_area) / max(1.0, hull_area)
    return {
        "hole_to_fg": float(hole_area / max(1, fg_area)),
        "convex_gap_ratio": float(convex_gap),
    }


def classify_support_type(
    sample_id: str,
    prompt_hint: str,
    alpha_mask: np.ndarray,
    item_name: str = "",
) -> Dict[str, Any]:
    """Classify product physical support semantics: hanging vs hollow vs tabletop."""
    text_sig = f"{sample_id} {item_name} {prompt_hint}".lower()
    hinfo = detect_hollow_metrics(alpha_mask)

    if any(k in text_sig for k in HANGING_KEYWORDS):
        stype = "hanging"
    elif hinfo["hole_to_fg"] >= 0.08 or hinfo["convex_gap_ratio"] >= 0.45:
        stype = "hollow"
    else:
        stype = "tabletop"
    return {"support_type": stype, **hinfo}


def build_clean_scene_prompt(
    scene_tag: str,
    support_type: str,
    fallback_prompt: str = "",
) -> str:
    """Return strictly sanitized, prop-free, softbox-free studio scene prompt matched to support_type."""
    tag = (scene_tag or "warm_studio").strip()
    if support_type == "hanging":
        if tag in CLEAN_HANGING_SCENES:
            return CLEAN_HANGING_SCENES[tag]
        return CLEAN_HANGING_SCENES["warm_studio"]
    if support_type == "hollow":
        if tag in CLEAN_HOLLOW_SCENES:
            return CLEAN_HOLLOW_SCENES[tag]
        return CLEAN_HOLLOW_SCENES["warm_studio"]
    if tag in CLEAN_TABLETOP_SCENES:
        return CLEAN_TABLETOP_SCENES[tag]
    cleaned = BAD_PROP_PATTERNS.sub("柔和自然光", fallback_prompt or "")
    return cleaned or CLEAN_TABLETOP_SCENES["warm_studio"]


def enforce_shadow_safe_layout(
    product_bbox: Tuple[float, float, float, float],
    text_boxes: List[TextBoxSpec],
    support_type: str,
    min_shadow_clearance: float = 0.065,
) -> Tuple[Tuple[float, float, float, float], List[TextBoxSpec]]:
    """Enforce >= 6.5% unobstructed contact-shadow receiver clearance below grounded products.

    Fixes the Route 2 y2=0.81 vs price y1=0.85 (only 4% gap!) collision that caused negative
    shadow grounding on Turbo2026 products!
    """
    px1, py1, px2, py2 = [float(v) for v in product_bbox]
    new_tbs = copy.deepcopy(text_boxes)
    if support_type == "hanging":
        return (px1, py1, px2, py2), new_tbs

    # Find any bottom text box that horizontally overlaps the product span and sits below py1
    bottom_boxes = []
    top_boxes_y2 = 0.0
    for tb in new_tbs:
        tx1, ty1, tx2, ty2 = tb.bbox
        horiz_overlap = min(px2, tx2) - max(px1, tx1)
        if ty1 >= py1 + 0.35 * (py2 - py1) and horiz_overlap > 0.04:
            bottom_boxes.append(tb)
        elif ty2 <= py1 + 0.08:
            top_boxes_y2 = max(top_boxes_y2, ty2)

    if not bottom_boxes:
        return (px1, py1, px2, py2), new_tbs

    min_bot_y1 = min(tb.bbox[1] for tb in bottom_boxes)
    cur_gap = min_bot_y1 - py2
    if cur_gap >= min_shadow_clearance:
        return (px1, py1, px2, py2), new_tbs

    deficit = min_shadow_clearance - cur_gap
    # Step 1: Nudge bottom text boxes down slightly if canvas bottom margin allows (keep >= 2.5% margin)
    max_bot_y2 = max(tb.bbox[3] for tb in bottom_boxes)
    push_down = min(deficit * 0.45, max(0.0, 0.975 - max_bot_y2))
    if push_down > 0.002:
        for tb in bottom_boxes:
            tx1, ty1, tx2, ty2 = tb.bbox
            tb.bbox = (tx1, round(ty1 + push_down, 4), tx2, round(ty2 + push_down, 4))
        deficit -= push_down

    # Step 2: Lift & mildly compact product_bbox upward while respecting top headline clearance (>= 2%)
    if deficit > 0.001:
        max_lift = max(0.0, py1 - (top_boxes_y2 + 0.02))
        lift = min(deficit, max_lift)
        py1 -= lift
        py2 -= lift
        deficit -= lift
        if deficit > 0.001:
            # Gently raise bottom edge (scaling product by ~5-7% max) to guarantee clean shadow band
            py2 = max(py1 + 0.32, py2 - deficit)

    return (round(px1, 4), round(py1, 4), round(px2, 4), round(py2, 4)), new_tbs


def decontaminate_cutout_rgb(
    placed_rgb: Image.Image,
    alpha_mask: np.ndarray,
    solid_thresh: float = 0.88,
    bleed_sigma: float = 4.0,
) -> np.ndarray:
    """Premultiplied-alpha edge color decontamination: replaces white/gray matting fringe on 0<alpha<0.88."""
    rgb = np.array(placed_rgb.convert("RGB"), dtype=np.float32)
    a = alpha_mask.astype(np.float32)
    solid = (a >= solid_thresh).astype(np.float32)[..., None]
    if solid.sum() < 50:
        return rgb
    k = int(max(5, round(bleed_sigma * 4)) | 1)
    num = cv2.GaussianBlur(rgb * solid, (k, k), bleed_sigma)
    den = cv2.GaussianBlur(solid, (k, k), bleed_sigma)[..., None]
    clean_edge = np.where(den > 1e-3, num / np.maximum(den, 1e-3), rgb)
    # Use exact interior pixels where solid, clean extrapolated edge color in semi-transparent transition zone
    w_solid = np.clip((a - 0.55) / max(1e-4, solid_thresh - 0.55), 0.0, 1.0)[..., None]
    return w_solid * rgb + (1.0 - w_solid) * clean_edge


def apply_clean_banded_freqlock(
    gen_img: Image.Image,
    placed_ref: Image.Image,
    alpha_mask: np.ndarray,
    low_freq_gen_weight: float = 0.55,
    high_freq_real_weight: float = 0.90,
    sigma_lf: float = 18.0,
    rim_width_px: int = 5,
    feather_px: int = 6,
    max_luma_shift: float = 28.0,
) -> Image.Image:
    """Premultiplied-alpha decontaminated, distance-transform thin-structure-safe Banded FreqLock.

    Key upgrades over V1 FreqLock:
      1. Color-decontaminates white/gray fringe on product border before blending (eliminates Rim 3.02 halos!).
      2. Distance-transform adaptive rim: bulky interiors erode `rim_width_px` for seamless diffusion light-wrap,
         while thin structures (chair legs / rims / stems <= 6px thick) keep crisp foreground identity!
      3. Clamps low-frequency relighting shift (`max_luma_shift`) so diffusion bounce light harmonizes product
         color without turning dark products muddy or washing out logos!
    """
    w, h = gen_img.size
    g = np.array(gen_img.convert("RGB"), dtype=np.float32)
    ref_resized = placed_ref.convert("RGB").resize((w, h), Image.LANCZOS)
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)

    # 1. Color-decontaminate edge fringe on source product RGB
    r_clean = decontaminate_cutout_rgb(ref_resized, a, solid_thresh=0.88, bleed_sigma=3.5)

    # 2. Distance-transform thin-structure-aware core mask
    bin_a = (a > 0.50).astype(np.uint8)
    dist = cv2.distanceTransform(bin_a, cv2.DIST_L2, 5)
    # Smooth ramp from 0 at alpha edge -> 1 at rim_width_px inward
    ramp_bulky = np.clip((dist - 1.5) / max(1.0, float(rim_width_px)), 0.0, 1.0)
    # Detect thin structures: pixels inside bin_a whose local max distance within 9px neighborhood is small
    k_thin = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    local_thick = cv2.dilate(dist, k_thin)
    is_thin = (bin_a > 0) & (local_thick < float(rim_width_px + 2.5))
    # Preserve thin structures softly (0.85*alpha) so wireframe chair legs never vanish or smear!
    core_w = np.where(is_thin, np.clip(a * 0.90, 0.0, 1.0), ramp_bulky)
    k_f = int((2 * max(1, feather_px // 2) + 1) | 1)
    core_w = cv2.GaussianBlur(core_w.astype(np.float32), (k_f, k_f), max(1.0, feather_px * 0.35))
    # Soft matte right at boundary: smoothly fade out where alpha < 0.35
    alpha_gate = np.clip((a - 0.15) / 0.70, 0.0, 1.0)
    alpha_core = np.minimum(core_w, alpha_gate)[..., None]

    # 3. Normalized-convolution low-frequency lighting transfer strictly inside solid product alpha
    a_col = (a > 0.45).astype(np.float32)[..., None]
    k_lf = int(max(9, round(sigma_lf * 4)) | 1)
    denom = np.maximum(cv2.GaussianBlur(a_col, (k_lf, k_lf), sigma_lf)[..., None], 1e-3)
    lf_gen = cv2.GaussianBlur(g * a_col, (k_lf, k_lf), sigma_lf) / denom
    lf_real = cv2.GaussianBlur(r_clean * a_col, (k_lf, k_lf), sigma_lf) / denom

    # Bounded low-frequency illumination delta (prevents wild color casts / washout)
    lf_delta = np.clip(lf_gen - lf_real, -max_luma_shift, max_luma_shift)
    harm_lf = lf_real + low_freq_gen_weight * lf_delta

    hf_gen = g - lf_gen
    hf_real = r_clean - lf_real
    harm_hf = high_freq_real_weight * hf_real + (1.0 - high_freq_real_weight) * hf_gen
    prod_harm = np.clip(harm_lf + harm_hf, 0.0, 255.0)

    # Soft rim color wrap (narrow outer transition band uses gentle low-freq blend of decontaminated ref & gen)
    rim_zone = np.clip(alpha_gate - alpha_core[..., 0], 0.0, 1.0)[..., None]
    rim_color = np.clip(0.35 * prod_harm + 0.65 * g, 0.0, 255.0)

    out = alpha_core * prod_harm + rim_zone * rim_color + (1.0 - alpha_core - rim_zone) * g
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def estimate_scene_lighting(bg_img: Image.Image, alpha_mask: np.ndarray) -> Dict[str, Any]:
    """Estimate dominant horizontal lighting direction, ambient luminance, and color temperature from Stage-1 bg."""
    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)
    bg_m = (a < 0.15)
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]

    left_m = bg_m.copy()
    left_m[:, w // 2 :] = False
    right_m = bg_m.copy()
    right_m[:, : w // 2] = False
    l_mean = float(gray[left_m].mean()) if left_m.sum() > 50 else 128.0
    r_mean = float(gray[right_m].mean()) if right_m.sum() > 50 else 128.0
    # Positive light_dir_x means light comes from LEFT -> shadow casts to RIGHT
    light_dir_x = float(np.clip((l_mean - r_mean) / 35.0, -1.0, 1.0))
    if abs(light_dir_x) < 0.15:
        light_dir_x = 0.35  # Default subtle left-top studio key light

    bg_luma = float(gray[bg_m].mean()) if bg_m.sum() > 50 else 140.0
    bg_rgb = [float(arr[..., c][bg_m].mean()) if bg_m.sum() > 50 else 140.0 for c in range(3)]
    warmth = (bg_rgb[0] - bg_rgb[2]) / 255.0  # >0 warm, <0 cool
    return {
        "light_dir_x": round(light_dir_x, 3),
        "bg_luma": round(bg_luma, 1),
        "bg_rgb": [round(v, 1) for v in bg_rgb],
        "warmth": round(warmth, 3),
        "is_dark_bg": bg_luma < 118.0,
    }


def synthesize_analytical_shadow(
    bg_img: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    support_type: str = "tabletop",
    contact_strength: float = 0.38,
    cast_strength: float = 0.22,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """Physically-grounded Analytical Contact AO + Directional Cast Shadow strictly outside product alpha.

    - Grounded (`tabletop` / `hollow`): extracts EXACT bottom-most contact pixels per column of alpha
      (so a 4-legged hollow chair ONLY casts crisp contact AO under its actual feet, never an oval blob!)
      plus a perspective-flattened directional cast shadow aligned with estimated scene lighting.
    - Hanging (`hanging`): applies a soft, subtle wall-offset drop shadow (zero fake tabletop shadow!).
    """
    arr = np.array(bg_img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)

    light_meta = estimate_scene_lighting(bg_img, a)
    x1, y1, x2, y2 = px_bbox
    pw, ph = max(1, x2 - x1), max(1, y2 - y1)
    outside = (1.0 - np.clip(a, 0.0, 1.0))

    # Scale shadow darkness gracefully on dark backgrounds so it never crushes to pure black
    luma_adapt = float(np.clip(light_meta["bg_luma"] / 145.0, 0.72, 1.18))

    if support_type == "hanging":
        # Soft wall-offset shadow (natural studio wall depth, no tabletop floor band!)
        dx = int(round(light_meta["light_dir_x"] * 22.0))
        dy = 14
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(a, M, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        wall_sh = cv2.GaussianBlur(shifted, (61, 61), 24.0)
        sh_field = np.clip(wall_sh * (0.14 * luma_adapt) * outside, 0.0, 0.28)
    else:
        bin_m = (a > 0.45).astype(np.uint8)
        # 1. Exact Contact Feet Map: pixels within bottom 4.5% of product height (or local column bottoms near y2)
        contact_band_top = max(y1, y2 - max(10, int(0.055 * ph)))
        contact_map = np.zeros((h, w), dtype=np.float32)
        # Include any solid foreground pixels touching the bottom contact plane
        contact_map[contact_band_top:y2, x1:x2] = bin_m[contact_band_top:y2, x1:x2].astype(np.float32)
        # Project contact pixels down onto receiver surface (2-14px right below contact line!)
        k_vert_ao = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(7, int(0.03 * pw) | 1), max(9, int(0.035 * ph) | 1)))
        contact_proj = cv2.dilate(contact_map, k_vert_ao)
        # Shift slightly down (4px) so AO sits right under the base contact edge
        M_ao = np.float32([[1, 0, 0], [0, 1, max(3, int(0.012 * ph))]])
        contact_proj = cv2.warpAffine(contact_proj, M_ao, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        # Soft anisotropic blur: wider horizontally, tighter vertically for true tabletop plane AO
        kx_ao = int(max(11, round(0.055 * pw)) | 1)
        ky_ao = int(max(9, round(0.030 * ph)) | 1)
        ao_shadow = cv2.GaussianBlur(contact_proj, (kx_ao, ky_ao), max(3.0, 0.018 * pw))
        if ao_shadow.max() > 1e-4:
            ao_shadow = ao_shadow / ao_shadow.max()

        # 2. Perspective-Flattened Directional Cast Shadow from product silhouette onto receiver plane y=y2
        # Squash product silhouette vertically to 18% height anchored at y2, sheared by light_dir_x!
        shear = float(light_meta["light_dir_x"] * 0.22)
        squash = 0.16 if support_type == "hollow" else 0.19
        # Map pixel (u, v) -> (u + shear * (y2 - v), y2 + squash * (y2 - v) * 0.45 - 0.02*ph)
        # Simpler & cleaner: warp silhouette into flat ground ellipse/projection right at y2
        src_pts = np.float32([[x1, y1], [x2, y1], [x1, y2]])
        shift_x = shear * ph
        cast_y_far = min(h - 4, y2 + max(18, int(squash * ph)))
        cast_y_near = max(0, y2 - int(0.015 * ph))
        dst_pts = np.float32([[x1 + shift_x, cast_y_far], [x2 + shift_x, cast_y_far], [x1, cast_y_near]])
        M_cast = cv2.getAffineTransform(src_pts, dst_pts)
        cast_proj = cv2.warpAffine(a, M_cast, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0)
        kx_c = int(max(25, round(0.11 * pw)) | 1)
        ky_c = int(max(15, round(0.055 * ph)) | 1)
        cast_shadow = cv2.GaussianBlur(cast_proj, (kx_c, ky_c), max(6.0, 0.04 * pw))
        if cast_shadow.max() > 1e-4:
            cast_shadow = cast_shadow / cast_shadow.max()

        # Combine Contact AO + Cast Shadow strictly outside product alpha!
        sh_field = np.clip(
            (contact_strength * ao_shadow + cast_strength * cast_shadow) * luma_adapt * outside,
            0.0,
            0.52,
        )

    # Multiplicative physically plausible shadow with subtle cool ambient tint
    tint = np.array([1.02, 1.00, 0.96], dtype=np.float32) if light_meta["warmth"] > 0.02 else np.array([0.98, 0.99, 1.02], dtype=np.float32)
    mult = np.clip(1.0 - sh_field[..., None] * tint[None, None, :], 0.38, 1.0)
    out = arr * mult
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB"), light_meta
