"""Route 2 V3.5 Cutout Forensics Card & Physical Display-Mode Router.

Implements the unanimous 5-model V3.5 paradigm shift:
    `SKU Forensics Card -> Photography / Display Logic -> Layout -> Theme`
instead of blind `SKU -> Theme`.

Inspects every product cutout BEFORE Stage-1 generation to produce a structured Forensics Card:
  - `display_mode`: one of 6 physically valid commercial photography routes:
      * `macro_tabletop`         : small fresh organic / fruit / jewelry (<100mm) — BANNED from architectural halls!
      * `ghost_mannequin_studio` : 3D invisible-mannequin apparel (no hanger) — neutral studio cyclorama, ZERO fake flat-lay or standing floor shadow!
      * `hanging_with_rail`      : garment cutout with visible hanger — MUST generate continuous hook + hanging rail!
      * `worn_full_body`         : full-body fashion model — continuous floor plane + adult scale + foot contact!
      * `hollow_floor`           : wireframe / legged furniture — clean floor + zero blocks under legs + exact feet AO!
      * `tabletop`               : standard standing countertop product
  - `has_baked_reflection`: detects glossy floor mirror reflection already baked into cutout RGBA (e.g. audio_00188)
      -> forces glossy / polished acrylic or marble tabletop (`roughness <= 0.1`), NEVER rough matte basalt!
  - `product_light_dir_x` & `light_confidence`: estimates dominant horizontal key-light direction baked in the cutout
      so Stage-1 scene sunlight obeys the product's existing lighting (`<=20 deg` azimuth consistency)!
  - `needs_mid_bright_backdrop` / `needs_mid_dark_backdrop`: guarantees `>=25 L*` figure-ground silhouette separation
      (NEVER dark black box on pitch-black wall; NEVER pure white puffer on blown-out white wall!).
  - `asset_risk`: `"strict_pixel_lock"` (Mode A default) vs `"controlled_pilot"`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image

from ecom_render.inference.analytical_shadow import detect_hollow_metrics


HOLLOW_MESH_KEYWORDS = (
    "mesh", "sieve", "strainer", "colander", "sifter", "basket",
    "rattan", "wire", "perforated", "lattice", "筛", "滤",
)


def _keyword_match(sig: str, keywords: Tuple[str, ...]) -> bool:
    """Word-boundary match for pure-ASCII tokens (with optional plural -s), substring match for CJK/compounds."""
    for kw in keywords:
        if kw.isascii() and kw.replace("-", "").isalnum():
            if re.search(rf"(?<![a-z0-9]){re.escape(kw)}s?(?![a-z0-9])", sig):
                return True
        else:
            if kw in sig:
                return True
    return False


MACRO_SMALL_KEYWORDS = (
    "cherry", "cherries", "berry", "strawberry", "fruit", "grape", "blueberry",
    "ring", "earring", "necklace", "jewelry", "bracelet", "lipstick", "lipgloss",
    "车厘子", "樱桃", "草莓", "蓝莓", "水果", "鲜果", "戒指", "耳环", "项链", "珠宝", "口红",
)

MACRO_FRESH_EXTRA_V463 = MACRO_SMALL_KEYWORDS + (
    "lime", "lemon", "banana", "peach", "mango", "kiwi", "fig", "avocado",
    "青柠", "柠檬", "香蕉",
)

FURNITURE_FLOOR_KEYWORDS = (
    "chair", "armchair", "sofa", "stool", "bench", "table", "desk", "cabinet",
    "furniture", "lamp", "扶手椅", "单椅", "悬臂椅", "沙发", "椅", "家具", "茶几",
)

APPAREL_KEYWORDS = (
    "apparel", "jacket", "puffer", "down", "coat", "overcoat", "trench", "blazer",
    "shirt", "hoodie", "sweater", "vest", "tshirt", "t-shirt", "garment", "clothing",
    "羽绒服", "外套", "大衣", "风衣", "衬衫", "卫衣", "毛衣", "服饰", "上衣",
)

MODEL_KEYWORDS = (
    "model", "woman", "man", "girl", "person", "lady", "dress", "gown", "skirt",
    "模特", "连衣裙", "吊带裙", "长裙", "礼服", "穿搭", "裙",
)

GLASS_LIQUID_KEYWORDS = (
    "drink", "juice", "lemon", "lime", "soda", "cocktail", "glass", "water", "tea_cup",
    "气泡", "冷萃", "果茶", "饮品", "玻璃杯", "汽水", "青柠",
)

BEAUTY_BOTTLE_KEYWORDS = (
    "skincare", "serum", "essence", "lotion", "cream", "perfume", "bottle", "cosmetic",
    "精华", "护肤", "面霜", "香水", "乳液", "瓶",
)

COFFEE_BOX_KEYWORDS = (
    "coffee", "espresso", "bean", "drip", "咖啡", "手冲", "挂耳",
)

TEA_KEYWORDS = (
    "tea", "longjing", "matcha", "porcelain", "celadon", "茶叶", "茶礼", "茶具", "龙井", "青瓷", "绿茶", "普洱", "乌龙",
)

AUDIO_TECH_KEYWORDS = (
    "audio", "earbud", "headphone", "airpod", "earphone", "speaker", "camera", "watch", "tech",
    "耳机", "声场", "音箱", "数码", "手表", "相机",
)

FIGURINE_COLLECTIBLE_KEYWORDS = (
    "fox", "animal", "figurine", "sculpture", "statue", "toy", "ornament", "collectible",
    "狐", "摆件", "雕塑", "手办", "器物", "陈设",
)

VEHICLE_FLOOR_KEYWORDS = (
    "motorcycle", "motorbike", "kawasaki", "ducati", "harley", "yamaha", "vespa", "scooter",
    "bicycle", "ebike", "sedan", "suv", "porsche", "mercedes", "ferrari", "lamborghini",
    "bmw", "toyota", "camry", "ford", "mustang", "rover",
    "机车", "摩托", "摩托车", "跑车", "汽车", "轿车", "自行车", "单车",
)

KITCHEN_TABLETOP_KEYWORDS = (
    "sifter", "strainer", "colander", "sieve", "mug", "pitcher", "kettle", "teapot",
    "blender", "toaster", "grinder", "面粉筛", "滤网", "咖啡壶", "水壶", "量杯", "厨具",
)

GADGET_PLAY_KEYWORDS = (
    "view-master", "viewmaster", "binocular", "binoculars", "super soaker", "soaker",
    "water gun", "nerf", "blaster", "controller", "gamepad", "console", "vr",
    "观片机", "望远镜", "水枪", "游戏手柄",
)

MUSICAL_INSTRUMENT_KEYWORDS = (
    "saxophone", "guitar", "piano", "violin", "trumpet", "flute", "clarinet",
    "cello", "drum", "ukulele", "harmonica", "萨克斯", "吉他", "钢琴", "小提琴", "乐器",
)

APPAREL_TOP_COMPOUNDS = (
    "dress shirt", "button shirt", "tank top", "crop top", "polo shirt", "t-shirt", "tshirt",
)

GLASS_LIQUID_KEYWORDS_V463 = (
    "drink", "juice", "soda", "cocktail", "glass", "tea_cup",
    "气泡", "冷萃", "果茶", "饮品", "玻璃杯", "汽水",
)


@dataclass
class CutoutForensicsCard:
    display_mode: str               # macro_tabletop | ghost_mannequin_studio | hanging_with_rail | worn_full_body | hollow_floor | tabletop
    legacy_support_type: str        # tabletop | hollow | hanging (for backwards compatibility with Stage-1 spatial branch)
    category: str
    mean_luma: float
    lab_l_mean: float
    std_luma: float
    black_clip_ratio: float
    white_clip_ratio: float
    mean_sat: float
    warm_score: float
    dominant_hue: float
    aspect_ratio_hw: float          # tight bbox height / width
    hole_to_fg: float
    convex_gap_ratio: float
    has_baked_reflection: bool
    reflection_score: float
    contact_seam_y_frac: float      # relative y inside tight product bbox where reflection meets solid base
    has_visible_hanger: bool
    has_clipped_specular: bool
    specular_ratio: float
    product_light_dir_x: float      # +1 means product is lit from LEFT (shadow right); -1 means lit from RIGHT
    light_confidence: float
    needs_mid_bright_backdrop: bool
    needs_mid_dark_backdrop: bool
    asset_risk: str                 # "strict_pixel_lock" (Mode A default)
    recommended_surface: str        # "polished_mirror" | "macro_stone" | "neutral_cyclorama" | "hanging_wall" | "floor_plane" | "matte_stone"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _crop_tight_rgba(product_rgba: Image.Image) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.array(product_rgba.convert("RGBA"), dtype=np.float32)
    a = arr[..., 3] / 255.0
    ys, xs = np.where(a > 0.08)
    if len(ys) < 20:
        return arr[..., :3], a
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    return arr[y1:y2, x1:x2, :3], a[y1:y2, x1:x2]


def _detect_baked_reflection(rgb: np.ndarray, a: np.ndarray) -> Tuple[bool, float, float]:
    """Detect whether the bottom region of a cutout already contains a glossy floor mirror reflection.

    Example: `audio_00188` earbuds case sits on a mirror with a clear upside-down reflection underneath.
    Checks vertical flip correlation + vertical luminance/alpha fade below candidate contact seams.
    """
    h, w = a.shape
    if h < 48 or w < 32:
        return False, 0.0, 1.0

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    row_width = (a > 0.25).sum(axis=1).astype(np.float32)
    row_alpha = a.mean(axis=1)

    best_score = 0.0
    best_seam = 1.0

    # Scan candidate contact seams between 52% and 78% of tight product height
    for frac in np.linspace(0.54, 0.78, 13):
        sy = int(round(h * frac))
        band = min(sy - 4, h - sy - 2, int(h * 0.28))
        if band < 12:
            continue
        top_a = a[sy - band : sy, :]
        bot_a = a[sy : sy + band, :][::-1, :]  # vertically flipped lower band!

        # 1. Silhouette mirror overlap (reflection shape mirrors the lower body of the product!)
        top_bin = (top_a > 0.25).astype(np.float32)
        bot_bin = (bot_a > 0.15).astype(np.float32)
        inter = float((top_bin * bot_bin).sum())
        union = float(np.maximum(top_bin, bot_bin).sum())
        if union < 80 or bot_bin.sum() < 0.35 * top_bin.sum():
            continue
        shape_iou = inter / max(1.0, union)

        # 2. RGB / luminance vertical-mirror correlation on overlapping pixels
        overlap = (top_a > 0.35) & (bot_a > 0.15)
        if overlap.sum() < 80:
            continue
        g_top = gray[sy - band : sy, :][overlap]
        g_bot = gray[sy : sy + band, :][::-1, :][overlap]
        if g_top.std() < 4.0 or g_bot.std() < 4.0:
            corr = 0.0
        else:
            corr = float(np.corrcoef(g_top, g_bot)[0, 1])

        # 3. Physical reflection attenuation: lower region fades in alpha or luminance toward bottom edge
        top_a_mean = float(top_a[top_a > 0.1].mean()) if (top_a > 0.1).any() else 1.0
        bot_a_far = a[min(h - 1, sy + int(band * 0.55)) : h, :]
        bot_a_mean = float(bot_a_far[bot_a_far > 0.05].mean()) if (bot_a_far > 0.05).any() else 0.0
        alpha_fade = float(np.clip((top_a_mean - bot_a_mean) / max(0.15, top_a_mean), 0.0, 1.0))

        luma_drop = float(np.clip((g_top.mean() - g_bot.mean()) / max(25.0, g_top.mean()), -0.2, 1.0))

        # 4. Contact-seam horizontal pinch or sharp luminance crease right at sy
        w_seam = float(row_width[max(0, sy - 2) : min(h, sy + 3)].mean())
        w_adj = float(max(row_width[max(0, sy - band // 2)], row_width[min(h - 1, sy + band // 2)]))
        pinch = float(np.clip((w_adj - w_seam) / max(10.0, w_adj), 0.0, 0.5))

        # Combined physical reflection score
        score = 0.45 * max(0.0, corr) + 0.30 * shape_iou + 0.25 * max(alpha_fade, max(0.0, luma_drop)) + 0.15 * pinch
        if score > best_score and shape_iou >= 0.58 and corr >= 0.45 and (alpha_fade >= 0.12 or (luma_drop >= 0.18 and pinch >= 0.08)):
            best_score = score
            best_seam = float(frac)

    return best_score >= 0.78, round(float(best_score), 3), round(float(best_seam), 3)


def _detect_visible_hanger(a: np.ndarray) -> bool:
    """Detect a narrow hanger neck/shoulder spike in the top 14% of an apparel cutout (e.g. 03988 vs 00120)."""
    h, w = a.shape
    if h < 48 or w < 32:
        return False
    top_n = max(6, int(h * 0.12))
    row_w = (a[:top_n, :] > 0.35).sum(axis=1).astype(np.float32) / float(w)
    mid_w = float((a[int(h * 0.25) : int(h * 0.55), :] > 0.35).sum(axis=1).mean()) / float(w)
    if mid_w < 0.20:
        return False
    # A visible wooden/wire hanger has a very narrow central hook (<8% of width) tapering rapidly above wide shoulders
    top_min_w = float(row_w[: max(3, top_n // 2)].min())
    top_max_w = float(row_w[: max(3, top_n // 2)].max())
    top_peak_xs = np.where(a[: max(4, top_n // 2), :] > 0.35)[1]
    if len(top_peak_xs) == 0:
        return False
    center_offset = abs(float(top_peak_xs.mean()) / float(w) - 0.5)
    return (top_min_w > 0.005) and (top_min_w < 0.075) and (top_max_w < 0.16) and (center_offset < 0.15) and (mid_w > 0.42)


def _detect_person_silhouette(rgb: np.ndarray, a: np.ndarray) -> bool:
    """Detect likely full-body standing human silhouette (narrow tall ratio + skin tone presence)."""
    h, w = a.shape
    if h < 64 or w < 24:
        return False
    ar = h / max(1.0, float(w))
    if ar < 1.85:
        return False
    # Check human skin color fraction in YCrCb space inside alpha
    m = a > 0.5
    if m.sum() < 100:
        return False
    ycrcb = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[..., 1][m]
    cb = ycrcb[..., 2][m]
    skin = ((cr >= 133) & (cr <= 175) & (cb >= 77) & (cb <= 127)).mean()
    # Narrow legs/feet at bottom 15% of silhouette
    bot_w = float((a[int(h * 0.85) :, :] > 0.35).sum(axis=1).mean()) / float(w)
    return (skin >= 0.12) and (bot_w < 0.45)


def _estimate_product_key_light(rgb: np.ndarray, a: np.ndarray) -> Tuple[float, float, bool, float]:
    """Estimate baked horizontal key-light direction & clipped studio specular ratio from product pixels.

    Returns: (light_dir_x in [-1, 1], confidence in [0, 1], has_clipped_specular, specular_ratio).
    Positive light_dir_x means LEFT side of product is brighter (key light from LEFT, shadow casts RIGHT).
    """
    h, w = a.shape
    m = a > 0.60
    if m.sum() < 80:
        return 0.35, 0.0, False, 0.0

    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1] / 255.0

    # Clipped white softbox specular pixels: very bright (>238) + low saturation (<0.18) inside opaque product
    spec_m = m & (gray > 238.0) & (sat < 0.18)
    spec_ratio = float(spec_m.sum() / max(1, m.sum()))
    # Exclude pure white garments from false specular flag
    mean_luma = float(gray[m].mean())
    has_spec = (spec_ratio >= 0.012) and (mean_luma < 195.0)

    # Compare left half vs right half of solid product foreground (excluding bottom 20% in case of shadow/reflection)
    cut_y = max(8, int(h * 0.80))
    m_up = m[:cut_y, :]
    g_up = gray[:cut_y, :]
    ys, xs = np.where(m_up)
    if len(xs) < 60:
        return 0.35, 0.0, has_spec, round(spec_ratio, 4)

    cx = float(xs.mean())
    left_vals = g_up[ys[xs < cx], xs[xs < cx]]
    right_vals = g_up[ys[xs >= cx], xs[xs >= cx]]
    if len(left_vals) < 25 or len(right_vals) < 25:
        return 0.35, 0.0, has_spec, round(spec_ratio, 4)

    # Use 80th percentile + mean blend so directional highlight side dominates robustly
    l_score = 0.5 * float(left_vals.mean()) + 0.5 * float(np.percentile(left_vals, 80))
    r_score = 0.5 * float(right_vals.mean()) + 0.5 * float(np.percentile(right_vals, 80))
    diff = l_score - r_score
    light_dir_x = float(np.clip(diff / 32.0, -1.0, 1.0))
    confidence = float(np.clip(abs(diff) / 22.0, 0.0, 1.0))
    if confidence < 0.22:
        light_dir_x = 0.35  # neutral fallback (gentle left-top studio light)
    return round(light_dir_x, 3), round(confidence, 3), has_spec, round(spec_ratio, 4)


def run_cutout_forensics(
    product_rgba: Image.Image,
    sample_id: str = "",
    item_name: str = "",
    hint_prompt: str = "",
    use_v445_forensics_fix: bool = False,
    use_v449_wide_concave_floor_keep: bool = False,
    use_v460_p0_forensics_support_routing: bool = False,
    use_v463_semantic_and_full_skeleton_typo: bool = False,
) -> CutoutForensicsCard:
    """Run deterministic CV Cutout Forensics on a product RGBA before Stage-1 planning."""
    rgb, a = _crop_tight_rgba(product_rgba)
    h, w = a.shape
    ar_hw = round(float(h) / max(1.0, float(w)), 3)
    hinfo = detect_hollow_metrics(a)
    tight_fill = float((a > 0.50).mean())
    bot8_fill = float((a[max(0, int(h * 0.92)) :, :] > 0.50).mean()) if h >= 10 else 0.0

    m = a > 0.55
    if m.sum() < 40:
        m = a > 0.10
    px = rgb[m] if m.any() else rgb.reshape(-1, 3)
    gray = 0.299 * px[:, 0] + 0.587 * px[:, 1] + 0.114 * px[:, 2]
    mean_luma = float(gray.mean())
    std_luma = float(gray.std())
    black_clip = float((gray < 14.0).mean())
    white_clip = float((gray > 244.0).mean())
    warm_score = float((px[:, 0].mean() - px[:, 2].mean()) / 255.0)

    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB)
    lab_l_mean = float(lab[..., 0][m].mean() * (100.0 / 255.0)) if m.any() else 50.0

    hsv = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
    hsv_m = hsv[m] if m.any() else hsv.reshape(-1, 3)
    mean_sat = float(hsv_m[:, 1].mean() / 255.0)
    sat_w = hsv_m[:, 1].astype(np.float32)
    if sat_w.sum() > 100:
        hist, _ = np.histogram(hsv_m[:, 0], bins=18, range=(0, 180), weights=sat_w)
        dom_hue = float((int(np.argmax(hist)) + 0.5) * 20.0)
    else:
        dom_hue = 0.0

    has_refl, refl_score, seam_y = _detect_baked_reflection(rgb, a)
    has_hanger = _detect_visible_hanger(a)
    is_person = _detect_person_silhouette(rgb, a)
    light_dir_x, light_conf, has_spec, spec_ratio = _estimate_product_key_light(rgb, a)

    sig = f"{sample_id} {item_name} {hint_prompt}".lower()

    v463 = bool(use_v463_semantic_and_full_skeleton_typo)
    kw_match = _keyword_match if v463 else (lambda s, kws: any(k in s for k in kws))

    # Semantic category detection
    if v463:
        is_glass_hint = _keyword_match(sig, GLASS_LIQUID_KEYWORDS_V463)
        is_macro_kw = _keyword_match(sig, MACRO_SMALL_KEYWORDS) or (
            _keyword_match(sig, MACRO_FRESH_EXTRA_V463) and (not is_glass_hint)
        )
    elif use_v445_forensics_fix or use_v460_p0_forensics_support_routing:
        is_macro_kw = _keyword_match(sig, MACRO_SMALL_KEYWORDS)
    else:
        is_macro_kw = any(k in sig for k in MACRO_SMALL_KEYWORDS)

    is_apparel_top_compound = v463 and _keyword_match(sig, APPAREL_TOP_COMPOUNDS)
    is_musical_instrument = v463 and _keyword_match(sig, MUSICAL_INSTRUMENT_KEYWORDS)
    is_beauty_kw = kw_match(sig, BEAUTY_BOTTLE_KEYWORDS)
    is_glass_liquid_kw = kw_match(sig, GLASS_LIQUID_KEYWORDS_V463 if v463 else GLASS_LIQUID_KEYWORDS)

    is_flatlay_apparel = bool(
        use_v460_p0_forensics_support_routing
        and kw_match(sig, APPAREL_KEYWORDS)
        and ar_hw <= 0.72
        and tight_fill >= 0.78
        and bot8_fill >= 0.65
        and (not has_hanger)
        and (not is_person)
    )

    if is_person or ((not is_apparel_top_compound) and kw_match(sig, MODEL_KEYWORDS)):
        cat = "fashion_model"
    elif is_flatlay_apparel:
        cat = "flatlay_tabletop"
    elif kw_match(sig, APPAREL_KEYWORDS) or is_apparel_top_compound:
        cat = "fashion_apparel"
    elif is_macro_kw:
        cat = "fresh_macro"
    elif use_v460_p0_forensics_support_routing and _keyword_match(sig, VEHICLE_FLOOR_KEYWORDS) and (not is_musical_instrument) and (not is_beauty_kw):
        cat = "vehicle_automotive"
    elif use_v460_p0_forensics_support_routing and _keyword_match(sig, KITCHEN_TABLETOP_KEYWORDS):
        cat = "kitchen_craft"
    elif use_v460_p0_forensics_support_routing and _keyword_match(sig, GADGET_PLAY_KEYWORDS):
        cat = "gadget_play"
    elif kw_match(sig, COFFEE_BOX_KEYWORDS):
        cat = "coffee_luxury"
    elif is_beauty_kw:
        cat = "beauty_skincare"
    elif is_glass_liquid_kw:
        cat = "beverage_glass"
    elif kw_match(sig, TEA_KEYWORDS):
        cat = "oriental_tea"
    elif kw_match(sig, AUDIO_TECH_KEYWORDS):
        cat = "modern_audio_tech"
    elif kw_match(sig, FURNITURE_FLOOR_KEYWORDS):
        cat = "furniture_design"
    elif kw_match(sig, FIGURINE_COLLECTIBLE_KEYWORDS):
        cat = "collectible_art"
    else:
        if use_v460_p0_forensics_support_routing:
            if _keyword_match(sig, HOLLOW_MESH_KEYWORDS) or (hinfo["hole_to_fg"] >= 0.35):
                cat = "furniture_design"
            else:
                cat = "general"
        elif use_v445_forensics_fix:
            # Drop 85.7%-FP `dom_hue < 25 -> fresh_macro` fallback & tighten hollow visual threshold
            if _keyword_match(sig, HOLLOW_MESH_KEYWORDS) or (
                (hinfo["hole_to_fg"] >= 0.14)
                or (hinfo["hole_to_fg"] >= 0.08 and hinfo["convex_gap_ratio"] >= 0.50)
            ):
                cat = "furniture_design"
            else:
                cat = "general"
        else:
            # Pure visual cues fallback (e.g. saturated small crimson fruit even without text!)
            if mean_sat > 0.42 and (dom_hue < 25 or dom_hue > 335) and hinfo["convex_gap_ratio"] > 0.25 and mean_luma < 140:
                cat = "fresh_macro"
            elif hinfo["hole_to_fg"] >= 0.08 or hinfo["convex_gap_ratio"] >= 0.45:
                cat = "furniture_design"
            else:
                cat = "general"

    # Physical display_mode routing (6 strict modes + P0 floor_showcase)
    if use_v460_p0_forensics_support_routing:
        if cat in ("kitchen_craft", "gadget_play", "flatlay_tabletop", "vehicle_automotive"):
            is_visual_hollow = False
        else:
            is_visual_hollow = _keyword_match(sig, HOLLOW_MESH_KEYWORDS) or (hinfo["hole_to_fg"] >= 0.35)
    elif use_v445_forensics_fix:
        is_wide_concave_floor = bool(
            use_v449_wide_concave_floor_keep
            and float(hinfo["convex_gap_ratio"]) >= 0.45
            and float(ar_hw) <= 0.42
        )
        is_visual_hollow = (
            _keyword_match(sig, HOLLOW_MESH_KEYWORDS)
            or (hinfo["hole_to_fg"] >= 0.14)
            or (hinfo["hole_to_fg"] >= 0.08 and hinfo["convex_gap_ratio"] >= 0.50)
            or is_wide_concave_floor
        )
    else:
        is_visual_hollow = (hinfo["hole_to_fg"] >= 0.08) or (hinfo["convex_gap_ratio"] >= 0.45)

    if cat == "fashion_model":
        display_mode = "worn_full_body"
        legacy_stype = "tabletop"  # Grounded on floor plane! Never floating hanging wall!
        rec_surface = "floor_plane"
    elif cat == "fashion_apparel":
        has_coat_kw = _keyword_match(sig, ("hanger", "coat", "overcoat", "trench", "衣架", "大衣")) if v463 else ("hanger" in sig or "衣架" in sig or "大衣" in sig or "coat" in sig)
        if has_hanger or has_coat_kw:
            display_mode = "hanging_with_rail"
            legacy_stype = "hanging"
            rec_surface = "hanging_wall"
        else:
            display_mode = "ghost_mannequin_studio"
            legacy_stype = "hanging"
            rec_surface = "neutral_cyclorama"
    elif cat == "fresh_macro":
        display_mode = "macro_tabletop"
        legacy_stype = "tabletop"
        rec_surface = "macro_stone"
    elif cat == "vehicle_automotive":
        display_mode = "floor_showcase"
        legacy_stype = "tabletop"
        rec_surface = "floor_plane"
    elif cat == "furniture_design" or is_visual_hollow:
        display_mode = "hollow_floor"
        legacy_stype = "hollow"
        rec_surface = "floor_plane"
    else:
        display_mode = "tabletop"
        legacy_stype = "tabletop"
        rec_surface = "polished_mirror" if has_refl else "matte_stone"

    # If baked reflection detected on any tabletop SKU (e.g. audio_00188), LOCK surface to polished mirror!
    if has_refl and display_mode == "tabletop":
        rec_surface = "polished_mirror"

    # Figure-ground luminance separation guards (>=25 L* separation!)
    needs_mid_bright = (lab_l_mean < 32.0) or (black_clip > 0.22)
    needs_mid_dark = (lab_l_mean > 76.0) or (white_clip > 0.22)

    return CutoutForensicsCard(
        display_mode=display_mode,
        legacy_support_type=legacy_stype,
        category=cat,
        mean_luma=round(mean_luma, 1),
        lab_l_mean=round(lab_l_mean, 1),
        std_luma=round(std_luma, 1),
        black_clip_ratio=round(black_clip, 4),
        white_clip_ratio=round(white_clip, 4),
        mean_sat=round(mean_sat, 3),
        warm_score=round(warm_score, 3),
        dominant_hue=round(dom_hue, 1),
        aspect_ratio_hw=ar_hw,
        hole_to_fg=round(float(hinfo["hole_to_fg"]), 4),
        convex_gap_ratio=round(float(hinfo["convex_gap_ratio"]), 4),
        has_baked_reflection=has_refl,
        reflection_score=refl_score,
        contact_seam_y_frac=seam_y,
        has_visible_hanger=has_hanger,
        has_clipped_specular=has_spec,
        specular_ratio=spec_ratio,
        product_light_dir_x=light_dir_x,
        light_confidence=light_conf,
        needs_mid_bright_backdrop=needs_mid_bright,
        needs_mid_dark_backdrop=needs_mid_dark,
        asset_risk="strict_pixel_lock",
        recommended_surface=rec_surface,
    )
