"""V4.0-P0 Product Fact Contract & Semantic Quantity-Drift Hard Gate.

Implements the unanimous 5-model V4.0-P0 commercial redline:
  1. `build_product_fact_contract`: inspects each input SKU cutout BEFORE generation to freeze a structured
     Fact Contract JSON:
       - `material_tier`: `opaque_diffuse | semi_gloss | reflective_metal | transparent_liquid`
       - `scene_compatibility_policy`: `studio_compatible_only` (chrome/glass) vs `full_diversity`
       - `fg_component_count` & per-component normalized bboxes/areas
       - `fg_chroma_clusters`: dominant vivid LAB (L, a, b) color centers of the SKU
       - `halo_risk`: white-studio hair/fur halo detection from `alpha_decontam.py`
       - `protected_ocr_texts`: native packaging texts/logos
  2. `detect_exterior_object_duplication`: fast deterministic `<15ms` OpenCV exterior clone/extra-object
     detector (catches `06371` 3rd cherry, extra bottles, cloned boxes, duplicate accessories outside alpha!).
  3. `DINOv2ExteriorCloneDetector`: optional GPU semantic patch-token verifier using local `dinov2-base`
     (`16x16` spatial patch tokens) — catches even neutral/achromatic cloned SKUs (black boxes, silver watches,
     white coats) where color-only detection wouldn't fire!
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from ecom_render.inference.alpha_decontam import detect_alpha_halo
from ecom_render.inference.cutout_forensics import CutoutForensicsCard, run_cutout_forensics


METAL_KEYWORDS = (
    "chrome", "metal", "steel", "silver", "gold", "brass", "aluminum", "aluminium",
    "watch", "jewelry", "ring", "earring", "kettle", "mirror", "faucet", "appliance",
    "cantilever", "bertoia", "bar cart", "mercedes", "mustang", "rover", "porsche", "boeing",
    "镀铬", "金属", "不锈钢", "银色", "金色", "手表", "首饰", "镜面", "水壶", "铝", "铬", "悬臂椅",
)

TRANSPARENT_KEYWORDS = (
    "glass", "crystal", "transparent", "clear", "water", "juice", "soda", "lime", "lemon",
    "drink", "cocktail", "perfume", "wine", "champagne", "acrylic", "ice", "bottle",
    "玻璃", "透明", "气泡", "冷萃", "果茶", "饮品", "香水", "冰块", "水晶", "亚克力", "汽水",
)

SEMI_GLOSS_KEYWORDS = (
    "ceramic", "porcelain", "leather", "silk", "satin", "lacquer", "gloss", "earbud",
    "headphone", "skincare", "serum", "cherry", "cherries", "fruit", "plastic",
    "陶瓷", "青瓷", "真丝", "缎面", "皮革", "小牛皮", "漆", "耳机", "精华", "车厘子", "水果",
)


@dataclass
class ProductFactContract:
    sample_id: str
    item_name: str
    display_mode: str
    category: str
    material_tier: str                 # opaque_diffuse | semi_gloss | reflective_metal | transparent_liquid
    scene_compatibility_policy: str    # studio_compatible_only | full_diversity
    fg_component_count: int
    fg_component_areas: List[float]    # normalized fraction of canvas
    fg_area_ratio: float
    fg_chroma_clusters: List[List[float]]  # [[L, a, b, chroma, area_frac], ...]
    fg_mean_chroma: float
    has_white_halo_risk: bool
    halo_width_px: float
    soft_edge_ratio: float
    product_light_dir_x: float
    light_confidence: float
    has_baked_reflection: bool
    protected_ocr_texts: List[str]
    difficulty_stratum: str            # primary stratum tag for 240-SKU benchmark

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _classify_material_tier(
    forensics: CutoutForensicsCard,
    sample_id: str,
    item_name: str,
    hint_prompt: str,
    rgb_crop: np.ndarray,
    a_crop: np.ndarray,
) -> str:
    # Strictly inspect SKU identity (`sample_id` + `item_name`), NEVER `hint_prompt` (which describes background sunlight like "暖金色侧光"!)
    sig = f"{sample_id} {item_name}".lower()

    # Check high-contrast glossy/metallic pixel statistics strictly in ERODED CORE (ignores white matting fringe!)
    bin_a = (a_crop > 0.65).astype(np.uint8)
    dist_in = cv2.distanceTransform(bin_a, cv2.DIST_L2, 5)
    m = (a_crop >= 0.95) & (dist_in >= 6.0)
    if m.sum() < 60:
        m = a_crop > 0.80
    if m.sum() >= 60:
        gray = 0.299 * rgb_crop[..., 0] + 0.587 * rgb_crop[..., 1] + 0.114 * rgb_crop[..., 2]
        hsv = cv2.cvtColor(np.clip(rgb_crop, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        sat = hsv[..., 1].astype(np.float32) / 255.0
        spec_frac = float(((gray > 236.0) & (sat < 0.14))[m].mean())
        dark_frac = float((gray < 52.0)[m].mean())
        luma_p95_p10 = float(np.percentile(gray[m], 95) - np.percentile(gray[m], 10))
        core_mean_sat = float(sat[m].mean())
        trans_mid_alpha = float(((a_crop > 0.12) & (a_crop < 0.88)).sum() / max(1, (a_crop > 0.05).sum()))
    else:
        spec_frac, dark_frac, luma_p95_p10, core_mean_sat, trans_mid_alpha = 0.0, 0.0, 0.0, 0.3, 0.0

    # Transparent / glass / liquid priority (exclude frosted opaque bottles & baked-reflection fades like audio_00188!)
    if forensics.category == "beverage_glass" or any(
        k in sig for k in ("drink", "juice", "soda", "glass", "crystal", "transparent", "clear", "water", "wine", "ice", "vitrine", "气泡", "果茶", "玻璃", "透明", "冷萃", "香水", "汽水")
    ):
        return "transparent_liquid"
    if (not forensics.has_baked_reflection) and trans_mid_alpha > 0.28 and forensics.category not in ("apparel_fashion", "collectible_art", "furniture_design", "beauty_skincare", "modern_audio_tech"):
        return "transparent_liquid"

    # Reflective chrome / mirror metal priority (eroded core specular OR explicit product metal keyword!)
    if any(k in sig for k in METAL_KEYWORDS) or (spec_frac >= 0.075 and dark_frac >= 0.24 and luma_p95_p10 > 190.0 and core_mean_sat < 0.11):
        return "reflective_metal"

    if forensics.has_baked_reflection or forensics.has_clipped_specular or any(k in sig for k in SEMI_GLOSS_KEYWORDS):
        return "semi_gloss"

    return "opaque_diffuse"


def _extract_fg_components_and_chroma(
    rgb: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[int, List[float], List[List[float]], float]:
    h, w = alpha.shape
    bin_a = (alpha > 0.50).astype(np.uint8)
    fg_total = int(bin_a.sum())
    if fg_total < 40:
        return 1, [0.0], [], 0.0

    # Mild morphological open (3x3) to ignore 1px speckle noise, then connected components
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_bin = cv2.morphologyEx(bin_a, cv2.MORPH_OPEN, k3)
    num_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(clean_bin, connectivity=8)
    comp_areas = []
    min_comp = max(45, int(0.015 * fg_total))
    for i in range(1, num_lbl):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= min_comp:
            comp_areas.append(area / float(h * w))
    comp_areas.sort(reverse=True)
    comp_count = max(1, len(comp_areas))

    # Extract LAB color clusters on solid interior pixels
    lab = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    # Center a,b around 0
    lab_a = lab[..., 1] - 128.0
    lab_b = lab[..., 2] - 128.0
    chroma = np.sqrt(lab_a * lab_a + lab_b * lab_b)

    fg_m = alpha > 0.75
    if fg_m.sum() < 40:
        fg_m = alpha > 0.50
    mean_chroma = float(chroma[fg_m].mean())

    # K-means (k=3) on subsampled foreground LAB pixels to capture vivid product color modes
    pts = np.stack([lab[..., 0][fg_m], lab_a[fg_m], lab_b[fg_m]], axis=-1)
    if len(pts) > 2000:
        step = max(1, len(pts) // 2000)
        pts = pts[::step]
    k_cl = min(3, max(1, len(pts) // 30))
    clusters: List[List[float]] = []
    if k_cl == 1:
        c = pts.mean(axis=0)
        ch = float(np.sqrt(c[1] ** 2 + c[2] ** 2))
        clusters.append([round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1), round(ch, 1), 1.0])
    else:
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
        _, cl_lbl, centers = cv2.kmeans(pts.astype(np.float32), k_cl, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        cl_lbl = cl_lbl.ravel()
        for ci in range(k_cl):
            frac = float((cl_lbl == ci).mean())
            c = centers[ci]
            ch = float(np.sqrt(c[1] ** 2 + c[2] ** 2))
            if frac >= 0.08:
                clusters.append([round(float(c[0]), 1), round(float(c[1]), 1), round(float(c[2]), 1), round(ch, 1), round(frac, 3)])
        clusters.sort(key=lambda x: -x[3])  # Most chromatic first!

    return comp_count, [round(x, 4) for x in comp_areas[:8]], clusters, round(mean_chroma, 2)


def assign_difficulty_stratum(
    material_tier: str,
    display_mode: str,
    fg_component_count: int,
    has_white_halo_risk: bool,
    halo_width_px: float,
    soft_edge_ratio: float,
    protected_ocr_texts: List[str],
    challenge_tags: Optional[List[str]] = None,
) -> str:
    """Assign primary difficulty bucket among the 8 open-category strata for the 240-SKU blind benchmark."""
    tags = set(challenge_tags or [])
    if material_tier == "transparent_liquid":
        return "transparent_liquid"
    if material_tier == "reflective_metal":
        return "reflective_metal"
    if fg_component_count >= 2 or display_mode == "macro_tabletop":
        return "multi_or_macro"
    if len(protected_ocr_texts) >= 1 or "text_pkg" in tags or "mtwi" in " ".join(tags).lower():
        return "text_heavy_pkg"
    if display_mode == "worn_full_body" or halo_width_px >= 2.5 or soft_edge_ratio >= 0.065:
        return "hair_fur_soft"
    if display_mode in ("hollow_floor", "hanging_with_rail", "ghost_mannequin_studio") or "hollow_structure" in tags:
        return "hollow_or_apparel"
    if material_tier == "semi_gloss" or "dark_or_reflective" in tags:
        return "semi_gloss_dark"
    return "opaque_diffuse"


def build_product_fact_contract(
    product_rgba: Image.Image,
    sample_id: str = "",
    item_name: str = "",
    hint_prompt: str = "",
    forensics: Optional[CutoutForensicsCard] = None,
    native_ocr_texts: Optional[List[str]] = None,
    challenge_tags: Optional[List[str]] = None,
) -> ProductFactContract:
    """Freeze a structured Fact Contract JSON for any input SKU cutout."""
    fc = forensics or run_cutout_forensics(
        product_rgba=product_rgba,
        sample_id=sample_id,
        item_name=item_name,
        hint_prompt=hint_prompt,
    )
    arr = np.array(product_rgba.convert("RGBA"), dtype=np.float32)
    rgb_full, a_full = arr[..., :3], arr[..., 3] / 255.0
    # Resize large cutouts to 512 max side for fast consistent forensics
    h, w = a_full.shape
    scale = min(1.0, 512.0 / max(1, max(h, w)))
    if scale < 1.0:
        nw, nh = max(32, int(round(w * scale))), max(32, int(round(h * scale)))
        rgb_s = cv2.resize(rgb_full, (nw, nh), interpolation=cv2.INTER_AREA)
        a_s = cv2.resize(a_full, (nw, nh), interpolation=cv2.INTER_AREA)
    else:
        rgb_s, a_s = rgb_full, a_full

    mat_tier = _classify_material_tier(fc, sample_id, item_name, hint_prompt, rgb_s, a_s)
    policy = "studio_compatible_only" if mat_tier in ("reflective_metal", "transparent_liquid") else "full_diversity"
    comp_cnt, comp_areas, clusters, mean_chroma = _extract_fg_components_and_chroma(rgb_s, a_s)
    halo_info = detect_alpha_halo(rgb_s, a_s)
    ocr_list = [t for t in (native_ocr_texts or []) if str(t).strip()]
    stratum = assign_difficulty_stratum(
        mat_tier, fc.display_mode, comp_cnt, halo_info["has_white_halo"],
        halo_info["halo_width_px"], halo_info["soft_edge_ratio"], ocr_list, challenge_tags,
    )

    return ProductFactContract(
        sample_id=sample_id,
        item_name=item_name,
        display_mode=fc.display_mode,
        category=fc.category,
        material_tier=mat_tier,
        scene_compatibility_policy=policy,
        fg_component_count=comp_cnt,
        fg_component_areas=comp_areas,
        fg_area_ratio=round(float((a_s > 0.5).mean()), 4),
        fg_chroma_clusters=clusters,
        fg_mean_chroma=mean_chroma,
        has_white_halo_risk=bool(halo_info["has_white_halo"]),
        halo_width_px=float(halo_info["halo_width_px"]),
        soft_edge_ratio=float(halo_info["soft_edge_ratio"]),
        product_light_dir_x=float(fc.product_light_dir_x),
        light_confidence=float(fc.light_confidence),
        has_baked_reflection=bool(fc.has_baked_reflection),
        protected_ocr_texts=ocr_list,
        difficulty_stratum=stratum,
    )


def detect_exterior_object_duplication(
    stage1_img: Image.Image,
    placed_ref: Image.Image,
    alpha_mask: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    fact_contract: Optional[ProductFactContract] = None,
    seam_dilate_px: int = 9,
) -> Dict[str, Any]:
    """Fast deterministic (<15ms) exterior clone / quantity-drift detector (catches 06371 3rd cherry & cloned SKUs!).

    Checks the exterior background (`alpha < 0.04`, excluding a 5px contact seam) for cohesive, edge-bounded
    objects whose LAB chromaticity + luminance tightly match the foreground SKU's signature clusters!
    """
    gen_u8 = np.array(stage1_img.convert("RGB"), dtype=np.uint8)
    h, w = gen_u8.shape[:2]
    ref_u8 = np.array(placed_ref.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.uint8)
    a = alpha_mask if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h))

    # Downscale to 384x384 for ultra-fast consistent spatial morphology (~6ms!)
    s = 384
    g3 = cv2.resize(gen_u8, (s, s), interpolation=cv2.INTER_AREA)
    r3 = cv2.resize(ref_u8, (s, s), interpolation=cv2.INTER_AREA)
    a3 = cv2.resize(a.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)

    fg_bin = (a3 > 0.55).astype(np.uint8)
    fg_area = int(fg_bin.sum())
    if fg_area < 40:
        return {"has_quantity_drift": False, "dup_blob_ratio": 0.0, "dup_blob_count": 0, "dup_reason": "empty_fg"}

    # Exterior search mask: strictly outside cutout + configurable seam dilation
    d_px = max(3, int(seam_dilate_px) | 1)
    k_seam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (d_px, d_px))
    ext_mask = (cv2.dilate((a3 > 0.10).astype(np.uint8), k_seam) == 0)

    lab_g = cv2.cvtColor(g3, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_r = cv2.cvtColor(r3, cv2.COLOR_RGB2LAB).astype(np.float32)
    gL, ga, gb = lab_g[..., 0], lab_g[..., 1] - 128.0, lab_g[..., 2] - 128.0
    rL, ra, rb = lab_r[..., 0], lab_r[..., 1] - 128.0, lab_r[..., 2] - 128.0

    # Gradient magnitude on generated image to confirm cohesive objectness (ignores smooth tinted wall light!)
    gray_g = cv2.cvtColor(g3, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray_g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_g, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)

    # Extract foreground vivid chromatic clusters directly from placed_ref (works even if contract omitted)
    if fact_contract is not None and fact_contract.fg_chroma_clusters:
        clusters = fact_contract.fg_chroma_clusters
    else:
        _, _, clusters, _ = _extract_fg_components_and_chroma(r3.astype(np.float32), a3)

    # Compute overall exterior background median LAB so we NEVER flag a background that simply shares a muted beige wall tone!
    ext_L_med = float(np.median(gL[ext_mask])) if ext_mask.sum() > 100 else 128.0
    ext_a_med = float(np.median(ga[ext_mask])) if ext_mask.sum() > 100 else 0.0
    ext_b_med = float(np.median(gb[ext_mask])) if ext_mask.sum() > 100 else 0.0

    best_ratio = 0.0
    dup_count = 0
    dup_reason = "clean"

    # Method 1: Vivid Foreground-Chroma Clone Blob Detector (lethal against extra cherries, red fruit, green tins, amber bottles!)
    for cl in clusters:
        cL, ca, cb, c_chroma, c_frac = cl
        if c_chroma < 18.0 or c_frac < 0.12:
            continue
        # Cluster must be distinctly separated from the general background wall/table median color!
        dist_from_bg = float(np.sqrt((ca - ext_a_med) ** 2 + (cb - ext_b_med) ** 2))
        if dist_from_bg < 16.0:
            continue

        # Exterior pixels matching this vivid SKU color closely
        dab = np.sqrt((ga - ca) ** 2 + (gb - cb) ** 2)
        dL = np.abs(gL - cL)
        g_chroma = np.sqrt(ga * ga + gb * gb)
        cand = ext_mask & (dab < 20.0) & (dL < 55.0) & (g_chroma > max(15.0, c_chroma * 0.55))

        cand_u8 = cand.astype(np.uint8)
        k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_OPEN, k5)
        cand_u8 = cv2.morphologyEx(cand_u8, cv2.MORPH_CLOSE, k5)

        n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(cand_u8, connectivity=8)
        # Exempt tiny detached citrus garnish slices (<10% of fg) on clear drink glasses while catching real clones!
        min_area_ratio = 0.11 if (fact_contract is not None and fact_contract.material_tier == "transparent_liquid") else 0.045
        for ci in range(1, n_cc):
            area = int(st[ci, cv2.CC_STAT_AREA])
            area_ratio = area / max(1.0, float(fg_area))
            if area < 90 or area_ratio < min_area_ratio or area_ratio > 0.95:
                continue
            bx, by, bw, bh = int(st[ci, cv2.CC_STAT_LEFT]), int(st[ci, cv2.CC_STAT_TOP]), int(st[ci, cv2.CC_STAT_WIDTH]), int(st[ci, cv2.CC_STAT_HEIGHT])
            extent = area / max(1.0, float(bw * bh))
            # Check object boundary sharpness (real cloned object has real contour edges, unlike soft wall bounce!)
            blob_m = (lbls == ci).astype(np.uint8)
            rim_m = (cv2.dilate(blob_m, k5) > 0) & (cv2.erode(blob_m, k5) == 0)
            rim_edge = float(gmag[rim_m].mean()) if rim_m.sum() >= 12 else 0.0
            # Compactness check: real cloned fruit/bottle/box has extent >= 0.35 and visible boundary edge >= 14
            if extent >= 0.32 and rim_edge >= 13.0:
                dup_count += 1
                if area_ratio > best_ratio:
                    best_ratio = area_ratio
                    dup_reason = f"chroma_clone(ab={c_chroma:.0f},ratio={area_ratio:.2f},edge={rim_edge:.1f})"

    # Method 2: High-Similarity Template-Match Duplicate Detector (catches neutral/black/white cloned products too!)
    # Crop tight foreground object at 2 scales (0.65x and 0.90x) and check normalized cross-correlation in exterior!
    ys, xs = np.where(fg_bin > 0)
    if len(ys) >= 40 and dup_count == 0:
        fy1, fy2 = int(ys.min()), int(ys.max()) + 1
        fx1, fx2 = int(xs.min()), int(xs.max()) + 1
        fw, fh = fx2 - fx1, fy2 - fy1
        if 28 <= fw <= int(s * 0.65) and 28 <= fh <= int(s * 0.65):
            # Mask out foreground in search image with background median so NCC only fires in exterior!
            search_gray = gray_g.copy()
            search_gray[~ext_mask] = float(np.median(gray_g[ext_mask])) if ext_mask.sum() > 50 else 128.0
            tpl_gray = cv2.cvtColor(r3[fy1:fy2, fx1:fx2], cv2.COLOR_RGB2GRAY).astype(np.float32)
            tpl_m = fg_bin[fy1:fy2, fx1:fx2].astype(np.float32)
            if tpl_gray.std() > 14.0:
                for sc_t in (0.70, 0.90):
                    tw, th = max(18, int(round(fw * sc_t))), max(18, int(round(fh * sc_t)))
                    if tw >= s - 16 or th >= s - 16:
                        continue
                    t_res = cv2.resize(tpl_gray, (tw, th), interpolation=cv2.INTER_AREA)
                    m_res = (cv2.resize(tpl_m, (tw, th), interpolation=cv2.INTER_NEAREST) > 0.5).astype(np.uint8)
                    if m_res.sum() < 80:
                        continue
                    res = cv2.matchTemplate(search_gray, t_res, cv2.TM_CCOEFF_NORMED, mask=m_res)
                    res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                    max_val = float(res.max())
                    if max_val > 0.72:
                        # Verify match center is strictly in exterior!
                        my, mx = np.unravel_index(int(np.argmax(res)), res.shape)
                        cy, cx = min(s - 1, my + th // 2), min(s - 1, mx + tw // 2)
                        if ext_mask[cy, cx]:
                            dup_count += 1
                            best_ratio = max(best_ratio, round(sc_t * sc_t, 3))
                            dup_reason = f"template_clone(ncc={max_val:.2f},scale={sc_t})"
                            break

    return {
        "has_quantity_drift": bool(dup_count > 0),
        "dup_blob_ratio": round(float(best_ratio), 4),
        "dup_blob_count": int(dup_count),
        "dup_reason": dup_reason,
    }


class DINOv2ExteriorCloneDetector:
    """GPU semantic patch-token clone detector using local `dinov2-base` (catches achromatic & semantic clones!)."""

    def __init__(self, dino_model: Any, dino_proc: Any, device: Any) -> None:
        self.dino = dino_model
        self.proc = dino_proc
        self.device = device

    def detect(
        self,
        stage1_img: Image.Image,
        alpha_mask: np.ndarray,
        sim_thresh: float = 0.72,
        min_cluster_patches: int = 3,
        aspect_aligned_letterbox: bool = False,
        edge_clone_guard: bool = False,
    ) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            rgb_full = np.array(stage1_img.convert("RGB"), dtype=np.uint8)
            h, w = rgb_full.shape[:2]
            a_full = alpha_mask.astype(np.float32) if alpha_mask.shape == (h, w) else cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

            if aspect_aligned_letterbox:
                # Native aspect-preserving multiple-of-patch_size grid (no CenterCrop, no padding distortion!):
                # 1:1 -> 16x16 (224x224), 3:4 -> 21x16 (294x224), 9:16 -> 28x16 (392x224).
                ps = int(getattr(getattr(self.dino, "config", None), "patch_size", 14) or 14)
                if h >= w:
                    gw = 16
                    gh = max(16, min(32, int(round(16.0 * h / max(1, w)))))
                else:
                    gh = 16
                    gw = max(16, min(32, int(round(16.0 * w / max(1, h)))))
                th, tw = gh * ps, gw * ps
                inp = self.proc(
                    images=stage1_img.convert("RGB"),
                    do_center_crop=False,
                    size={"height": th, "width": tw},
                    return_tensors="pt",
                ).to(self.device)
                assert tuple(inp["pixel_values"].shape[-2:]) == (th, tw), f"Unexpected DINO shape {inp['pixel_values'].shape}"
                feats = self.dino(**inp).last_hidden_state[0, 1:, :].float()
                if int(feats.shape[0]) != gh * gw:
                    return {"dino_clone_detected": False, "dino_max_ext_sim": 0.0, "dino_clone_patches": 0}
                feats = F.normalize(feats, dim=-1).reshape(gh, gw, -1)
            else:
                inp = self.proc(images=stage1_img.convert("RGB"), return_tensors="pt").to(self.device)
                feats = self.dino(**inp).last_hidden_state[0, 1:, :].float()  # [N, D], typically 16x16=256
                n_tok = int(feats.shape[0])
                gs = int(round(n_tok ** 0.5))
                if gs * gs != n_tok:
                    return {"dino_clone_detected": False, "dino_max_ext_sim": 0.0, "dino_clone_patches": 0}
                gh = gw = gs
                feats = F.normalize(feats, dim=-1).reshape(gh, gw, -1)

            a_grid = cv2.resize(a_full, (gw, gh), interpolation=cv2.INTER_AREA)
            fg_p = a_grid > 0.65
            # Dilate foreground by 1 patch (14px) so boundary seam/contact shadow patches don't self-trigger
            fg_dil = cv2.dilate((a_grid > 0.12).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ext_p = ~fg_dil

            if fg_p.sum() < 2 or ext_p.sum() < 8:
                return {"dino_clone_detected": False, "dino_max_ext_sim": 0.0, "dino_clone_patches": 0}

            # Suppress pure deep-shadow patches in exterior (prevents cast shadows of dark coats/chairs false-firing!)
            rgb_g = cv2.resize(rgb_full.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)
            luma_g = 0.299 * rgb_g[..., 0] + 0.587 * rgb_g[..., 1] + 0.114 * rgb_g[..., 2]
            fg_luma = float(luma_g[fg_p].mean())
            not_cast_shadow = np.ones((gh, gw), dtype=bool)
            if fg_luma < 80.0:
                not_cast_shadow = luma_g > 32.0

            fg_vecs = feats[torch.from_numpy(fg_p).to(self.device)]  # [K, D]
            ext_vecs = feats.reshape(-1, feats.shape[-1])            # [N, D]
            sim_mat = torch.matmul(ext_vecs, fg_vecs.T)              # [N, K]
            max_sim_map = sim_mat.max(dim=-1).values.reshape(gh, gw).cpu().numpy()

            ext_sims = max_sim_map[ext_p]
            bg_med = float(np.median(ext_sims))
            eff_thr = max(sim_thresh, bg_med + 0.27)

            hot = (ext_p & not_cast_shadow & (max_sim_map >= eff_thr)).astype(np.uint8)
            n_cc, cc_labels, st, _ = cv2.connectedComponentsWithStats(hot, connectivity=8)
            max_cluster = 0
            edge_clone_detected = False
            edge_thr_2p = max(0.84, bg_med + 0.36)
            edge_thr_1p = max(0.86, bg_med + 0.50)
            for i in range(1, n_cc):
                c_area = int(st[i, cv2.CC_STAT_AREA])
                max_cluster = max(max_cluster, c_area)
                if edge_clone_guard and c_area >= 1:
                    cx0 = int(st[i, cv2.CC_STAT_LEFT])
                    cw = int(st[i, cv2.CC_STAT_WIDTH])
                    cy0 = int(st[i, cv2.CC_STAT_TOP])
                    ch = int(st[i, cv2.CC_STAT_HEIGHT])
                    cy_center = cy0 + 0.5 * ch
                    touches_lr = (cx0 == 0) or ((cx0 + cw) >= gw)
                    if touches_lr and cw <= int(0.45 * gw) and (0.10 * gh <= cy_center <= 0.88 * gh):
                        c_sim = float(max_sim_map[cc_labels == i].max())
                        req_thr = edge_thr_2p if c_area >= 2 else edge_thr_1p
                        if c_sim >= req_thr:
                            edge_clone_detected = True

            max_ext = float(ext_sims.max()) if ext_sims.size > 0 else 0.0
            return {
                "dino_clone_detected": bool((max_cluster >= min_cluster_patches) or edge_clone_detected),
                "dino_edge_clone_detected": bool(edge_clone_detected),
                "dino_max_ext_sim": round(max_ext, 4),
                "dino_bg_med_sim": round(bg_med, 4),
                "dino_clone_patches": int(max_cluster),
            }
