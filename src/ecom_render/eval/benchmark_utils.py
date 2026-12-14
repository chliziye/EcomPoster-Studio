"""Shared benchmark, evaluation, scoring, and collage utilities for EcomGenRender."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ecom_render.data.ocr_extractor import HighRecallEcomOCR, compute_sharpness
from ecom_render.data.schema import TextBoxSpec
from ecom_render.rewards.ocr_reward import normalized_edit_similarity
from ecom_render.utils.paths import get_fonts_dir

if TYPE_CHECKING:
    import torch
    from ecom_render.eval.route2_metrics import Route2CommercialEvaluator

FONT_ZH_PATH = get_fonts_dir() / "SourceHanSansSC-Bold.otf"



def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


TEXT_CLAUSE_RE = re.compile(r"，画面清晰精准呈现文字：.*?(?=，高清商业摄影|，真实自然光影|$)")
TURBO_TEXT_RE = re.compile(r"，画面(?:顶部|上方)[^，]*“[^”]+”[^，]*“[^”]+”")
TEXT_ENG_TRIGGER_RE = re.compile(
    r"\b("
    r"with\s+chinese\s+characters(?:\s+and\s+the\s+words)?|"
    r"chinese\s+characters(?:\s+are\s+written\s+on\s+it)?|"
    r"and\s+the\s+words|with\s+the\s+words|with\s+text|a\s+poster\s+with"
    r")\b",
    re.I,
)


def strip_text_from_prompt(prompt: str, source_dataset: str) -> str:
    """Create a scene-only prompt (visual product/style only, no text strings)."""
    if source_dataset.startswith("anyword_"):
        out = TEXT_CLAUSE_RE.sub("", prompt)
        return out if out.strip() else prompt
    out = TURBO_TEXT_RE.sub("，极简留白商业排版构图", prompt)
    return out if out.strip() else prompt


def clean_scene_prompt(prompt: str, source_dataset: str) -> str:
    """Strip both Chinese target text lists and English text-trigger phrases."""
    p = strip_text_from_prompt(prompt, source_dataset)
    p = TEXT_ENG_TRIGGER_RE.sub(" ", p)
    p = re.sub(r"\s+", " ", p).replace("， ，", "，").replace("，，", "，").strip(" ，,")
    if not p:
        p = "高清商业电商摄影海报"
    return p


def bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    ua = max(1e-8, (a[2] - a[0]) * (a[3] - a[1])) + max(1e-8, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return float(inter / max(1e-8, ua))


def evaluate_generated_image(
    img: Image.Image,
    target_boxes: List[TextBoxSpec],
    ocr: HighRecallEcomOCR,
) -> Dict[str, Any]:
    """Compute in-box OCR NED (spatial-matched + rec-only crop), exact-hit rate (>=0.90), IoU, global recall, sharpness."""
    w, h = img.size
    sharpness = compute_sharpness(img)

    # 1. Full-image multi-scale OCR extraction
    full_res = ocr.extract(img, gt_boxes=None, strict_mode=False)
    det_boxes = full_res.boxes

    # 2. Strict in-box OCR accuracy: combine (a) full-image detections spatially inside/overlapping target box (IoU>=0.25)
    #    and (b) direct recognition-only OCR (use_det=False) on the target crop (avoids DB det failing on tight crops!).
    box_neds: List[float] = []
    box_preds: List[str] = []
    for tb in target_boxes:
        x1, y1, x2, y2 = tb.bbox
        bw, bh = x2 - x1, y2 - y1

        # (a) Full-image detections spatially locked to this box
        local_dets = []
        for db in det_boxes:
            iou = bbox_iou(tb.bbox, db.bbox)
            dcx = 0.5 * (db.bbox[0] + db.bbox[2])
            dcy = 0.5 * (db.bbox[1] + db.bbox[3])
            center_in = (x1 - bw * 0.15 <= dcx <= x2 + bw * 0.15) and (y1 - bh * 0.20 <= dcy <= y2 + bh * 0.20)
            if iou >= 0.25 or (center_in and iou >= 0.10):
                local_dets.append((iou, db.bbox[0], db.text))
        local_dets.sort(key=lambda t: t[1])
        spatial_txt = "".join(t[2] for t in local_dets)
        ned_spatial = normalized_edit_similarity(spatial_txt, tb.text) if spatial_txt else 0.0

        # (b) Direct rec-only crop OCR for horizontal boxes (10% margin so bold strokes aren't clipped)
        ned_crop = 0.0
        crop_txt = ""
        if bw >= bh * 0.75:
            px1 = max(0, int((x1 - bw * 0.10) * w))
            py1 = max(0, int((y1 - bh * 0.12) * h))
            px2 = min(w, max(px1 + 4, int((x2 + bw * 0.10) * w)))
            py2 = min(h, max(py1 + 4, int((y2 + bh * 0.12) * h)))
            crop = img.crop((px1, py1, px2, py2))
            if max(crop.size) < 160:
                sc = 160.0 / max(1, max(crop.size))
                crop = crop.resize((max(4, int(crop.size[0] * sc)), max(4, int(crop.size[1] * sc))), Image.BICUBIC)
            res_rec, _ = ocr.engine(np.array(crop.convert("RGB")), use_det=False, use_cls=False, use_rec=True)
            if res_rec and len(res_rec[0]) >= 1:
                crop_txt = str(res_rec[0][0]).strip()
                ned_crop = normalized_edit_similarity(crop_txt, tb.text)

        if ned_spatial >= ned_crop:
            box_neds.append(ned_spatial)
            box_preds.append(spatial_txt)
        else:
            box_neds.append(ned_crop)
            box_preds.append(crop_txt)

    # 3. Full-image global matching for spatial IoU + global character recall + extra hallucinated boxes
    matched_ious: List[float] = []
    global_box_neds: List[float] = []
    used_det = set()
    for tb in target_boxes:
        best_score = -1.0
        best_iou = 0.0
        best_ned = 0.0
        best_di = -1
        for di, db in enumerate(det_boxes):
            iou = bbox_iou(tb.bbox, db.bbox)
            ned = normalized_edit_similarity(db.text, tb.text)
            comb = 0.55 * iou + 0.45 * ned
            if comb > best_score:
                best_score = comb
                best_iou = iou
                best_ned = ned
                best_di = di
        if best_di >= 0 and (best_iou >= 0.15 or best_ned >= 0.40):
            used_det.add(best_di)
            matched_ious.append(best_iou)
            global_box_neds.append(best_ned)
        else:
            matched_ious.append(0.0)
            global_box_neds.append(0.0)

    extra_boxes = max(0, len(det_boxes) - len(used_det))
    mean_inbox_ned = float(np.mean(box_neds)) if box_neds else 1.0
    exact_hit_rate = float(np.mean([1.0 if s >= 0.90 else 0.0 for s in box_neds])) if box_neds else 1.0
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    mean_global_ned = float(np.mean(global_box_neds)) if global_box_neds else 1.0

    return {
        "inbox_ned": round(mean_inbox_ned, 4),
        "box_exact_hit_90": round(exact_hit_rate, 4),
        "matched_box_iou": round(mean_iou, 4),
        "global_ned": round(mean_global_ned, 4),
        "extra_boxes": int(extra_boxes),
        "garbage_boxes": int(len(full_res.low_conf_garbage_boxes)),
        "sharpness": round(sharpness, 1),
        "inbox_preds": box_preds,
        "full_det_texts": [db.text for db in det_boxes],
    }


TARGET_SKUS_V35: List[Tuple[str, str, Dict[str, str]]] = [
    (
        "sku200_subj_subj200k_00112", "sku200",
        {"product_title": "中世纪实木单人扶手椅", "mood_head": "暖日栖居", "sub": "人体工学曲木包裹 · 客厅雕塑单椅", "proof": "北美黑胡桃实木", "price": "¥1299", "orig_price": "¥1699", "price_label": "超品价"},
    ),
    (
        "r2_subj_subj200k_00348", "dev24",
        {"product_title": "包豪斯镀铬悬臂皮椅", "mood_head": "极简悬臂", "sub": "头层小牛皮坐垫 · 现代空间线条", "proof": "304精钢一体弯管", "price": "¥1680", "orig_price": "¥2180", "price_label": "超品价"},
    ),
    (
        "r2_turbo_turbo_coffee_00417", "dev24",
        {"product_title": "单品手冲挂耳咖啡礼盒", "mood_head": "深烘私藏", "sub": "耶加雪菲日晒庄园豆 · 20袋礼盒装", "proof": "48h新鲜烘焙直发", "price": "¥299", "orig_price": "¥368", "price_label": "到手价"},
    ),
    (
        "r2_turbo_turbo_drink_00136", "dev24",
        {"product_title": "鲜榨青柠冷萃气泡果茶", "mood_head": "青柠冷萃", "sub": "NFC香水柠檬原汁 · 0糖清爽绵密", "proof": "0糖0脂轻负担", "price": "¥68", "orig_price": "¥88", "price_label": "6瓶装"},
    ),
    (
        "r2_turbo_turbo_tea_00373", "dev24",
        {"product_title": "明前特级西湖龙井茶礼", "mood_head": "山岚青瓷", "sub": "核心产区头采嫩芽 · 附青瓷品茗杯", "proof": "地理标志核心产区", "price": "¥398", "orig_price": "¥498", "price_label": "礼遇价"},
    ),
    (
        "r2_turbo_turbo_skincare_00451", "dev24",
        {"product_title": "山茶花植萃修护精华液", "mood_head": "微光赋活", "sub": "高活性修护微囊 · 30ml 稳护强韧", "proof": "敏感肌专研配方", "price": "¥520", "orig_price": "¥620", "price_label": "星品价"},
    ),
    (
        "r2_turbo_turbo_audio_00188", "dev24",
        {"product_title": "旗舰主动降噪无线耳机", "mood_head": "静界声场", "sub": "48dB自适应降噪 · 空间音频Hi-Res", "proof": "48dB深度降噪", "price": "¥1499", "orig_price": "¥1799", "price_label": "首发价"},
    ),
    (
        "r2_turbo_turbo_apparel_00120", "dev24",
        {"product_title": "90白鹅绒轻盈立领羽绒服", "mood_head": "秋冬廓形", "sub": "防钻绒哑光防风面料 · 轻暖不臃肿", "proof": "90%高蓬松白鹅绒", "price": "¥899", "orig_price": "¥1199", "price_label": "焕新价"},
    ),
    (
        "sku200_pq_subj200k_06371", "sku200",
        {"product_title": "智利JJJ级鲜采车厘子", "mood_head": "红宝石季", "sub": "果径30mm+脆甜爆汁 · 5斤源头礼盒", "proof": "顺丰空运冷链直达", "price": "¥198", "orig_price": "¥258", "price_label": "尝鲜价"},
    ),
    (
        "sku200_pq_subj200k_03988", "sku200",
        {"product_title": "澳洲精纺羊毛双排扣大衣", "mood_head": "都会大衣", "sub": "100%绵羊毛手工双面呢 · 挺括显瘦", "proof": "100%精纺羊毛", "price": "¥1890", "orig_price": "¥2390", "price_label": "超品价"},
    ),
    (
        "sku200_pq_subj200k_04497", "sku200",
        {"product_title": "法式真丝缎面度假吊带裙", "mood_head": "暮光柔纱", "sub": "斜裁垂坠显瘦廓形 · 丝滑光泽感", "proof": "19姆米桑蚕丝", "price": "¥699", "orig_price": "¥899", "price_label": "上新价"},
    ),
    (
        "sku200_subj_subj200k_00832", "sku200",
        {"product_title": "手工彩绘耳廓狐艺术摆件", "mood_head": "灵动藏品", "sub": "限量编号家居雕塑 · 桌面治愈陈设", "proof": "大师手工细绘", "price": "¥480", "orig_price": "¥580", "price_label": "藏品价"},
    ),
]


def _save_jpg(img: Image.Image, path: Path, max_side: int = 768) -> None:
    w, h = img.size
    if max(w, h) > max_side:
        s = max_side / float(max(w, h))
        img = img.resize((int(w * s), int(h * s)), Image.LANCZOS)
    img.convert("RGB").save(path, quality=92)


def _check_256px_thumbnail_ocr(img: Image.Image, ocr_engine: Any, expected_price: str, expected_title: str) -> Dict[str, Any]:
    """Verify commercial readability on a real 256x256 mobile e-commerce feed thumbnail!"""
    thumb = img.convert("RGB").resize((256, 256), Image.LANCZOS)
    # Upscale cleanly to 512 for OCR detector input while keeping exact 256px optical information ceiling
    thumb_eval = thumb.resize((512, 512), Image.BICUBIC)
    preds = ocr_engine.extract(thumb_eval, gt_boxes=None, strict_mode=False).boxes
    joined = " ".join(p.text for p in preds)
    digits = "".join(c for c in expected_price if c.isdigit())
    price_hit = bool(digits and digits in joined)
    # Check how many non-space chars of title are recovered
    title_chars = [c for c in expected_title if c.strip()]
    hit_chars = sum(1 for c in title_chars if c in joined)
    title_recall = hit_chars / max(1, len(title_chars))
    return {
        "thumb256_price_hit": price_hit,
        "thumb256_title_recall": round(float(title_recall), 3),
        "thumb256_ocr_text": joined[:90],
    }


def _smart_copy_for_blind_sku(item: Dict[str, Any], idx: int) -> Dict[str, str]:
    """Category-accurate commercial Chinese copy for unseen open-category blind SKUs."""
    raw_name = (item.get("item_name") or item["sample_id"]).strip()
    sig = f"{raw_name} {item['sample_id']}".lower()
    fc = item.get("fact_contract", {})
    cat = fc.get("category", "general")
    stratum = fc.get("difficulty_stratum", "opaque_diffuse")

    def _has_wb(*kws: str) -> bool:
        import re as _re
        return any(bool(_re.search(rf"(?<![a-z0-9]){_re.escape(k)}s?(?![a-z0-9])", sig)) for k in kws)

    if _has_wb("boeing", "plane", "aircraft", "jet"):
        t_zh, sub_zh, proof_zh = "合金仿真民航飞机模型", "高精度涂装工艺 · 典藏桌面摆件", "精工航模"
    elif _has_wb("ducati", "motorcycle", "moto", "bike"):
        t_zh, sub_zh, proof_zh = "杜卡迪机械重机车典藏版", "精铸金属质感 · 细节忠实还原", "旗舰机车"
    elif _has_wb("skincare", "serum", "essence", "lotion", "perfume"):
        t_zh, sub_zh, proof_zh = "高定植萃修护护肤精华", "细腻亲肤活性微囊 · 稳护强韧肌底", "专研配方"
    elif _has_wb("toyota", "camry", "honda", "civic", "car", "mercedes", "ford", "rover"):
        t_zh, sub_zh, proof_zh = "旗舰级轿车精工合金车模", "流线金属烤漆 · 典藏展示臻品", "合金精铸"
    elif _has_wb("saxophone", "alto saxophone", "sax"):
        t_zh, sub_zh, proof_zh = "经典精工中音萨克斯乐器", "一体黄铜管身镀漆 · 温润醇厚舞台音色", "音乐典藏"
    elif _has_wb("guitar", "boss", "pedal", "ds-1"):
        t_zh, sub_zh, proof_zh = "经典单块失真吉他效果器", "标志性暖调过载 · 舞台级音色", "乐手经典"
    elif _has_wb("knife", "cleaver"):
        t_zh, sub_zh, proof_zh = "主厨精钢锋利料理厨刀", "高碳锻打刀身 · 均衡握持利落切配", "精工厨刃"
    elif _has_wb("scissor", "tool"):
        t_zh, sub_zh, proof_zh = "精钢锋利手工裁缝剪刀", "人体工学握柄 · 利落顺滑剪切", "精工刃具"
    elif _has_wb("footwear", "shoe", "sneaker", "boot"):
        t_zh, sub_zh, proof_zh = "轻盈回弹复古运动跑鞋", "透气网面鞋身 · 缓震支撑大底", "轻质缓震"
    elif _has_wb("home", "candle", "scent"):
        t_zh, sub_zh, proof_zh = "天然植物精油香薰蜡烛", "手工灌注大豆蜡 · 舒缓木质余韵", "静谧香氛"
    elif _has_wb("weatherstrip", "seal strip", "gasket", "cable"):
        t_zh, sub_zh, proof_zh = "高弹密封隔音防护胶条", "耐候柔韧材质 · 严密防风降噪", "实用臻品"
    elif _has_wb("dining", "table", "chair", "rattan", "desk", "hall tree", "furniture", "highboy", "bed"):
        t_zh, sub_zh, proof_zh = "现代极简实木设计家具", "建筑比例美学 · 甄选天然木纹", "空间臻选"
    elif _has_wb("naia", "fox", "figurine", "animal"):
        t_zh, sub_zh, proof_zh = "手工彩绘灵动艺术摆件", "匠心细腻塑形 · 当代桌面陈设", "限量收藏"
    elif cat == "beverage_glass" or _has_wb("drink"):
        t_zh, sub_zh, proof_zh = "鲜榨青柠冷萃气泡果茶", "清冽绵密气泡 · 真实鲜果原汁", "冰爽直达"
    else:
        t_zh, sub_zh, proof_zh = "严选质感设计生活好物", "匠心工艺细节 · 当代品质之选", "官方严选"

    prices = ["¥199", "¥298", "¥368", "¥450", "¥520", "¥680", "¥890", "¥1280"]
    origs = ["¥269", "¥398", "¥468", "¥580", "¥660", "¥860", "¥1090", "¥1580"]
    pi = idx % len(prices)
    return {
        "product_title": t_zh,
        "mood_head": t_zh[:6],
        "sub": sub_zh,
        "proof": proof_zh,
        "price": prices[pi],
        "orig_price": origs[pi],
        "price_label": "到手价",
        "copy_source": "blind_auto",
    }


def _set_lora_state(transformer: torch.nn.Module, enabled: bool, scale_mult: float = 1.0) -> None:
    from ecom_render.models.route2_lora import Route2LoRALinear

    for mod in transformer.modules():
        if isinstance(mod, Route2LoRALinear):
            mod.enabled = bool(enabled)
            mod.scale = (mod.alpha * float(scale_mult)) / float(max(1, mod.rank))


def compute_v43_unbiased_score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """V2 Unbiased Quality + Physical Grounding + Segmented Latency Suite (runs alongside Legacy Pareto)."""
    from autoresearch.eval_harness import compute_pareto_score

    legacy = compute_pareto_score(rows)
    n = max(1, len(rows))

    qas = [min(100.0, max(0.0, float(r["qa"]["qa_score"]))) for r in rows]
    mean_qa_c = float(np.mean(qas))
    p10_qa_c = float(np.percentile(qas, 10))
    qa_agg_v2 = 0.70 * mean_qa_c + 0.30 * p10_qa_c
    qa_term_v2 = 0.35 * qa_agg_v2

    # Target-match fusion score over ALL N SKUs (native light-matched items receive 1.0 instead of 0.0!)
    f_scores: List[float] = []
    for r in rows:
        rl = r["relight"]
        if (not rl.get("relight_applied", False)) or float(rl.get("fusion_delta_e", 0.0)) <= 1e-4:
            f_scores.append(1.0)
        else:
            id_pen = max(0.0, float(rl.get("intrinsic_de00_p95", 0.0)) - 0.85) / 0.80
            sm_pen = max(0.0, float(rl.get("rim_seam_after", 1.5)) - float(rl.get("rim_seam_before", 1.5))) * 1.5
            s_ok = max(0.45, 1.0 - id_pen) * max(0.50, 1.0 - sm_pen)
            f_scores.append(float(np.clip(s_ok, 0.0, 1.0)))
    v2_fusion_term = 18.0 * float(np.mean(f_scores))

    # Grounding & contour contrast diagnostics
    grounded_rows = [r for r in rows if r.get("display_mode", "tabletop") not in ("ghost_mannequin_studio", "hanging_with_rail")]
    cs_scores = [float(r["qa"].get("contact_shadow_score", 60.0)) for r in grounded_rows] if grounded_rows else [60.0]
    contact_shadow_rate = float(np.mean([1.0 if s >= 25.0 else 0.0 for s in cs_scores]))
    mean_contact_shadow = float(np.mean(cs_scores))

    ring_dl_p15s = [float(r["qa"].get("ring_delta_l_p15", r["qa"].get("l_sep", 20.0))) for r in rows]
    mean_ring_dl_p15 = float(np.mean(ring_dl_p15s))

    sub_crs = [float(r["solver"].get("min_sub_wcag_cr", r["solver"].get("min_wcag_cr", 4.5))) for r in rows]
    subcopy_cr_pass_rate = float(np.mean([1.0 if c >= 3.5 else 0.0 for c in sub_crs]))
    mean_sub_cr = float(np.mean(sub_crs))

    hf_rets = [float(r["qa"].get("hf_texture_retention", 1.0)) for r in rows]
    mean_hf_ret = float(np.mean(hf_rets))

    bg_term_v2 = 10.0 * legacy["non_plastic_rate"] + 6.0 * min(1.2, max(0.0, mean_ring_dl_p15 / 18.0))
    seam_term = float(legacy["score_breakdown"]["seam_term"])
    latency_term = float(legacy["score_breakdown"]["latency_term"])

    # Segmented timings
    dit_total_s = [float(r["timing_ms"].get("dit_denoise_ms", 0.0)) / 1000.0 for r in rows]
    cands_l = [max(1, int(r["qa"].get("num_candidates_tried", 1))) for r in rows]
    dit_per_cand_s = [d / float(c) for d, c in zip(dit_total_s, cands_l)]
    lats = [float(r["latency_s"]) for r in rows]
    retry_rate = float(np.mean([1.0 if c > 1 else 0.0 for c in cands_l]))

    v2_score = round(
        qa_term_v2 + v2_fusion_term + seam_term + bg_term_v2 + latency_term - 40.0 * legacy["hard_violations"],
        3,
    )

    return {
        "v2_score": v2_score,
        "legacy_research_score": legacy["research_score"],
        "hard_gates_all_pass": legacy["hard_gates_all_pass"],
        "hard_violations": legacy["hard_violations"],
        "redlines": legacy["redlines"],
        "v2_quality_agg": round(qa_agg_v2, 2),
        "p10_qa_clamped": round(p10_qa_c, 2),
        "v2_fusion_term": round(v2_fusion_term, 3),
        "bg_term_v2": round(bg_term_v2, 3),
        "contact_shadow_rate": round(contact_shadow_rate, 4),
        "mean_contact_shadow": round(mean_contact_shadow, 1),
        "mean_ring_dl_p15": round(mean_ring_dl_p15, 2),
        "subcopy_cr_pass_rate": round(subcopy_cr_pass_rate, 4),
        "mean_sub_cr": round(mean_sub_cr, 2),
        "mean_hf_retention": round(mean_hf_ret, 4),
        "mean_dit_per_cand_s": round(float(np.mean(dit_per_cand_s)), 2),
        "mean_dit_total_s": round(float(np.mean(dit_total_s)), 2),
        "mean_total_s": round(float(np.mean(lats)), 2),
        "p95_total_s": round(float(np.percentile(lats, 95)), 2),
        "retry_rate": round(retry_rate, 4),
        "legacy_summary": legacy,
    }


def _paired_bootstrap_ci(vals_a: List[float], vals_b: List[float], n_boot: int = 2000, seed: int = 2026) -> Dict[str, float]:
    """Compute paired mean(B - A) and 95% bootstrap CI."""
    diffs = np.array([b - a for a, b in zip(vals_a, vals_b)], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(n_boot, len(diffs)))
    means = diffs[idx].mean(axis=1)
    return {
        "mean_delta": round(float(diffs.mean()), 3),
        "ci95_low": round(float(np.percentile(means, 2.5)), 3),
        "ci95_high": round(float(np.percentile(means, 97.5)), 3),
    }


def _pick_12_unseen_dev160(dev160: List[Dict[str, Any]], train_sids: set, train_stems: set) -> List[Dict[str, Any]]:
    from autoresearch.eval_harness import CANARY_SPEC

    canary_sids = {sid for sid, _, _ in CANARY_SPEC}
    by_id = {r["sample_id"]: r for r in dev160}
    anchor_ids = [
        "sku200_pq_subj200k_01231",
        "sku200_pq_subj200k_04630",
        "sku200_pq_subj200k_06241",
        "turbo_audio_00153",
    ]
    picked: List[Dict[str, Any]] = []
    seen_sids = set()
    seen_buckets = set()
    for aid in anchor_ids:
        if aid in by_id and Path(by_id[aid]["product_rgba_path"]).exists():
            r = by_id[aid]
            picked.append(r)
            seen_sids.add(aid)
            fc = r.get("fact_contract", {})
            seen_buckets.add((fc.get("category", "general"), fc.get("difficulty_stratum", "opaque_diffuse")))

    for strict_bucket in (True, False):
        for r in dev160:
            if len(picked) >= 12:
                break
            sid = r["sample_id"]
            stem = r.get("canonical_stem", "")
            if sid in canary_sids or sid in seen_sids or sid in train_sids or (stem and stem in train_stems):
                continue
            if not Path(r["product_rgba_path"]).exists():
                continue
            fc = r.get("fact_contract", {})
            bucket = (fc.get("category", "general"), fc.get("difficulty_stratum", "opaque_diffuse"))
            if strict_bucket and bucket in seen_buckets:
                continue
            picked.append(r)
            seen_sids.add(sid)
            seen_buckets.add(bucket)
    return picked[:12]


def _sha16(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]


def _border_strip_diag(st1_img: Image.Image) -> Dict[str, Any]:
    """Exact replica of `qa_gates.detect_outer_frame_artifact` per-side stats."""
    arr = np.array(st1_img.convert("RGB"), dtype=np.float32)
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
    diag: Dict[str, Any] = {}
    for k in ("top", "bottom", "left", "right"):
        s = strips[k]
        inn = inner_ring[k]
        s_std = float(s.std())
        s_mean = float(s.mean())
        i_mean = float(inn.mean())
        delta = abs(s_mean - i_mean)
        diag[k] = {
            "mean": round(s_mean, 1),
            "std": round(s_std, 1),
            "inner_mean": round(i_mean, 1),
            "delta": round(delta, 1),
            "flagged": bool(s_std < 14.0 and delta > 32.0),
        }
    return diag


def _render_multi_col_collage_v451(
    columns: Sequence[Tuple[str, List[Dict[str, Any]], Path]],
    out_path: Path,
    tile_size: int = 440,
    row_tags: List[str] | None = None,
) -> None:
    """Render 2-col or 3-col comparison JPEG (<= 1.15 MB) with rDL15 / subCR / ls / AO / D / c headers."""
    n_cols = len(columns)
    n_rows = max(1, len(columns[0][1]))
    tile_w, header_h, img_h = tile_size, 64, tile_size
    tile_h = header_h + img_h
    canvas = Image.new("RGB", (n_cols * tile_w, n_rows * tile_h), (14, 19, 31))
    draw = ImageDraw.Draw(canvas)
    f_t = ImageFont.truetype(str(FONT_ZH_PATH), size=13 if n_cols == 3 else 14) if FONT_ZH_PATH.exists() else ImageFont.load_default()
    f_m = ImageFont.truetype(str(FONT_ZH_PATH), size=10 if n_cols == 3 else 11) if FONT_ZH_PATH.exists() else ImageFont.load_default()

    for r_i in range(n_rows):
        extra_tag = f"[{row_tags[r_i]}] " if row_tags and r_i < len(row_tags) else ""
        for c_i, (lbl, rows, bdir) in enumerate(columns):
            row = rows[r_i]
            x0, y0 = c_i * tile_w, r_i * tile_h
            sub_cr = float(row["solver"].get("min_sub_wcag_cr", 0.0))
            hp = row["qa"]["hard_pass"] and row["thumb256"]["thumb256_price_hit"] and (row["dino"] >= 0.992) and (sub_cr >= 3.5)
            draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + header_h - 1], fill=(20, 29, 46) if hp else (64, 20, 26))
            l1 = f"{extra_tag}[{lbl}] {row['item_name'][:11]} ({row['sample_id'][-5:]}) · {row['backdrop_family'][:12]}"
            l2 = (
                f"QA:{row['qa']['qa_score']:.1f} rDL15:{row['qa'].get('ring_delta_l_p15', 0):.1f} subCR:{sub_cr:.2f} "
                f"AO:{row['qa'].get('contact_shadow_score', 0):.0f} D:{row['dino']:.4f} c={row['qa'].get('num_candidates_tried', 1)}"
            )
            draw.text((x0 + 8, y0 + 8), l1, fill=(241, 245, 249), font=f_t)
            draw.text((x0 + 8, y0 + 35), l2, fill=(148, 224, 184) if hp else (252, 165, 165), font=f_m)
            im = Image.open(bdir / row["img_val"]).convert("RGB").resize((tile_w, img_h), Image.Resampling.LANCZOS)
            canvas.paste(im, (x0, y0 + header_h))

    q = 88
    canvas.save(out_path, format="JPEG", quality=q, optimize=True)
    while out_path.stat().st_size > 1_150_000 and q > 56:
        q -= 6
        canvas.save(out_path, format="JPEG", quality=q, optimize=True)


def _compute_arm_stats_v451(base_rows: List[Dict[str, Any]], new_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "base_v2": compute_v43_unbiased_score(base_rows),
        "new_v2": compute_v43_unbiased_score(new_rows),
        "ci95": {
            "qa_score": _paired_bootstrap_ci([r["qa"]["qa_score"] for r in base_rows], [r["qa"]["qa_score"] for r in new_rows]),
            "ring_delta_l_p15": _paired_bootstrap_ci([r["qa"].get("ring_delta_l_p15", 0.0) for r in base_rows], [r["qa"].get("ring_delta_l_p15", 0.0) for r in new_rows]),
            "min_sub_wcag_cr": _paired_bootstrap_ci([float(r["solver"].get("min_sub_wcag_cr", 0.0)) for r in base_rows], [float(r["solver"].get("min_sub_wcag_cr", 0.0)) for r in new_rows]),
            "contact_shadow_score": _paired_bootstrap_ci([r["qa"].get("contact_shadow_score", 0.0) for r in base_rows], [r["qa"].get("contact_shadow_score", 0.0) for r in new_rows]),
            "hf_texture_retention": _paired_bootstrap_ci([r["qa"].get("hf_texture_retention", 1.0) for r in base_rows], [r["qa"].get("hf_texture_retention", 1.0) for r in new_rows]),
            "bg_lap_var": _paired_bootstrap_ci([r["qa"].get("bg_lap_var", 20.0) for r in base_rows], [r["qa"].get("bg_lap_var", 20.0) for r in new_rows]),
            "latency_s": _paired_bootstrap_ci([r["latency_s"] for r in base_rows], [r["latency_s"] for r in new_rows]),
        },
        "bloat_c1_to_c3": sum(1 for a, b in zip(base_rows, new_rows) if a["qa"]["num_candidates_tried"] == 1 and b["qa"]["num_candidates_tried"] >= 3),
        "min_sub_wcag_cr_min": round(min(float(r["solver"].get("min_sub_wcag_cr", 0.0)) for r in new_rows), 2),
        "min_sub_wcag_cr_mean": round(float(np.mean([float(r["solver"].get("min_sub_wcag_cr", 0.0)) for r in new_rows])), 2),
        "subcopy_cr_ge_3_5_count": sum(1 for r in new_rows if float(r["solver"].get("min_sub_wcag_cr", 0.0)) >= 3.5),
    }


def _default_relight() -> Dict[str, Any]:
    return {
        "relight_applied": False,
        "s_min": 1.0,
        "s_max": 1.0,
        "intrinsic_de00_p95": 0.0,
        "chroma_delta_ab": 0.0,
        "hue_drift_deg": 0.0,
        "fusion_delta_e": 0.0,
        "rim_seam_before": 0.0,
        "rim_seam_after": 0.0,
        "identity_pass": True,
        "wb_clamped": False,
        "wb_clamp_scale": 1.0,
    }


def _build_eval_row(
    *,
    arm_label: str,
    sid: str,
    pool_name: str,
    rec: Dict[str, Any],
    copy_spec: Dict[str, str],
    out: Dict[str, Any],
    st1_img: Image.Image,
    val_img: Image.Image,
    qa_report: Dict[str, Any],
    lm_out: Dict[str, Any],
    solver_info: Dict[str, Any],
    t_ms: Dict[str, Any],
    evaluator: Route2CommercialEvaluator,
    img_dir: Path,
    file_prefix: str,
) -> Dict[str, Any]:
    ap = out["art_plan"]
    dp = out["diverse_plan"]
    alpha = out["alpha"]
    m_s1 = evaluator.evaluate(
        st1_img, out["placed_ref"], alpha, out["px_bbox"], [], support_type=out["support_info"]["support_type"]
    )
    border_diag = _border_strip_diag(st1_img)
    rl = qa_report.get("relight", _default_relight())
    sched_payload = {
        "category": out["forensics"].category,
        "display_mode": out["forensics"].display_mode,
        "lighting_id": dp.lighting_id if dp else "",
        "backdrop_family": dp.backdrop_family if dp else "",
        "compat_id": dp.compat_id if dp else "",
        "grade_preset": dp.grade_preset if dp else ap.grade_preset,
        "accent_hint": dp.accent_hint if dp else ap.accent_hint,
        "enforce_lowkey": bool(dp.enforce_lowkey) if dp else False,
    }
    lat_s = round(float(t_ms["total_stage1_ms"]) / 1000.0, 2)
    t256 = _check_256px_thumbnail_ocr(val_img, evaluator.ocr, copy_spec["price"], copy_spec["product_title"])

    (img_dir / "images").mkdir(parents=True, exist_ok=True)
    s1_name = f"{file_prefix}_{sid}_s1.jpg"
    val_name = f"{file_prefix}_{sid}_val.jpg"
    _save_jpg(st1_img, img_dir / "images" / s1_name, 768)
    _save_jpg(val_img, img_dir / "images" / val_name, 768)

    return {
        "arm": arm_label,
        "sample_id": sid,
        "pool": pool_name,
        "item_name": rec.get("item_name", sid),
        "product_title": copy_spec["product_title"],
        "category": out["forensics"].category,
        "display_mode": out["forensics"].display_mode,
        "material_tier": out["fact_contract"].material_tier,
        "lighting_id": dp.lighting_id if dp else "",
        "lighting_name_zh": dp.lighting_name_zh if dp else "",
        "backdrop_family": dp.backdrop_family if dp else "",
        "is_studio_compat": bool(dp.is_studio_compatible_mode) if dp else False,
        "prompt_sha256": _sha16(ap.scene_prompt),
        "neg_sha256": _sha16(ap.negative_prompt),
        "schedule_payload": sched_payload,
        "border_diag": border_diag,
        "relight": rl,
        "deficit_ao": lm_out.get("deficit_ao", {"applied": False, "reason": "disabled_or_non_ground"}),
        "solver": solver_info,
        "timing_ms": t_ms,
        "latency_s": lat_s,
        "qa": qa_report,
        "dino": round(float(m_s1["dinov2_sim"]), 4),
        "thumb256": t256,
        "img_s1": f"images/{s1_name}",
        "img_val": f"images/{val_name}",
    }


def _compute_honest_scorecard(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    hqas = [float(r["qa"].get("honest_qa_score", min(100.0, float(r["qa"]["qa_score"])))) for r in rows]
    hpass = [1.0 if r["qa"].get("honest_hard_pass", r["qa"]["hard_pass"]) else 0.0 for r in rows]
    sev_tang = sum(1 for r in rows if "severe_tangent_conflict" in r["qa"].get("honest_fail_reasons", []))
    miss_ao = sum(1 for r in rows if "missing_contact_ao" in r["qa"].get("honest_fail_reasons", []))
    flg_tot = sum(int(r["qa"].get("flagged_sides", 0)) for r in rows)
    real_copy = float(np.mean([1.0 if r.get("is_real_copy", False) else 0.0 for r in rows]))
    div_col = sum(1 for r in rows if r["solver"].get("divider_collision", False))
    top_obs_max = max(float(r["solver"].get("top_obstacle_overlap_ratio", 0.0)) for r in rows)
    sub_pass = float(np.mean([1.0 if float(r["solver"].get("min_sub_wcag_cr", 4.5)) >= 4.5 else 0.0 for r in rows]))
    ocr_pass = float(np.mean([1.0 if r["thumb256"]["thumb256_price_hit"] else 0.0 for r in rows]))
    return {
        "honest_qa_mean": round(float(np.mean(hqas)), 2),
        "honest_qa_p10": round(float(np.percentile(hqas, 10)), 2),
        "honest_hard_pass_rate": round(float(np.mean(hpass)), 4),
        "severe_tangent_count": int(sev_tang),
        "missing_ao_count": int(miss_ao),
        "flagged_sides_total": int(flg_tot),
        "real_copy_rate": round(real_copy, 4),
        "divider_collision_count": int(div_col),
        "top_obstacle_overlap_max": round(top_obs_max, 5),
        "subcr_ge_45_rate": round(sub_pass, 4),
        "ocr_256px_rate": round(ocr_pass, 4),
    }


PRIORITY_ANCHOR_SIDS = [
    "sku200_turbo_turbo_skincare_00014",
    "sku200_pq_subj200k_01943",
    "sku200_mtwi_mtwi2018_mtwi2018_train_12_00500",
    "sku200_mtwi_mtwi2018_mtwi2018_train_3_00017",
    "sku200_pq_subj200k_05035",
    "sku200_pq_subj200k_03914",
    "sku200_pq_subj200k_04234",
    "sku200_subj_subj200k_00539",
    "sku200_pq_subj200k_03519",
    "sku200_pq_subj200k_01842",
    "sku200_pq_subj200k_02812",
    "sku200_pq_subj200k_01015",
    "r2_subj_subj200k_00143",
    "sku200_subj_subj200k_00074",
    "sku200_pq_subj200k_04684",
    "sku200_turbo_turbo_tea_00513",
    "sku200_turbo_turbo_coffee_00489",
    "sku200_turbo_turbo_drink_00186",
]


def _pick_unseen24(rem: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_sid = {r["sample_id"]: r for r in rem}
    picked: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for sid in PRIORITY_ANCHOR_SIDS:
        if sid in by_sid and sid not in seen:
            picked.append(by_sid[sid])
            seen.add(sid)
    # Fill remaining up to 24 with diverse unseen strata/categories (no same category flood)
    strata_want = ["fresh_macro", "semi_gloss_dark", "reflective_metal", "multi_or_macro", "text_heavy_pkg", "hollow_or_apparel"]
    rem_sorted = sorted([r for r in rem if r["sample_id"] not in seen], key=lambda x: x["sample_id"])
    for st in strata_want:
        if len(picked) >= 24:
            break
        for r in rem_sorted:
            if r["sample_id"] in seen:
                continue
            if r.get("fact_contract", {}).get("difficulty_stratum") == st:
                picked.append(r)
                seen.add(r["sample_id"])
                break
    for r in rem_sorted:
        if len(picked) >= 24:
            break
        if r["sample_id"] not in seen:
            picked.append(r)
            seen.add(r["sample_id"])
    assert len(picked) == 24
    return picked
