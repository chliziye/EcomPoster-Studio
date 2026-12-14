"""Build Route 2 Product-Matting Training Dataset + Held-Out 24-Case Real Commercial Poster Benchmark.

Extracts GPU-accelerated briaai/RMBG-1.4 alpha mattes across:
  - Train pool (strictly zero overlap with eval!):
      1. 551 Z-Image-Turbo 2026 studio posters (real shadows + crisp Chinese typography)
      2. ~500 Subjects200k real-scene target photos (real products in rich lighting scenes)
      3. ~300 clean multi-box MTWI2018 e-commerce posters
  - Held-out Commercial Eval Benchmark (eval_route2.jsonl, 24 diverse real cutouts x 3-4 box Chinese layouts):
      1. 12 real white-background studio cutouts from reserved held-out Subjects200k *_ref.jpg
      2. 12 real 2026 product cutouts from held-out eval_gold.jsonl Turbo images (text-free cutouts!)
    Paired with brand-new contrasting lighting scenes + multi-box Chinese e-commerce layouts (headlines,
    price callouts, vertical ribbons, strictly non-overlapping with product_bbox).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

from ecom_render.data.product_matting import RMBGProductMatter
from ecom_render.eval.benchmark_utils import clean_scene_prompt, load_jsonl
from ecom_render.utils import configure_rocm_environment
from ecom_render.utils.paths import default_data_path, default_model_path, default_output_path


COMMERCIAL_SCENES = [
    ("warm_studio", "极简高端商业摄影无缝影棚背景，温暖柔润米杏色渐变墙面与平坦木纹底面，柔和午后暖金色侧光，细腻自然接触投影，画面空旷极简留白无多余杂物，8k超清"),
    ("marble_luxury", "极简轻奢电商棚拍无缝背景，浅灰纹理天然大理石平坦展台，清透柔光箱顶光与真实台面接触阴影，背景纯净空旷无多余物品，8k超清"),
    ("moody_slate", "高级暗调商业摄影棚拍，深灰哑光石质平坦台面，细腻戏剧性柔光与真实底部环境光遮蔽阴影，背景纯净留白无多余物体，8k超清"),
    ("sunny_linen", "清新现代生活方式电商影棚，柔和暖白色亚麻质感平坦底面，明媚自然窗光与柔和斑驳投影，纯净极简留白无杂物，8k超清"),
    ("sage_plinth", "现代极简美学商业影棚，低饱和莫兰迪灰绿色柔和渐变背景与干净平坦展台，漫反射柔光与自然底部阴影，空旷纯净无多余物品，8k超清"),
    ("golden_sandstone", "高级极简品牌主图棚拍，温暖浅砂岩微水泥平坦地面与柔光背景，金色黄昏斜射柔光与自然长投影，画面极简空旷无多余道具，8k超清"),
]

# Diverse 3-4 box commercial Chinese layouts strictly placed in safe margins around product_bbox!
LAYOUT_TEMPLATES = [
    # Template 0: Center-bottom product [0.22, 0.30, 0.78, 0.80] + Top Headline + Top Subtitle + Bottom Price + Right Vertical Ribbon!
    {
        "name": "hero_top_vert_price",
        "product_bbox": [0.20, 0.30, 0.74, 0.81],
        "text_boxes": [
            {"box_id": "t0", "text": "官方旗舰直降", "bbox": [0.08, 0.05, 0.92, 0.16], "role": "headline", "align": "center"},
            {"box_id": "t1", "text": "品质甄选 匠心工艺", "bbox": [0.16, 0.18, 0.84, 0.25], "role": "subhead", "align": "center"},
            {"box_id": "t2", "text": "顺丰包邮", "bbox": [0.83, 0.34, 0.94, 0.72], "role": "vertical", "align": "center"},
            {"box_id": "t3", "text": "到手价¥299", "bbox": [0.24, 0.85, 0.76, 0.95], "role": "price", "align": "center"},
        ],
    },
    # Template 1: Right-shifted product [0.36, 0.28, 0.92, 0.83] + Left-aligned stack + Bottom CTA!
    {
        "name": "split_left_copy",
        "product_bbox": [0.38, 0.28, 0.93, 0.84],
        "text_boxes": [
            {"box_id": "t0", "text": "新品首发", "bbox": [0.06, 0.06, 0.62, 0.17], "role": "headline", "align": "left"},
            {"box_id": "t1", "text": "限时买二送一", "bbox": [0.06, 0.20, 0.44, 0.27], "role": "subhead", "align": "left"},
            {"box_id": "t2", "text": "七天无理由退换", "bbox": [0.06, 0.87, 0.56, 0.94], "role": "body", "align": "left"},
            {"box_id": "t3", "text": "¥199起", "bbox": [0.64, 0.86, 0.94, 0.95], "role": "price", "align": "right"},
        ],
    },
    # Template 2: Center product [0.22, 0.28, 0.78, 0.80] + Left Vertical Tag + Bold Top Headline + Bottom Banner!
    {
        "name": "center_left_vert",
        "product_bbox": [0.24, 0.28, 0.82, 0.81],
        "text_boxes": [
            {"box_id": "t0", "text": "秋冬焕新季", "bbox": [0.10, 0.05, 0.90, 0.16], "role": "headline", "align": "center"},
            {"box_id": "t1", "text": "正品保障", "bbox": [0.05, 0.32, 0.16, 0.72], "role": "vertical", "align": "center"},
            {"box_id": "t2", "text": "全场满300减50", "bbox": [0.16, 0.85, 0.84, 0.94], "role": "subhead", "align": "center"},
        ],
    },
    # Template 3: Left-shifted product [0.07, 0.28, 0.62, 0.84] + Right-aligned clean commercial typography!
    {
        "name": "split_right_copy",
        "product_bbox": [0.07, 0.28, 0.60, 0.83],
        "text_boxes": [
            {"box_id": "t0", "text": "爆款狂欢购", "bbox": [0.10, 0.05, 0.92, 0.16], "role": "headline", "align": "center"},
            {"box_id": "t1", "text": "大牌直供", "bbox": [0.64, 0.34, 0.94, 0.43], "role": "subhead", "align": "center"},
            {"box_id": "t2", "text": "立省120元", "bbox": [0.64, 0.47, 0.94, 0.56], "role": "price", "align": "center"},
            {"box_id": "t3", "text": "次日极速达", "bbox": [0.18, 0.87, 0.82, 0.94], "role": "body", "align": "center"},
        ],
    },
]


def make_full_poster_prompt(item_desc: str, scene_prompt: str, text_boxes: List[Dict[str, Any]]) -> str:
    txt_clause = "，".join(f"“{tb['text']}”" for tb in text_boxes)
    return (
        f"电商商业视觉海报，{scene_prompt}，"
        f"画面清晰精准呈现文字：{txt_clause}，字体清晰锐利，无多余杂乱小字，8k超清"
    )


def make_clean_scene_only_prompt(item_desc: str, scene_prompt: str) -> str:
    # Strictly describe pure studio environment & lighting (NO extra object mention -> zero ghost duplicate products!)
    return f"电商商业视觉海报，{scene_prompt}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Route 2 product matting dataset + 24-case real cutout benchmark")
    parser.add_argument("--train-gold", default=default_data_path("ecom_typo_v2/gold/train_gold.jsonl"))
    parser.add_argument("--eval-gold", default=default_data_path("ecom_typo_v2/gold/eval_gold.jsonl"))
    parser.add_argument("--processed-train", default=default_data_path("ecom_data/processed/train.jsonl"))
    parser.add_argument("--processed-images-dir", default=default_data_path("ecom_data/processed/images"))
    parser.add_argument("--rmbg-dir", default=default_model_path("briaai/RMBG-1.4"))
    parser.add_argument("--output-dir", default=default_output_path("ecom_route2"))
    parser.add_argument("--oss-dir", default="")
    parser.add_argument("--max-mtwi-train", type=int, default=300)
    parser.add_argument("--eval-per-source", type=int, default=12)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    t0 = time.time()
    rng = random.Random(args.seed)
    device = configure_rocm_environment()
    out_dir = Path(args.output_dir)
    oss_dir = Path(args.oss_dir) if args.oss_dir else None
    proc_img_dir = Path(args.processed_images_dir)
    masks_dir = out_dir / "masks"
    cutouts_dir = out_dir / "eval_cutouts"
    masks_dir.mkdir(parents=True, exist_ok=True)
    cutouts_dir.mkdir(parents=True, exist_ok=True)
    if oss_dir is not None:
        oss_dir.mkdir(parents=True, exist_ok=True)

    print(f"[R2 DATA] Loading RMBG-1.4 from {args.rmbg_dir} on {device} ...", flush=True)
    matter = RMBGProductMatter(args.rmbg_dir, device=device, infer_size=1024)

    train_gold = load_jsonl(Path(args.train_gold))
    eval_gold = load_jsonl(Path(args.eval_gold))
    proc_all = load_jsonl(Path(args.processed_train))
    subj200k_all = [r for r in proc_all if r.get("source_dataset") == "subjects200k"]
    rng.shuffle(subj200k_all)

    # Strictly split Subjects200k into 40 eval candidates (first 40) and remaining for train -> ZERO leakage!
    subj_eval_pool = subj200k_all[:40]
    subj_train_pool = subj200k_all[40:]

    # =========================================================================
    # 1. Build Held-Out 24-Case Commercial Benchmark (eval_route2.jsonl)
    # =========================================================================
    eval_records: List[Dict[str, Any]] = []
    # (a) 12 real white-background studio cutouts from held-out Subjects200k *_ref.jpg
    subj_selected = 0
    for rec in subj_eval_pool:
        if subj_selected >= args.eval_per_source:
            break
        sid = rec["sample_id"]
        ref_path = proc_img_dir / f"{sid}_ref.jpg"
        if not ref_path.exists():
            continue
        im = Image.open(ref_path).convert("RGB")
        res = matter.extract_cutout(im, min_area=0.08, max_area=0.68, min_cc_ratio=0.72)
        if not res.passed_quality:
            continue
        cut_path = cutouts_dir / f"{sid}.png"
        res.rgba_crop.save(cut_path)

        scene_tag, scene_p = COMMERCIAL_SCENES[subj_selected % len(COMMERCIAL_SCENES)]
        tpl = LAYOUT_TEMPLATES[subj_selected % len(LAYOUT_TEMPLATES)]
        item_name = str(rec.get("item_name", "精致商业商品")).strip()
        full_p = make_full_poster_prompt(item_name, scene_p, tpl["text_boxes"])
        clean_p = make_clean_scene_only_prompt(item_name, scene_p)

        eval_records.append(
            {
                "sample_id": f"r2_subj_{sid}",
                "source_dataset": "subjects200k_real_cutout",
                "item_name": item_name,
                "cutout_rgba_path": str(cut_path),
                "source_ref_path": str(ref_path),
                "scene_tag": scene_tag,
                "template_name": tpl["name"],
                "product_bbox": tpl["product_bbox"],
                "prompt": full_p,
                "scene_prompt": clean_p,
                "layout": {"canvas_size": [1024, 1024], "text_boxes": tpl["text_boxes"]},
            }
        )
        subj_selected += 1

    # (b) 12 real 2026 product cutouts from held-out eval_gold.jsonl Turbo images
    turbo_eval_pool = [r for r in eval_gold if r["source_dataset"] == "zimage_turbo_self_distill"]
    turbo_selected = 0
    for rec in turbo_eval_pool:
        if turbo_selected >= args.eval_per_source:
            break
        sid = rec["sample_id"]
        im = Image.open(rec["target_image_path"]).convert("RGB")
        gt_tboxes = [tuple(tb["bbox"]) for tb in rec["layout"]["text_boxes"]]
        res = matter.extract_cutout(im, exclude_text_bboxes=gt_tboxes, min_area=0.08, max_area=0.58, min_cc_ratio=0.72)
        if not res.passed_quality:
            continue
        cut_path = cutouts_dir / f"{sid}.png"
        res.rgba_crop.save(cut_path)

        scene_tag, scene_p = COMMERCIAL_SCENES[(turbo_selected + 2) % len(COMMERCIAL_SCENES)]
        tpl = LAYOUT_TEMPLATES[(turbo_selected + 1) % len(LAYOUT_TEMPLATES)]
        # Extract short Chinese product description from the start of Turbo prompt
        item_desc = rec["prompt"].split("，")[0].strip() or "现代高端消费品"
        full_p = make_full_poster_prompt(item_desc, scene_p, tpl["text_boxes"])
        clean_p = make_clean_scene_only_prompt(item_desc, scene_p)

        eval_records.append(
            {
                "sample_id": f"r2_turbo_{sid}",
                "source_dataset": "turbo2026_real_cutout",
                "item_name": item_desc,
                "cutout_rgba_path": str(cut_path),
                "source_ref_path": rec["target_image_path"],
                "scene_tag": scene_tag,
                "template_name": tpl["name"],
                "product_bbox": tpl["product_bbox"],
                "prompt": full_p,
                "scene_prompt": clean_p,
                "layout": {"canvas_size": [1024, 1024], "text_boxes": tpl["text_boxes"]},
            }
        )
        turbo_selected += 1

    print(f"[R2 DATA] Built {len(eval_records)} held-out real cutout eval cases ({subj_selected} Subjects200k + {turbo_selected} Turbo2026) in {time.time()-t0:.1f}s", flush=True)

    # =========================================================================
    # 2. Build Route 2 Product-Harmonization & Shadow Training Set (train_route2.jsonl)
    # =========================================================================
    train_records: List[Dict[str, Any]] = []
    counts = {"turbo": 0, "subj200k": 0, "mtwi": 0}

    # (a) All 551 Turbo 2026 train posters (product + real cast shadow + crisp Chinese text!)
    turbo_train = [r for r in train_gold if r["source_dataset"] == "zimage_turbo_self_distill"]
    for idx, rec in enumerate(turbo_train):
        sid = rec["sample_id"]
        im = Image.open(rec["target_image_path"]).convert("RGB")
        gt_tboxes = [tuple(tb["bbox"]) for tb in rec["layout"]["text_boxes"]]
        res = matter.extract_cutout(im, exclude_text_bboxes=gt_tboxes, min_area=0.07, max_area=0.60, min_cc_ratio=0.68)
        if not res.passed_quality:
            continue
        m_path = masks_dir / f"{sid}.png"
        Image.fromarray((res.alpha * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(m_path)
        train_records.append(
            {
                "sample_id": sid,
                "source_dataset": "zimage_turbo_self_distill",
                "target_image_path": rec["target_image_path"],
                "alpha_mask_path": str(m_path),
                "product_bbox": list(res.bbox_norm),
                "area_ratio": res.area_ratio,
                "prompt": rec["prompt"],
                "scene_prompt": clean_scene_prompt(rec["prompt"], rec["source_dataset"]),
                "layout": rec["layout"],
            }
        )
        counts["turbo"] += 1
        if (idx + 1) % 150 == 0:
            print(f"  [R2 TRAIN Turbo {idx+1}/{len(turbo_train)}] kept={counts['turbo']}", flush=True)

    # (b) Subjects200k real-scene target images (rich outdoor/studio lighting + authentic contact shadows!)
    for idx, rec in enumerate(subj_train_pool):
        sid = rec["sample_id"]
        tgt_path = proc_img_dir / f"{sid}_tgt.jpg"
        if not tgt_path.exists():
            continue
        im = Image.open(tgt_path).convert("RGB")
        res = matter.extract_cutout(im, min_area=0.07, max_area=0.62, min_cc_ratio=0.68)
        if not res.passed_quality:
            continue
        m_path = masks_dir / f"{sid}_tgt.png"
        Image.fromarray((res.alpha * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(m_path)
        item_name = str(rec.get("item_name", "commercial product")).strip()
        p_txt = str(rec.get("prompt", f"Studio commercial product photo of {item_name}")).strip()
        train_records.append(
            {
                "sample_id": f"{sid}_tgt",
                "source_dataset": "subjects200k_scene",
                "target_image_path": str(tgt_path),
                "alpha_mask_path": str(m_path),
                "product_bbox": list(res.bbox_norm),
                "area_ratio": res.area_ratio,
                "prompt": p_txt,
                "scene_prompt": p_txt,
                "layout": {"canvas_size": [im.size[0], im.size[1]], "text_boxes": []},
            }
        )
        counts["subj200k"] += 1
        if (idx + 1) % 150 == 0:
            print(f"  [R2 TRAIN Subj200k {idx+1}/{len(subj_train_pool)}] kept={counts['subj200k']}", flush=True)

    # (c) Clean single-product MTWI2018 multi-box e-commerce train posters
    mtwi_train = [r for r in train_gold if r["source_dataset"] == "anyword_mtwi2018" and len(r["layout"]["text_boxes"]) <= 5]
    rng.shuffle(mtwi_train)
    for rec in mtwi_train:
        if counts["mtwi"] >= args.max_mtwi_train:
            break
        sid = rec["sample_id"]
        im = Image.open(rec["target_image_path"]).convert("RGB")
        gt_tboxes = [tuple(tb["bbox"]) for tb in rec["layout"]["text_boxes"]]
        res = matter.extract_cutout(im, exclude_text_bboxes=gt_tboxes, min_area=0.08, max_area=0.58, min_cc_ratio=0.72)
        if not res.passed_quality:
            continue
        m_path = masks_dir / f"{sid}.png"
        Image.fromarray((res.alpha * 255.0).clip(0, 255).astype(np.uint8), mode="L").save(m_path)
        train_records.append(
            {
                "sample_id": sid,
                "source_dataset": "anyword_mtwi2018",
                "target_image_path": rec["target_image_path"],
                "alpha_mask_path": str(m_path),
                "product_bbox": list(res.bbox_norm),
                "area_ratio": res.area_ratio,
                "prompt": rec["prompt"],
                "scene_prompt": clean_scene_prompt(rec["prompt"], rec["source_dataset"]),
                "layout": rec["layout"],
            }
        )
        counts["mtwi"] += 1

    train_path = out_dir / "train_route2.jsonl"
    eval_path = out_dir / "eval_route2.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for r in train_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with eval_path.open("w", encoding="utf-8") as f:
        for r in eval_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "train_total": len(train_records),
        "train_breakdown": counts,
        "eval_total": len(eval_records),
        "eval_breakdown": {"subjects200k_real_cutout": subj_selected, "turbo2026_real_cutout": turbo_selected},
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (out_dir / "route2_dataset_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    if oss_dir is not None:
        shutil.copy2(train_path, oss_dir / "train_route2.jsonl")
        shutil.copy2(eval_path, oss_dir / "eval_route2.jsonl")
        shutil.copy2(out_dir / "route2_dataset_summary.json", oss_dir / "route2_dataset_summary.json")
        shutil.copytree(cutouts_dir, oss_dir / "eval_cutouts", dirs_exist_ok=True)
    print("[R2 DATA DONE]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
