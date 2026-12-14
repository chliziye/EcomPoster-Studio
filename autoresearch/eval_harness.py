"""EcomGenRender-AutoResearch LOCKED Immutable GPU Evaluation Harness.

DO NOT modify this file during AutoResearch optimization iterations.
Runs the fixed 6-SKU Hard Canary (5 core stress-test archetypes + 1 strictly unseen `dev_160.jsonl` open-category SKU),
enforces zero leakage against `sealed_test_80.jsonl`, checks all 7 Hard Commercial Redlines, computes the
Pareto `research_score`, renders a compact `<600KB` 3x2 visual audit collage with Chinese labels, and mirrors
results to OSS.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from ecom_render.eval.benchmark_utils import (
    TARGET_SKUS_V35,
    _check_256px_thumbnail_ocr,
    _save_jpg,
    load_jsonl,
)
from ecom_render.eval.route2_metrics import Route2CommercialEvaluator
from ecom_render.inference.fact_contract import DINOv2ExteriorCloneDetector
from ecom_render.inference.layout_solver_v41 import solve_and_render_v41_poster
from ecom_render.inference.route2_engine import generate_route2_v35_commercial_poster
from ecom_render.inference.scene_diversity import BatchDiversityScheduler
from ecom_render.models.route2_spatial_branch import load_route2_spatial_conditioner
from ecom_render.utils import configure_rocm_environment
from ecom_render.utils.paths import (
    default_data_path,
    default_model_path,
    default_output_path,
    get_fonts_dir,
)


FONT_ZH_PATH = get_fonts_dir() / "SourceHanSansSC-Bold.otf"

CANARY_SPEC: List[Tuple[str, str, Dict[str, str]]] = [
    ("sku200_pq_subj200k_06371", "sku200", {}),
    ("sku200_pq_subj200k_04497", "sku200", {}),
    ("r2_subj_subj200k_00348", "dev24", {}),
    ("r2_turbo_turbo_drink_00136", "dev24", {}),
    ("r2_turbo_turbo_skincare_00451", "dev24", {}),
    (
        "sku200_pq_subj200k_05272",
        "dev160",
        {
            "product_title": "VOX AC30 经典电子管吉他音箱",
            "mood_head": "英伦经典声场",
            "sub": "全电子管双十二寸箱体 · 标志性清音过载",
            "proof": "英伦摇滚传奇",
            "price": "¥6880",
            "orig_price": "¥7680",
            "price_label": "臻品价",
        },
    ),
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    if FONT_ZH_PATH.exists():
        return ImageFont.truetype(str(FONT_ZH_PATH), size=size)
    return ImageFont.load_default()


def _render_collage(rows: List[Dict[str, Any]], img_dir: Path, out_path: Path) -> None:
    """Render 3x2 visual audit collage (1536x1152, JPEG <= 600KB) with crisp Chinese headers."""
    tile_w, header_h, img_h = 512, 64, 512
    tile_h = header_h + img_h
    cols, n_rows = 3, 2
    canvas = Image.new("RGB", (cols * tile_w, n_rows * tile_h), (14, 19, 31))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(18)
    f_meta = _load_font(14)

    for idx, row in enumerate(rows[:6]):
        r_i, c_i = divmod(idx, cols)
        x0, y0 = c_i * tile_w, r_i * tile_h
        tile_bg = (19, 27, 44) if row["qa"]["hard_pass"] else (58, 18, 24)
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + header_h - 1], fill=tile_bg)

        short_title = row["product_title"][:16]
        sid_short = row["sample_id"][-5:]
        rl = row["relight"]
        st_tag = "OK" if (row["qa"]["hard_pass"] and row["thumb256"]["thumb256_price_hit"]) else "FAIL"
        st_col = (74, 222, 128) if st_tag == "OK" else (248, 113, 113)

        line1 = f"[{idx+1}] {short_title} ({sid_short})"
        line2 = (
            f"QA:{row['qa']['qa_score']:.1f} D:{row['dino']:.4f} "
            f"deF:{rl['fusion_delta_e']:.2f} sm:{rl['rim_seam_before']:.1f}->{rl['rim_seam_after']:.1f} "
            f"C:{row['qa']['num_candidates_tried']} {row['latency_s']:.1f}s"
        )
        draw.text((x0 + 10, y0 + 8), line1, fill=(241, 245, 249), font=f_title)
        draw.text((x0 + tile_w - 58, y0 + 8), st_tag, fill=st_col, font=f_title)
        draw.text((x0 + 10, y0 + 36), line2, fill=(148, 163, 184), font=f_meta)

        val_path = img_dir / Path(row["img_val"]).name
        tile_img = Image.open(val_path).convert("RGB").resize((tile_w, img_h), Image.LANCZOS)
        canvas.paste(tile_img, (x0, y0 + header_h))
        draw.rectangle([x0, y0, x0 + tile_w - 1, y0 + tile_h - 1], outline=(38, 54, 84), width=2)

    q = 84
    canvas.save(out_path, format="JPEG", quality=q, optimize=True)
    while out_path.stat().st_size > 590_000 and q > 60:
        q -= 6
        canvas.save(out_path, format="JPEG", quality=q, optimize=True)


def compute_pareto_score(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Locked Pareto Research Score + 7 Hard Commercial Redlines."""
    qty_drift_count = sum(1 for r in rows if r["qa"]["has_quantity_drift"])
    outer_frame_count = sum(1 for r in rows if r["qa"]["has_outer_frame"])
    ghost_count = sum(1 for r in rows if r["qa"].get("has_ghost_silhouette", False))
    rel_active = [r["relight"] for r in rows if r["relight"].get("relight_applied")]
    relight_id_rate = (
        float(np.mean([1.0 if x["identity_pass"] else 0.0 for x in rel_active])) if rel_active else 1.0
    )
    ocr_rate = float(np.mean([1.0 if r["thumb256"]["thumb256_price_hit"] else 0.0 for r in rows]))
    mean_dino = float(np.mean([r["dino"] for r in rows]))
    max_ov = float(max(r["solver"]["forbidden_overlap_ratio"] for r in rows))

    redlines = {
        "qty_drift_zero": qty_drift_count == 0,
        "outer_frame_zero": outer_frame_count == 0,
        "ghost_silhouette_zero": ghost_count == 0,
        "relight_identity_pass": relight_id_rate >= 0.9999,
        "ocr_256px_all_hit": ocr_rate >= 0.9999,
        "mean_dino_ge_0992": mean_dino >= 0.992,
        "max_forbidden_ov_le_0005": max_ov <= 0.005,
    }
    hard_violations = sum(0 if ok else 1 for ok in redlines.values())
    hard_gates_all_pass = hard_violations == 0

    mean_qa = float(np.mean([r["qa"]["qa_score"] for r in rows]))
    mean_fusion_de = float(np.mean([x["fusion_delta_e"] for x in rel_active])) if rel_active else 0.0
    mean_intrinsic_de = float(np.mean([x["intrinsic_de00_p95"] for x in rel_active])) if rel_active else 0.0
    mean_seam_before = float(np.mean([x["rim_seam_before"] for x in rel_active])) if rel_active else 0.0
    mean_seam_after = float(np.mean([x["rim_seam_after"] for x in rel_active])) if rel_active else 0.0
    non_plastic_rate = float(np.mean([0.0 if r["qa"].get("is_plastic_gradient", False) else 1.0 for r in rows]))
    mean_l_sep = float(np.mean([r["qa"]["l_sep"] for r in rows]))
    mean_lat = float(np.mean([r["latency_s"] for r in rows]))
    mean_cands = float(np.mean([r["qa"]["num_candidates_tried"] for r in rows]))

    qa_term = 0.35 * mean_qa
    fusion_term = 18.0 * min(1.15, max(0.0, mean_fusion_de / 2.2))
    seam_gain_ratio = (mean_seam_before - mean_seam_after) / max(0.5, mean_seam_before)
    seam_term = 8.0 * min(0.8, max(-0.5, seam_gain_ratio)) - 4.0 * max(0.0, mean_seam_after - 1.5)
    bg_term = 10.0 * non_plastic_rate + 6.0 * min(1.2, max(0.0, mean_l_sep / 30.0))
    latency_term = 20.0 * min(1.25, max(0.0, (140.0 - mean_lat) / 90.0))
    penalty = 40.0 * hard_violations
    research_score = round(qa_term + fusion_term + seam_term + bg_term + latency_term - penalty, 3)

    return {
        "research_score": research_score,
        "hard_gates_all_pass": hard_gates_all_pass,
        "hard_violations": hard_violations,
        "redlines": redlines,
        "qty_drift_count": qty_drift_count,
        "outer_frame_count": outer_frame_count,
        "ghost_count": ghost_count,
        "relight_identity_pass_rate": round(relight_id_rate, 4),
        "ocr_256px_hit_rate": round(ocr_rate, 4),
        "mean_dino": round(mean_dino, 4),
        "max_forbidden_overlap": round(max_ov, 5),
        "mean_qa_score": round(mean_qa, 2),
        "mean_fusion_de": round(mean_fusion_de, 3),
        "mean_intrinsic_de00": round(mean_intrinsic_de, 3),
        "mean_rim_seam_before": round(mean_seam_before, 3),
        "mean_rim_seam_after": round(mean_seam_after, 3),
        "non_plastic_rate": round(non_plastic_rate, 4),
        "mean_l_sep": round(mean_l_sep, 2),
        "mean_latency_s": round(mean_lat, 2),
        "mean_cands": round(mean_cands, 2),
        "score_breakdown": {
            "qa_term": round(qa_term, 3),
            "fusion_term": round(fusion_term, 3),
            "seam_term": round(seam_term, 3),
            "bg_term": round(bg_term, 3),
            "latency_term": round(latency_term, 3),
            "penalty": round(penalty, 3),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender-AutoResearch Locked 6-SKU Canary Harness")
    parser.add_argument("--iter-id", required=True)
    parser.add_argument("--config", default="autoresearch/experiment_config.json")
    parser.add_argument("--out-root", default=default_output_path("ecom_autoresearch"))
    parser.add_argument("--oss-root", default="")
    parser.add_argument("--seed", type=int, default=2041)
    parser.add_argument("--base-model", default=default_model_path("Tongyi-MAI/Z-Image"))
    parser.add_argument("--spatial-ckpt", default=default_output_path("exp_route2_v2_spatial/checkpoints/final_ema"))
    args = parser.parse_args()

    t0 = time.time()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    out_dir = Path(args.out_root) / args.iter_id
    img_dir = out_dir / "images"
    oss_dir = (Path(args.oss_root) / args.iter_id) if args.oss_root else None
    img_dir.mkdir(parents=True, exist_ok=True)
    if oss_dir is not None:
        Path(args.oss_root).mkdir(parents=True, exist_ok=True)

    # Zero-Leakage Guarantee: assert NONE of the canary SKUs are inside sealed_test_80.jsonl!
    sealed80_ids = {
        r["sample_id"]
        for r in load_jsonl(Path(default_data_path("ecom_route2_v4_blind240/sealed_test_80.jsonl")))
    }
    canary_ids = {sid for sid, _, _ in CANARY_SPEC}
    overlap = canary_ids & sealed80_ids
    assert not overlap, f"LEAKAGE DETECTED against sealed_test_80.jsonl: {overlap}"

    dev24_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2/eval_route2.jsonl")))}
    sku200_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2_sku200_clean/eval_sku200_clean.jsonl")))}
    dev160_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2_v4_blind240/dev_160.jsonl")))}
    v35_copy_map = {sid: copy_spec for sid, _, copy_spec in TARGET_SKUS_V35}

    device = configure_rocm_environment()
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    pipe.to(device)
    spatial_mod = load_route2_spatial_conditioner(args.spatial_ckpt, device=device, dtype=torch.bfloat16)
    evaluator = Route2CommercialEvaluator(device=device)
    dino_det = DINOv2ExteriorCloneDetector(evaluator.dino, evaluator.dino_proc, device)
    sched = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)

    rows: List[Dict[str, Any]] = []
    for idx, (sid, pool_name, custom_copy) in enumerate(CANARY_SPEC):
        if pool_name == "dev24":
            rec = dev24_map[sid]
            copy_spec = dict(v35_copy_map[sid])
        elif pool_name == "sku200":
            rec = sku200_map[sid]
            copy_spec = dict(v35_copy_map[sid])
        else:
            rec = dev160_map[sid]
            copy_spec = dict(custom_copy)

        rgba = Image.open(rec.get("product_rgba_path") or rec["cutout_rgba_path"]).convert("RGBA")
        sd = args.seed + idx * 17

        out = generate_route2_v35_commercial_poster(
            pipe=pipe,
            product_rgba=rgba,
            product_bbox=tuple(rec.get("product_bbox", [0.2, 0.22, 0.8, 0.78])),
            text_boxes=[],
            sample_id=sid,
            item_name=f"{rec.get('item_name', sid)} {copy_spec['product_title']}",
            fallback_scene_prompt=rec.get("scene_prompt", ""),
            use_v38_skeleton_framing=True,
            strict_pixel_lock=True,
            num_candidates=int(cfg.get("num_candidates", 2)),
            height=1024,
            width=1024,
            num_inference_steps=int(cfg.get("num_inference_steps", 24)),
            guidance_bg=float(cfg.get("guidance_bg", 4.2)),
            sigma_rim_release=float(cfg.get("sigma_rim_release", 0.35)),
            sigma_core_release=float(cfg.get("sigma_core_release", 0.18)),
            enforce_layout_clearance=False,
            spatial_conditioner=spatial_mod,
            spatial_cond_scale=1.0,
            seed=sd,
            use_v4_p0=True,
            diversity_scheduler=sched,
            dino_clone_detector=dino_det,
            native_ocr_texts=rec.get("native_cutout_ocr_texts", []),
            use_v41_relighting=True,
            fast_early_stop=True,
            exp_config=cfg,
        )
        ap = out["art_plan"]
        st1 = out["stage1_img"]
        alpha = out["alpha"]

        val_img, solver_info = solve_and_render_v41_poster(
            st1,
            copy_spec,
            alpha,
            ratio_tag="1:1",
            preferred_skeleton=ap.layout_skeleton,
            display_mode=out["forensics"].display_mode,
            typo_style=ap.typo_style,
            accent_hint=ap.accent_hint,
            eyebrow_en=ap.eyebrow_en,
            mode="value",
        )
        out["timing_ms"]["typo_ms"] = solver_info["solve_ms"]
        out["timing_ms"]["total_stage1_ms"] = round(out["timing_ms"]["total_stage1_ms"] + solver_info["solve_ms"], 2)
        lat_s = round(out["timing_ms"]["total_stage1_ms"] / 1000.0, 2)

        m_s1 = evaluator.evaluate(
            st1,
            out["placed_ref"],
            alpha,
            out["px_bbox"],
            [],
            support_type=out["support_info"]["support_type"],
        )
        t256 = _check_256px_thumbnail_ocr(val_img, evaluator.ocr, copy_spec["price"], copy_spec["product_title"])

        _save_jpg(st1, img_dir / f"{sid}_s1.jpg", 768)
        _save_jpg(val_img, img_dir / f"{sid}_val.jpg", 768)

        rl = out["qa_report"].get(
            "relight",
            {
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
            },
        )
        dp = out["diverse_plan"]

        rows.append(
            {
                "sample_id": sid,
                "pool": pool_name,
                "product_title": copy_spec["product_title"],
                "display_mode": out["forensics"].display_mode,
                "material_tier": out["fact_contract"].material_tier,
                "lighting_id": dp.lighting_id,
                "lighting_name_zh": dp.lighting_name_zh,
                "backdrop_family": dp.backdrop_family,
                "is_studio_compat": dp.is_studio_compatible_mode,
                "relight": rl,
                "solver": solver_info,
                "timing_ms": out["timing_ms"],
                "latency_s": lat_s,
                "qa": out["qa_report"],
                "dino": round(float(m_s1["dinov2_sim"]), 4),
                "thumb256": t256,
                "img_s1": f"images/{sid}_s1.jpg",
                "img_val": f"images/{sid}_val.jpg",
            }
        )
        print(
            f"[{args.iter_id} {idx+1}/6] {sid:28s} hp={int(out['qa_report']['hard_pass'])} "
            f"qa={out['qa_report']['qa_score']:.1f} dino={m_s1['dinov2_sim']:.4f} "
            f"deI={rl['intrinsic_de00_p95']:.2f} deF={rl['fusion_delta_e']:.2f} "
            f"seam={rl['rim_seam_before']:.2f}->{rl['rim_seam_after']:.2f} "
            f"cands={out['qa_report']['num_candidates_tried']} 256px={int(t256['thumb256_price_hit'])} t={lat_s:.1f}s",
            flush=True,
        )

    collage_path = out_dir / f"{args.iter_id}_collage.jpg"
    _render_collage(rows, img_dir, collage_path)

    summary = compute_pareto_score(rows)
    summary["iter_id"] = args.iter_id
    summary["wall_minutes"] = round((time.time() - t0) / 60.0, 2)
    summary["collage_bytes"] = collage_path.stat().st_size

    metrics_payload = {
        "summary": summary,
        "config": cfg,
        "per_sku": rows,
    }
    (out_dir / f"{args.iter_id}_metrics.json").write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    if oss_dir is not None:
        if oss_dir.exists():
            shutil.rmtree(oss_dir)
        shutil.copytree(out_dir, oss_dir)
    print(
        "[AUTORESEARCH EVAL COMPLETE]",
        json.dumps(summary, ensure_ascii=False, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    main()
