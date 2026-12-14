"""EcomGenRender V4.6.4 Production Inference CLI (`v4.6.4-prod-baseline`).

Runs the frozen Stage-1 (Z-Image 6B + Spatial V2 + Forensics + Bounded Relight + Micro-AO + Honest Early-Stop)
and Stage-2 (Full 5-Skeleton Honest WCAG>=4.5 Vector Typography) pipeline on a single RGBA cutout
or a JSONL batch manifest using `autoresearch/experiment_config.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

_REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(_REPO_ROOT / "src"), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from PIL import Image
import torch

from ecom_render.eval.benchmark_utils import _set_lora_state
from ecom_render.eval.route2_metrics import Route2CommercialEvaluator
from ecom_render.inference.config_profiles import resolve_exp_config
from ecom_render.inference.copy_composer_v46 import compose_v460_sku_copy
from ecom_render.inference.fact_contract import DINOv2ExteriorCloneDetector
from ecom_render.inference.layout_solver_v41 import solve_and_render_v41_poster
from ecom_render.inference.multiratio_engine import expand_stage1_to_ratio
from ecom_render.inference.route2_engine import generate_route2_v35_commercial_poster
from ecom_render.inference.scene_diversity import BatchDiversityScheduler
from ecom_render.models.route2_lora import load_route2_lora
from ecom_render.models.route2_spatial_branch import load_route2_spatial_conditioner
from ecom_render.utils import configure_rocm_environment
from ecom_render.utils.paths import REPO_ROOT, default_model_path, default_output_path


def _load_records(args: argparse.Namespace) -> List[Dict[str, Any]]:
    if args.manifest:
        lines = Path(args.manifest).read_text(encoding="utf-8").splitlines()
        return [json.loads(line) for line in lines if line.strip()]
    if args.rgba:
        rgba_path = Path(args.rgba)
        return [{
            "sample_id": args.sample_id or rgba_path.stem,
            "item_name": args.item_name or rgba_path.stem,
            "product_rgba_path": str(rgba_path),
            "scene_prompt": args.scene_prompt,
            "product_bbox": [0.2, 0.22, 0.8, 0.78],
        }]
    raise SystemExit("Provide either --rgba <cutout.png> or --manifest <items.jsonl>.")


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender V4.6.4 Production Inference CLI")
    parser.add_argument("--rgba", default="", help="Path to a single transparent product PNG (RGBA)")
    parser.add_argument("--manifest", default="", help="Path to a JSONL manifest of product records")
    parser.add_argument("--sample-id", default="", help="Optional sample_id for single --rgba mode")
    parser.add_argument("--item-name", default="", help="Optional product name/category hint for single --rgba mode")
    parser.add_argument("--title", default="", help="Optional explicit Chinese poster title (overrides auto copy)")
    parser.add_argument("--subtitle", default="", help="Optional explicit Chinese subtitle")
    parser.add_argument("--price", default="", help="Optional explicit price string (e.g. ¥298)")
    parser.add_argument("--scene-prompt", default="", help="Optional fallback scene prompt hint")
    parser.add_argument("--ratio", default="1:1", choices=("1:1", "3:4", "9:16"), help="Poster aspect ratio tag")
    parser.add_argument("--seed", type=int, default=7041, help="Base deterministic seed")
    parser.add_argument("--config", default=str(REPO_ROOT / "autoresearch" / "experiment_config.json"))
    parser.add_argument("--base-model", default=default_model_path("Tongyi-MAI/Z-Image"))
    parser.add_argument("--spatial-v2", default=default_output_path("exp_route2_v2_spatial/checkpoints/final_ema"))
    parser.add_argument("--p1-lora", default=default_output_path("exp_route2_v44_p1_physics_lora/checkpoints/final_ema"))
    parser.add_argument("--out-dir", required=True, help="Output directory for posters, stage1 scenes, and telemetry JSON")
    args = parser.parse_args()

    records = _load_records(args)
    exp_cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    res_cfg = resolve_exp_config(exp_cfg_raw)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = configure_rocm_environment()
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    pipe.to(device)
    evaluator = Route2CommercialEvaluator(device=device)
    dino_det = DINOv2ExteriorCloneDetector(evaluator.dino, evaluator.dino_proc, device)
    spatial_v2 = load_route2_spatial_conditioner(args.spatial_v2, device=device, dtype=torch.bfloat16)
    if args.p1_lora and Path(args.p1_lora).exists():
        load_route2_lora(pipe.transformer, args.p1_lora, scale_mult=float(res_cfg.get("conditional_p1_lora_scale", 0.55)))
        # Keep P1 Physics LoRA disabled by default; route2_engine activates it only for conditional fallback
        _set_lora_state(pipe.transformer, enabled=False, scale_mult=0.0)

    scheduler = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)
    manifest_out: List[Dict[str, Any]] = []

    for idx, rec in enumerate(records):
        if idx > 0 and idx % 12 == 0:
            scheduler = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)
        sid = str(rec["sample_id"])
        rgba = Image.open(rec.get("product_rgba_path") or rec["cutout_rgba_path"]).convert("RGBA")
        item_name = str(rec.get("item_name") or sid)
        hp = str(rec.get("scene_prompt", ""))
        sd = int(args.seed) + idx * 17

        out = generate_route2_v35_commercial_poster(
            pipe=pipe,
            product_rgba=rgba,
            product_bbox=tuple(rec.get("product_bbox", [0.2, 0.22, 0.8, 0.78])),
            text_boxes=[],
            sample_id=sid,
            item_name=f"{item_name} {args.title}".strip(),
            fallback_scene_prompt=hp,
            use_v38_skeleton_framing=True,
            strict_pixel_lock=True,
            num_candidates=int(res_cfg.get("num_candidates", 2)),
            height=1024,
            width=1024,
            num_inference_steps=int(res_cfg.get("num_inference_steps", 16)),
            guidance_bg=float(res_cfg.get("guidance_bg", 4.2)),
            sigma_rim_release=float(res_cfg.get("sigma_rim_release", 0.35)),
            sigma_core_release=float(res_cfg.get("sigma_core_release", 0.18)),
            enforce_layout_clearance=False,
            spatial_conditioner=spatial_v2,
            spatial_cond_scale=1.0,
            seed=sd,
            use_v4_p0=True,
            diversity_scheduler=scheduler,
            dino_clone_detector=dino_det,
            native_ocr_texts=rec.get("native_cutout_ocr_texts", []),
            use_v41_relighting=True,
            fast_early_stop=True,
            exp_config=exp_cfg_raw,
        )

        base_copy = None
        if args.title:
            base_copy = {
                "product_title": args.title,
                "mood_head": args.title[:4],
                "sub": args.subtitle or "甄选质感工艺 · 当代商业美学",
                "proof": "官方严选",
                "price": args.price or "¥298",
                "price_label": "到手价",
            }
        copy_spec = compose_v460_sku_copy(
            rec,
            idx,
            base_copy=base_copy,
            forensics=out["forensics"],
            use_v463_semantic_copy=bool(res_cfg.get("use_v463_semantic_and_full_skeleton_typo", True)),
            use_v464_semantic_copy_tail=bool(res_cfg.get("use_v464_honest_early_stop_and_copy_tail", True)),
        )
        ap = out["art_plan"]
        dp = out.get("diverse_plan")
        stage1_img = out["stage1_img"]
        stage1_alpha = out["alpha"]
        if args.ratio in ("3:4", "9:16"):
            stage1_img, stage1_alpha, _, _ = expand_stage1_to_ratio(
                pipe=pipe,
                stage1_1x1=stage1_img,
                product_rgba=rgba,
                safe_pbox_1x1=out["safe_pbox"],
                ratio_tag=args.ratio,
                scene_prompt=out["clean_scene_prompt"],
                negative_prompt=dp.negative_prompt if dp else "",
                fact_contract=out["fact_contract"],
                light_meta=out["lighting_meta"],
                grade_preset=dp.grade_preset if dp else ap.grade_preset,
                enforce_lowkey=bool(out.get("finish_ctx", {}).get("enforce_lowkey_flag", False)),
                num_inference_steps=int(res_cfg.get("num_inference_steps", 16)),
                guidance_scale=4.0,
                seed=sd,
            )
        poster_img, solver_info = solve_and_render_v41_poster(
            stage1_img,
            copy_spec,
            stage1_alpha,
            ratio_tag=args.ratio,
            preferred_skeleton=ap.layout_skeleton,
            display_mode=out["forensics"].display_mode,
            typo_style=ap.typo_style,
            accent_hint=ap.accent_hint,
            eyebrow_en=str(copy_spec.get("eyebrow_en") or ap.eyebrow_en),
            mode="value",
            v43_subcopy_guard=bool(res_cfg.get("v43_subcopy_guard", True)),
            v445_vertical_editorial=bool(res_cfg.get("use_v445_vertical_editorial_layout", True)),
            use_v446_dark_plinth_scrim=bool(res_cfg.get("use_v446_dark_plinth_scrim", True)),
            use_v451_adaptive_subcopy_scrim=False,
            use_v452_tight_bbox_scrim=bool(res_cfg.get("use_v452_tight_bbox_scrim", True)),
            use_v460_p05_subject_safe_typography=bool(res_cfg.get("use_v460_p05_subject_safe_typography", True)),
            use_v462_honest_typography=bool(res_cfg.get("use_v462_honest_typography", True)),
            use_v463_semantic_and_full_skeleton_typo=bool(res_cfg.get("use_v463_semantic_and_full_skeleton_typo", True)),
        )

        s1_path = out_dir / f"{sid}_stage1.jpg"
        poster_path = out_dir / f"{sid}_poster.jpg"
        stage1_img.convert("RGB").save(s1_path, quality=94, optimize=True)
        poster_img.convert("RGB").save(poster_path, quality=94, optimize=True)

        qa = out["qa_report"]
        row = {
            "sample_id": sid,
            "config_version": exp_cfg_raw.get("config_version"),
            "display_mode": out["forensics"].display_mode,
            "category": out["forensics"].category,
            "backdrop_family": out["diverse_plan"].backdrop_family if out.get("diverse_plan") else "",
            "product_title": copy_spec["product_title"],
            "honest_hard_pass": bool(qa.get("honest_hard_pass", False)),
            "honest_qa_score": float(qa.get("honest_qa_score", 0.0)),
            "contact_shadow_score": float(qa.get("contact_shadow_score", 0.0)),
            "min_wcag_cr": float(solver_info.get("min_wcag_cr", 0.0)),
            "min_sub_wcag_cr": float(solver_info.get("min_sub_wcag_cr", 0.0)),
            "stage1_path": str(s1_path),
            "poster_path": str(poster_path),
        }
        manifest_out.append(row)
        print(
            f"[V4.6.4 INFER {idx+1}/{len(records)}] {sid} | hHP={row['honest_hard_pass']} "
            f"hQA={row['honest_qa_score']:.1f} AO={row['contact_shadow_score']:.0f} "
            f"CR={row['min_wcag_cr']:.2f}/{row['min_sub_wcag_cr']:.2f} -> {poster_path}",
            flush=True,
        )

    summary_path = out_dir / "inference_manifest.json"
    summary_path.write_text(json.dumps(manifest_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {len(manifest_out)} posters and telemetry to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
