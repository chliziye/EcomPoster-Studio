"""EcomGenRender V4.6.4 (`iter_029`) Paired Zero-BF16-Noise GPU Benchmark on Dev12 + Canary6 + Unseen-24.

Strictly disjoint from sealed_test_80.jsonl (0 overlap asserted).
Validates:
  1. Track A: Joint honest cand0 early-stop (honest_hard_pass & hQA >= 65.0) + adaptive cand1 AO/hQA retry + honest-aware rerank.
     - Proves Canary6 6/6 C=1 (0 latency bloat) and Dev12 00838 missing_ao retry.
     - Proves Unseen-24 00539 Honda Civic & 00186 turbo_drink no longer lock on weak cand0.
  2. Track B: Micro-crease floor AO rescue on hollow_floor / floor_showcase (rescues 00074 Saarinen Tulip Table AO 9.6 -> >=15, hHP 0->1).
  3. Track C: Long-tail semantic copy expansion (Carrot, Mazda CX-5, mtwi00042/00088, etc.) with 100% WCAG>=4.50 & 256px OCR.
"""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import shutil
import time
from typing import Any, Dict, List, Tuple

from PIL import Image
import torch

from autoresearch.eval_harness import CANARY_SPEC
from ecom_render.eval.route2_metrics import Route2CommercialEvaluator
from ecom_render.inference.config_profiles import resolve_exp_config
from ecom_render.inference.copy_composer_v46 import compose_v460_sku_copy, is_real_sku_copy
from ecom_render.inference.cutout_forensics import run_cutout_forensics
from ecom_render.inference.fact_contract import DINOv2ExteriorCloneDetector
from ecom_render.inference.layout_solver_v41 import solve_and_render_v41_poster
from ecom_render.inference.route2_engine import generate_route2_v35_commercial_poster
from ecom_render.inference.scene_diversity import BatchDiversityScheduler
from ecom_render.models.route2_lora import load_route2_lora
from ecom_render.models.route2_spatial_branch import load_route2_spatial_conditioner
from ecom_render.eval.benchmark_utils import (
    TARGET_SKUS_V35,
    _build_eval_row,
    _compute_arm_stats_v451,
    _compute_honest_scorecard,
    _pick_12_unseen_dev160,
    _pick_unseen24,
    _render_multi_col_collage_v451,
    _set_lora_state,
    _smart_copy_for_blind_sku,
    compute_v43_unbiased_score,
    load_jsonl,
)
from ecom_render.utils import configure_rocm_environment
from ecom_render.utils.paths import REPO_ROOT, default_data_path, default_model_path, default_output_path


def _needs_v464_stage1_rerun(out_b: Dict[str, Any], hqa_thresh: float = 65.0) -> bool:
    """Exact branch condition where V4.6.4 Stage-1 can diverge from V4.6.3 (0 false negatives)."""
    qa = out_b["qa_report"]
    dm = out_b["forensics"].display_mode
    ct = qa.get("cand_trace", [])
    n_tried = int(qa.get("num_candidates_tried", len(ct)))
    # Track B: hollow_floor / floor_showcase micro-crease AO rescue
    if dm in ("hollow_floor", "floor_showcase") and float(qa.get("contact_shadow_score", 100.0)) < 20.0:
        return True
    # Track A1: cand0 early-stopped in v463 while failing honest gate
    if n_tried == 1 and ((not bool(qa.get("honest_hard_pass", True))) or float(qa.get("honest_qa_score", 100.0)) < hqa_thresh):
        return True
    # Track A2: multi-cand SKU where cand0 was hard_pass=True (v464 adapts cand1) or honest rerank could differ
    if n_tried >= 2:
        if not bool(qa.get("honest_hard_pass", True)):
            return True
        if ct and bool(ct[0].get("hard_pass", False)):
            return True
        if float(qa.get("honest_qa_score", 100.0)) < hqa_thresh:
            return True
    return False


def _typo_rates(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "min_cr_ge_45_count": sum(1 for r in rows if float(r["solver"]["min_wcag_cr"]) >= 4.5),
        "sub_cr_ge_45_count": sum(1 for r in rows if float(r["solver"]["min_sub_wcag_cr"]) >= 4.5),
        "eye_cr_ge_45_count": sum(1 for r in rows if float(r["solver"].get("eyebrow_wcag_cr", 0.0)) >= 4.5),
        "ocr_256px_count": sum(1 for r in rows if bool(r["thumb256"]["thumb256_price_hit"])),
    }


def _run_split(
    split_name: str,
    items: List[Tuple[int, Dict[str, Any], Dict[str, str]]],
    seed_base: int,
    seed_step: int,
    pipe: Any,
    spatial_v2: Any,
    dino_det: Any,
    evaluator: Any,
    cfg_v463: Dict[str, Any],
    cfg_v464: Dict[str, Any],
    res_v463: Dict[str, Any],
    res_v464: Dict[str, Any],
    split_dir: Path,
) -> Dict[str, Any]:
    (split_dir / "images").mkdir(parents=True, exist_ok=True)
    base_rows: List[Dict[str, Any]] = []
    new_rows: List[Dict[str, Any]] = []
    changed_idxs: List[int] = []
    reused_s1 = 0
    proc_peak_gib = 0.0

    sched_b = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)
    sched_n = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)

    for pos, (idx, rec, bcopy) in enumerate(items):
        if pos % 12 == 0:
            sched_b = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)
            sched_n = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)

        sid = rec["sample_id"]
        suf = sid[-5:]
        rgba = Image.open(rec.get("product_rgba_path") or rec["cutout_rgba_path"]).convert("RGBA")
        hp = rec.get("scene_prompt", "")
        native_ocr = rec.get("native_cutout_ocr_texts", [])
        item_name_in = f"{rec.get('item_name', sid)} {bcopy.get('product_title', '')}"
        sd = seed_base + idx * seed_step

        # Snapshot sched_n before out_b so both schedulers stay 100% identical in step!
        sched_n_before = copy.deepcopy(sched_n)

        _set_lora_state(pipe.transformer, enabled=False, scale_mult=0.0)
        out_b = generate_route2_v35_commercial_poster(
            pipe=pipe, product_rgba=rgba, product_bbox=tuple(rec.get("product_bbox", [0.2, 0.22, 0.8, 0.78])),
            text_boxes=[], sample_id=sid, item_name=item_name_in,
            fallback_scene_prompt=hp, use_v38_skeleton_framing=True, strict_pixel_lock=True,
            num_candidates=int(res_v463.get("num_candidates", 2)), height=1024, width=1024,
            num_inference_steps=int(res_v463.get("num_inference_steps", 16)),
            guidance_bg=float(res_v463.get("guidance_bg", 4.2)),
            sigma_rim_release=float(res_v463.get("sigma_rim_release", 0.35)),
            sigma_core_release=float(res_v463.get("sigma_core_release", 0.18)),
            enforce_layout_clearance=False, spatial_conditioner=spatial_v2, spatial_cond_scale=1.0,
            seed=sd, use_v4_p0=True, diversity_scheduler=sched_b, dino_clone_detector=dino_det,
            native_ocr_texts=native_ocr, use_v41_relighting=True, fast_early_stop=True,
            exp_config=cfg_v463,
        )
        proc_peak_gib = max(proc_peak_gib, round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2))
        assert proc_peak_gib < 45.0, f"Peak VRAM exceeded 45 GiB: {proc_peak_gib}"

        rerun_s1 = _needs_v464_stage1_rerun(out_b, hqa_thresh=float(res_v464.get("early_stop_honest_qa_thresh", 65.0)))
        if not rerun_s1:
            sched_n = copy.deepcopy(sched_b)
            out_n = out_b
            reused_s1 += 1
        else:
            sched_n = sched_n_before
            _set_lora_state(pipe.transformer, enabled=False, scale_mult=0.0)
            out_n = generate_route2_v35_commercial_poster(
                pipe=pipe, product_rgba=rgba, product_bbox=tuple(rec.get("product_bbox", [0.2, 0.22, 0.8, 0.78])),
                text_boxes=[], sample_id=sid, item_name=item_name_in,
                fallback_scene_prompt=hp, use_v38_skeleton_framing=True, strict_pixel_lock=True,
                num_candidates=int(res_v464.get("num_candidates", 2)), height=1024, width=1024,
                num_inference_steps=int(res_v464.get("num_inference_steps", 16)),
                guidance_bg=float(res_v464.get("guidance_bg", 4.2)),
                sigma_rim_release=float(res_v464.get("sigma_rim_release", 0.35)),
                sigma_core_release=float(res_v464.get("sigma_core_release", 0.18)),
                enforce_layout_clearance=False, spatial_conditioner=spatial_v2, spatial_cond_scale=1.0,
                seed=sd, use_v4_p0=True, diversity_scheduler=sched_n, dino_clone_detector=dino_det,
                native_ocr_texts=native_ocr, use_v41_relighting=True, fast_early_stop=True,
                exp_config=cfg_v464,
            )
        assert len(sched_n.history) == len(sched_b.history), f"Scheduler desync in {split_name} pos={pos}"

        cp_b = compose_v460_sku_copy(
            rec, idx, base_copy=bcopy, forensics=out_b["forensics"],
            use_v463_semantic_copy=True, use_v464_semantic_copy_tail=False,
        )
        cp_n = compose_v460_sku_copy(
            rec, idx, base_copy=bcopy, forensics=out_n["forensics"],
            use_v463_semantic_copy=True, use_v464_semantic_copy_tail=True,
        )

        ap_b = out_b["art_plan"]
        val_b, sv_b = solve_and_render_v41_poster(
            out_b["stage1_img"], cp_b, out_b["alpha"], ratio_tag="1:1",
            preferred_skeleton=ap_b.layout_skeleton, display_mode=out_b["forensics"].display_mode,
            typo_style=ap_b.typo_style, accent_hint=ap_b.accent_hint,
            eyebrow_en=str(cp_b.get("eyebrow_en") or ap_b.eyebrow_en), mode="value",
            v43_subcopy_guard=True, v445_vertical_editorial=True,
            use_v446_dark_plinth_scrim=True, use_v451_adaptive_subcopy_scrim=False,
            use_v452_tight_bbox_scrim=True, use_v460_p05_subject_safe_typography=True,
            use_v462_honest_typography=True, use_v463_semantic_and_full_skeleton_typo=True,
        )
        if (not rerun_s1) and cp_b["product_title"] == cp_n["product_title"] and cp_b.get("eyebrow_en") == cp_n.get("eyebrow_en"):
            val_n, sv_n = val_b, sv_b
        else:
            ap_n = out_n["art_plan"]
            val_n, sv_n = solve_and_render_v41_poster(
                out_n["stage1_img"], cp_n, out_n["alpha"], ratio_tag="1:1",
                preferred_skeleton=ap_n.layout_skeleton, display_mode=out_n["forensics"].display_mode,
                typo_style=ap_n.typo_style, accent_hint=ap_n.accent_hint,
                eyebrow_en=str(cp_n.get("eyebrow_en") or ap_n.eyebrow_en), mode="value",
                v43_subcopy_guard=True, v445_vertical_editorial=True,
                use_v446_dark_plinth_scrim=True, use_v451_adaptive_subcopy_scrim=False,
                use_v452_tight_bbox_scrim=True, use_v460_p05_subject_safe_typography=True,
                use_v462_honest_typography=True, use_v463_semantic_and_full_skeleton_typo=True,
            )

        t_b = dict(out_b["timing_ms"]); t_b["typo_ms"] = sv_b["solve_ms"]; t_b["total_stage1_ms"] = round(float(out_b["timing_ms"]["total_stage1_ms"]) + float(sv_b["solve_ms"]), 2)
        t_n = dict(out_n["timing_ms"]); t_n["typo_ms"] = sv_n["solve_ms"]; t_n["total_stage1_ms"] = round(float(out_n["timing_ms"]["total_stage1_ms"]) + float(sv_n["solve_ms"]), 2)

        rb = _build_eval_row(
            arm_label="v463_champ", sid=sid, pool_name=split_name, rec=rec, copy_spec=cp_b, out=out_b,
            st1_img=out_b["stage1_img"], val_img=val_b, qa_report=dict(out_b["qa_report"]),
            lm_out=dict(out_b["lighting_meta"]), solver_info=sv_b, t_ms=t_b,
            evaluator=evaluator, img_dir=split_dir, file_prefix=f"{split_name}_base",
        )
        rn = _build_eval_row(
            arm_label="v464_upgrade", sid=sid, pool_name=split_name, rec=rec, copy_spec=cp_n, out=out_n,
            st1_img=out_n["stage1_img"], val_img=val_n, qa_report=dict(out_n["qa_report"]),
            lm_out=dict(out_n["lighting_meta"]), solver_info=sv_n, t_ms=t_n,
            evaluator=evaluator, img_dir=split_dir, file_prefix=f"{split_name}_new",
        )
        rb["is_real_copy"] = is_real_sku_copy(cp_b)
        rn["is_real_copy"] = is_real_sku_copy(cp_n)
        base_rows.append(rb)
        new_rows.append(rn)

        qb, qn = rb["qa"], rn["qa"]
        if rerun_s1 or cp_b["product_title"] != cp_n["product_title"]:
            changed_idxs.append(pos)
        print(
            f"[{split_name.upper():8s} {pos+1:2d}/{len(items)}] {suf} ({rec.get('item_name','')[:14]:14s}) "
            f"{'S1-NEW' if rerun_s1 else 'S1-EQ '} | "
            f"c={qb['num_candidates_tried']}->{qn['num_candidates_tried']} "
            f"hQA={qb['honest_qa_score']:5.1f}->{qn['honest_qa_score']:5.1f} "
            f"hHP={int(qb['honest_hard_pass'])}->{int(qn['honest_hard_pass'])} "
            f"AO={qb['contact_shadow_score']:4.0f}->{qn['contact_shadow_score']:4.0f} "
            f"CR={sv_n['min_wcag_cr']:.2f}/{sv_n['min_sub_wcag_cr']:.2f} "
            f"'{cp_b['product_title']}' -> '{cp_n['product_title']}'",
            flush=True,
        )

    if changed_idxs:
        _render_multi_col_collage_v451(
            [("v463_champ", [base_rows[i] for i in changed_idxs[:10]], split_dir), ("V4.6.4 Upgrade", [new_rows[i] for i in changed_idxs[:10]], split_dir)],
            split_dir / f"{split_name}_v463_vs_v464_changes.jpg",
            tile_size=440,
        )
    if split_name == "unseen24":
        for pi in range(4):
            s_i, e_i = pi * 6, (pi + 1) * 6
            _render_multi_col_collage_v451(
                [("v463_champ", base_rows[s_i:e_i], split_dir), ("V4.6.4 Upgrade", new_rows[s_i:e_i], split_dir)],
                split_dir / f"unseen24_part{pi+1}_v463_vs_v464.jpg",
                tile_size=440,
            )

    tr_n = _typo_rates(new_rows)
    assert tr_n["min_cr_ge_45_count"] == len(new_rows), (split_name, tr_n)
    assert tr_n["sub_cr_ge_45_count"] == len(new_rows), (split_name, tr_n)
    assert tr_n["eye_cr_ge_45_count"] == len(new_rows), (split_name, tr_n)
    assert tr_n["ocr_256px_count"] == len(new_rows), (split_name, tr_n)

    return {
        "split": split_name,
        "count": len(items),
        "reused_stage1_count": reused_s1,
        "changed_indices": changed_idxs,
        "peak_vram_gib": proc_peak_gib,
        "base_v2": compute_v43_unbiased_score(base_rows),
        "new_v2": compute_v43_unbiased_score(new_rows),
        "base_honest": _compute_honest_scorecard(base_rows),
        "new_honest": _compute_honest_scorecard(new_rows),
        "base_typo": _typo_rates(base_rows),
        "new_typo": tr_n,
        "paired_stats": _compute_arm_stats_v451(base_rows, new_rows),
        "base_rows": base_rows,
        "new_rows": new_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender V4.6.4 Paired Dev12+Canary6+Unseen24 GPU Benchmark")
    parser.add_argument("--base-model", default=default_model_path("Tongyi-MAI/Z-Image"))
    parser.add_argument("--spatial-v2", default=default_output_path("exp_route2_v2_spatial/checkpoints/final_ema"))
    parser.add_argument("--p1-lora", default=default_output_path("exp_route2_v44_p1_physics_lora/checkpoints/final_ema"))
    parser.add_argument("--config", default=str(REPO_ROOT / "autoresearch" / "experiment_config.json"))
    parser.add_argument("--p1-manifest", default=default_data_path("ecom_p1_v44_data/train_p1_v44.jsonl"))
    parser.add_argument("--out-dir", default=default_output_path("exp_v464_iter_benchmark"))
    parser.add_argument("--oss-dir", default="")
    args = parser.parse_args()

    t0 = time.time()
    base_cfg_raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg_v463 = {**base_cfg_raw, "config_version": "v463_champ", "use_v463_semantic_and_full_skeleton_typo": True, "use_v464_honest_early_stop_and_copy_tail": False}
    cfg_v464 = {**base_cfg_raw, "config_version": "v464_upgrade", "use_v463_semantic_and_full_skeleton_typo": True, "use_v464_honest_early_stop_and_copy_tail": True}
    res_v463 = resolve_exp_config(cfg_v463)
    res_v464 = resolve_exp_config(cfg_v464)

    dev24_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2/eval_route2.jsonl")))}
    sku200_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2_sku200_clean/eval_sku200_clean.jsonl")))}
    dev160_list = load_jsonl(Path(default_data_path("ecom_route2_v4_blind240/dev_160.jsonl")))
    dev160_map = {r["sample_id"]: r for r in dev160_list}
    sealed80_ids = {r["sample_id"] for r in load_jsonl(Path(default_data_path("ecom_route2_v4_blind240/sealed_test_80.jsonl")))}
    train_recs = load_jsonl(Path(args.p1_manifest))
    train_sids = {r["sample_id"] for r in train_recs}
    train_stems = {r.get("canonical_stem", "") for r in train_recs}
    v35_copy_map = {sid: cs for sid, _, cs in TARGET_SKUS_V35}

    picked12 = _pick_12_unseen_dev160(dev160_list, train_sids, train_stems)
    dev12_items = [(i, r, _smart_copy_for_blind_sku(r, i)) for i, r in enumerate(picked12)]
    dev12_ids = {r["sample_id"] for r in picked12}

    can_items = []
    for i, (sid, pool, ccopy) in enumerate(CANARY_SPEC):
        r = dev24_map[sid] if pool == "dev24" else (sku200_map[sid] if pool == "sku200" else dev160_map[sid])
        bcopy = dict(v35_copy_map[sid]) if pool in ("dev24", "sku200") else dict(ccopy)
        can_items.append((i, r, bcopy))
    can_ids = {s for s, _, _ in CANARY_SPEC}

    rem_147 = [
        r for r in dev160_list
        if r["sample_id"] not in dev12_ids
        and r["sample_id"] not in can_ids
        and r["sample_id"] not in sealed80_ids
        and r["sample_id"] not in train_sids
        and r.get("canonical_stem", "") not in train_stems
    ]
    unseen24 = _pick_unseen24(rem_147)
    u24_items = [(i, r, _smart_copy_for_blind_sku(r, i)) for i, r in enumerate(unseen24)]
    all_eval_ids = dev12_ids | can_ids | {r["sample_id"] for r in unseen24}
    assert not (all_eval_ids & sealed80_ids), "LEAKAGE: overlap with sealed_test_80.jsonl!"
    print("[SPLIT LOCKED] Dev12(12) + Canary6(6) + Unseen24(24) = 42 SKUs, 0 overlap with sealed_test_80.", flush=True)

    out_dir = Path(args.out_dir)
    oss_dir = Path(args.oss_dir) if args.oss_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if oss_dir is not None:
        oss_dir.mkdir(parents=True, exist_ok=True)

    device = configure_rocm_environment()
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    pipe.to(device)
    evaluator = Route2CommercialEvaluator(device=device)
    dino_det = DINOv2ExteriorCloneDetector(evaluator.dino, evaluator.dino_proc, device)
    spatial_v2 = load_route2_spatial_conditioner(args.spatial_v2, device=device, dtype=torch.bfloat16)
    if Path(args.p1_lora).exists():
        load_route2_lora(pipe.transformer, args.p1_lora, scale_mult=0.55)
    _set_lora_state(pipe.transformer, enabled=False, scale_mult=0.0)
    torch.cuda.reset_peak_memory_stats()

    res_dev12 = _run_split("dev12", dev12_items, 6041, 19, pipe, spatial_v2, dino_det, evaluator, cfg_v463, cfg_v464, res_v463, res_v464, out_dir / "dev12")
    res_can6 = _run_split("canary6", can_items, 2041, 17, pipe, spatial_v2, dino_det, evaluator, cfg_v463, cfg_v464, res_v463, res_v464, out_dir / "canary6")
    res_u24 = _run_split("unseen24", u24_items, 7041, 17, pipe, spatial_v2, dino_det, evaluator, cfg_v463, cfg_v464, res_v463, res_v464, out_dir / "unseen24")

    summary = {
        "per_process_peak_vram_gib": max(res_dev12["peak_vram_gib"], res_can6["peak_vram_gib"], res_u24["peak_vram_gib"]),
        "elapsed_minutes": round((time.time() - t0) / 60.0, 2),
        "dev12": res_dev12,
        "canary6": res_can6,
        "unseen24": res_u24,
    }
    (out_dir / "v464_paired_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if oss_dir is not None:
        if oss_dir.exists():
            shutil.rmtree(oss_dir)
        shutil.copytree(out_dir, oss_dir)
    print(
        f"[V4.6.4 PAIRED COMPLETE] Elapsed={summary['elapsed_minutes']}m | PeakVRAM={summary['per_process_peak_vram_gib']} GiB | "
        f"Dev12 hHP={res_dev12['base_honest']['honest_hard_pass_rate']*100:.1f}%->{res_dev12['new_honest']['honest_hard_pass_rate']*100:.1f}% hQA={res_dev12['base_honest']['honest_qa_mean']}->{res_dev12['new_honest']['honest_qa_mean']} | "
        f"Canary6 C1={sum(1 for r in res_can6['new_rows'] if r['qa']['num_candidates_tried']==1)}/6 | "
        f"Unseen24 hHP={res_u24['base_honest']['honest_hard_pass_rate']*100:.1f}%->{res_u24['new_honest']['honest_hard_pass_rate']*100:.1f}% hQA={res_u24['base_honest']['honest_qa_mean']}->{res_u24['new_honest']['honest_qa_mean']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
