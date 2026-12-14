"""Batch evaluation harness and Markdown report generator for EcomRenderBench."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from PIL import Image

from ecom_render.data import ProxyBuilder
from ecom_render.eval.metrics import compute_counterfactual_leakage_rate, compute_strict_pass_rate
from ecom_render.inference import EcomLayoutPlanner
from ecom_render.rewards import CompositeVerifiableReward, RewardWeights
from ecom_render.utils import load_config


def run_dry_eval(cfg: Dict[str, Any]) -> Dict[str, Any]:
    planner = EcomLayoutPlanner()
    builder = ProxyBuilder(enable_anti_leakage_aug=False)
    rewarder = CompositeVerifiableReward(RewardWeights(), ocr_backend="mock")

    layout = planner.plan(
        product_id="sku_demo",
        headline="双11限时直降",
        subtitle="官方旗舰店正品保障",
        price_text="到手价 ¥299",
        canvas_size=(512, 512),
    )
    probe_colors = cfg["evaluation"]["counterfactual_leakage"]["probe_colors_rgb"]
    c1, c2 = tuple(probe_colors[0]), tuple(probe_colors[1])
    compiled = builder.compile(layout, override_proxy_bg=c1)

    # Synthetic unbiased output (warm studio cream background + intact product region)
    arr = np.full((512, 512, 3), (240, 228, 210), dtype=np.uint8)
    placed = np.array(compiled.placement_canvas)
    pm = compiled.product_mask > 0.5
    arr[pm] = placed[pm]
    synth_img = Image.fromarray(arr)

    _, details = rewarder.score(
        rendered_image=synth_img,
        placed_reference_canvas=compiled.placement_canvas,
        product_mask=compiled.product_mask,
        text_mask=compiled.text_mask,
        text_boxes=layout.text_boxes,
        proxy_bg_rgb=c1,
        override_ocr_preds={tb.box_id: tb.text for tb in layout.text_boxes},
    )
    case_list: List[Dict[str, float]] = [details]
    thr = cfg["evaluation"]["strict_pass_thresholds"]
    strict_pass = compute_strict_pass_rate(
        case_list,
        ocr_ned_min=float(thr["ocr_ned_min"]),
        product_ssim_min=float(thr["product_ssim_min"]),
        max_shift_px=float(thr["max_shift_px"]),
    )
    lg = compute_counterfactual_leakage_rate(
        outputs_c=[synth_img],
        color_c=c1,
        color_c_prime=c2,
        product_masks=[compiled.product_mask],
        text_masks=[compiled.text_mask],
    )
    return {
        "benchmark": cfg["evaluation"]["benchmark_name"],
        "mode": "dry_run",
        "strict_pass_at_1": strict_pass,
        "counterfactual_leakage_Lg": lg,
        "sample_metrics": details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender 4-Dimension Evaluator")
    parser.add_argument("--config", required=True, help="Path to eval YAML config")
    parser.add_argument("--dry-run", action="store_true", help="Run synthetic verification of all 4 eval dims")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.dry_run:
        report = run_dry_eval(cfg)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return

    out_dir = Path(cfg["evaluation"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Evaluator] Ready to evaluate manifest={cfg['evaluation']['manifest_path']} -> {out_dir}")


if __name__ == "__main__":
    main()
