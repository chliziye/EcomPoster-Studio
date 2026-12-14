"""EcomGenRender-AutoResearch 4-Model Multimodal Visual Research Council.

Convenes GPT (`gpt-6-astra` via `codex exec`) + Qoder Flagships (`Qwen4-Max`, `GLM-5.4`, `DeepSeek-V4-Pro`
via `run_qoder.sh --pure`) in parallel on every AutoResearch iteration, feeding the rendered 3x2 visual collage,
per-SKU metrics, historical `results.tsv`, and current `experiment_config.json` to synthesize the next
highest-leverage hypothesis.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import time
from typing import Any, Dict, List, Optional


QODER_RUNNER = Path(os.environ.get("QODER_RUNNER", "run_qoder.sh"))


def _format_sku_table(per_sku: List[Dict[str, Any]]) -> str:
    lines = [
        "| # | SKU ID | 商品 | 材质层 | 光位/模式 | QA分 | L*分离 | 塑料渐变 | DINO | deI(本体) | deF(融合) | 边缘seam变化 | 256pxOCR | 数量漂移 | 候选次数 | 耗时(s) | HardPass | 失败原因 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for idx, r in enumerate(per_sku, 1):
        rl = r["relight"]
        qa = r["qa"]
        reasons = ",".join(qa.get("hard_fail_reasons", [])) or "-"
        seam_str = f"{rl['rim_seam_before']:.2f}->{rl['rim_seam_after']:.2f}"
        lines.append(
            f"| {idx} | {r['sample_id']} | {r['product_title'][:12]} | {r['material_tier']} | "
            f"{r['lighting_id']} ({'compat' if r['is_studio_compat'] else 'editorial'}) | "
            f"{qa['qa_score']:.1f} | {qa['l_sep']:.1f} | {qa.get('is_plastic_gradient', False)} | {r['dino']:.4f} | "
            f"{rl['intrinsic_de00_p95']:.2f} | {rl['fusion_delta_e']:.2f} | {seam_str} | "
            f"{r['thumb256']['thumb256_price_hit']} | {qa['has_quantity_drift']} | "
            f"{qa['num_candidates_tried']} | {r['latency_s']:.1f} | {qa['hard_pass']} | {reasons} |"
        )
    return "\n".join(lines)


def _build_prompts(
    iter_id: str,
    metrics: Dict[str, Any],
    cfg: Dict[str, Any],
    results_tsv_text: str,
    prev_metrics: Optional[Dict[str, Any]],
    has_prev_collage: bool,
) -> tuple[str, str]:
    summary = metrics["summary"]
    per_sku = metrics["per_sku"]
    sku_table = _format_sku_table(per_sku)

    prev_block = ""
    if prev_metrics is not None:
        ps = prev_metrics["summary"]
        prev_block = (
            f"\n### 对比上一轮最优 (`{ps['iter_id']}`)\n"
            f"- `research_score`: {ps['research_score']} -> {summary['research_score']} (Δ={summary['research_score']-ps['research_score']:+.3f})\n"
            f"- `mean_latency_s`: {ps['mean_latency_s']}s -> {summary['mean_latency_s']}s (Δ={summary['mean_latency_s']-ps['mean_latency_s']:+.2f}s)\n"
            f"- `mean_qa_score`: {ps['mean_qa_score']} -> {summary['mean_qa_score']}\n"
            f"- `mean_fusion_de`: {ps['mean_fusion_de']} -> {summary['mean_fusion_de']}\n"
            f"- `mean_rim_seam_after`: {ps['mean_rim_seam_after']} -> {summary['mean_rim_seam_after']}\n"
        )

    attach_note = (
        "所附图片为本轮 6-SKU Canary 3×2 实测拼图（以及如有第二张则为上一轮对比拼图），"
        if has_prev_collage
        else "所附图片为本轮 `iter_id` 渲染出的 6-SKU Hard Canary 3×2 实测拼图（顺序对应表内 #1~#6），"
    )

    body = f"""## 角色与任务
你是 **EcomGenRender-AutoResearch**（商业电商生成引擎自动科研闭环）的核心视觉科研委员会成员。
请结合 **像素级视觉审美/物理缺陷观察** + **量化指标与耗时结构** + **历史实验账本 `results.tsv`**，诊断当前迭代 `{iter_id}` 的瓶颈，并为下一轮提出**唯一一个最高杠杆、低风险、可直接落地的改法**。

## 当前轮 `{iter_id}` 汇总指标与 Pareto 研究评分
- **`research_score`**: `{summary['research_score']}`（分解：`{json.dumps(summary['score_breakdown'], ensure_ascii=False)}`）
- **`hard_gates_all_pass`**: `{summary['hard_gates_all_pass']}` (`violations={summary['hard_violations']}`, `{json.dumps(summary['redlines'], ensure_ascii=False)}`)
- **核心均值**: `mean_qa={summary['mean_qa_score']}`, `mean_dino={summary['mean_dino']}`, `mean_fusion_de={summary['mean_fusion_de']}`, `mean_intrinsic_de00={summary['mean_intrinsic_de00']}`, `rim_seam={summary['mean_rim_seam_before']}->{summary['mean_rim_seam_after']}`, `non_plastic={summary['non_plastic_rate']}`, `mean_l_sep={summary['mean_l_sep']}`, `mean_cands={summary['mean_cands']}`, `mean_latency={summary['mean_latency_s']}s`
{prev_block}
## 逐 SKU 量化明细表（#1~#6 Canary，含 #6 严格未见开集 Vox AC30 吉他音箱）
{sku_table}

## 当前 `experiment_config.json`
```json
{json.dumps(cfg, ensure_ascii=False, indent=2)}
```

## 历史实验账本 `results.tsv`
```tsv
{results_tsv_text.strip()}
```

## 可调研究面说明
- `experiment_config.json`:
  - `num_inference_steps` (当前 {cfg.get('num_inference_steps')}, DiT 去噪占 1×1 耗时 ~90%，可选如 16/18/20)
  - `guidance_bg`, `sigma_rim_release`, `sigma_core_release`, `early_stop_qa_thresh`
  - `dup_seam_dilate_px` (外围克隆**检测器**在 `fact_contract.py` 中的掩码膨胀半径，当前 {cfg.get('dup_seam_dilate_px')}；仅调节检测灵敏度，不改变生成像素；抑制背景误生多余器皿/物体需改提示词、负向词或采样/条件参数)
  - `relax_tonal_lsep_for_compat_and_lowkey` (当前 {cfg.get('relax_tonal_lsep_for_compat_and_lowkey')}；对 `studio_compatible_only` / `obsidian_lowkey_mirror` 高级影调若 `l_sep>=5.0` 不判 `low_figure_ground_sep` 硬失败，避免 3 倍重跑)
  - `ban_fruit_props_for_nonfood` (当前 {cfg.get('ban_fruit_props_for_nonfood')}；对非生鲜/饮品类强禁桌面无关水果小摆件)
  - `extra_negative_prompt`
  - `relight_s_min`, `relight_s_max`, `relight_dir_gain`, `relight_global_gain`, `relight_bot_ao`, `relight_wb_strength`, `relight_feather_model`, `relight_feather_std`, `light_wrap_strong`, `light_wrap_std`
- 也可建议编辑 `src/ecom_render/inference/{{route2_engine,relighting_v41,qa_gates,fact_contract,scene_diversity,editorial_finish,layout_solver_v41}}.py` 中的具体轻量改动（禁止改动 `eval_harness.py`！）。
- 红线硬约束：`qty_drift==0`, `outer_frame==0`, `ghost==0`, `relight_identity_pass==1.0` (`intrinsic_de00<=1.25`, `hue<=2.0deg`), `256px_OCR==1.0`, `mean_dino>=0.992`, `max_forbidden_overlap<=0.005`。

## 输出要求（严格按以下 3 节精炼输出）
### 1. 逐 SKU 视觉像素级诊断
对 #1~#6 每个 tile（结合你在图中真实看到的背景质感、光影融合、边缘溢色/白边/贴纸感、杂物props、排版遮挡、商品清晰度）给出犀利视觉判断（Text-only 成员请明确标注基于量化遥测+美学推理，不臆造像素）。
### 2. 视觉 × 指标联合归因与第一瓶颈
指出当前 `research_score` 失分最多、或商业美学仍不够完美的前 2 个根本原因。
### 3. 下一轮唯一高杠杆可执行方案
只给 1 个最推荐在下一轮验证的方案（可组合 1~2 个强协同参数/代码点）：
- 给出精确的 `experiment_config.json` JSON diff（可直接合入）；
- 如需轻量修改 `.py` 模块，给出精确函数名与逻辑；
- 明确预期指标变化幅度（得分/耗时/视觉改善）与潜在回退风险。
"""

    multimodal_prompt = (
        "请直接用中文输出最终视觉与指标分析报告，不要调用任何工具、不要执行命令、不要读写文件。\n\n"
        + f"### 视觉附件说明\n{attach_note}请先仔细观察拼图里每一个 SKU 的真实画面细节，再结合下面数据作答。\n\n"
        + body
    )
    text_prompt = (
        "请直接用中文输出最终视觉架构与指标分析报告，不要调用任何工具、不要执行命令、不要读写文件。\n\n"
        + body
    )
    return multimodal_prompt, text_prompt


def _run_gpt(prompt_file: Path, collage: Path, out_md: Path, prev_collage: Optional[Path]) -> Dict[str, Any]:
    t0 = time.time()
    cmd = [
        "codex", "exec",
        "--skip-git-repo-check",
        "-m", "gpt-6-astra",
        "-s", "read-only",
        "-c", "model_reasoning_effort=medium",
        "-i", str(collage),
    ]
    if prev_collage is not None and prev_collage.exists():
        cmd.extend(["-i", str(prev_collage)])
    cmd.extend(["-o", str(out_md), "-"])
    try:
        proc = subprocess.run(
            cmd,
            input=prompt_file.read_text(encoding="utf-8"),
            text=True,
            capture_output=True,
            timeout=240,
        )
        txt = out_md.read_text(encoding="utf-8") if out_md.exists() else ""
        if not txt.strip():
            txt = proc.stdout or proc.stderr
            out_md.write_text(txt, encoding="utf-8")
        return {
            "model": "GPT (gpt-6-astra)",
            "key": "gpt6_astra",
            "ok": proc.returncode == 0 and len(txt.strip()) > 60,
            "elapsed_s": round(time.time() - t0, 1),
            "chars": len(txt),
            "out_file": str(out_md),
            "stderr_tail": (proc.stderr or "")[-240:],
        }
    except Exception as e:
        return {
            "model": "GPT (gpt-6-astra)",
            "key": "gpt6_astra",
            "ok": False,
            "elapsed_s": round(time.time() - t0, 1),
            "chars": 0,
            "out_file": str(out_md),
            "stderr_tail": repr(e),
        }


def _run_qoder(model_name: str, key: str, prompt_file: Path, out_md: Path, collage: Optional[Path] = None) -> Dict[str, Any]:
    t0 = time.time()
    cmd = ["bash", str(QODER_RUNNER), "--pure", "-m", model_name]
    if collage is not None and collage.exists():
        cmd.extend(["--attachment", str(collage)])
    try:
        proc = subprocess.run(
            cmd,
            input=prompt_file.read_text(encoding="utf-8"),
            text=True,
            capture_output=True,
            timeout=240,
        )
        txt = (proc.stdout or "").strip()
        if not txt and proc.stderr:
            txt = f"[STDERR]\n{proc.stderr.strip()}"
        out_md.write_text(txt, encoding="utf-8")
        return {
            "model": f"Qoder {model_name}",
            "key": key,
            "ok": proc.returncode == 0 and len(txt) > 60,
            "elapsed_s": round(time.time() - t0, 1),
            "chars": len(txt),
            "out_file": str(out_md),
            "stderr_tail": (proc.stderr or "")[-240:],
        }
    except Exception as e:
        return {
            "model": f"Qoder {model_name}",
            "key": key,
            "ok": False,
            "elapsed_s": round(time.time() - t0, 1),
            "chars": 0,
            "out_file": str(out_md),
            "stderr_tail": repr(e),
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender-AutoResearch 4-Model Visual Council")
    parser.add_argument("--iter-id", required=True)
    parser.add_argument("--collage", required=True)
    parser.add_argument("--metrics", required=True)
    parser.add_argument("--config", default="autoresearch/experiment_config.json")
    parser.add_argument("--results-tsv", default="autoresearch/results.tsv")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prev-collage", default="")
    parser.add_argument("--prev-metrics", default="")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    collage = Path(args.collage)
    prev_collage = Path(args.prev_collage) if args.prev_collage else None
    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    results_tsv = Path(args.results_tsv).read_text(encoding="utf-8") if Path(args.results_tsv).exists() else ""
    prev_metrics = json.loads(Path(args.prev_metrics).read_text(encoding="utf-8")) if (args.prev_metrics and Path(args.prev_metrics).exists()) else None

    mm_prompt, txt_prompt = _build_prompts(
        args.iter_id,
        metrics,
        cfg,
        results_tsv,
        prev_metrics,
        has_prev_collage=bool(prev_collage and prev_collage.exists()),
    )
    mm_file = out_dir / "prompt_multimodal.md"
    txt_file = out_dir / "prompt_text.md"
    mm_file.write_text(mm_prompt, encoding="utf-8")
    txt_file.write_text(txt_prompt, encoding="utf-8")

    tasks = {}
    with ThreadPoolExecutor(max_workers=4) as ex:
        f_gpt = ex.submit(_run_gpt, mm_file, collage, out_dir / "gpt6_astra.md", prev_collage)
        f_qwen = ex.submit(_run_qoder, "Qwen4-Max", "qwen4_max", mm_file, out_dir / "qwen4_max.md", collage)
        f_glm = ex.submit(_run_qoder, "GLM-5.4", "glm54", mm_file, out_dir / "glm54.md", collage)
        f_ds = ex.submit(_run_qoder, "DeepSeek-V4-Pro", "deepseek_v4_pro", txt_file, out_dir / "deepseek_v4_pro.md", None)
        for fut in as_completed([f_gpt, f_qwen, f_glm, f_ds]):
            res = fut.result()
            tasks[res["key"]] = res
            print(f"[COUNCIL {args.iter_id}] {res['model']:22s} ok={res['ok']} t={res['elapsed_s']}s chars={res['chars']}", flush=True)

    ordered = [tasks[k] for k in ("gpt6_astra", "qwen4_max", "glm54", "deepseek_v4_pro") if k in tasks]
    for item in ordered:
        p = Path(item["out_file"])
        item["text"] = p.read_text(encoding="utf-8") if p.exists() else ""

    summary_path = out_dir / "council_summary.json"
    summary_path.write_text(
        json.dumps({"iter_id": args.iter_id, "models": ordered}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[COUNCIL COMPLETE] saved -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
