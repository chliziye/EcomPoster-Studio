# EcomGenRender-AutoResearch Charter (`program.md`)

Inspired by `karpathy/autoresearch` and upgraded for **multimodal commercial photography generation**: every hypothesis cycle pairs a deterministic GPU Hard-Canary evaluation (`autoresearch/eval_harness.py`) with a **4-Model Multimodal Visual Research Council** (`GPT gpt-6-astra` + Qoder `Qwen4-Max` + Qoder `GLM-5.4` + Qoder `DeepSeek-V4-Pro`) that directly inspects rendered `3×2` visual collages alongside quantitative metrics before proposing the next code/config intervention.

---

## 1. File Ownership Boundaries (Immutable vs. Editable)

### 🔒 LOCKED / IMMUTABLE (Do NOT modify during iterations)
- `autoresearch/eval_harness.py` — Fixed 6-SKU Hard Canary, leakage guard against `sealed_test_80.jsonl`, Hard Commercial Redlines, Pareto `research_score` formula, and `3×2` visual collage renderer.

### ✏️ EDITABLE RESEARCH SURFACE
- `autoresearch/experiment_config.json` — Tunable diffusion schedule, candidate early-stop, relighting strength, halo/feathering, and negative-prompt/QA knobs.
- `src/ecom_render/inference/route2_engine.py`
- `src/ecom_render/inference/relighting_v41.py`
- `src/ecom_render/inference/qa_gates.py`
- `src/ecom_render/inference/fact_contract.py`
- `src/ecom_render/inference/scene_diversity.py`
- `src/ecom_render/inference/editorial_finish.py`
- `src/ecom_render/inference/layout_solver_v41.py`
- `src/ecom_render/inference/alpha_decontam.py`

---

## 2. Fixed 6-SKU Hard Canary (Zero Leakage into `sealed_test_80.jsonl`)

1. **`sku200_pq_subj200k_06371`** (`fresh_macro` — 智利JJJ级鲜采车厘子): quantity drift, tight-seam 3rd cherry clone stress test.
2. **`sku200_pq_subj200k_04497`** (`worn_full_body` — 法式真丝缎面吊带裙): hair halo decontamination, ghost silhouette prevention, linear diffuse relighting on model.
3. **`r2_subj_subj200k_00348`** (`furniture` / reflective chrome — 包豪斯镀铬悬臂皮椅): `studio_compatible_only` tonal L* separation & candidate early-stop.
4. **`r2_turbo_turbo_drink_00136`** (`beverage_glass` / `transparent_liquid` — 鲜榨青柠冷萃气泡果茶): citrus garnish exemption & transparent glass fidelity.
5. **`r2_turbo_turbo_skincare_00451`** (`skincare` / masthead — 山茶花植萃修护精华液): non-food prop hygiene & masthead composition.
6. **`sku200_pq_subj200k_05272`** (**Unseen Open-Category `dev_160.jsonl` SKU** — `Vox AC30 Guitar Amplifier` / VOX AC30 经典电子管吉他音箱): out-of-showcase generalization check (strictly excluded from `sealed_test_80.jsonl`).

---

## 3. Hard Commercial Redlines (Zero-Tolerance Gate)

An iteration **CANNOT** be `KEEP` unless **ALL 7** Hard Redlines pass (`hard_gates_all_pass == True`):
1. `qty_drift_count == 0`
2. `outer_frame_count == 0`
3. `ghost_silhouette_count == 0`
4. `relight_identity_pass_rate == 1.0` (intrinsic $\Delta E_{00}$ P95 $\le 1.25$, chroma $\Delta ab \le 1.05$, hue drift $\le 2.0^\circ$, edge SSIM $\ge 0.985$)
5. `ocr_256px_hit_rate == 1.0` (all prices readable on 256×256 mobile feed thumbnails)
6. `mean_dino >= 0.992`
7. `max_forbidden_overlap <= 0.005` ($\le 0.5\%$ key-text product overlap)

---

## 4. Pareto Research Objective (`research_score`)

Balances visual quality, lighting fusion, boundary seam smoothness, textured backdrops, and GPU speed:
$$\text{score} = 0.35\cdot\overline{\text{QA}} + 18\min\left(1.15,\frac{\overline{\Delta E_{\text{fusion}}}}{2.2}\right) + \text{SeamTerm} + \text{BgTerm} + 20\min\left(1.25,\frac{140 - \overline{T_{\text{sec}}}}{90}\right) - 40\cdot N_{\text{violations}}$$

---

## 5. Closed-Loop Iteration Protocol

1. **GPU Canary Eval (`eval_harness.py`)** → produces `iter_XXX_metrics.json` + `iter_XXX_collage.jpg` (`1536×1152`, `<600KB`).
2. **Visual Audit (`read_file` on collage)** → human/coordinator inspects every SKU pixel-by-pixel.
3. **4-Model Visual Research Council (`council.py`)** → parallel multimodal critique from `GPT (gpt-6-astra)`, `Qoder Qwen4-Max`, `Qoder GLM-5.4`, and `Qoder DeepSeek-V4-Pro`, reading both pixels and metrics + `results.tsv` history.
4. **Single High-Leverage Intervention** → implement converged config/code delta, `scp` + `py_compile` on remote GPU, run `iter_(XXX+1)`.
5. **Strict Keep / Discard Git Gate**:
   - `KEEP`: `hard_gates_all_pass == True` AND (`research_score > best_score` OR clear visual improvement with `research_score >= best_score - 0.5`) → `git commit` + update `best_state.json`.
   - `DISCARD`: revert editable files via `git checkout` + resync clean baseline to GPU → record failure/tradeoff in `results.tsv` so future Councils learn from it!
