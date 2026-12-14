<div align="center">

# EcomPoster-Studio

### 面向商业级电商主图与营销海报的两阶段生成式渲染框架

<p>
  <img src="https://img.shields.io/badge/Baseline-V4.6.4%20Frozen-15803d?style=flat-square" alt="V4.6.4 Frozen"/>
  <img src="https://img.shields.io/badge/Honest%20Hard%20Pass-42%2F42%20(100%25)-22c55e?style=flat-square" alt="42/42 Honest HP"/>
  <img src="https://img.shields.io/badge/Missing%20AO-0%2F42-10b981?style=flat-square" alt="0 Missing AO"/>
  <img src="https://img.shields.io/badge/WCAG%20Contrast-%E2%89%A54.50%20(5%20Skeletons)-38bdf8?style=flat-square" alt="WCAG 4.5"/>
  <img src="https://img.shields.io/badge/Backbone-Z--Image%206B%20%2B%20Spatial%20V2-6366f1?style=flat-square" alt="Z-Image 6B"/>
  <img src="https://img.shields.io/badge/License-Apache--2.0-f59e0b?style=flat-square" alt="Apache-2.0"/>
</p>

<p>
  <a href="#商业海报精选画廊">精选画廊</a> &nbsp;·&nbsp;
  <a href="#两阶段端到端渲染管线">渲染管线</a> &nbsp;·&nbsp;
  <a href="#全-5-骨架诚实排版美学">排版系统</a> &nbsp;·&nbsp;
  <a href="#8-光位--6-建筑背景族多样性">场景多样性</a> &nbsp;·&nbsp;
  <a href="#基准评测与物理接地消融">基准评测</a> &nbsp;·&nbsp;
  <a href="#快速开始">快速开始</a>
</p>

<p>
  输入一张 <b>透明商品抠图（RGBA）</b> 与商品信息，自动生成 <b>主体零畸变、光影物理落地、中文矢量排版清晰达标</b> 的商业级电商海报。<br/>
  当前稳定生产基线：<code>v4.6.4-prod-baseline</code>（<code>iter_029</code> · 42/42 全通过 · 4 模型 4:0 KEEP）。
</p>

</div>

---

## 商业海报精选画廊

<p align="center">
  <img src="docs/assets/01_hero_gallery.jpg" alt="12-Category Commercial Poster Masterpiece Wall" width="100%" />
  <br/>
  <sub>跨 12 大电商品类的 V4.6.4 端到端直出成品：覆盖透明玻璃、反光金属、镀铬镂空家具、美妆护肤、东方茶礼、精品咖啡、生鲜微距与服饰幽灵人台。</sub>
</p>

---

## 两阶段端到端渲染管线

<p align="center">
  <img src="docs/assets/02_pipeline_stages.jpg" alt="Two-Stage Pipeline: Cutout to Scene to Poster" width="88%" />
  <br/>
  <sub>左：输入透明 RGBA 商品抠图 &nbsp;|&nbsp; 中：Stage-1 无字纯净商业实景（像素级主体锁定 + 物理重光照/接地阴影） &nbsp;|&nbsp; 右：Stage-2 全 5 骨架矢量排版成品。</sub>
</p>

| 阶段 | 核心模块 | 解决的关键痛点 |
| :--- | :--- | :--- |
| **前置取证与路由** | `cutout_forensics.py` · `fact_contract.py` · `scene_diversity.py` | 确定性识别摆放形态、固有光向与材质分层；词边界消歧杜绝品类误匹配；8 光位 × 6 背景族批内去重。 |
| **Stage-1 场景生成** | `route2_engine.py` · `alpha_decontam.py` · `relighting_v41.py` · `editorial_finish.py` | Alpha 发丝净边 + Spatial V2 物理语义注入 + Z-Image 6B 16 步流匹配；受限漫反射重光照、微缝接触 AO 与 DINOv2 防克隆。 |
| **诚实质检与早停** | `qa_gates.py` · `route2_engine.py` | 硬红线拦截白边相框/人影/商品克隆；`honest_hard_pass & hQA ≥ 65` 联合早停与自适应重抽，兼顾速度与长尾下限。 |
| **Stage-2 矢量排版** | `copy_composer_v46.py` · `layout_solver_v41.py` · `editorial_typography_v38.py` | 自动避让商品掩码与顶部障碍物；全 5 骨架双极性光学渐变护底，实测主/副标题与眉题全部 **WCAG ≥ 4.50**。 |

---

## 全 5 骨架诚实排版美学

<p align="center">
  <img src="docs/assets/03_five_skeletons_typography.jpg" alt="Full 5-Skeleton Commercial Layout System" width="100%" />
  <br/>
  <sub>全 5 套商业版式骨架（Masthead · Footer Band · Asymmetric · Swiss Grid · Oriental Vertical），全部自动匹配品类气质与商品占比。</sub>
</p>

<p align="center">
  <img src="docs/assets/05_typography_wcag_upgrade.jpg" alt="Stage-2 Honest WCAG Contrast Protection" width="100%" />
  <br/>
  <sub><b>无廉价色块贴片、纯光学渐变护底</b>：在高亮纯白、强纹理混凝土与明暗交界背景的强压测试中，双极性自适应护底将 Swiss / Oriental 对比度从 1.43~4.24 全部稳定拉升至 ≥ 5.01。</sub>
</p>

---

## 8 光位 × 6 建筑背景族多样性

<p align="center">
  <img src="docs/assets/04_lighting_backdrop_diversity.jpg" alt="6 Architectural Backdrop Families" width="96%" />
  <br/>
  <sub>告别“千图一面”塑料棚拍：暖洞石灰泥、清水混凝土、宋式青瓷亚麻、美术馆柔光棚、胡桃玄武岩暗调、北欧高调水磨石 6 大建筑材质家族按批次自动轮换，并为金属/透明材质自动匹配兼容光场。</sub>
</p>

---

## 基准评测与物理接地消融

42-SKU 零噪声配对实测（`Dev12 + Canary6 + Unseen-24`，`0` 重叠 `sealed_test_80.jsonl`，峰值显存 `23.31 GiB`，4 模型 `GPT-6-Astra / Qwen4-Max / GLM-5.4 / DeepSeek-V4-Pro` **4:0 一致 KEEP**）：

| 分集 | N | Honest Hard Pass | missing_ao | Honest QA (P10) | minCR / subCR / eyeCR ≥ 4.5 | 256px OCR |
|---|---:|---:|---:|---:|---:|---:|
| **Dev12** | 12 | **100.0% (12/12)** | **0** | **85.01** (75.88) | **12/12** | **100%** |
| **Canary6** (`6/6 C=1`) | 6 | **100.0% (6/6)** | **0** | **80.92** (75.92) | **6/6** | **100%** |
| **Unseen-24** | 24 | **100.0% (24/24)** | **0** | **81.17** (67.64) | **24/24** | **100%** |
| **合计** | **42** | **100.0% (42/42)** | **0** | — | **42/42 (100%)** | **100%** |

- 离线 147 篇未见语料语义审计：`bug_errors = 0`，泛化兜底文案从 `81/147` 压降至 **`7/147`**（其余 140 类精准匹配品类语义与英文眉题）。

<p align="center">
  <img src="docs/assets/06_ablation_physics_grounding.jpg" alt="V4.6.4 Physics Grounding and Honest Early-Stop Ablation" width="100%" />
  <br/>
  <sub>V4.6.4 零噪声配对消融：透明玻璃分离度跃升（hQA +43.7）、金属耳机接地投影（AO 52→90）、缺影悬浮抢救（AO 0→25）与汽车实景地坪落地（AO 26→52）。</sub>
</p>

---

## 快速开始

### 1. 安装依赖与准备字体

```bash
git clone https://github.com/chliziye/EcomPoster-Studio.git
cd EcomPoster-Studio

# 安装基础包（含完整训练与评测依赖；请先按硬件环境安装 PyTorch ROCm 或 CUDA 版本）
pip install -e ".[train,rewards]"
# AMD MI308X / ROCm 环境亦可直接使用：
# pip install -r requirements-rocm.txt
```

> **中文字体准备（Stage-2 商业排版必需）**：仓库不包含第三方字体二进制文件。请将开源思源字体（SIL OFL 协议，如 `SourceHanSerifSC-Heavy.otf`、`SourceHanSerifSC-SemiBold.otf`、`SourceHanSerifSC-ExtraLight.otf`、`SourceHanSansSC-Bold.otf`）放入 `assets/fonts/`，或通过 `ECOM_FONTS_DIR` 指定本地字体目录。缺失中文字体时 Linux 环境会退化为 Pillow 默认英文点阵字体。

### 2. 运行测试与生产推理

```bash
PY=python3

# 1. 秒级运行 V4.6.4 生产基线单元测试（无需下载大模型权重）
PYTHONPATH=src:. $PY tests/test_v464_baseline.py

# 2. 运行底层框架冒烟测试
PYTHONPATH=src:. $PY tests/test_framework_smoke.py

# 可选：通过环境变量指定本地模型、数据、输出与字体目录（默认相对路径 ./models、./data、./outputs、assets/fonts）
export ECOM_MODEL_ROOT=/path/to/models
export ECOM_DATA_ROOT=/path/to/data
export ECOM_OUTPUT_ROOT=/path/to/outputs
export ECOM_FONTS_DIR=assets/fonts

# 3. 生产单图推理（自动加载冻结的 autoresearch/experiment_config.json；支持 --ratio 1:1 / 3:4 / 9:16）
PYTHONPATH=src:. $PY scripts/infer_v464_production.py \
  --rgba /path/to/product_cutout.png \
  --item-name "skincare serum" \
  --title "高定植萃修护护肤精华" \
  --price "¥298" \
  --base-model /path/to/Tongyi-MAI/Z-Image \
  --spatial-v2 /path/to/spatial_v2_final_ema \
  --out-dir outputs/prod_infer_demo

# 4. 生产批量 JSONL 推理
PYTHONPATH=src:. $PY scripts/infer_v464_production.py \
  --manifest /path/to/products.jsonl \
  --base-model /path/to/Tongyi-MAI/Z-Image \
  --spatial-v2 /path/to/spatial_v2_final_ema \
  --out-dir outputs/prod_infer_batch
```

<details>
<summary><b>展开查看完整仓库目录结构</b></summary>

```text
EcomPoster-Studio/
├── README.md                              # 项目总览、实拍画廊与快速开始
├── LICENSE                                # Apache License 2.0 开源协议
├── autoresearch/                          # 自动研究闭环（严禁修改 eval_harness.py）
│   ├── experiment_config.json             # 冻结 V4.6.4 生产配置（v46_production + 6 开关）
│   ├── eval_harness.py                    # 不可变官方评测基准
│   ├── results.tsv                        # iter_000 ~ iter_029 完整实验台账
│   ├── council.py                         # 多模型联合评审脚本（可选，需本地配置外部评审 CLI）
│   └── program.md                         # 自动研究协议
├── docs/
│   ├── assets/                            # 6 张高清 GitHub 展示图（总计 1.70 MB）
│   ├── DESIGN.md                          # 架构设计、数据配方与优化方案
│   └── EXPERIMENTS.md                     # 消融实验与评测协议
├── src/ecom_render/
│   ├── inference/                         # V4.6.4 核心推理管线（Stage-1 + Stage-2）
│   ├── models/                            # Z-Image / Spatial V2 / LoRA 模型封装
│   ├── eval/                              # 商业视觉评测、公共评测工具与 DINOv2 / LPIPS / OCR 指标
│   ├── data/                              # 数据 Schema、抠图与 OCR 提取
│   ├── rewards/ & training/               # 训练损失、SFT 与 GRPO 组件
│   └── utils/                             # ROCm / CUDA 环境初始化与可移植路径配置（paths.py）
├── scripts/                               # 8 个核心生产推理、训练、构建与验证脚本
│   ├── infer_v464_production.py           # V4.6.4 生产单图 / 批量推理入口
│   ├── audit_v464_controls.py             # 离线回归与 147 语料审计
│   ├── eval_v464_paired_benchmark.py      # 42-SKU 零噪声配对 GPU 验收脚本
│   ├── train_route2_spatial_branch.py     # Spatial V2 物理条件分支训练
│   ├── train_v44_p1_physics_lora.py       # P1 材质/物理 LoRA 训练
│   ├── build_route2_product_dataset.py    # Route 2 商业商品抠图数据集构建
│   ├── build_v4_blind_benchmark.py        # 240-SKU 开放盲测集构建
│   └── env_check_mi308x.sh                # ROCm / GPU 硬件环境自检
├── tests/
│   ├── test_v464_baseline.py              # V4.6.4 生产基线 CPU 秒级单元测试
│   └── test_framework_smoke.py            # 框架底层模块冒烟测试
└── configs/                               # YAML 训练与评测配置
```

</details>

> 如需开启新版本算法实验，请从冻结标签 `v4.6.4-prod-baseline` 切新分支，并严禁修改 `autoresearch/eval_harness.py` 或重复刷测 `sealed_test_80.jsonl`。
