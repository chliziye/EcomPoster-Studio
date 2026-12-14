# EcomGenRender 整体技术方案与框架设计

> **项目定位**：一套同时服务于 **顶会级可控生成算法实验** 与 **电商主图/大促海报生产落地** 的生成式图像渲染框架。  
> **目标硬件**：AMD Instinct MI308X（单卡 192GB HBM3 / `gfx942` / ROCm 6.4，支持单卡开发与 8 卡多机扩展）。

---

## 1. 问题定义：把电商生图重构为“生成式渲染”

传统电商文生图/图编工具存在四大顽疾：
1. **商品漂移与变形**：换背景或调光影时，瓶身 Logo、轮廓比例、纹理细节被扩散模型重画走样；
2. **中文密集排版崩溃**：大标题偶尔能对，但遇到多行促销文案、价格标签、规格参数时笔画粘连、缺字错字；
3. **多参考串味（Attribute Leakage）**：同时塞入商品图、模特图、风格参考图时，元素互相污染或在背景里莫名重复长出商品；
4. **条件泄漏（Condition Overreach）**：传入粗草图/白模/字形框后，模型把草图的硬边缘、白底色块或黑底白字生硬照抄进画面，导致“贴图感”严重、光影不融合。

借鉴《Video Models as Generative Renderers》的 **Specification Ladder（规范阶梯）** 思想，本框架明确拆分上下游职责：

| 层级 | 负责模块 | 确定性产出（明确可控） | 留给模型的自由度（生成式补全） |
| :--- | :--- | :--- | :--- |
| **上游规范层** | `LayoutPlanner` + `ProxyBuilder` | 商品精确位置与 Mask、文字框坐标与精确字形草图（Glyph Canvas）、可选 3D 商品视角/灰模 | 无需手工建完整场景、无需打光与材质贴图 |
| **生成式渲染层** | `BackboneAdapter` + `EntityBinding` + `ConditionSchedule` | 严格服从商品几何与文字字形边界，按实体 ID 绑定对应参考图 | 逼真电商棚拍/生活化背景、自然接触阴影、环境反光、字体材质与艺术光效 |
| **质检闭环层** | `CompositeReward` / `EcomRenderPipeline` | 自动校验中文 OCR 准确率与商品 Mask 保真度 | 仅对不达标局部框自动触发局部重绘（Inpainting） |

---

## 2. MI308X（ROCm 6.4 / 192GB）硬件适配与工程策略

与 24GB 消费级 NVIDIA 显卡不同，**AMD Instinct MI308X（192GB HBM3）** 具备独特优势与生态约束，本框架针对性做了如下设计：

### 2.1 显存红利最大化（192GB HBM3）
- **全程原生 BF16，不做有损 4-bit 量化训练**：`Z-Image (6B)` + VLM/文本编码器 + VAE + 优化器状态在 BF16 下仅占约 45~65GB 显存，单张 MI308X 即可轻松支持 **高分辨率（1024×1024 / 1024×1536）+ 较大 Batch Size + 高 Rank LoRA（r=64/128）乃至全参微调**。
- **单卡同驻 GRPO Rollout 与可验证奖励模型**：Stage 3 RLVR 后训练时，Actor（6B）、Reference（共享底座仅切 LoRA）、OCR/DINO/LPIPS 奖励模型可全部常驻同一张 192GB HBM，无需频繁 CPU Offload，单卡即可稳定跑出 `group_size=8` 的 GRPO 采样。

### 2.2 ROCm 6.4 生态避坑规范
- **禁用 CUDA 专属二进制依赖**：不依赖 `bitsandbytes`、`xformers` 或 NVIDIA 专属 `flash-attn` wheel；统一采用 PyTorch 2.6+ 原生 `F.scaled_dot_product_attention`（底层自动走 ROCm FlashAttention / Mem-Efficient / Math 后端）。
- **通信与多卡扩展**：单卡直接运行；扩展至 8×MI308X 时通过 `torchrun` + `nccl` 后端（ROCm 下自动映射到 **RCCL**），支持 DDP 与 FSDP2。
- **存储分层策略**：
  - 项目仓库目录仅存放**代码、配置、小规模评测集与精选 Checkpoint**；
  - 大规模原始数据集与模型缓存统一通过环境变量 `HF_HOME` / `ECOM_MODEL_ROOT` / `ECOM_DATA_ROOT` / `ECOM_OUTPUT_ROOT` 指向本地高速 NVMe 存储或共享对象存储，并支持 `datasets` 流式分片读取。

---

## 3. 底座选型与统一适配层

框架在 `src/ecom_render/models/backbone_adapter.py` 中抽象统一接口，支持多底座横向消融：

1. **主力实验与落地底座：`Z-Image`（6B, S3-DiT, Apache 2.0）**
   - 单流 DiT 结构天然契合 In-Context Token 拼接（文本 + 草图 + 多参考图 + 目标图）；
   - Apache 2.0 协议彻底扫清电商商业工具化部署的版权障碍；
   - 具备 Turbo（8 步）与 Base 双版本，便于研究“少步蒸馏下如何保住商品保真与中文排版”。
2. **对比 Baseline 1：`FLUX.2 [klein]`（4B / 9B）**
   - 用于对比小体量写实商业模型在多参考商品渲染与品牌色值（Hex）上的表现。
3. **对比 Baseline 2：`Qwen-Image-2.1`（7B）**
   - 用于对比原生图编一体底座在中文密集排版及“编辑防漂移”任务上的差距。

---

## 4. 数据集体系与结构草图编译流水线

### 4.1 开源数据集组合策略

| 阶段 | 数据源 | 采样策略与量级 | 核心作用 |
| :--- | :--- | :--- | :--- |
| **Stage 1：接口与绑定对齐** | `Yuanshi/Subjects200K` + `bytedance-research/UNO-1M` + `stzhao/AnyWord-3M`（中文子集） | 精选高分 **50K ~ 100K** 样本（对齐精度优先于数量） | 教会模型理解“商品参考 + 空间 Mask + 字形草图”三类条件契约 |
| **Stage 2：电商垂类精调** | `cyberagent/crello` + `PKU-PosterLayout` + `AnyWord-3M` 电商/海报过滤子集 + ABO 3D 商品合成对 | **15K ~ 30K** 高美学、严对齐商业海报与换背景对 | 拉高商业棚拍光影、商品接触阴影与多行中文促销排版美学 |
| **Stage 3：GRPO 可验证后训练** | **无需人工精修目标图**，仅需 2K~5K 真实商品白底图 + 真实促销文案/版式 Prompt | 2K ~ 5K 组条件输入 | 通过自动 OCR 与商品 Mask 保真奖励，大幅提高一次出图通过率 |

### 4.2 上游结构草图编译器（`src/ecom_render/data/proxy_builder.py`）
每条样本在进入模型前，由 `ProxyBuilder` 统一编译为标准化条件张量：
1. **Placement Canvas（放置结构图）**：把商品/主体放到目标框内，生成二值 `product_mask` 与边缘/轮廓结构图；
2. **Glyph Canvas（中文排版字形图）**：根据版式 JSON 中的 `text_boxes`，用标准中文字体（思源黑体/宋体等）在精确坐标框内渲染清晰字形图与 `text_mask`；
3. **反泄漏数据增广（Anti-Leakage Augmentation）**：
   - 对字形草图：随机改变草图前景/背景灰度对比度、轻微描边抖动，防止模型把“纯黑字/白底块”生硬贴图，而是学会按场景自动匹配金属字/立体字/发光字材质；
   - 对商品参考图：随机缩放、去背加纯色/灰噪背景、小幅亮度扰动，训练模型适应真实用户上传的粗糙白底图，并只保留核心商品外观而非参考图背景。

---

## 5. 核心算法设计（三大创新点）

### 5.1 创新点一：软/硬实体空间注意力掩码（`entity_binding.py`）
将条件与目标统一编码为序列 Token 后，构造块状空间注意力偏置矩阵 $M \in \mathbb{R}^{L_q \times L_k}$：
- 对于目标画布上的空间位置 $p$：
  - 若 $p \in \Omega_{\text{product}}$（商品区域）：允许高权重关注对应 `product_ref` Token，屏蔽其他无关实体参考；
  - 若 $p \in \Omega_{\text{text}_j}$（第 $j$ 个文字框）：绑定对应的 `glyph` 区域特征与文本语义 Token；
  - 若 $p \in \Omega_{\text{bg}}$（背景区域）：对 `product_ref` 施加负偏置 $-\beta$（硬掩码 $\beta=\infty$，软掩码 $\beta \in [2.0, 6.0]$ 并对商品边缘膨胀带做高斯过渡），既**杜绝背景乱长重复商品**，又允许商品边缘与环境自然产生**反射光和投影**。

### 5.2 创新点二：分阶段去噪调度 + 商品区像素锁定损失（`schedule.py` & `losses.py`）
1. **分阶段条件强度调度（Denoising-Time Schedule）**：
   - 设 Flow Matching 时间步 $t \in [0, 1]$（$t=1$ 纯噪声，$t=0$ 清晰图）：
   - **粗结构草图/字形轮廓**：在高噪段（$t \in [t_{\text{cut}}, 1.0]$，默认 $t_{\text{cut}}=0.35$）全权重注入；低噪精修段（$t < t_{\text{cut}}$）线性衰减或关闭，释放先验去补全真实字体质感、玻璃折射、水滴和边缘融合。
   - **商品参考图**：全程保持有效权重，确保高频 Logo 纹理在低噪步依然锐利。
2. **复合保真训练损失（`CompositeRenderLoss`）**：
   $$\mathcal{L} = \mathcal{L}_{\text{FM}} + \lambda_{\text{prod}} \cdot \mathcal{L}_{\text{FM}}^{\text{prod\_mask}} + \lambda_{\text{text}} \cdot \mathcal{L}_{\text{FM}}^{\text{text\_mask}} + \lambda_{\text{edge}} \cdot \mathcal{L}_{\text{Sobel}}^{\text{prod}}$$
   - 对商品区域与文字框区域提升去噪加权，并引入一步预测洁净图 $\hat{x}_0$ 在商品 Mask 内的 Sobel 高频结构一致性约束，有效抑制编辑漂移与 Logo 模糊。

### 5.3 创新点三：面向电商交付的 GRPO 可验证奖励后训练（`grpo_trainer.py` & `rewards/`）
对每个条件输入采样一组 $G$ 张图 $\{Y_1, \dots, Y_G\}$，计算零人工标注的可验证复合奖励：
$$R(Y_i) = w_{\text{ocr}} R_{\text{OCR}}(Y_i) + w_{\text{prod}} R_{\text{Product}}(Y_i) + w_{\text{layout}} R_{\text{Layout}}(Y_i) - w_{\text{leak}} R_{\text{Leak}}(Y_i)$$
- $R_{\text{OCR}}$：对每个指定文字框裁剪后跑 OCR，计算 $1 - \text{NormalizedEditDistance}$；
- $R_{\text{Product}}$：在商品 `product_mask` 内计算与原商品图的 `SSIM` + `DINOv2` 特征相似度 + 边缘对齐度；
- $R_{\text{Layout}}$：检测生成图文字与商品位置是否越界、重叠；
- $R_{\text{Leak}}$：检测字形草图底色或白模灰底是否生硬残留在输出中（惩罚贴图感）。
组内归一化优势 $A_i = \frac{R_i - \mu_R}{\sigma_R + \epsilon}$，按 clipped surrogate + KL 正则更新 LoRA 参数。

---

## 6. 业务落地推理闭环（`inference/pipeline.py`）

面向真实电商生产环境（主图换场景、大促海报批量生成），采用 **“规划 → 渲染 → 自动质检 → 局部自愈”** 4 步闭环：
1. **版式规划（`LayoutPlanner`）**：接收商品白底图 + 促销标题/副标题/利益点，按电商构图规则（或 MLLM）输出标准 `LayoutSpec`（主图占比、黄金分割文字框、留白防遮挡）；
2. **结构草图编译（`ProxyBuilder`）**：毫秒级生成 `Placement Canvas` + `Glyph Canvas` + `Entity Masks`；
3. **生成式渲染**：调用微调后的 `Z-Image` 渲染器生成高质感成品；
4. **自动质检与局部自愈（Self-Healing Inpaint）**：
   - 自动检查：所有文字框 OCR 字符匹配度是否 $\ge 0.95$？商品 Mask 内 SSIM/DINO 是否达标？
   - 若某一行促销字错了一个字，**只针对该 `text_box` 区域做局部重绘（最多重试 2 次）**，而不重画整张图，显著降低业务抽卡耗时与算力成本。

---

## 7. 迭代路线图（4 周落地节奏）

- **Week 1（工程与数据基建）**：在 MI308X 上跑通 `Z-Image` 底座加载、数据流式管线、`ProxyBuilder` 与冒烟评测基线（Zero-Shot Baseline）。
- **Week 2（Stage 1 + 核心消融 Exp 1~3）**：接入 `EntityMaskedAttention` 与 `ConditionSchedule`，在精选 30K~50K 数据上跑通 LoRA 训练，出齐掩码绑定与反泄漏消融曲线。
- **Week 3（Stage 2 电商精调 + 业务闭环）**：在商业海报 + ABO/实拍商品数据上精调，接通 `LayoutPlanner` + OCR 自动质检自愈管线，产出可视化 Demo。
- **Week 4（Stage 3 GRPO + 评测报告）**：基于可验证奖励跑 GRPO 后训练，在 `EcomRenderBench` 上汇总 4 维指标与反事实泄漏报告，完成论文/技术文档初稿与 API 服务化封装。
