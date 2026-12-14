# EcomGenRender 算法实验设计与评测协议

本文档定义 EcomGenRender 的标准化算法实验矩阵与量化评测体系，直接对标《Video Models as Generative Renderers》(arXiv:2612.02428) 第 8 章提出的 **分因子遵守度（Per-Factor Adherence）** 与 **反事实泄漏率（Counterfactual Leakage Rate, $L_g$）** 评测规范。

---

## 1. 四组核心消融与对比实验

所有实验固定同一套 500 样本离线验证集 `EcomRenderBench-500`（包含：200 张商品换背景、200 张多行中文促销海报、100 张多主体商品+配饰组合图），固定随机种子与分辨率（`1024x1024`）。

### Exp 1：跨底座主对比实验（验证框架通用性）
- **对比对象**：
  1. `Z-Image (Base / Turbo)` 零样本原生推理
  2. `FLUX.2 [klein]` 零样本原生推理
  3. `Qwen-Image-2.1` 零样本原生推理
  4. **EcomGenRender (ours, on Z-Image 6B)**
  5. **EcomGenRender (ours, on FLUX.2 Klein)**（可选跨底座验证）
- **预期结论**：在同等甚至更小参数量下，我们的框架在商品零漂移（Product SSIM/LPIPS）与密集中文 OCR 准确率上大幅超越零样本开源旗舰。

### Exp 2：实体空间绑定消融（验证创新点一）
- **变量**：
  - `A0`：无空间掩码（普通 In-Context 拼接）
  - `A1`：硬空间掩码（Hard Mask，$\beta = \infty$）
  - `A2`：边缘过渡软掩码（Soft Boundary Mask，$\beta = 4.0$，边界膨胀 8px 高斯羽化）
- **观察指标**：多主体属性串味率、背景重复生成商品率、商品边缘光影自然度（Boundary Blending Score / 盲测偏好）。

### Exp 3：反泄漏调度与增广消融（验证创新点二）
- **变量**：
  - `B0`：全程注入草图（$t \in [0, 1]$）+ 无草图颜色扰动
  - `B1`：全程注入草图 + 草图颜色/对比度去相关增广
  - `B2`：分阶段调度（仅高噪段 $t \in [0.35, 1.0]$ 注入草图）+ 颜色去相关增广
- **观察指标**：**反事实泄漏率 $L_g$**（测字形草图底色/白模颜色泄漏程度）与 **布局/OCR 遵守度** 的帕累托前沿。

### Exp 4：可验证奖励 GRPO 后训练消融（验证创新点三）
- **变量**：
  - `C0`：仅 Stage 1+2 SFT/LoRA
  - `C1`：SFT + 单目标 OCR-GRPO
  - `C2`：SFT + 复合奖励 GRPO（OCR + Product Fidelity + Layout + Anti-Leakage）
- **观察指标**：验证单目标 RL 是否会损害画质或商品保真（Reward Hacking），以及复合奖励如何将**“全约束一次通过率（Strict Pass@1）”**拉升至实用水平。

---

## 2. 四维量化评测指标

| 维度 | 核心指标 | 计算方式 | 目标方向 |
| :--- | :--- | :--- | :---: |
| **① 排版与结构遵守度** | `OCR_NED` / `OCR_ExactMatch` / `Box_mIoU` | 对指定文字框裁剪运行 OCR 计算归一化编辑距离与整行精确匹配率；检测实体位置 IoU | ↑ |
| **② 商品主体保真度** | `Prod_SSIM` / `Prod_LPIPS` / `Prod_DINO` / `Shift_px` | 在 `product_mask` 内部对齐比较生成图与原商品图；相位相关/特征匹配测量像素级漂移距离 | SSIM/DINO ↑<br>LPIPS/Shift ↓ |
| **③ 反事实泄漏率（亮点）** | **Counterfactual Leakage $L_g$** | 固定商品与 Prompt，仅把结构草图/字形图底色从配置 $\mathcal{C}$ 改为冲突色 $\mathcal{C}'$（如青色 vs 玫红），统计输出属性更接近 $\mathcal{C}$ 的比例：$L_g = \Pr[d_g(\Phi_g(Y), g(\mathcal{C})) < d_g(\Phi_g(Y), g(\mathcal{C}'))]$ | 越接近 **0.50** 越好（1.0 为严重泄漏） |
| **④ 商业美学与抽卡成本** | `Aesthetic` / `VLM_WinRate` / `Pass@1` | 视觉美学打分、隐藏草图后的 VLM/人工盲测胜率，以及同时满足 `OCR >= 0.95 & Prod_SSIM >= 0.85` 的一次通过率 | ↑ |

---

## 3. 评测防坑约定
1. **避免单一指标掩盖失败**：必须同时报告 `Pass@1 (Strict)`（所有约束联合通过的比例），防止“文字对了但商品歪了”拉高平均分；
2. **盲测隔离**：做 VLM Judge 时不向裁判暴露中间草图日志或工具调用成功记录，避免裁判偏置；
3. **严格数据隔离**：测试集 `EcomRenderBench-500` 的商品 SKU、品牌 Logo、促销模板与训练集完全零交集。
