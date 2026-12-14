"""End-to-end smoke test verifying every EcomGenRender module on AMD MI308X (ROCm) or CPU."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from ecom_render.data import ProxyBuilder
from ecom_render.eval.evaluator import run_dry_eval
from ecom_render.inference import EcomLayoutPlanner, EcomRenderPipeline
from ecom_render.models import (
    ConditionScheduleConfig,
    ConditionStrengthScheduler,
    EntityBindingConfig,
    EntityMaskedAttentionBias,
    apply_entity_bound_sdpa,
)
from ecom_render.training import CompositeRenderLoss, LossWeights
from ecom_render.training.grpo_trainer import compute_grpo_advantages, grpo_clipped_objective
from ecom_render.training.sft_trainer import EcomSFTTrainer
from ecom_render.utils import configure_rocm_environment, get_device_summary, load_config


def make_dummy_product(size: tuple[int, int] = (256, 256)) -> Image.Image:
    img = Image.new("RGBA", size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.rounded_rectangle([40, 20, 216, 236], radius=24, fill=(210, 45, 55, 255), outline=(255, 215, 0, 255), width=6)
    draw.rectangle([70, 90, 186, 150], fill=(255, 245, 220, 255))
    return img


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    device = configure_rocm_environment()
    print("[1/6] Device summary:", get_device_summary())

    # 2. Config inheritance test
    cfg_s1 = load_config(repo_root / "configs/exp_stage1_alignment.yaml")
    cfg_eval = load_config(repo_root / "configs/eval_ecom_bench.yaml")
    assert cfg_s1["hardware"]["gpu_model"] == "AMD Instinct MI308X"
    assert cfg_s1["model"]["entity_binding"]["mode"] == "soft"
    print("[2/6] YAML config inheritance OK")

    # 3. LayoutPlanner + ProxyBuilder + Inference QC Pipeline
    planner = EcomLayoutPlanner()
    layout = planner.plan(
        product_id="bottle_01",
        headline="双11大促满减",
        subtitle="旗舰店官方直发",
        price_text="¥199",
        canvas_size=(512, 512),
    )
    prod_img = make_dummy_product()

    def dummy_render(_prompt, compiled, _refs):
        # Preserve placed product + warm studio background (no proxy gray leakage)
        bg = np.full((512, 512, 3), (242, 230, 212), dtype=np.uint8)
        placed = np.array(compiled.placement_canvas)
        pm = compiled.product_mask > 0.5
        bg[pm] = placed[pm]
        return Image.fromarray(bg)

    pipe = EcomRenderPipeline(render_fn=dummy_render, ocr_backend="mock")
    res = pipe.generate(
        prompt="电商棚拍，暖色石材台面，柔和侧光",
        layout=layout,
        product_images={"bottle_01": prod_img},
        override_ocr_preds={tb.box_id: tb.text for tb in layout.text_boxes},
    )
    assert res.passed_strict_qc, f"Expected strict QC pass, got {res.qc_metrics}"
    print(f"[3/6] LayoutPlanner + ProxyBuilder + QC Pipeline OK | metrics={res.qc_metrics}")

    # 4. Entity-Masked SDPA + Denoising Schedule on MI308X BF16
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    binder = EntityMaskedAttentionBias(EntityBindingConfig(mode="soft", bg_suppression_bias=4.0)).to(device)
    m_prod = torch.zeros((2, 1, 16, 16), device=device)
    m_prod[:, :, 4:12, 4:12] = 1.0
    bias = binder.build_target_to_ref_bias([m_prod], [32], dtype=dtype)
    q = torch.randn((2, 8, 256, 64), device=device, dtype=dtype)
    k = torch.randn((2, 8, 256 + 32, 64), device=device, dtype=dtype)
    v = torch.randn_like(k)
    out = apply_entity_bound_sdpa(q, k, v, target_to_ref_bias=bias, ref_offset=256)
    assert out.shape == q.shape and torch.isfinite(out).all()

    sched = ConditionStrengthScheduler(ConditionScheduleConfig(proxy_cutoff_t=0.35, proxy_decay_mode="cosine"))
    w_high = float(sched.proxy_weight(0.8).item())
    w_low = float(sched.proxy_weight(0.1).item())
    assert w_high == 1.0 and 0.0 < w_low < 0.5
    print(f"[4/6] Entity-Masked SDPA ({dtype}) + Schedule OK | w(t=0.8)={w_high:.2f}, w(t=0.1)={w_low:.3f}")

    # 5. Stage 1 SFT Loss + Stage 3 GRPO objective on MI308X
    trainer = EcomSFTTrainer(cfg_s1)
    sft_stats = trainer.dry_run_step()
    assert sft_stats["loss_total"] > 0

    rewards = torch.tensor([[0.9, 0.7, 0.4, 0.8]], device=device)
    adv = compute_grpo_advantages(rewards)
    lp_old = torch.randn((1, 4), device=device)
    lp_ref = lp_old.clone()
    lp_new = (lp_old + 0.05).requires_grad_(True)
    grpo_loss, grpo_stats = grpo_clipped_objective(lp_new, lp_old, lp_ref, adv)
    grpo_loss.backward()
    assert lp_new.grad is not None and torch.isfinite(lp_new.grad).all()
    print(f"[5/6] SFT CompositeLoss + GRPO Objective OK | sft_total={sft_stats['loss_total']:.4f}, grpo={grpo_stats['grpo_loss']:.4f}")

    # 6. 4-Dimension Evaluator dry-run
    eval_rep = run_dry_eval(cfg_eval)
    assert eval_rep["strict_pass_at_1"] == 1.0
    print(f"[6/6] Evaluator + Counterfactual Leakage OK | strict_pass={eval_rep['strict_pass_at_1']}, L_g={eval_rep['counterfactual_leakage_Lg']}")
    print("\nALL SMOKE TESTS PASSED SUCCESSFULLY ON", device)


if __name__ == "__main__":
    main()
