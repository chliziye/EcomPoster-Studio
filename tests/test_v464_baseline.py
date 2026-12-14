"""Fast CPU unit tests protecting the frozen EcomGenRender V4.6.4 production baseline (`v4.6.4-prod-baseline`)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
for _p in (str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
from PIL import Image

from ecom_render.inference.config_profiles import PRODUCTION_V46_BASE_FLAGS, resolve_exp_config
from ecom_render.inference.copy_composer_v46 import compose_v460_sku_copy
from ecom_render.inference.cutout_forensics import run_cutout_forensics
from ecom_render.inference.editorial_finish import apply_v452_deficit_ambient_ao
from ecom_render.inference.route2_engine import _should_trigger_adaptive_cand1


def test_production_config_resolution() -> None:
    cfg_raw = json.loads((REPO_ROOT / "autoresearch/experiment_config.json").read_text(encoding="utf-8"))
    assert cfg_raw["config_version"] == "iter_029_v464_honest_early_stop_copy_tail"
    assert cfg_raw["config_profile"] == "v46_production"
    resolved = resolve_exp_config(cfg_raw)
    for k, v in PRODUCTION_V46_BASE_FLAGS.items():
        assert resolved.get(k) is v, f"Base profile flag drift: {k}"
    for active_flag in (
        "use_v460_p0_forensics_support_routing",
        "use_v460_p05_subject_safe_typography",
        "use_v461_residual_polish",
        "use_v462_honest_typography",
        "use_v463_semantic_and_full_skeleton_typo",
        "use_v464_honest_early_stop_and_copy_tail",
    ):
        assert resolved.get(active_flag) is True, f"Missing active V4.6 switch: {active_flag}"


def test_forensics_and_copy_word_boundary_disambiguation() -> None:
    dummy = Image.new("RGBA", (256, 256), (120, 110, 100, 255))
    cases = [
        ("sku200_turbo_turbo_skincare_00561", "turbo_skincare_00561", "", "beauty_skincare", "精华", "车模"),
        ("sku200_pq_subj200k_01943", "Carrot", "", "general", "农产", "车模"),
        ("sku200_pq_subj200k_05035", "Yamaha YAS-62 Alto Saxophone", "", "general", "萨克斯", "车模"),
        ("sku200_pq_subj200k_03914", "dress shirt", "", "fashion_apparel", "上装", "车模"),
        ("sku200_subj_subj200k_00883", "Jaguar", "", "general", "博物", "车模"),
        ("sku200_subj_subj200k_00681", "Mazda CX-5", "", "general", "车模", "博物"),
        ("sku200_pq_subj200k_02735", "toaster", "", "kitchen_craft", "家电", "极简美学"),
        ("sku200_mtwi_mtwi2018_mtwi2018_train_5_00088", "mtwi2018_mtwi2018_train_5_00088", "a group of balloons with lights on them", "general", "潮流摆件", "胶条"),
    ]
    for sid, name, prompt, exp_cat, exp_sub, forbid_sub in cases:
        fc = run_cutout_forensics(
            dummy,
            sample_id=sid,
            item_name=name,
            hint_prompt=prompt,
            use_v460_p0_forensics_support_routing=True,
            use_v463_semantic_and_full_skeleton_typo=True,
        )
        assert fc.category == exp_cat, (sid, name, fc.category, exp_cat)
        cp = compose_v460_sku_copy(
            {"sample_id": sid, "item_name": name, "scene_prompt": prompt},
            0,
            forensics=fc,
            use_v463_semantic_copy=True,
            use_v464_semantic_copy_tail=True,
        )
        assert exp_sub in cp["product_title"] and forbid_sub not in cp["product_title"], (sid, name, cp)


def test_honest_early_stop_and_micro_floor_ao_boundaries() -> None:
    # Canary6 good c=1 must NOT retry
    assert not _should_trigger_adaptive_cand1(
        prev_hard_pass=True, prev_qa_score=91.5, prev_l_sep=18.0, early_stop_qa_thresh=70.0,
        use_v446_low_qa_adapt=True, use_v464_honest_adapt=True,
        prev_honest_hard_pass=True, prev_honest_qa=73.5, early_stop_honest_qa_thresh=65.0,
    )
    # Dev12 00838 missing_ao (hHP=False) MUST retry
    assert _should_trigger_adaptive_cand1(
        prev_hard_pass=True, prev_qa_score=96.3, prev_l_sep=22.0, early_stop_qa_thresh=70.0,
        use_v446_low_qa_adapt=True, use_v464_honest_adapt=True,
        prev_honest_hard_pass=False, prev_honest_qa=66.4, early_stop_honest_qa_thresh=65.0,
    )
    # Unseen-24 00539 weak cand0 (hQA < 65) MUST retry
    assert _should_trigger_adaptive_cand1(
        prev_hard_pass=True, prev_qa_score=72.2, prev_l_sep=7.7, early_stop_qa_thresh=70.0,
        use_v446_low_qa_adapt=True, use_v464_honest_adapt=True,
        prev_honest_hard_pass=True, prev_honest_qa=54.1, early_stop_honest_qa_thresh=65.0,
    )

    bg = Image.new("RGB", (512, 512), (160, 160, 160))
    arr = np.array(bg, dtype=np.uint8)
    arr[380:430, 180:330] = 175
    bg = Image.fromarray(arr)
    alpha = np.zeros((512, 512), dtype=np.float32)
    alpha[120:380, 180:330] = 1.0

    _, tel_tab = apply_v452_deficit_ambient_ao(
        bg, alpha, (180, 120, 330, 380), display_mode="tabletop",
        existing_diff_shadow=-0.10, ao_trigger_thresh=30.0, skip_bright_underfloor_thresh=-0.06,
        use_v464_micro_floor_ao=True,
    )
    assert (not tel_tab["applied"]) and tel_tab["reason"] == "bright_underfloor_skip"

    _, tel_hol = apply_v452_deficit_ambient_ao(
        bg, alpha, (180, 120, 330, 380), display_mode="hollow_floor",
        existing_diff_shadow=-0.10, ao_trigger_thresh=30.0, skip_bright_underfloor_thresh=-0.06,
        use_v464_micro_floor_ao=True,
    )
    assert tel_hol["reason"] != "bright_underfloor_skip", tel_hol


def test_production_cli_lora_default_off_and_multiratio_specs() -> None:
    from ecom_render.eval.benchmark_utils import _set_lora_state
    from ecom_render.inference.multiratio_engine import RATIO_SPECS
    from ecom_render.models.route2_lora import Route2LoRALinear
    import torch.nn as nn

    assert RATIO_SPECS["3:4"][:2] == (896, 1152)
    assert RATIO_SPECS["9:16"][:2] == (768, 1344)

    base_linear = nn.Linear(16, 16, bias=False)
    wrapped = Route2LoRALinear(base_linear, rank=4, alpha=4.0)
    assert wrapped.enabled is True
    _set_lora_state(wrapped, enabled=False, scale_mult=0.0)
    assert wrapped.enabled is False and wrapped.scale == 0.0

    cli_src = (REPO_ROOT / "scripts/infer_v464_production.py").read_text(encoding="utf-8")
    assert "_set_lora_state(pipe.transformer, enabled=False, scale_mult=0.0)" in cli_src
    assert "expand_stage1_to_ratio(" in cli_src


def main() -> None:
    test_production_config_resolution()
    test_forensics_and_copy_word_boundary_disambiguation()
    test_honest_early_stop_and_micro_floor_ao_boundaries()
    test_production_cli_lora_default_off_and_multiratio_specs()
    print("[V4.6.4 BASELINE TESTS PASSED] All 4 unit suites passed!")


if __name__ == "__main__":
    main()
