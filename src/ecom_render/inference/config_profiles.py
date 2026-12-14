"""Consolidated Production Configuration Profiles for EcomGenRender.

Eliminates multi-generation boolean switch debt (`55` legacy rollout toggles ->
`config_profile: "v46_production"` + `4` active V4.6 switches) while keeping
100% bit-exact backward compatibility with legacy explicit dictionaries.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

# 32 settled pre-V4.6 boolean switches promoted permanently into the `v46_production` profile.
PRODUCTION_V46_BASE_FLAGS: Dict[str, bool] = {
    "relax_tonal_lsep_for_compat_and_lowkey": True,
    "relax_tonal_lsep_for_editorial": True,
    "ban_fruit_props_for_nonfood": True,
    "scope_vessel_negatives": True,
    "use_v43_p0_cv_guardrails": True,
    "use_v43_p0_gates": True,
    "use_v43_p0_retry": True,
    "v43_subcopy_guard": True,
    "compat_grounding_enable": True,
    "rim_feather_unclamped": True,
    "use_v432_glass_contour_gate": True,
    "use_v432_wall_shadow": True,
    "dark_shadow_floor_enable": True,
    "v432_rerank": True,
    "conditional_p1_glass_fallback": True,
    "use_v441_clean_prompts": True,
    "use_v441_adaptive_retry": True,
    "use_v442_dino_aspect_fix": True,
    "use_v443_strict_hardpass_retry": True,
    "use_v444_retry_vessel_guard": True,
    "use_v444_rgba_debris_guard": True,
    "use_v445_cand1_whiteframe_fix": True,
    "use_v446_low_qa_adaptive_cand1": True,
    "use_v445_vertical_editorial_layout": True,
    "use_v446_dark_plinth_scrim": True,
    "use_v448_cand1_uniform_overhead_floor": True,
    "use_v451_norm_contour_sep": True,
    "use_v452_tight_bbox_scrim": True,
    "use_v453_intrinsic_wb_clamp": True,
    "use_v453_calibrated_deficit_ao": True,
    "use_v454_midstep_cand0_abort": True,
    "use_v454_p15_contour_polish": True,
}


def resolve_exp_config(exp_config: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Expand `config_profile` defaults while letting explicit keys override everything."""
    if not exp_config:
        return {}
    profile = exp_config.get("config_profile")
    if profile == "v46_production":
        out: Dict[str, Any] = dict(PRODUCTION_V46_BASE_FLAGS)
        out.update(exp_config)
        return out
    return dict(exp_config)
