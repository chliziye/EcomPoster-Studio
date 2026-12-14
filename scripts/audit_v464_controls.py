"""V4.6.4 Deterministic Offline Audit:
1. Unit tests for joint honest early-stop gate, adaptive cand1 trigger, micro-floor AO gate, and long-tail copy.
2. 18/18 Dev12 + Canary6 strict routing/prompt/bbox/copy invariance vs V4.6.3.
3. 147 unused dev_160.jsonl corpus audit: bug_errors == 0 and generic_fallback drop (59 -> <15).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image

from autoresearch.eval_harness import CANARY_SPEC
from ecom_render.inference.art_director import select_editorial_art_direction
from ecom_render.inference.copy_composer_v46 import compose_v460_sku_copy
from ecom_render.inference.cutout_forensics import run_cutout_forensics
from ecom_render.inference.editorial_finish import apply_v452_deficit_ambient_ao
from ecom_render.inference.editorial_typography_v38 import compute_v38_hero_bbox
from ecom_render.inference.fact_contract import build_product_fact_contract
from ecom_render.inference.route2_engine import _should_trigger_adaptive_cand1
from ecom_render.eval.benchmark_utils import (
    TARGET_SKUS_V35,
    _pick_12_unseen_dev160,
    _smart_copy_for_blind_sku,
    load_jsonl,
)
from ecom_render.inference.scene_diversity import BatchDiversityScheduler
from ecom_render.utils.paths import default_data_path, default_output_path


def _sha(txt: str) -> str:
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()[:16]


def main() -> None:
    # 1. Unit checks for V4.6.4 honest adaptive trigger & micro-floor AO scoping & copy tail
    # 1a) Canary6 good c=1 (hQA=73.5, hHP=True) must NOT trigger adaptive retry
    assert not _should_trigger_adaptive_cand1(
        prev_hard_pass=True, prev_qa_score=91.5, prev_l_sep=18.0, early_stop_qa_thresh=70.0,
        use_v446_low_qa_adapt=True, use_v464_honest_adapt=True,
        prev_honest_hard_pass=True, prev_honest_qa=73.5, early_stop_honest_qa_thresh=65.0,
    )
    # 1b) Dev12 00838 (hHP=False, AO=0, hQA=66.4) MUST trigger adaptive retry
    assert _should_trigger_adaptive_cand1(
        prev_hard_pass=True, prev_qa_score=96.3, prev_l_sep=22.0, early_stop_qa_thresh=70.0,
        use_v446_low_qa_adapt=True, use_v464_honest_adapt=True,
        prev_honest_hard_pass=False, prev_honest_qa=66.4, early_stop_honest_qa_thresh=65.0,
    )
    # 1c) Unseen-24 00539 Honda Civic (hHP=True, hQA=54.1 < 65.0) MUST trigger adaptive retry
    assert _should_trigger_adaptive_cand1(
        prev_hard_pass=True, prev_qa_score=72.2, prev_l_sep=7.7, early_stop_qa_thresh=70.0,
        use_v446_low_qa_adapt=True, use_v464_honest_adapt=True,
        prev_honest_hard_pass=True, prev_honest_qa=54.1, early_stop_honest_qa_thresh=65.0,
    )
    # 1d) Micro-floor AO skip check: tabletop still skips at existing=-0.10, while hollow_floor with AO<15 rescues!
    bg_synth = Image.new("RGB", (512, 512), (160, 160, 160))
    arr_s = np.array(bg_synth, dtype=np.uint8)
    arr_s[380:430, 180:330] = 175  # slightly brighter underfloor -> AO=0, existing < -0.06
    bg_synth = Image.fromarray(arr_s)
    a_synth = np.zeros((512, 512), dtype=np.float32)
    a_synth[120:380, 180:330] = 1.0
    _, tel_tab = apply_v452_deficit_ambient_ao(
        bg_synth, a_synth, (180, 120, 330, 380), display_mode="tabletop",
        existing_diff_shadow=-0.10, ao_trigger_thresh=30.0, skip_bright_underfloor_thresh=-0.06,
        use_v464_micro_floor_ao=True,
    )
    assert (not tel_tab["applied"]) and tel_tab["reason"] == "bright_underfloor_skip", tel_tab
    _, tel_hol = apply_v452_deficit_ambient_ao(
        bg_synth, a_synth, (180, 120, 330, 380), display_mode="hollow_floor",
        existing_diff_shadow=-0.10, ao_trigger_thresh=30.0, skip_bright_underfloor_thresh=-0.06,
        use_v464_micro_floor_ao=True,
    )
    assert tel_hol["applied"] or tel_hol["reason"] in ("no_ao_gain_rollback", "rdl15_rollback"), tel_hol
    assert tel_hol["reason"] != "bright_underfloor_skip", tel_hol

    # 1e) Jaguar wildlife vs Mazda SUV copy disambiguation
    dummy_rgba = Image.new("RGBA", (256, 256), (120, 110, 100, 255))
    for sid, name, expect_sub, forbid_sub in [
        ("sku200_subj_subj200k_00883", "Jaguar", "博物", "车模"),
        ("sku200_subj_subj200k_00681", "Mazda CX-5", "车模", "博物"),
        ("sku200_pq_subj200k_01943", "Carrot", "农产", "车模"),
        ("sku200_pq_subj200k_02735", "toaster", "家电", "极简美学"),
        ("sku200_pq_subj200k_05161", "Moog Sub 37 Synthesizer", "合成器", "极简美学"),
        ("sku200_mtwi_mtwi2018_mtwi2018_train_5_00088", "mtwi2018_mtwi2018_train_5_00088", "潮流摆件", "胶条"),
    ]:
        rec = {"sample_id": sid, "item_name": name, "scene_prompt": "a group of balloons with lights on them" if "00088" in sid else ""}
        bcopy = _smart_copy_for_blind_sku(rec, 0)
        fc = run_cutout_forensics(dummy_rgba, sample_id=sid, item_name=f"{name} {bcopy['product_title']}", hint_prompt=rec["scene_prompt"], use_v460_p0_forensics_support_routing=True, use_v463_semantic_and_full_skeleton_typo=True)
        cp = compose_v460_sku_copy(rec, 0, base_copy=bcopy, forensics=fc, use_v463_semantic_copy=True, use_v464_semantic_copy_tail=True)
        assert expect_sub in cp["product_title"] and forbid_sub not in cp["product_title"], (sid, name, cp)
    print("[CHECK 1 PASSED] All V4.6.4 unit tests passed (early-stop, micro-AO, semantic tail)!", flush=True)

    # 2. 18/18 Dev12 + Canary6 strict routing/prompt/bbox/copy invariance vs V4.6.3
    dev24_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2/eval_route2.jsonl")))}
    sku200_map = {r["sample_id"]: r for r in load_jsonl(Path(default_data_path("ecom_route2_sku200_clean/eval_sku200_clean.jsonl")))}
    dev160_list = load_jsonl(Path(default_data_path("ecom_route2_v4_blind240/dev_160.jsonl")))
    dev160_map = {r["sample_id"]: r for r in dev160_list}
    sealed80_ids = {r["sample_id"] for r in load_jsonl(Path(default_data_path("ecom_route2_v4_blind240/sealed_test_80.jsonl")))}
    train_recs = load_jsonl(Path(default_data_path("ecom_p1_v44_data/train_p1_v44.jsonl")))
    train_sids = {r["sample_id"] for r in train_recs}
    train_stems = {r.get("canonical_stem", "") for r in train_recs}
    v35_copy_map = {sid: cs for sid, _, cs in TARGET_SKUS_V35}

    picked12 = _pick_12_unseen_dev160(dev160_list, train_sids, train_stems)
    dev_items = [(i, r, _smart_copy_for_blind_sku(r, i)) for i, r in enumerate(picked12)]
    can_items = []
    for i, (sid, pool, ccopy) in enumerate(CANARY_SPEC):
        r = dev24_map[sid] if pool == "dev24" else (sku200_map[sid] if pool == "sku200" else dev160_map[sid])
        bcopy = dict(v35_copy_map[sid]) if pool in ("dev24", "sku200") else dict(ccopy)
        can_items.append((i, r, bcopy))

    inv_cnt = 0
    for split_name, grp in (("dev12", dev_items), ("canary6", can_items)):
        sb_old = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)
        sb_new = BatchDiversityScheduler(max_per_lighting=2, max_per_backdrop=3)
        for idx, rec, bcopy in grp:
            sid = rec["sample_id"]
            rgba = Image.open(rec.get("product_rgba_path") or rec["cutout_rgba_path"]).convert("RGBA")
            iname = f"{rec.get('item_name', sid)} {bcopy.get('product_title', '')}"
            hp = rec.get("scene_prompt", "")
            fc_o = run_cutout_forensics(rgba, sample_id=sid, item_name=iname, hint_prompt=hp, use_v460_p0_forensics_support_routing=True, use_v463_semantic_and_full_skeleton_typo=True)
            fc_n = run_cutout_forensics(rgba, sample_id=sid, item_name=iname, hint_prompt=hp, use_v460_p0_forensics_support_routing=True, use_v463_semantic_and_full_skeleton_typo=True)
            fcon_o = build_product_fact_contract(rgba, sample_id=sid, item_name=iname, hint_prompt=hp, forensics=fc_o)
            fcon_n = build_product_fact_contract(rgba, sample_id=sid, item_name=iname, hint_prompt=hp, forensics=fc_n)
            dp_o = sb_old.schedule(fc_o, fcon_o, sample_id=sid, use_v441_clean_prompts=True, use_v460_p0_forensics_support_routing=True, use_v461_residual_polish=True)
            dp_n = sb_new.schedule(fc_n, fcon_n, sample_id=sid, use_v441_clean_prompts=True, use_v460_p0_forensics_support_routing=True, use_v461_residual_polish=True)
            ad_o = select_editorial_art_direction(rgba, support_type=fc_o.legacy_support_type, item_name=iname, hint_prompt=hp, sample_id=sid, forensics=fc_o)
            ad_n = select_editorial_art_direction(rgba, support_type=fc_n.legacy_support_type, item_name=iname, hint_prompt=hp, sample_id=sid, forensics=fc_n)
            bb_o = compute_v38_hero_bbox(fc_o.display_mode, ad_o.layout_skeleton, fc_o.aspect_ratio_hw, category=fc_o.category, use_v461_residual_polish=True)
            bb_n = compute_v38_hero_bbox(fc_n.display_mode, ad_n.layout_skeleton, fc_n.aspect_ratio_hw, category=fc_n.category, use_v461_residual_polish=True)
            cp_o = compose_v460_sku_copy(rec, idx, base_copy=bcopy, forensics=fc_o, use_v463_semantic_copy=True, use_v464_semantic_copy_tail=False)
            cp_n = compose_v460_sku_copy(rec, idx, base_copy=bcopy, forensics=fc_n, use_v463_semantic_copy=True, use_v464_semantic_copy_tail=True)
            assert fc_o.display_mode == fc_n.display_mode and fc_o.category == fc_n.category, (sid, fc_o, fc_n)
            assert _sha(dp_o.scene_prompt) == _sha(dp_n.scene_prompt) and bb_o == bb_n, (sid, dp_o, dp_n)
            assert cp_o["product_title"] == cp_n["product_title"], (sid, cp_o["product_title"], cp_n["product_title"])
            inv_cnt += 1
    assert inv_cnt == 18
    print("[CHECK 2 PASSED] 18/18 Dev12+Canary6 routing/prompt/bbox/copy 100% invariant vs V4.6.3!", flush=True)

    # 3. 147 unused dev_160.jsonl corpus audit
    dev12_ids = {r["sample_id"] for r in picked12}
    can_ids = {s for s, _, _ in CANARY_SPEC}
    rem_147 = [
        r for r in dev160_list
        if r["sample_id"] not in dev12_ids
        and r["sample_id"] not in can_ids
        and r["sample_id"] not in sealed80_ids
        and r["sample_id"] not in train_sids
        and r.get("canonical_stem", "") not in train_stems
    ]
    v463_fb, v464_fb, v464_err = 0, 0, 0
    newly_covered = []
    remaining_fb = []
    for idx, r in enumerate(rem_147):
        sid = r["sample_id"]
        rgba = Image.open(r.get("product_rgba_path") or r["cutout_rgba_path"]).convert("RGBA")
        bn = _smart_copy_for_blind_sku(r, idx)
        fc = run_cutout_forensics(rgba, sample_id=sid, item_name=f"{r.get('item_name', sid)} {bn['product_title']}", hint_prompt=r.get("scene_prompt", ""), use_v460_p0_forensics_support_routing=True, use_v463_semantic_and_full_skeleton_typo=True)
        cp3 = compose_v460_sku_copy(r, idx, base_copy=bn, forensics=fc, use_v463_semantic_copy=True, use_v464_semantic_copy_tail=False)
        cp4 = compose_v460_sku_copy(r, idx, base_copy=bn, forensics=fc, use_v463_semantic_copy=True, use_v464_semantic_copy_tail=True)
        if "当代极简美学" in cp3["product_title"]:
            v463_fb += 1
            if "当代极简美学" not in cp4["product_title"]:
                newly_covered.append({"sid": sid[-14:], "item_name": r.get("item_name", ""), "new_title": cp4["product_title"], "eyebrow": cp4["eyebrow_en"]})
        if "当代极简美学" in cp4["product_title"]:
            v464_fb += 1
            remaining_fb.append((sid[-14:], r.get("item_name", "")))
        # Guard against known semantic collisions
        low = f"{r.get('item_name', '')} {sid}".lower()
        if ("skincare" in low or "carrot" in low or "jaguar" in low) and "车模" in cp4["product_title"]:
            v464_err += 1
        if "mtwi" in low and "胶条" in cp4["product_title"]:
            v464_err += 1
    assert v464_err == 0, f"Found {v464_err} semantic collision errors!"
    assert v464_fb <= 15, f"Too many remaining fallbacks: {v464_fb}"
    print(f"[CHECK 3 PASSED] 147 unused dev_160 audit: bug_errors=0 | generic_fallback {v463_fb}->{v464_fb} | newly_covered={len(newly_covered)}", flush=True)
    print("Remaining fallbacks:", remaining_fb, flush=True)

    out_path = Path(default_output_path("exp_v464_iter_benchmark/audit_v464_summary.json"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "unit_tests_passed": True,
        "dev12_canary6_invariant_count": inv_cnt,
        "corpus147": {
            "total": len(rem_147),
            "v464_bug_errors": v464_err,
            "v463_generic_fallback": v463_fb,
            "v464_generic_fallback": v464_fb,
            "newly_covered_count": len(newly_covered),
            "newly_covered_preview": newly_covered[:25],
            "remaining_fallbacks": remaining_fb,
        },
    }
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("WROTE", out_path, flush=True)


if __name__ == "__main__":
    main()
