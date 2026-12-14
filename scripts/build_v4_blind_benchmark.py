"""V4.0-P0 Frozen 240-SKU Stratified Open Blind Benchmark & Fact Contract Builder.

Constructs a strictly zero-leakage 240-SKU open benchmark (`160 dev` + `80 sealed_test`),
disjoint from the 12-SKU showcase set, with a structured `ProductFactContract` JSON per SKU.
Outputs saved to `$ECOM_OUTPUT_ROOT/ecom_route2_v4_blind240` (optional `--oss-dir` mirror).
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
import shutil
import time
from typing import Any, Dict, List, Set

import numpy as np
from PIL import Image

from ecom_render.eval.benchmark_utils import TARGET_SKUS_V35, load_jsonl
from ecom_render.inference.fact_contract import build_product_fact_contract
from ecom_render.utils.paths import default_data_path, default_output_path


def _canonical_stem(sid: str) -> str:
    """Strip prefixes like `sku200_subj_`, `r2_turbo_` to prevent same-source leakage across splits."""
    s = re.sub(r"^(sku200_(subj|pq|turbo|mtwi)_|r2_(subj|turbo)_)", "", sid)
    return s.lower().strip()


def _materialize_rgba_from_pair(img_path: Path, mask_path: Path, out_png: Path) -> bool:
    if out_png.exists():
        return True
    try:
        im = Image.open(img_path).convert("RGB")
        mk = Image.open(mask_path).convert("L").resize(im.size, Image.LANCZOS)
        a_np = np.array(mk, dtype=np.uint8)
        ys, xs = np.where(a_np > 20)
        if len(ys) < 400:
            return False
        y1, y2 = max(0, int(ys.min()) - 6), min(im.height, int(ys.max()) + 7)
        x1, x2 = max(0, int(xs.min()) - 6), min(im.width, int(xs.max()) + 7)
        rgba = Image.merge("RGBA", (*im.split(), mk)).crop((x1, y1, x2, y2))
        out_png.parent.mkdir(parents=True, exist_ok=True)
        rgba.save(out_png)
        return True
    except Exception:
        return False


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Build 240-SKU Open Blind Benchmark (dev_160 + sealed_test_80)")
    parser.add_argument("--out-dir", default=default_output_path("ecom_route2_v4_blind240"))
    parser.add_argument("--oss-dir", default="")
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.out_dir)
    oss_dir = Path(args.oss_dir) if args.oss_dir else None
    extra_cutout_dir = out_dir / "extra_cutouts"
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_cutout_dir.mkdir(parents=True, exist_ok=True)

    showcase_ids = {sid for sid, _, _ in TARGET_SKUS_V35}
    showcase_stems = {_canonical_stem(sid) for sid in showcase_ids}

    pool: List[Dict[str, Any]] = []
    seen_stems: Set[str] = set(showcase_stems)

    # 1. Heldout clean 200-SKU pool (expected 195 disjoint SKUs)
    sku200 = load_jsonl(Path(default_data_path("ecom_route2_sku200_clean/eval_sku200_clean.jsonl")))
    for r in sku200:
        sid = r["sample_id"]
        stem = _canonical_stem(sid)
        p = Path(r.get("product_rgba_path", ""))
        if stem in seen_stems or not p.exists():
            continue
        seen_stems.add(stem)
        pool.append({
            "sample_id": sid,
            "canonical_stem": stem,
            "source_pool": "eval_sku200_clean",
            "source_dataset": r.get("source_dataset", "unknown"),
            "product_rgba_path": str(p),
            "item_name": r.get("item_name", ""),
            "scene_prompt": r.get("scene_prompt", ""),
            "product_bbox": r.get("product_bbox", [0.20, 0.22, 0.80, 0.78]),
            "challenge_tags": r.get("challenge_tags", []),
            "native_cutout_ocr_texts": r.get("native_cutout_ocr_texts", []),
        })

    # 2. Disjoint SKUs from eval_route2.jsonl (expected 17 disjoint SKUs)
    dev24 = load_jsonl(Path(default_data_path("ecom_route2/eval_route2.jsonl")))
    for r in dev24:
        sid = r["sample_id"]
        stem = _canonical_stem(sid)
        p = Path(r.get("cutout_rgba_path", ""))
        if stem in seen_stems or not p.exists():
            continue
        seen_stems.add(stem)
        pool.append({
            "sample_id": sid,
            "canonical_stem": stem,
            "source_pool": "eval_route2",
            "source_dataset": r.get("source_dataset", "unknown"),
            "product_rgba_path": str(p),
            "item_name": r.get("item_name", ""),
            "scene_prompt": r.get("scene_prompt", ""),
            "product_bbox": r.get("product_bbox", [0.20, 0.22, 0.80, 0.78]),
            "challenge_tags": [],
            "native_cutout_ocr_texts": [],
        })

    # 3. Top up cleanly to exact 240 SKUs with diverse material/challenge strata from disjoint train_route2 pool
    need = max(0, 240 - len(pool))
    if need > 0:
        train_rows = load_jsonl(Path(default_data_path("ecom_route2/train_route2.jsonl")))
        rng_top = random.Random(2040)
        # Prioritize underrepresented strata (glass/drink, metal/watch, apparel, text-heavy MTWI, subjects200k)
        buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in train_rows:
            sid = r["sample_id"]
            stem = _canonical_stem(sid)
            if stem in seen_stems:
                continue
            pr = (r.get("scene_prompt") or r.get("prompt") or "").lower()
            ds = r.get("source_dataset", "other")
            if any(k in pr or k in sid.lower() for k in ("drink", "glass", "瓶", "玻璃", "气泡", "香水", "透明")):
                buckets["glass"].append(r)
            elif any(k in pr or k in sid.lower() for k in ("audio", "watch", "metal", "耳机", "金属", "手表", "镀铬")):
                buckets["metal"].append(r)
            elif any(k in pr or k in sid.lower() for k in ("apparel", "羽绒", "大衣", "连衣裙", "服饰")):
                buckets["apparel"].append(r)
            elif ds == "anyword_mtwi2018":
                buckets["text_pkg"].append(r)
            else:
                buckets["general"].append(r)

        for k in buckets:
            rng_top.shuffle(buckets[k])

        order = ["glass", "metal", "apparel", "text_pkg", "general"]
        cursors = {k: 0 for k in order}
        added = 0
        while added < need:
            progressed = False
            for k in order:
                if added >= need:
                    break
                lst = buckets[k]
                while cursors[k] < len(lst):
                    r = lst[cursors[k]]
                    cursors[k] += 1
                    sid = r["sample_id"]
                    stem = _canonical_stem(sid)
                    if stem in seen_stems:
                        continue
                    ip = Path(r.get("target_image_path", ""))
                    mp = Path(r.get("alpha_mask_path", ""))
                    if not (ip.exists() and mp.exists()):
                        continue
                    out_png = extra_cutout_dir / f"{sid}.png"
                    if not _materialize_rgba_from_pair(ip, mp, out_png):
                        continue
                    seen_stems.add(stem)
                    pool.append({
                        "sample_id": sid,
                        "canonical_stem": stem,
                        "source_pool": "train_route2_disjoint_supplement",
                        "source_dataset": r.get("source_dataset", "unknown"),
                        "product_rgba_path": str(out_png),
                        "item_name": r.get("item_name", sid),
                        "scene_prompt": r.get("scene_prompt", ""),
                        "product_bbox": r.get("product_bbox", [0.20, 0.22, 0.80, 0.78]),
                        "challenge_tags": [k],
                        "native_cutout_ocr_texts": [],
                    })
                    added += 1
                    progressed = True
                    break
            if not progressed:
                break

    assert len(pool) == 240, f"Expected 240 SKUs, got {len(pool)}"

    # 4. Build ProductFactContract for every single SKU!
    contracts: List[Dict[str, Any]] = []
    by_stratum: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for idx, item in enumerate(pool):
        rgba = Image.open(item["product_rgba_path"]).convert("RGBA")
        fc = build_product_fact_contract(
            product_rgba=rgba,
            sample_id=item["sample_id"],
            item_name=item["item_name"],
            hint_prompt=item["scene_prompt"],
            native_ocr_texts=item["native_cutout_ocr_texts"],
            challenge_tags=item["challenge_tags"],
        )
        fc_dict = fc.to_dict()
        item["fact_contract"] = fc_dict
        contracts.append(fc_dict)
        by_stratum[fc.difficulty_stratum].append(item)
        if (idx + 1) % 40 == 0:
            print(f"[FACT CONTRACTS] {idx + 1}/240 processed...", flush=True)

    # 5. Deterministic Stratified Split: 160 dev / 80 sealed_test (exact 1/3 sealed per stratum, zero leakage!)
    rng = random.Random(2040)
    dev_items: List[Dict[str, Any]] = []
    sealed_items: List[Dict[str, Any]] = []
    remainders: List[Dict[str, Any]] = []

    for st_name in sorted(by_stratum.keys()):
        grp = list(by_stratum[st_name])
        rng.shuffle(grp)
        n_seal = len(grp) // 3
        sealed_items.extend(grp[:n_seal])
        dev_items.extend(grp[n_seal:])

    # Fine-adjust exact counts to 80 sealed / 160 dev by moving from largest dev strata
    while len(sealed_items) < 80:
        # Pick largest stratum in dev
        cnt_dev = Counter(x["fact_contract"]["difficulty_stratum"] for x in dev_items)
        top_st = cnt_dev.most_common(1)[0][0]
        for i, x in enumerate(dev_items):
            if x["fact_contract"]["difficulty_stratum"] == top_st:
                sealed_items.append(dev_items.pop(i))
                break
    while len(sealed_items) > 80:
        cnt_s = Counter(x["fact_contract"]["difficulty_stratum"] for x in sealed_items)
        top_st = cnt_s.most_common(1)[0][0]
        for i, x in enumerate(sealed_items):
            if x["fact_contract"]["difficulty_stratum"] == top_st:
                dev_items.append(sealed_items.pop(i))
                break

    # Hard Zero-Leakage Assertions!
    dev_stems = {x["canonical_stem"] for x in dev_items}
    seal_stems = {x["canonical_stem"] for x in sealed_items}
    assert len(dev_items) == 160 and len(sealed_items) == 80
    assert len(dev_stems & seal_stems) == 0, "Leakage between dev and sealed_test!"
    assert len((dev_stems | seal_stems) & showcase_stems) == 0, "Leakage with 12-SKU showcase!"

    for x in dev_items:
        x["split"] = "dev_160"
    for x in sealed_items:
        x["split"] = "sealed_test_80"

    def _write_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    _write_jsonl(out_dir / "dev_160.jsonl", dev_items)
    _write_jsonl(out_dir / "sealed_test_80.jsonl", sealed_items)
    (out_dir / "fact_contracts_240.json").write_text(json.dumps(contracts, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {
        "total_skus": 240,
        "dev_160_count": len(dev_items),
        "sealed_test_80_count": len(sealed_items),
        "zero_leakage_verified": True,
        "showcase_excluded_count": len(showcase_ids),
        "source_pools": dict(Counter(x["source_pool"] for x in pool)),
        "material_tiers_all": dict(Counter(c["material_tier"] for c in contracts)),
        "difficulty_strata_all": dict(Counter(c["difficulty_stratum"] for c in contracts)),
        "difficulty_strata_dev160": dict(Counter(x["fact_contract"]["difficulty_stratum"] for x in dev_items)),
        "difficulty_strata_sealed80": dict(Counter(x["fact_contract"]["difficulty_stratum"] for x in sealed_items)),
        "halo_risk_count": sum(1 for c in contracts if c["has_white_halo_risk"]),
        "studio_compat_only_count": sum(1 for c in contracts if c["scene_compatibility_policy"] == "studio_compatible_only"),
        "multi_component_count": sum(1 for c in contracts if c["fg_component_count"] >= 2),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    if oss_dir is not None:
        if oss_dir.exists():
            shutil.rmtree(oss_dir)
        shutil.copytree(out_dir, oss_dir)
    print("[V4.0 240-SKU BLIND BENCHMARK BUILT]", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
