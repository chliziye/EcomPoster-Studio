"""Multi-source dataset loader supporting streaming HF repos and local JSONL manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from PIL import Image
import torch
from torch.utils.data import Dataset

from .proxy_builder import ProxyBuilder
from .schema import EcomRenderSample, EntityBox, LayoutSpec, TextBoxSpec


class EcomManifestDataset(Dataset):
    """Loads unified EcomRenderSample items from a JSONL manifest and compiles proxies on the fly."""

    def __init__(
        self,
        manifest_path: str | Path,
        canvas_size: tuple[int, int] = (1024, 1024),
        enable_anti_leakage_aug: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.canvas_size = canvas_size
        self.proxy_builder = ProxyBuilder(enable_anti_leakage_aug=enable_anti_leakage_aug)
        self.samples: List[EcomRenderSample] = self._load_manifest()

    def _load_manifest(self) -> List[EcomRenderSample]:
        samples: List[EcomRenderSample] = []
        if not self.manifest_path.exists():
            return samples
        with self.manifest_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                layout_d = rec.get("layout", {})
                entities = [EntityBox(**e) for e in layout_d.get("entities", [])]
                text_boxes = [TextBoxSpec(**t) for t in layout_d.get("text_boxes", [])]
                layout = LayoutSpec(
                    canvas_size=tuple(layout_d.get("canvas_size", self.canvas_size)),
                    entities=entities,
                    text_boxes=text_boxes,
                    brand_hex_colors=layout_d.get("brand_hex_colors", []),
                )
                samples.append(
                    EcomRenderSample(
                        sample_id=rec["sample_id"],
                        prompt=rec["prompt"],
                        layout=layout,
                        target_image_path=rec.get("target_image_path"),
                        source_dataset=rec.get("source_dataset", "manifest"),
                        meta=rec.get("meta", {}),
                    )
                )
        return samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = self.samples[idx]
        prod_imgs: Dict[str, Image.Image] = {}
        for ent in sample.layout.entities:
            if ent.ref_image_path and Path(ent.ref_image_path).exists():
                prod_imgs[ent.entity_id] = Image.open(ent.ref_image_path).convert("RGBA")

        compiled = self.proxy_builder.compile(sample.layout, product_images=prod_imgs)
        item: Dict[str, Any] = {
            "sample_id": sample.sample_id,
            "prompt": sample.prompt,
            "placement_canvas": compiled.placement_canvas,
            "glyph_canvas": compiled.glyph_canvas,
            "product_mask": torch.from_numpy(compiled.product_mask),
            "text_mask": torch.from_numpy(compiled.text_mask),
            "entity_masks": {k: torch.from_numpy(v) for k, v in compiled.entity_masks.items()},
            "text_boxes": sample.layout.text_boxes,
        }
        if sample.target_image_path and Path(sample.target_image_path).exists():
            item["target_image"] = Image.open(sample.target_image_path).convert("RGB").resize(
                sample.layout.canvas_size, Image.BICUBIC
            )
        return item


def iter_hf_source_preview(repo_id: str, split: str = "train", limit: int = 3) -> Iterator[Dict[str, Any]]:
    """Streaming preview helper for large HF corpora (AnyWord-3M, UNO-1M, Subjects200K, Crello)."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, split=split, streaming=True)
    for i, row in enumerate(ds):
        if i >= limit:
            break
        yield row


def main() -> None:
    parser = argparse.ArgumentParser(description="EcomGenRender Data Preparation & Validation")
    parser.add_argument("--dry-run", action="store_true", help="Run offline synthetic proxy compile sanity check")
    args = parser.parse_args()

    if args.dry_run:
        layout = LayoutSpec(
            canvas_size=(512, 512),
            entities=[EntityBox(entity_id="sku_01", role="product", bbox=(0.25, 0.30, 0.75, 0.85))],
            text_boxes=[
                TextBoxSpec(box_id="t1", text="双11狂欢直降", bbox=(0.10, 0.05, 0.90, 0.18), role="headline"),
                TextBoxSpec(box_id="t2", text="到手价 ¥299", bbox=(0.20, 0.19, 0.80, 0.27), role="price"),
            ],
        )
        builder = ProxyBuilder(enable_anti_leakage_aug=True, seed=42)
        compiled = builder.compile(layout)
        print(
            f"[OK] ProxyBuilder dry-run passed | placement={compiled.placement_canvas.size} "
            f"glyph={compiled.glyph_canvas.size} product_cov={compiled.product_mask.mean():.3f} "
            f"text_cov={compiled.text_mask.mean():.3f}"
        )


if __name__ == "__main__":
    main()
