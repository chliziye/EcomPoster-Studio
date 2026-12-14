"""EcomGenRender V4.4 P1 Physics-Decoupled LoRA Trainer (Frozen 6B DiT + Frozen Spatial V2, Rank-8 Attn-Only).

Fixes V4.2 regression root causes:
  1. Freezes BOTH Z-Image 6B base AND Route2SpatialConditioner V2 (zero spatial/geometric drift).
  2. Injects lightweight `rank=8, alpha=8` LoRA ONLY into attention `to_q,to_k,to_v,to_out.0` (zero FFN edits).
  3. Physics-Neutralized Input Conditioning (`80% x0_prod_neutral` stripping LF studio directional light & tint
     + `20% raw`), forcing LoRA to synthesize grounded contact shadows, directional lighting, and glass refraction.
  4. Mean-Normalized Physics `w_map` (`4.0x` contact/shadow, `3.0x` rim, `2.5x` transparent body, `1.5–2.0x` bg,
     `0.15x` opaque core + `0.25x` HF spatial-gradient preservation in core so VOX/lattice details never soften).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import shutil
import time
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

from ecom_render.inference.analytical_shadow import decontaminate_cutout_rgb
from ecom_render.inference.route2_engine import make_halo_free_product_canvas
from ecom_render.models.route2_lora import inject_route2_lora, save_route2_lora
from ecom_render.models.route2_spatial_branch import (
    build_route2_physical_masks,
    compute_zimage_unified_seq_len,
    load_route2_spatial_conditioner,
)
from ecom_render.eval.benchmark_utils import load_jsonl
from ecom_render.utils import configure_rocm_environment, get_device_summary
from ecom_render.utils.paths import default_data_path, default_model_path, default_output_path
from scripts.train_route2_spatial_branch import build_text_exclusion_mask_lat


class CpuLoRAEMA:
    """Tracks exponential moving average of trainable LoRA weights on CPU."""

    def __init__(self, named_params: List[Tuple[str, nn.Parameter]], decay: float = 0.985) -> None:
        self.decay = float(decay)
        self.named_params = named_params
        self.shadow: Dict[str, torch.Tensor] = {
            k: p.detach().to(device="cpu", dtype=torch.float32).clone()
            for k, p in named_params
        }

    @torch.no_grad()
    def update(self) -> None:
        d = self.decay
        for k, p in self.named_params:
            self.shadow[k].mul_(d).add_(p.detach().to(device="cpu", dtype=torch.float32), alpha=1.0 - d)

    @torch.no_grad()
    def swap_into(self) -> Dict[str, torch.Tensor]:
        bak: Dict[str, torch.Tensor] = {}
        for k, p in self.named_params:
            bak[k] = p.detach().clone()
            p.copy_(self.shadow[k].to(device=p.device, dtype=p.dtype))
        return bak

    @torch.no_grad()
    def restore_from(self, bak: Dict[str, torch.Tensor]) -> None:
        for k, p in self.named_params:
            p.copy_(bak[k])


def _neutralize_foreground_physics(
    decont_arr: np.ndarray,
    alpha: np.ndarray,
    material_tier: str,
) -> Image.Image:
    """Create physics-neutralized studio cutout preserving 100% HF texture & albedo while stripping LF lighting/cast."""
    arr01 = np.clip(decont_arr.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(arr01 <= 0.04045, arr01 / 12.92, ((arr01 + 0.055) / 1.055) ** 2.4)
    fg_m = alpha > 0.35
    if fg_m.sum() < 64:
        return Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")

    # 1. Separate LF directional luminance field across foreground & attenuate 60% of LF gradient
    y_lin = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    m_f = fg_m.astype(np.float32)
    num_y = cv2.GaussianBlur(y_lin * m_f, (65, 65), 24.0)
    den_y = np.maximum(cv2.GaussianBlur(m_f, (65, 65), 24.0), 1e-4)
    lf_y = num_y / den_y
    y_mean = max(0.06, float(lf_y[fg_m].mean()))
    rel_lf = np.clip(lf_y / y_mean, 0.55, 1.85)
    # Undo 60% of low-frequency directional lighting variation cleanly inside mask
    inv_shade = np.clip(rel_lf ** (-0.60), 0.78, 1.28)
    inv_shade = np.where(fg_m, inv_shade, 1.0)[..., None]
    neut_lin = np.clip(lin * inv_shade, 0.0, 1.0)

    # 2. Restrained D65 white-balance neutralization (only on non-extreme neutrals/midtones)
    mid_m = fg_m & (y_lin > 0.12) & (y_lin < 0.85)
    if mid_m.sum() >= 64:
        rgb_m = neut_lin[mid_m].mean(axis=0)
        wb = rgb_m.mean() / np.maximum(rgb_m, 1e-3)
        wb_gain = np.clip(1.0 + 0.45 * (wb - 1.0), 0.88, 1.14).astype(np.float32)
        neut_lin = np.clip(neut_lin * np.where(fg_m[..., None], wb_gain[None, None, :], 1.0), 0.0, 1.0)

    # 3. For transparent_liquid, blend 12% LF interior toward neutral bright studio backdrop (HF bubbles intact!)
    if material_tier == "transparent_liquid":
        lf_t = cv2.GaussianBlur(neut_lin, (19, 19), 6.0)
        hf_t = neut_lin - lf_t
        studio_neutral = np.full_like(lf_t, 0.68)
        tr_w = (np.clip((alpha - 0.15) / 0.85, 0.0, 1.0) * 0.12)[..., None]
        neut_lin = np.clip((1.0 - tr_w) * lf_t + tr_w * studio_neutral + hf_t, 0.0, 1.0)

    srgb = np.where(neut_lin <= 0.0031308, neut_lin * 12.92, 1.055 * (np.clip(neut_lin, 0.0, 1.0) ** (1.0 / 2.4)) - 0.055)
    return Image.fromarray(np.clip(srgb * 255.0, 0, 255).astype(np.uint8), mode="RGB")


def _precache_p1_dataset(
    pipe: Any,
    records: List[Dict[str, Any]],
    cache_dir: Path,
    device: torch.device,
    resolution: int = 1024,
) -> Tuple[Path, Dict[str, torch.Tensor], List[Dict[str, Any]]]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    lat_dir = cache_dir / "latents"
    lat_dir.mkdir(parents=True, exist_ok=True)
    prompt_cache_path = cache_dir / "prompt_embeds_v44.pt"
    manifest_path = cache_dir / "cached_manifest.jsonl"

    if prompt_cache_path.exists():
        prompt_cache: Dict[str, torch.Tensor] = torch.load(prompt_cache_path, map_location="cpu", weights_only=True)
        print(f"[P1 CACHE] Loaded prompt embeds ({len(prompt_cache)})", flush=True)
    else:
        uniq_prompts = sorted({""} | {r["scene_prompt"] for r in records})
        print(f"[P1 CACHE] Encoding {len(uniq_prompts)} unique clean prompts...", flush=True)
        t_c = time.time()
        prompt_cache = {}
        with torch.no_grad():
            for i in range(0, len(uniq_prompts), 32):
                chunk = uniq_prompts[i : i + 32]
                embs, _ = pipe.encode_prompt(
                    prompt=list(chunk),
                    do_classifier_free_guidance=False,
                    device=device,
                    max_sequence_length=256,
                )
                for p_txt, emb in zip(chunk, embs):
                    prompt_cache[p_txt] = emb.detach().to("cpu", dtype=torch.bfloat16)
        torch.save(prompt_cache, prompt_cache_path)
        print(f"[P1 CACHE] Saved {len(prompt_cache)} prompt embeds in {time.time()-t_c:.1f}s", flush=True)

    if hasattr(pipe, "text_encoder") and pipe.text_encoder is not None:
        pipe.text_encoder.to("cpu")
        del pipe.text_encoder
        gc.collect()
        torch.cuda.empty_cache()

    res = int(resolution)
    hl, wl = res // 8, res // 8
    vae = pipe.vae
    shift_f = float(vae.config.shift_factor)
    scale_f = float(vae.config.scaling_factor)

    @torch.no_grad()
    def encode_img(im: Image.Image) -> torch.Tensor:
        arr = np.array(im.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=vae.dtype)
        return ((vae.encode(t).latent_dist.mode() - shift_f) * scale_f).squeeze(0).to("cpu", dtype=torch.float16)

    if manifest_path.exists():
        prev = load_jsonl(manifest_path)
        if len(prev) == len(records) and all(Path(x["cache_pt"]).exists() for x in prev):
            print(f"[P1 CACHE] Reusing complete latent cache ({len(prev)} samples)", flush=True)
            return cache_dir, prompt_cache, prev

    cached_items: List[Dict[str, Any]] = []
    t_v = time.time()
    for idx, r in enumerate(records):
        sid = r["sample_id"]
        pt_path = lat_dir / f"{sid}.pt"
        tbs = r.get("text_boxes", [])
        inpaint_bxs = r.get("inpainted_boxes", [])
        if not pt_path.exists():
            tgt = Image.open(r["target_image_path"]).convert("RGB").resize((res, res), Image.BICUBIC)
            alpha = (np.array(Image.open(r["alpha_mask_path"]).convert("L").resize((res, res), Image.BILINEAR), dtype=np.float32) / 255.0).clip(0.0, 1.0)
            ys, xs = np.where(alpha > 0.35)
            if len(xs) >= 16:
                px_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            else:
                pb = r["product_bbox"]
                px_bbox = (int(pb[0] * res), int(pb[1] * res), int(pb[2] * res), int(pb[3] * res))

            stype = r.get("support_type", "tabletop")
            mat_tier = r.get("material_tier", "opaque_diffuse")
            stratum = r.get("p1_stratum", "grounded_physics")
            bleed_s = 2.5 if stype == "hollow" else 4.5

            decont_arr = decontaminate_cutout_rgb(tgt, alpha, solid_thresh=0.88, bleed_sigma=3.0)
            decont_pil = Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")
            neut_pil = _neutralize_foreground_physics(decont_arr, alpha, mat_tier)

            halo_raw = make_halo_free_product_canvas(decont_pil, alpha, bleed_sigma=bleed_s)
            halo_neut = make_halo_free_product_canvas(neut_pil, alpha, bleed_sigma=bleed_s)

            x0_tgt = encode_img(tgt)
            x0_prod_raw = encode_img(halo_raw)
            x0_prod_neut = encode_img(halo_neut)

            phys_np = build_route2_physical_masks(alpha, px_bbox, support_type=stype)
            phys_t = torch.from_numpy(phys_np).unsqueeze(0).float()
            phys_lat = F.interpolate(phys_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)

            a_lat = phys_lat[:, 0:1]
            hollow_lat = phys_lat[:, 1:2]
            recv_lat = phys_lat[:, 2:3]
            contact_lat = phys_lat[:, 3:4]

            m_prod = (a_lat > 0.35).float()
            m_ero2 = (1.0 - F.max_pool2d(1.0 - m_prod, kernel_size=5, stride=1, padding=2)).clamp(0.0, 1.0)
            m_dil2 = F.max_pool2d(m_prod, kernel_size=5, stride=1, padding=2).clamp(0.0, 1.0)
            rim_band = (m_dil2 - m_ero2).clamp(0.0, 1.0)
            ext_bg = (1.0 - m_dil2).clamp(0.0, 1.0)

            # Roundtable-ratified w_map: 4.0x shadow/contact, 3.0x rim, 2.5x glass body, 1.5-2.0x bg, 0.15x opaque core!
            bg_w = 2.0 if stratum == "single_apparel_wall" else 1.5
            if mat_tier == "transparent_liquid":
                core_w = 2.5 * m_ero2
            else:
                core_w = 0.15 * m_ero2

            horizon_band = (4.0 * recv_lat * (1.0 - recv_lat)).clamp(0.0, 1.0)
            shadow_zone = torch.clamp(contact_lat * 1.3 + 0.55 * horizon_band * ext_bg, 0.0, 1.0)

            w_map = torch.ones_like(a_lat) * 1.0
            w_map = torch.where(m_ero2 > 0.5, core_w, w_map)
            w_map = torch.where(ext_bg > 0.5, torch.full_like(w_map, bg_w), w_map)
            w_map = torch.maximum(w_map, 3.0 * rim_band)
            w_map = torch.maximum(w_map, 2.5 * hollow_lat)
            w_map = torch.maximum(w_map, 4.0 * shadow_zone)
            # Strict mean=1.0 per-image normalization so gradients don't scale with object size!
            core_excl = (m_ero2 * (0.0 if mat_tier == "transparent_liquid" else 1.0))
            if tbs:
                t_excl = build_text_exclusion_mask_lat(tbs, hl, wl, hflip=False, pad_cells=2)
                t_mask = 1.0 - torch.from_numpy(t_excl).unsqueeze(0).unsqueeze(0).float()
                w_map = w_map * t_mask
                core_excl = core_excl * t_mask
            elif inpaint_bxs:
                # Inpainted patches are 100% text-free visually; gently downweight to 0.20x instead of learning smooth inpaint!
                inp_specs = [{"bbox": b} for b in inpaint_bxs]
                t_excl = build_text_exclusion_mask_lat(inp_specs, hl, wl, hflip=False, pad_cells=2)
                t_mask = 1.0 - 0.80 * torch.from_numpy(t_excl).unsqueeze(0).unsqueeze(0).float()
                w_map = w_map * t_mask
                core_excl = core_excl * t_mask
            w_map = w_map / w_map.mean().clamp_min(1e-4)

            torch.save(
                {
                    "x0_tgt": x0_tgt,
                    "x0_prod_raw": x0_prod_raw,
                    "x0_prod_neut": x0_prod_neut,
                    "phys_lat": phys_lat.squeeze(0).to(torch.float16),
                    "w_map": w_map.squeeze(0).to(torch.float16),
                    "core_mask": core_excl.squeeze(0).to(torch.float16),
                },
                pt_path,
            )

        cached_items.append({
            "sample_id": sid,
            "scene_prompt": r["scene_prompt"],
            "sampling_weight": float(r.get("sampling_weight", 1.0)),
            "cache_pt": str(pt_path),
            "p1_stratum": r.get("p1_stratum", "grounded_physics"),
            "has_text_boxes": bool(tbs or inpaint_bxs),
        })
        if (idx + 1) % 200 == 0:
            print(f"[P1 CACHE] Encoded {idx+1}/{len(records)} latents ({time.time()-t_v:.1f}s)", flush=True)

    manifest_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in cached_items) + "\n", encoding="utf-8")
    print(f"[P1 CACHE] Complete: {len(cached_items)} items in {time.time()-t_v:.1f}s", flush=True)
    return cache_dir, prompt_cache, cached_items


def main() -> None:
    parser = argparse.ArgumentParser(description="Train V4.4 P1 Physics LoRA (Frozen 6B + Frozen Spatial V2, r=8)")
    parser.add_argument("--base-model", default=default_model_path("Tongyi-MAI/Z-Image"))
    parser.add_argument("--frozen-spatial", default=default_output_path("exp_route2_v2_spatial/checkpoints/final_ema"))
    parser.add_argument("--train-manifest", default=default_data_path("ecom_p1_v44_data/train_p1_v44.jsonl"))
    parser.add_argument("--cache-dir", default=default_output_path("ecom_p1_v44_cache"))
    parser.add_argument("--out-dir", default=default_output_path("exp_route2_v44_p1_physics_lora"))
    parser.add_argument("--oss-dir", default="")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--lora-rank", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=160)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr-lora", type=float, default=8.0e-5)
    parser.add_argument("--warmup-steps", type=int, default=15)
    parser.add_argument("--ema-decay", type=float, default=0.985)
    parser.add_argument("--save-every", type=int, default=80)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = configure_rocm_environment()
    print("[P1 LORA] Device:", json.dumps(get_device_summary(), ensure_ascii=False), flush=True)

    out_dir = Path(args.out_dir)
    oss_dir = Path(args.oss_dir) if args.oss_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if oss_dir is not None:
        oss_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(Path(args.train_manifest))
    print(f"[P1 LORA] Loaded {len(records)} curated physics records", flush=True)

    from diffusers import ZImagePipeline

    pipe = ZImagePipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    pipe.to(device)
    _, prompt_cache, cached_items = _precache_p1_dataset(
        pipe, records, Path(args.cache_dir), device=device, resolution=args.resolution
    )

    transformer = pipe.transformer
    del pipe.vae
    del pipe
    gc.collect()
    torch.cuda.empty_cache()

    # Strictly FREEZE BOTH 6B Base DiT AND Spatial V2!
    transformer.requires_grad_(False)
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()
    else:
        transformer.gradient_checkpointing = True
    transformer.train()

    spatial_v2 = load_route2_spatial_conditioner(args.frozen_spatial, device=device, dtype=torch.bfloat16)
    spatial_v2.requires_grad_(False)
    spatial_v2.eval()

    lora_params = inject_route2_lora(transformer, rank=args.lora_rank, alpha=float(args.lora_rank))
    n_lora_m = sum(p.numel() for p in lora_params) / 1e6
    print(f"[P1 LORA] Spatial V2 FROZEN | Attn-only LoRA r={args.lora_rank} trainable={n_lora_m:.2f}M", flush=True)

    named_trainable = [(k, p) for k, p in transformer.named_parameters() if p.requires_grad]
    ema = CpuLoRAEMA(named_trainable, decay=args.ema_decay)

    optimizer = torch.optim.AdamW(lora_params, lr=args.lr_lora, betas=(0.9, 0.999), weight_decay=1.0e-2)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    weights = [x["sampling_weight"] for x in cached_items]
    hl = wl = args.resolution // 8

    t_pl = time.time()
    ram_cache: Dict[str, Dict[str, torch.Tensor]] = {
        it["sample_id"]: torch.load(it["cache_pt"], map_location="cpu", weights_only=True)
        for it in cached_items
    }
    print(f"[P1 CACHE] Preloaded {len(ram_cache)} latent dicts in {time.time() - t_pl:.1f}s", flush=True)

    def load_batch(chosen: List[Dict[str, Any]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        x0_l, mx_l, phys_l, w_l, cm_l, cap_l = [], [], [], [], [], []
        for it in chosen:
            d = ram_cache[it["sample_id"]]
            x0_t = d["x0_tgt"].float()
            # 80% physics-neutralized (continuous 0.7..1.0 mix), 20% clean raw
            u_neut = random.uniform(0.70, 1.0) if random.random() < 0.80 else 0.0
            x0_p = (1.0 - u_neut) * d["x0_prod_raw"].float() + u_neut * d["x0_prod_neut"].float()
            phys = d["phys_lat"].float()
            w_m = d["w_map"].float()
            c_m = d["core_mask"].float()

            if (not it.get("has_text_boxes", False)) and random.random() < 0.5:
                x0_t = torch.flip(x0_t, dims=[2])
                x0_p = torch.flip(x0_p, dims=[2])
                phys = torch.flip(phys, dims=[2])
                w_m = torch.flip(w_m, dims=[2])
                c_m = torch.flip(c_m, dims=[2])

            a_lat = phys[0:1]
            x0_l.append(x0_t.unsqueeze(0))
            mx_l.append((x0_p * a_lat).unsqueeze(0))
            phys_l.append(phys.unsqueeze(0))
            w_l.append(w_m.unsqueeze(0))
            cm_l.append(c_m.unsqueeze(0))
            pk = "" if random.random() < 0.10 else it["scene_prompt"]
            cap_l.append(prompt_cache[pk].to(device=device, dtype=torch.bfloat16))

        return (
            torch.cat(x0_l, dim=0).to(device=device),
            torch.cat(mx_l, dim=0).to(device=device),
            torch.cat(phys_l, dim=0).to(device=device),
            torch.cat(w_l, dim=0).to(device=device),
            torch.cat(cm_l, dim=0).to(device=device),
            cap_l,
        )

    def save_lora_ckpt(tag: str) -> Path:
        ckpt_dir = out_dir / "checkpoints" / tag
        bak = ema.swap_into()
        try:
            save_route2_lora(transformer, ckpt_dir, rank=args.lora_rank, alpha=float(args.lora_rank))
        finally:
            ema.restore_from(bak)
        return ckpt_dir

    history: List[Dict[str, Any]] = []
    acc = {"tot": 0.0, "phys": 0.0, "hf": 0.0, "n": 0}
    t_loop = time.time()

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        s_tot, s_phys, s_hf = 0.0, 0.0, 0.0

        for _ in range(args.grad_accum):
            chosen = random.choices(cached_items, weights=weights, k=args.micro_batch_size)
            x0_b, mx_b, phys_b, w_b, core_b, cap_list = load_batch(chosen)
            bsz = x0_b.shape[0]

            u = torch.randn((bsz,), device=device, dtype=torch.float32)
            sigma = torch.sigmoid(u).clamp(0.02, 0.98)
            sig_4d = sigma.view(bsz, 1, 1, 1)
            eps = torch.randn_like(x0_b)
            x_t = (1.0 - sig_4d) * x0_b + sig_4d * eps
            v_target = x0_b - eps
            t_z = (1.0 - sigma).to(device=device, dtype=torch.float32)

            unified_seq_len = compute_zimage_unified_seq_len(hl, wl, cap_list)
            lat_list = list(x_t.to(dtype=torch.bfloat16).unsqueeze(2).unbind(dim=0))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    block_samples = spatial_v2.compute_block_samples(
                        masked_x0_prod=mx_b,
                        phys_masks_lat=phys_b,
                        unified_seq_len=unified_seq_len,
                        conditioning_scale=1.0,
                        out_dtype=torch.bfloat16,
                    )
                out_list = transformer(
                    lat_list,
                    t_z,
                    cap_list,
                    controlnet_block_samples=block_samples,
                    return_dict=False,
                )[0]
                pred = torch.stack([o.squeeze(1) for o in out_list], dim=0).float()

            mse_map = (pred - v_target).pow(2).mean(dim=1, keepdim=True)
            loss_w = (mse_map * w_b).sum() / w_b.sum().clamp_min(1.0)

            # High-frequency gradient retention loss inside opaque core (protects VOX textures!)
            dx_p, dy_p = pred[:, :, :, 1:] - pred[:, :, :, :-1], pred[:, :, 1:, :] - pred[:, :, :-1, :]
            dx_t, dy_t = v_target[:, :, :, 1:] - v_target[:, :, :, :-1], v_target[:, :, 1:, :] - v_target[:, :, :-1, :]
            cx = core_b[:, :, :, 1:] * core_b[:, :, :, :-1]
            cy = core_b[:, :, 1:, :] * core_b[:, :, :-1, :]
            loss_hf = 0.5 * (
                ((dx_p - dx_t).abs().mean(dim=1, keepdim=True) * cx).sum() / cx.sum().clamp_min(1.0)
                + ((dy_p - dy_t).abs().mean(dim=1, keepdim=True) * cy).sum() / cy.sum().clamp_min(1.0)
            )
            loss = loss_w + 0.25 * loss_hf

            phys_mask = (w_b >= 2.0).float()
            loss_phys = (mse_map * phys_mask).sum() / phys_mask.sum().clamp_min(1.0)

            (loss / float(args.grad_accum)).backward()
            s_tot += float(loss.item()) / args.grad_accum
            s_phys += float(loss_phys.item()) / args.grad_accum
            s_hf += float(loss_hf.item()) / args.grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        if not math.isfinite(gn):
            raise RuntimeError(f"Non-finite grad_norm={gn} at step {step}")
        optimizer.step()
        scheduler.step()
        ema.update()

        acc["tot"] += s_tot
        acc["phys"] += s_phys
        acc["hf"] += s_hf
        acc["n"] += 1

        if step == 1 or step % args.log_every == 0:
            nr = max(1, acc["n"])
            vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "step": step,
                "loss_tot": round(acc["tot"] / nr, 4),
                "loss_phys": round(acc["phys"] / nr, 4),
                "loss_hf": round(acc["hf"] / nr, 4),
                "grad_norm": round(gn, 3),
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
                "vram_gib": round(vram_g, 1),
                "elapsed_min": round((time.time() - t_loop) / 60.0, 2),
            }
            history.append(rec)
            (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(
                f"[P1 LORA {step:3d}/{args.max_steps}] tot={rec['loss_tot']:.4f} phys={rec['loss_phys']:.4f} "
                f"hf={rec['loss_hf']:.4f} gn={rec['grad_norm']:.2f} vram={rec['vram_gib']:.1f}G | {rec['elapsed_min']:.1f}m",
                flush=True,
            )
            acc = {"tot": 0.0, "phys": 0.0, "hf": 0.0, "n": 0}

        if step % args.save_every == 0 and step < args.max_steps:
            ck = save_lora_ckpt(f"step_{step:04d}")
            print(f"[P1 LORA] Saved EMA checkpoint -> {ck}", flush=True)

    final_ck = save_lora_ckpt("final_ema")
    summary = {
        "train_samples": len(cached_items),
        "frozen_spatial": str(args.frozen_spatial),
        "lora_rank": args.lora_rank,
        "lora_params_m": round(n_lora_m, 2),
        "max_steps": args.max_steps,
        "eff_batch_size": args.micro_batch_size * args.grad_accum,
        "final_loss": history[-1] if history else {},
        "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 1),
        "total_minutes": round((time.time() - t0) / 60.0, 2),
        "final_ckpt": str(final_ck),
    }
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if oss_dir is not None:
        shutil.copy2(out_dir / "train_history.json", oss_dir / "train_history.json")
        shutil.copy2(out_dir / "train_summary.json", oss_dir / "train_summary.json")
        oss_ck = oss_dir / "checkpoints" / "final_ema"
        if oss_ck.exists():
            shutil.rmtree(oss_ck)
        shutil.copytree(final_ck, oss_ck)
    print("[P1 LORA TRAINING COMPLETE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
