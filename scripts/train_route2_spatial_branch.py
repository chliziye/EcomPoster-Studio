"""Train Route 2 V2 Lightweight 4-Channel Physical-Scene Conditioning Branch (Week 2 P1).

Trains ONLY `Route2SpatialConditioner` (7.40M params, zero-init into frozen Z-Image 6B layers 0,5,10,15)
on clean real commercial scenes (`train_route2.jsonl`, 2x sampling weight on text-free Subjects200k):
  1. Zero background leakage: encodes `halo_free_train` (product pixels only!) -> `masked_x0_prod = x0_prod * a_lat`
     matching inference 100%!
  2. Zero destructive color jitter: uses physically exact random horizontal flip (`p=0.5`) only!
  3. Clean scene prompts (strips any marketing text clauses + 10% empty prompt for CFG alignment) +
     zero FM loss weight inside `layout.text_boxes` so the spatial branch NEVER learns to paint text!
  4. Physical-region Flow-Matching loss weighting:
       1.0 (base bg) + 1.5 * product_alpha + 2.5 * hollow_visible_bg + 2.5 * (contact_feet + horizon_band)
     directly fixing floor/tabletop horizon alignment (`subj200k_00112`) and hollow-chair background coherence!
"""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F

from ecom_render.inference.analytical_shadow import (
    classify_support_type,
    decontaminate_cutout_rgb,
)
from ecom_render.inference.route2_engine import make_halo_free_product_canvas
from ecom_render.models.route2_spatial_branch import (
    Route2SpatialConditioner,
    build_route2_physical_masks,
    compute_zimage_unified_seq_len,
    save_route2_spatial_conditioner,
)
from ecom_render.eval.benchmark_utils import clean_scene_prompt, load_jsonl
from ecom_render.utils import configure_rocm_environment, get_device_summary
from ecom_render.utils.paths import default_data_path, default_model_path, default_output_path


def build_text_exclusion_mask_lat(
    text_boxes: List[Dict[str, Any]],
    hl: int,
    wl: int,
    hflip: bool = False,
    pad_cells: int = 2,
) -> np.ndarray:
    """Return [hl, wl] float32 mask with 1.0 inside dilated poster text boxes (0.0 elsewhere)."""
    m = np.zeros((hl, wl), dtype=np.float32)
    for tb in text_boxes:
        bx1, by1, bx2, by2 = [float(v) for v in tb["bbox"]]
        if hflip:
            bx1, bx2 = 1.0 - bx2, 1.0 - bx1
        x1 = max(0, int(math.floor(bx1 * wl)) - pad_cells)
        y1 = max(0, int(math.floor(by1 * hl)) - pad_cells)
        x2 = min(wl, int(math.ceil(bx2 * wl)) + pad_cells)
        y2 = min(hl, int(math.ceil(by2 * hl)) + pad_cells)
        if x2 > x1 and y2 > y1:
            m[y1:y2, x1:x2] = 1.0
    return m


class CpuEma:
    def __init__(self, mod: torch.nn.Module, decay: float = 0.990) -> None:
        self.decay = float(decay)
        self.shadow = {k: v.detach().to("cpu", dtype=torch.float32).clone() for k, v in mod.state_dict().items()}

    @torch.no_grad()
    def update(self, mod: torch.nn.Module) -> None:
        for k, v in mod.state_dict().items():
            self.shadow[k].mul_(self.decay).add_(v.detach().to("cpu", dtype=torch.float32), alpha=1.0 - self.decay)

    @torch.no_grad()
    def swap_into(self, mod: torch.nn.Module) -> Dict[str, torch.Tensor]:
        bak = {k: v.detach().clone() for k, v in mod.state_dict().items()}
        dev = next(mod.parameters()).device
        dt = next(mod.parameters()).dtype
        mod.load_state_dict({k: v.to(device=dev, dtype=dt) for k, v in self.shadow.items()}, strict=True)
        return bak

    @torch.no_grad()
    def restore_from(self, mod: torch.nn.Module, bak: Dict[str, torch.Tensor]) -> None:
        mod.load_state_dict(bak, strict=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Route 2 V2 4-Channel Physical-Scene Conditioning Branch")
    parser.add_argument("--base-model", default=default_model_path("Tongyi-MAI/Z-Image"))
    parser.add_argument("--train-manifest", default=default_data_path("ecom_route2/train_route2.jsonl"))
    parser.add_argument("--out-dir", default=default_output_path("exp_route2_v2_spatial"))
    parser.add_argument("--oss-dir", default="")
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.0e-4)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--ema-decay", type=float, default=0.990)
    parser.add_argument("--save-every", type=int, default=150)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=202612)
    args = parser.parse_args()

    t0 = time.time()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = configure_rocm_environment()
    print("[R2-V2] Device:", json.dumps(get_device_summary(), ensure_ascii=False), flush=True)

    out_dir = Path(args.out_dir)
    oss_dir = Path(args.oss_dir) if args.oss_dir else None
    out_dir.mkdir(parents=True, exist_ok=True)
    if oss_dir is not None:
        oss_dir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(Path(args.train_manifest))
    # Keep only valid image + mask records
    valid_recs: List[Dict[str, Any]] = []
    for r in records:
        if Path(r["target_image_path"]).exists() and Path(r["alpha_mask_path"]).exists():
            cp = clean_scene_prompt(r.get("scene_prompt") or r.get("prompt") or "", r.get("source_dataset", "subjects200k_scene"))
            import re as _re
            cp = _re.sub(r"[，,]?画面[^，。]*?(?:大字|小字|标题|副标题|文字)[^，。]*", "", cp)
            cp = _re.sub(r'[，,]?[^，。]*?[“"][^”"]+[”"][^，。]*', "", cp)
            cp = _re.sub(r"[，,]?(?:严格要求|禁止出现|字体清晰|字形规范)[^，。]*", "", cp).strip(" ，,。")
            r["_clean_prompt"] = cp if cp else "极简商业广告棚拍场景，柔和自然光影，8k超清" 
            valid_recs.append(r)
    print(f"[R2-V2] Loaded {len(valid_recs)} valid Route 2 scenes", flush=True)

    # 2x sampling weight on clean text-free Subjects200k scenes (rich real floor/tabletop horizons & hollow objects!)
    weights = [2.0 if r["source_dataset"] == "subjects200k_scene" else 1.0 for r in valid_recs]

    from diffusers import ZImagePipeline
    pipe = ZImagePipeline.from_pretrained(args.base_model, torch_dtype=torch.bfloat16)
    pipe.to(device)

    # 1. Pre-cache all unique clean scene prompt embeddings (including "" for CFG dropout), then free text_encoder!
    cache_path = out_dir / "prompt_embeds_r2v2.pt"
    if cache_path.exists():
        prompt_cache: Dict[str, torch.Tensor] = torch.load(cache_path, map_location="cpu", weights_only=False)
        print(f"[R2-V2 CACHE] Loaded {len(prompt_cache)} cached prompt embeds", flush=True)
    else:
        uniq_prompts = sorted({""} | {r["_clean_prompt"] for r in valid_recs})
        print(f"[R2-V2 CACHE] Encoding {len(uniq_prompts)} unique clean scene prompts...", flush=True)
        prompt_cache = {}
        t_c = time.time()
        bs_enc = 32
        with torch.no_grad():
            for i in range(0, len(uniq_prompts), bs_enc):
                batch_p = uniq_prompts[i : i + bs_enc]
                embeds, _ = pipe.encode_prompt(
                    prompt=list(batch_p),
                    do_classifier_free_guidance=False,
                    device=device,
                    max_sequence_length=256,
                )
                for p_txt, emb in zip(batch_p, embeds):
                    prompt_cache[p_txt] = emb.detach().to("cpu", dtype=torch.bfloat16)
        torch.save(prompt_cache, cache_path)
        print(f"[R2-V2 CACHE] Saved {len(prompt_cache)} prompts in {time.time() - t_c:.1f}s", flush=True)

    # Free Qwen3 text_encoder VRAM (~14GB) since prompts are pre-cached!
    pipe.text_encoder.to("cpu")
    del pipe.text_encoder
    torch.cuda.empty_cache()

    transformer = pipe.transformer
    vae = pipe.vae
    transformer.requires_grad_(False)
    vae.requires_grad_(False)
    transformer.eval()
    vae.eval()
    # Enable gradient checkpointing on frozen DiT so backward passes from layer 29 -> layer 0 stay <32GB VRAM at 1024^2!
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()
    else:
        transformer.gradient_checkpointing = True

    # Build trainable fp32 Route2SpatialConditioner (zero-initialized -> exact 0.0 at step 0!)
    spatial_mod = Route2SpatialConditioner(in_channels=20, feat_dim=256, dit_dim=3840, inject_layers=(0, 5, 10, 15))
    spatial_mod.to(device=device, dtype=torch.float32).train()
    n_params = sum(p.numel() for p in spatial_mod.parameters())
    print(f"[R2-V2] Trainable Route2SpatialConditioner: {n_params / 1e6:.2f}M params (frozen 6B DiT)", flush=True)

    optimizer = torch.optim.AdamW(
        spatial_mod.parameters(),
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=args.weight_decay,
    )
    ema = CpuEma(spatial_mod, decay=args.ema_decay)

    def lr_lambda(step_idx: int) -> float:
        if step_idx < args.warmup_steps:
            return float(step_idx + 1) / float(max(1, args.warmup_steps))
        prog = float(step_idx - args.warmup_steps) / float(max(1, args.max_steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    res = int(args.resolution)
    hl, wl = res // 8, res // 8
    shift_f = float(vae.config.shift_factor)
    scale_f = float(vae.config.scaling_factor)

    @torch.no_grad()
    def encode_pil_to_lat(pil_img: Image.Image) -> torch.Tensor:
        arr = np.array(pil_img.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=vae.dtype)
        lat = (vae.encode(t).latent_dist.mode() - shift_f) * scale_f
        return lat.float()

    def prepare_single_item(rec: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        tgt = Image.open(rec["target_image_path"]).convert("RGB").resize((res, res), Image.BICUBIC)
        alpha_im = Image.open(rec["alpha_mask_path"]).convert("L").resize((res, res), Image.BILINEAR)
        alpha_np = (np.array(alpha_im, dtype=np.float32) / 255.0).clip(0.0, 1.0)

        hflip = random.random() < 0.5
        if hflip:
            tgt = tgt.transpose(Image.FLIP_LEFT_RIGHT)
            alpha_np = np.ascontiguousarray(alpha_np[:, ::-1])

        ys, xs = np.where(alpha_np > 0.35)
        if len(xs) >= 16:
            px_bbox = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
        else:
            pb = rec["product_bbox"]
            px1, px2 = int(pb[0] * res), int(pb[2] * res)
            if hflip:
                px1, px2 = res - px2, res - px1
            px_bbox = (max(0, px1), max(0, int(pb[1] * res)), min(res, max(px1 + 16, px2)), min(res, max(int(pb[1] * res) + 16, int(pb[3] * res))))

        sinfo = classify_support_type(rec["sample_id"], rec["_clean_prompt"], alpha_np)
        stype = sinfo["support_type"]

        # Build ZERO-LEAKAGE halo-free product canvas (erases ALL scene background pixels, identical to inference!)
        decont_arr = decontaminate_cutout_rgb(tgt, alpha_np, solid_thresh=0.88, bleed_sigma=3.0)
        decont_pil = Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")
        bleed_s = 2.5 if stype == "hollow" else 5.0
        halo_free = make_halo_free_product_canvas(decont_pil, alpha_np, bleed_sigma=bleed_s)

        x0_tgt = encode_pil_to_lat(tgt)          # [1, 16, Hl, Wl]
        x0_prod = encode_pil_to_lat(halo_free)   # [1, 16, Hl, Wl]

        phys_np = build_route2_physical_masks(alpha_np, px_bbox, support_type=stype)  # [4, H, W]
        phys_t = torch.from_numpy(phys_np).unsqueeze(0).to(device=device, dtype=torch.float32)
        phys_lat = F.interpolate(phys_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)
        a_lat = phys_lat[:, 0:1]
        hollow_lat = phys_lat[:, 1:2]
        recv_lat = phys_lat[:, 2:3]
        contact_lat = phys_lat[:, 3:4]

        masked_x0_prod = x0_prod * a_lat

        # Physical region loss weights (prioritize product fidelity, hollow bg, horizon seam, and contact feet!)
        horizon_band = (4.0 * recv_lat * (1.0 - recv_lat)).clamp(0.0, 1.0)
        w_map = 1.0 + 1.5 * a_lat + 2.5 * hollow_lat + 2.5 * (contact_lat + horizon_band).clamp(0.0, 1.5)

        # Exclude poster text regions from FM loss so branch NEVER learns to paint background text!
        tbs = rec.get("layout", {}).get("text_boxes", [])
        if tbs:
            t_excl = build_text_exclusion_mask_lat(tbs, hl, wl, hflip=hflip, pad_cells=2)
            t_excl_t = torch.from_numpy(t_excl).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
            w_map = w_map * (1.0 - t_excl_t)

        # 10% empty prompt dropout for CFG unconditional alignment
        p_key = "" if random.random() < 0.10 else rec["_clean_prompt"]
        cap_emb = prompt_cache[p_key].to(device=device, dtype=torch.bfloat16)
        return x0_tgt, masked_x0_prod, phys_lat, w_map, cap_emb

    def save_ckpt(tag: str, use_ema: bool = True) -> Path:
        d = out_dir / "checkpoints" / tag
        bak = ema.swap_into(spatial_mod) if use_ema else None
        try:
            save_route2_spatial_conditioner(spatial_mod, d, save_dtype=torch.bfloat16)
        finally:
            if bak is not None:
                ema.restore_from(spatial_mod, bak)
        return d

    history: List[Dict[str, Any]] = []
    running = {"tot": 0.0, "base": 0.0, "phys": 0.0, "n": 0}
    t_loop = time.time()

    for step in range(1, args.max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_tot, step_base, step_phys = 0.0, 0.0, 0.0

        for _ in range(args.grad_accum):
            chosen = random.choices(valid_recs, weights=weights, k=args.micro_batch_size)
            x0_list, mx_list, phys_list, w_list, cap_list = [], [], [], [], []
            for rec in chosen:
                x0_i, mx_i, pl_i, wm_i, cap_i = prepare_single_item(rec)
                x0_list.append(x0_i)
                mx_list.append(mx_i)
                phys_list.append(pl_i)
                w_list.append(wm_i)
                cap_list.append(cap_i)

            x0_b = torch.cat(x0_list, dim=0)       # [B, 16, Hl, Wl]
            mx_b = torch.cat(mx_list, dim=0)       # [B, 16, Hl, Wl]
            phys_b = torch.cat(phys_list, dim=0)   # [B, 4, Hl, Wl]
            w_b = torch.cat(w_list, dim=0)         # [B, 1, Hl, Wl]
            bsz = x0_b.shape[0]

            # Rectified Flow logit-normal sigma sampling (matching Z-Image native convention: x_t = (1-sigma)*x0 + sigma*eps)
            u = torch.randn((bsz,), device=device, dtype=torch.float32)
            sigma = torch.sigmoid(u).clamp(0.02, 0.98)
            sig_4d = sigma.view(bsz, 1, 1, 1)
            eps = torch.randn_like(x0_b)
            x_t = (1.0 - sig_4d) * x0_b + sig_4d * eps
            # Z-Image transformer convention: predicts -v_target where v_target = eps - x0 => target = x0 - eps!
            v_target = (x0_b - eps)
            t_z = (1.0 - sigma).to(device=device, dtype=torch.float32)

            unified_seq_len = compute_zimage_unified_seq_len(hl, wl, cap_list)
            lat_in = x_t.to(dtype=torch.bfloat16).unsqueeze(2)
            lat_list = list(lat_in.unbind(dim=0))

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                block_samples = spatial_mod.compute_block_samples(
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

            mse_map = (pred - v_target).pow(2).mean(dim=1, keepdim=True)  # [B, 1, Hl, Wl]
            loss_w = (mse_map * w_b).sum() / w_b.sum().clamp_min(1.0)
            loss_base = mse_map.mean()
            phys_mask = (w_b > 1.5).float()
            loss_phys = (mse_map * phys_mask).sum() / phys_mask.sum().clamp_min(1.0)

            (loss_w / float(args.grad_accum)).backward()
            step_tot += float(loss_w.item()) / args.grad_accum
            step_base += float(loss_base.item()) / args.grad_accum
            step_phys += float(loss_phys.item()) / args.grad_accum

        gn = float(torch.nn.utils.clip_grad_norm_(spatial_mod.parameters(), 1.0).item())
        optimizer.step()
        scheduler.step()
        ema.update(spatial_mod)

        running["tot"] += step_tot
        running["base"] += step_base
        running["phys"] += step_phys
        running["n"] += 1

        if step == 1 or step % args.log_every == 0:
            n_r = max(1, running["n"])
            vram_g = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec_log = {
                "step": step,
                "loss_tot": round(running["tot"] / n_r, 4),
                "loss_base": round(running["base"] / n_r, 4),
                "loss_phys": round(running["phys"] / n_r, 4),
                "proj_rms": round(spatial_mod.proj_rms(), 5),
                "grad_norm": round(gn, 3),
                "lr": round(float(scheduler.get_last_lr()[0]), 7),
                "vram_gib": round(vram_g, 1),
                "elapsed_min": round((time.time() - t_loop) / 60.0, 2),
            }
            history.append(rec_log)
            print(
                f"[R2-V2 {step:3d}/{args.max_steps}] tot={rec_log['loss_tot']:.4f} base={rec_log['loss_base']:.4f} "
                f"phys={rec_log['loss_phys']:.4f} proj_rms={rec_log['proj_rms']:.5f} gn={rec_log['grad_norm']:.2f} "
                f"vram={rec_log['vram_gib']:.1f}G | {rec_log['elapsed_min']:.1f}m",
                flush=True,
            )
            running = {"tot": 0.0, "base": 0.0, "phys": 0.0, "n": 0}

        if step % args.save_every == 0 and step < args.max_steps:
            ck = save_ckpt(f"step_{step:04d}", use_ema=True)
            print(f"[R2-V2] Saved EMA checkpoint -> {ck}", flush=True)

    final_ck = save_ckpt("final_ema", use_ema=True)
    summary = {
        "max_steps": args.max_steps,
        "resolution": res,
        "trainable_params_m": round(n_params / 1e6, 2),
        "final_proj_rms": round(spatial_mod.proj_rms(), 5),
        "final_ckpt": str(final_ck),
        "total_minutes": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "train_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Optional archive of checkpoints & summaries
    if oss_dir is not None:
        shutil.copy2(out_dir / "train_history.json", oss_dir / "train_history.json")
        shutil.copy2(out_dir / "train_summary.json", oss_dir / "train_summary.json")
        oss_ck = oss_dir / "checkpoints" / "final_ema"
        if oss_ck.exists():
            shutil.rmtree(oss_ck)
        shutil.copytree(final_ck, oss_ck)
    print("[R2-V2 COMPLETE]", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
