"""V4.0-P1 Series-Consistent Guided Multi-Ratio Vertical Outpaint Engine (`1:1` -> `3:4` & `9:16`).

Takes any winning `1:1` (`1024x1024`) Stage-1 commercial photograph and expands it seamlessly into:
  - `3:4`  (`896x1152`): Xiaohongshu / Taobao Feed main visual
  - `9:16` (`768x1344`): Douyin / Short-Video vertical cover
WITHOUT cropping the product, WITHOUT regenerating an unrelated room, and WITH 100% full-resolution
product placement + P1 bounded diffuse relighting + platform safe-zone headroom!
"""

from __future__ import annotations

import time
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ecom_render.inference.editorial_finish import apply_editorial_film_grade
from ecom_render.inference.fact_contract import ProductFactContract
from ecom_render.inference.relighting_v41 import apply_bounded_diffuse_relighting
from ecom_render.inference.route2_engine import place_product_on_canvas


RATIO_SPECS: Dict[str, Tuple[int, int, float]] = {
    # ratio_tag -> (target_w, target_h, center_y_offset_frac)
    # 896x1152 (3:4): 896x896 placed at y = 144..1040 (+144px top headroom, +112px bottom floor)
    "3:4": (896, 1152, 0.125),
    # 768x1344 (9:16): 768x768 placed at y = 256..1024 (+256px top above status bar, +320px bottom above Douyin CTA!)
    "9:16": (768, 1344, 0.190),
}


@torch.no_grad()
def expand_stage1_to_ratio(
    pipe: Any,
    stage1_1x1: Image.Image,
    product_rgba: Image.Image,
    safe_pbox_1x1: Tuple[float, float, float, float],
    ratio_tag: str,
    scene_prompt: str,
    negative_prompt: str,
    fact_contract: Optional[ProductFactContract] = None,
    light_meta: Optional[Dict[str, Any]] = None,
    grade_preset: str = "cool_museum",
    enforce_lowkey: bool = False,
    num_inference_steps: int = 16,
    guidance_scale: float = 4.0,
    seed: int = 2041,
) -> Tuple[Image.Image, np.ndarray, Tuple[int, int, int, int], Dict[str, Any]]:
    """Guided RePaint-Flow vertical outpaint preserving the exact `1:1` scene & product while extending top/bottom."""
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )

    t0 = time.perf_counter()
    assert ratio_tag in RATIO_SPECS, f"Unsupported ratio_tag: {ratio_tag}"
    tw, th, y_off_frac = RATIO_SPECS[ratio_tag]
    device = pipe._execution_device
    dtype = pipe.transformer.dtype

    # 1. Place resized `1:1` Stage-1 scene cleanly inside vertical canvas, edge-replicated for smooth VAE init!
    s1_w = tw
    s1_h = tw  # 1:1 square
    y0 = int(round(th * y_off_frac))
    y1 = min(th, y0 + s1_h)
    s1_res = stage1_1x1.convert("RGB").resize((s1_w, y1 - y0), Image.LANCZOS)
    s1_arr = np.array(s1_res, dtype=np.uint8)

    # Edge-replicated seed canvas (avoids harsh black/gray jump at y0 and y1 during VAE encode!)
    init_arr = np.zeros((th, tw, 3), dtype=np.uint8)
    init_arr[y0:y1, :, :] = s1_arr
    if y0 > 0:
        top_strip = np.median(s1_arr[:12, :, :], axis=0, keepdims=True).astype(np.uint8)
        init_arr[:y0, :, :] = np.broadcast_to(top_strip, (y0, tw, 3))
    if y1 < th:
        bot_strip = np.median(s1_arr[-12:, :, :], axis=0, keepdims=True).astype(np.uint8)
        init_arr[y1:, :, :] = np.broadcast_to(bot_strip, (th - y1, tw, 3))
    init_pil = Image.fromarray(init_arr, mode="RGB")

    # Map original `1:1` normalized product bbox into new `(tw, th)` normalized coordinates!
    px1_n, py1_n, px2_n, py2_n = safe_pbox_1x1
    new_pbox = (
        px1_n,
        (y0 + py1_n * (y1 - y0)) / float(th),
        px2_n,
        (y0 + py2_n * (y1 - y0)) / float(th),
    )
    placed_rgb, alpha_new, px_bbox_new = place_product_on_canvas(product_rgba, (tw, th), new_pbox, bg_color=(128, 128, 128))

    # 2. Build smooth anchor mask (`1.0` inside original 1:1 center minus 28px top/bottom seam feather; `0.0` in new extensions!)
    keep_mask = np.zeros((th, tw), dtype=np.float32)
    seam = 28
    keep_mask[min(th, y0 + seam) : max(0, y1 - seam), :] = 1.0
    # Always protect full product alpha inside anchor!
    keep_mask = np.maximum(keep_mask, (alpha_new > 0.35).astype(np.float32))
    keep_mask = cv2.GaussianBlur(keep_mask, (31, 31), 10.0)
    keep_mask = np.clip(keep_mask, 0.0, 1.0)

    # 3. VAE encode seed + 16-step RePaint-Flow vertical outpaint
    enc_gen = torch.Generator(device=device).manual_seed(seed)
    inp_t = pipe.image_processor.preprocess(init_pil, height=th, width=tw).to(device=device, dtype=pipe.vae.dtype)
    x0_init = ((retrieve_latents(pipe.vae.encode(inp_t), generator=enc_gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float()
    hl, wl = int(x0_init.shape[2]), int(x0_init.shape[3])

    m_t = torch.from_numpy(keep_mask).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    m_lat = F.interpolate(m_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)

    outpaint_prompt = (
        f"{scene_prompt}；上下竖向无缝延展同款纯净背景墙面与平坦地面，画面上方与底部延展区域保持极简连贯微肌理、"
        "无任何新增物体、无额外商品、无多余人物、无接缝无白边"
    )
    cap_in, _ = pipe.encode_prompt(
        prompt=[outpaint_prompt, negative_prompt],
        do_classifier_free_guidance=False,
        device=device,
        max_sequence_length=256,
    )

    gen_o = torch.Generator(device=device).manual_seed(seed + 13)
    eps_0 = pipe.prepare_latents(1, pipe.transformer.in_channels, th, tw, torch.float32, device, gen_o)
    latents = eps_0.clone()

    image_seq_len = (hl // 2) * (wl // 2)
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    sigmas = get_default_z_image_sigmas(num_inference_steps)
    timesteps, _ = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    for step_idx, t in enumerate(timesteps):
        sigma_t = float(pipe.scheduler.sigmas[step_idx].item())
        if sigma_t >= 0.16:
            x_known_t = (1.0 - sigma_t) * x0_init + sigma_t * eps_0
            latents = m_lat * x_known_t + (1.0 - m_lat) * latents

        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(2, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(2)

        out_list = pipe.transformer(lat_list, t_in, cap_in, return_dict=False)[0]
        pred = out_list[0].float() + guidance_scale * (out_list[0].float() - out_list[1].float())
        latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    dec_img = pipe.vae.decode(z_dec, return_dict=False)[0]
    outpainted = pipe.image_processor.postprocess(dec_img, output_type="pil")[0]

    # 4. Seamlessly restore crisp original `1:1` inner background (zero VAE blur!) + full-res P1-relit product cutout!
    op_arr = np.array(outpainted.convert("RGB"), dtype=np.float32)
    orig_full = init_arr.astype(np.float32)
    # Feather blend inner 1:1 center cleanly into outpainted top/bottom extensions
    blend_m = np.zeros((th, tw), dtype=np.float32)
    b_pad = 36
    blend_m[min(th, y0 + b_pad) : max(0, y1 - b_pad), :] = 1.0
    blend_m = cv2.GaussianBlur(blend_m, (41, 41), 14.0)[..., None]
    merged_bg = Image.fromarray(np.clip(blend_m * orig_full + (1.0 - blend_m) * op_arr, 0, 255).astype(np.uint8), mode="RGB")

    # Re-composite full-res cutout with identical P1 bounded diffuse relighting!
    relit_img, rel_rep = apply_bounded_diffuse_relighting(
        merged_bg, placed_rgb, alpha_new, px_bbox_new,
        fact_contract=fact_contract, light_meta=light_meta, enable_relighting=True,
    )
    final_s1 = apply_editorial_film_grade(
        relit_img, alpha_new, grade_preset=grade_preset,
        strict_pixel_lock=True, add_subtle_grain=True,
        light_dir_x=float((light_meta or {}).get("light_dir_x", 0.35)),
        enforce_lowkey=enforce_lowkey,
    )

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return final_s1, alpha_new, px_bbox_new, {
        "ratio_tag": ratio_tag,
        "size": [tw, th],
        "outpaint_ms": elapsed_ms,
        "relight": rel_rep,
    }
