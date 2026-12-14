"""Route 2 Unified Subject-Preserving Product + V4-DPOP Pixel-Aligned Chinese Typography Engine.

Supports 4 benchmarkable generation modes on the exact same Z-Image 6B + V4-DPOP-EMA ControlNet:
  1. Naive Copy-Paste Baseline: generate poster with V4-DPOP, paste RGBA cutout on top (no shadows/relighting).
  2. Unconstrained SDEdit Baseline: composite cutout on neutral canvas, run img2img (drifts logos/geometry).
  3. Route 2 Unified (Zero-Shot OR Trained Harmonization LoRA):
       - Edge-bleed halo-free VAE encoding of the real product cutout (eliminates gray/white edge halos!).
       - Dual-Zone Consistent-Noise RePaint-Flow Latent Anchoring:
           * Early steps (0..45%): full silhouette locked so tabletop perspective & grounded shadows form cleanly.
           * Mid steps (45..78%): outer 8px rim released to absorb scene bounce light & natural occlusion.
           * Late steps (78..100%): full product gently released for studio relighting & atmospheric harmonization.
       - Simultaneous V4-DPOP-EMA ControlNet + Spatial-Gated Regional CFG for razor-sharp Chinese typography
         with zero background hallucination!
       - Frequency-Separated Laplacian Identity Preservation (interior core only, rim untouched): combines
         diffusion scene relighting (low-freq) with real sub-pixel product logos/textures (high-freq).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ecom_render.data import TextBoxSpec
from ecom_render.eval.route2_metrics import place_product_on_canvas
from ecom_render.inference.config_profiles import resolve_exp_config
from ecom_render.inference.spatial_anti_halluc import (
    DEFAULT_NEG_ANTI_TEXT,
    build_soft_text_mask_lat,
    generate_spatial_gated_controlnet,
)


def make_halo_free_product_canvas(
    placed_canvas: Image.Image,
    alpha_mask: np.ndarray,
    bleed_sigma: float = 12.0,
) -> Image.Image:
    """Bleed product edge RGB colors outward via normalized convolution so VAE 8x filters see zero gray/white halo."""
    rgb = np.array(placed_canvas.convert("RGB"), dtype=np.float32)
    a = alpha_mask.astype(np.float32)[..., None]
    w_rgb = rgb * a
    k = int(max(5, round(bleed_sigma * 4)) | 1)
    blur_wrgb = cv2.GaussianBlur(w_rgb, (k, k), bleed_sigma)
    blur_a = cv2.GaussianBlur(a, (k, k), bleed_sigma)[..., None]
    bleed_rgb = np.where(blur_a > 1e-3, blur_wrgb / np.maximum(blur_a, 1e-3), rgb)
    # Keep exact original pixels inside solid product alpha, smooth bleed outside
    out = rgb * a + bleed_rgb * (1.0 - a)
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


def apply_frequency_separated_detail_lock(
    gen_img: Image.Image,
    placed_ref: Image.Image,
    alpha_mask: np.ndarray,
    low_freq_gen_weight: float = 0.65,
    high_freq_real_weight: float = 0.80,
    sigma_lf: float = 14.0,
    erode_px: int = 5,
    feather_px: int = 5,
) -> Image.Image:
    """Combine diffusion scene relighting (low-freq) + real sub-pixel product details (high-freq) strictly inside core.

    The outer silhouette rim and all cast shadows remain 100% diffusion-generated for seamless commercial integration!
    """
    w, h = gen_img.size
    g = np.array(gen_img.convert("RGB"), dtype=np.float32)
    r = np.array(placed_ref.convert("RGB").resize((w, h), Image.LANCZOS), dtype=np.float32)
    if alpha_mask.shape != (h, w):
        a = cv2.resize(alpha_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        a = alpha_mask.astype(np.float32)

    # Erode slightly so the 5px outer rim remains 100% diffusion light-wrapped!
    bin_a = (a > 0.55).astype(np.uint8)
    k_ero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
    core_bin = cv2.erode(bin_a, k_ero).astype(np.float32)
    k_feath = (2 * feather_px + 1) | 1
    alpha_core = cv2.GaussianBlur(core_bin, (k_feath, k_feath), feather_px * 0.6)
    alpha_core = np.minimum(alpha_core, a)[..., None]

    # Normalized-convolution low-frequency lighting estimation strictly inside product alpha (prevents bg color bleeding!)
    a_col = (a > 0.35).astype(np.float32)[..., None]
    k_lf = int(max(9, round(sigma_lf * 4)) | 1)
    denom = np.maximum(cv2.GaussianBlur(a_col, (k_lf, k_lf), sigma_lf)[..., None], 1e-3)
    lf_gen = cv2.GaussianBlur(g * a_col, (k_lf, k_lf), sigma_lf) / denom
    lf_real = cv2.GaussianBlur(r * a_col, (k_lf, k_lf), sigma_lf) / denom

    hf_gen = g - lf_gen
    hf_real = r - lf_real

    harm_lf = low_freq_gen_weight * lf_gen + (1.0 - low_freq_gen_weight) * lf_real
    harm_hf = high_freq_real_weight * hf_real + (1.0 - high_freq_real_weight) * hf_gen
    prod_harm = np.clip(harm_lf + harm_hf, 0.0, 255.0)

    out = alpha_core * prod_harm + (1.0 - alpha_core) * g
    return Image.fromarray(out.clip(0, 255).astype(np.uint8), mode="RGB")


@torch.no_grad()
def generate_naive_copypaste(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    full_prompt: str,
    scene_prompt: str,
    control_image: Image.Image,
    text_boxes: List[TextBoxSpec],
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    scale_fn: Optional[Callable[[float], float]] = None,
    seed: int = 42,
) -> Image.Image:
    """Baseline 1: Generate poster via V4-DPOP + Regional CFG, then naively paste product RGBA on top."""
    bg_img = generate_spatial_gated_controlnet(
        pipe,
        full_prompt=full_prompt,
        scene_prompt=scene_prompt,
        control_image=control_image,
        text_boxes=text_boxes,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        guidance_txt=4.0,
        guidance_bg=3.5,
        guidance_anti=0.0,
        scale_fn=scale_fn,
        seed=seed,
    )
    placed_rgb, alpha, _ = place_product_on_canvas(product_rgba, (width, height), product_bbox)
    g = np.array(bg_img.convert("RGB"), dtype=np.float32)
    p = np.array(placed_rgb, dtype=np.float32)
    a = alpha[..., None]
    comp = a * p + (1.0 - a) * g
    return Image.fromarray(comp.clip(0, 255).astype(np.uint8), mode="RGB")


@torch.no_grad()
def generate_sdedit_inpaint(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    full_prompt: str,
    scene_prompt: str,
    control_image: Image.Image,
    text_boxes: List[TextBoxSpec],
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    strength: float = 0.70,
    scale_fn: Optional[Callable[[float], float]] = None,
    seed: int = 42,
) -> Image.Image:
    """Baseline 2: Unconstrained SDEdit img2img over composite (no latent mask anchoring -> product drifts)."""
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )

    cfg = resolve_exp_config(exp_config)
    if cfg:
        num_inference_steps = int(cfg.get("num_inference_steps", num_inference_steps))
        guidance_bg = float(cfg.get("guidance_bg", guidance_bg))
        sigma_rim_release = float(cfg.get("sigma_rim_release", sigma_rim_release))
        sigma_core_release = float(cfg.get("sigma_core_release", sigma_core_release))
        num_candidates = int(cfg.get("num_candidates", num_candidates))
    early_stop_qa_thresh = float(cfg.get("early_stop_qa_thresh", 80.0))

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    placed_rgb, _, _ = place_product_on_canvas(product_rgba, (width, height), product_bbox, bg_color=(165, 160, 155))
    init_t = pipe.prepare_image(image=placed_rgb, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    x0_init = (retrieve_latents(pipe.vae.encode(init_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    x0_init = x0_init.float()

    cap_in, _ = pipe.encode_prompt(prompt=[full_prompt, scene_prompt, ""], do_classifier_free_guidance=False, device=device, max_sequence_length=256)
    bsz = len(cap_in)

    ctrl_t = pipe.prepare_image(image=control_image, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    ctrl_lat = ((retrieve_latents(pipe.vae.encode(ctrl_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(dtype=dtype).unsqueeze(2)
    ctrl_batch = ctrl_lat.repeat(bsz, 1, 1, 1, 1)

    hl, wl = int(x0_init.shape[2]), int(x0_init.shape[3])
    m_in_4d = build_soft_text_mask_lat(text_boxes, hl, wl, device=device, pad_cells=2, blur_iters=2).squeeze(0).unsqueeze(1)

    image_seq_len = (hl // 2) * (wl // 2)
    mu = calculate_shift(
        image_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    sigmas = get_default_z_image_sigmas(num_inference_steps)
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    start_idx = max(0, min(len(timesteps) - 2, int(round((1.0 - strength) * len(timesteps)))))
    eps = torch.randn(x0_init.shape, generator=gen, device=device, dtype=torch.float32)
    sig0 = float(pipe.scheduler.sigmas[start_idx].item())
    latents = (1.0 - sig0) * x0_init + sig0 * eps
    pipe.scheduler._step_index = start_idx

    for step_idx in range(start_idx, len(timesteps)):
        t = timesteps[step_idx]
        progress = step_idx / max(1, len(timesteps) - 1)
        cur_scale = float(scale_fn(progress)) if scale_fn is not None else 0.90
        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(bsz, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(bsz)
        cn_samples = pipe.controlnet(lat_list, t_in, cap_in, ctrl_batch, conditioning_scale=cur_scale) if cur_scale > 1e-4 else None
        out_list = pipe.transformer(lat_list, t_in, cap_in, controlnet_block_samples=cn_samples, return_dict=False)[0]
        pos_full, pos_scene, uncond = out_list[0].float(), out_list[1].float(), out_list[2].float()
        pred = m_in_4d * (pos_full + 4.0 * (pos_full - uncond)) + (1.0 - m_in_4d) * (pos_scene + 3.5 * (pos_scene - uncond))
        latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    return pipe.image_processor.postprocess(img, output_type="pil")[0]


@torch.no_grad()
def generate_route2_unified(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    full_prompt: str,
    scene_prompt: str,
    control_image: Image.Image,
    text_boxes: List[TextBoxSpec],
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    guidance_txt: float = 4.0,
    guidance_bg: float = 3.5,
    guidance_anti: float = 0.0,
    neg_anti_text: str = DEFAULT_NEG_ANTI_TEXT,
    scale_fn: Optional[Callable[[float], float]] = None,
    p_rim_release: float = 0.45,
    p_core_release: float = 0.78,
    use_freq_detail_lock: bool = True,
    low_freq_gen_weight: float = 0.65,
    high_freq_real_weight: float = 0.80,
    seed: int = 42,
) -> Tuple[Image.Image, Image.Image]:
    """Route 2 Unified Subject-Anchored Flow-Matching + V4-DPOP Regional CFG + Frequency-Separated Detail Lock.

    Returns:
        (final_img, pure_diffusion_img) so we can quantitatively measure BOTH pure-diffusion harmonization AND +FreqLock!
    """
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )

    cfg = resolve_exp_config(exp_config)
    if cfg:
        num_inference_steps = int(cfg.get("num_inference_steps", num_inference_steps))
        guidance_bg = float(cfg.get("guidance_bg", guidance_bg))
        sigma_rim_release = float(cfg.get("sigma_rim_release", sigma_rim_release))
        sigma_core_release = float(cfg.get("sigma_core_release", sigma_core_release))
        num_candidates = int(cfg.get("num_candidates", num_candidates))
    early_stop_qa_thresh = float(cfg.get("early_stop_qa_thresh", 80.0))

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Place product & create halo-free edge-bleed canvas for artifact-free VAE encoding
    placed_rgb, alpha_np, _ = place_product_on_canvas(product_rgba, (width, height), product_bbox, bg_color=(128, 128, 128))
    bleed_rgb = make_halo_free_product_canvas(placed_rgb, alpha_np, bleed_sigma=12.0)

    prod_t = pipe.prepare_image(image=bleed_rgb, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    x0_prod = (retrieve_latents(pipe.vae.encode(prod_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    x0_prod = x0_prod.float()  # [1, 16, Hl, Wl]
    hl, wl = int(x0_prod.shape[2]), int(x0_prod.shape[3])

    # 2. Build prompts & V4-DPOP ControlNet glyph latent
    use_anti = guidance_anti > 1e-4 and bool(neg_anti_text.strip())
    prompts = [full_prompt, scene_prompt, ""] + ([neg_anti_text] if use_anti else [])
    cap_in, _ = pipe.encode_prompt(prompt=list(prompts), do_classifier_free_guidance=False, device=device, max_sequence_length=256)
    bsz = len(cap_in)

    ctrl_t = pipe.prepare_image(image=control_image, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    ctrl_lat = ((retrieve_latents(pipe.vae.encode(ctrl_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(dtype=dtype).unsqueeze(2)
    ctrl_batch = ctrl_lat.repeat(bsz, 1, 1, 1, 1)

    # 3. Dual-Zone Product Masks (M_soft full silhouette vs M_core eroded 1-cell interior) strictly disjoint from text!
    m_text_lat = build_soft_text_mask_lat(text_boxes, hl, wl, device=device, pad_cells=2, blur_iters=2)  # [1, 1, Hl, Wl]
    m_text_core = build_soft_text_mask_lat(text_boxes, hl, wl, device=device, pad_cells=0, blur_iters=0)
    m_in_4d = m_text_lat.squeeze(0).unsqueeze(1)  # [1, 1, Hl, Wl] for [16, 1, Hl, Wl]

    a_t = torch.from_numpy(alpha_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    a_lat = F.interpolate(a_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)
    m_soft = ((a_lat > 0.30).float()) * (1.0 - (m_text_core > 0.5).float())
    # Thin-structure-safe interior core: erode bulky silhouettes by 1 cell for rim light wrap, while preserving
    # thin 1-2 cell features (chair legs, handles, watch straps) at 0.85 lock so they never dissolve!
    m_ero = (1.0 - F.max_pool2d(1.0 - m_soft, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)
    m_core_final = torch.maximum(m_ero, 0.70 * a_lat) * m_soft

    # 4. Consistent-Noise Flow-Matching Schedule
    eps_0 = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen)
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
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    for step_idx, t in enumerate(timesteps):
        progress = step_idx / max(1, len(timesteps) - 1)
        sigma_t = float(pipe.scheduler.sigmas[step_idx].item())

        # Progressive Dual-Zone RePaint-Flow Latent Anchoring with fixed shared eps_0!
        if progress <= p_core_release:
            x_prod_t = (1.0 - sigma_t) * x0_prod + sigma_t * eps_0
            if progress <= p_rim_release:
                anchor_m = m_soft
            else:
                # Smoothly transition from full silhouette -> interior core, then gently taper before p_core_release
                frac_rim = min(1.0, (progress - p_rim_release) / max(1e-4, 0.15))
                anchor_m = (1.0 - frac_rim) * m_soft + frac_rim * m_core_final
                if progress > p_core_release - 0.10:
                    taper = max(0.0, (p_core_release - progress) / 0.10)
                    anchor_m = anchor_m * taper
            latents = anchor_m * x_prod_t + (1.0 - anchor_m) * latents

        cur_scale = float(scale_fn(progress)) if scale_fn is not None else 0.90
        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(bsz, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(bsz)

        cn_samples = pipe.controlnet(lat_list, t_in, cap_in, ctrl_batch, conditioning_scale=cur_scale) if cur_scale > 1e-4 else None
        out_list = pipe.transformer(lat_list, t_in, cap_in, controlnet_block_samples=cn_samples, return_dict=False)[0]
        pos_full = out_list[0].float()
        pos_scene = out_list[1].float()
        uncond = out_list[2].float()

        pred_in = pos_full + guidance_txt * (pos_full - uncond)
        pred_out = pos_scene + guidance_bg * (pos_scene - uncond)
        if use_anti:
            neg_txt = out_list[3].float()
            pred_out = pred_out - guidance_anti * (neg_txt - uncond)

        pred = m_in_4d * pred_in + (1.0 - m_in_4d) * pred_out
        latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    pure_diff_img = pipe.image_processor.postprocess(img, output_type="pil")[0]

    if use_freq_detail_lock:
        final_img = apply_frequency_separated_detail_lock(
            pure_diff_img,
            placed_rgb,
            alpha_np,
            low_freq_gen_weight=low_freq_gen_weight,
            high_freq_real_weight=high_freq_real_weight,
        )
    else:
        final_img = pure_diff_img

    return final_img, pure_diff_img


# =============================================================================
# W1-2 ZERO-TRAIN OVERHAUL: Sigma-Gated Hollow-Safe RePaint + Hygiene + Analytical Shadow + Decoupled 2-Stage
# =============================================================================

@torch.no_grad()
def generate_route2_w1_stage1_scene(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    text_boxes: List[TextBoxSpec],
    sample_id: str = "",
    scene_tag: str = "warm_studio",
    fallback_scene_prompt: str = "",
    item_name: str = "",
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    guidance_bg: float = 3.8,
    sigma_rim_release: float = 0.35,
    sigma_core_release: float = 0.18,
    enforce_layout_clearance: bool = True,
    use_clean_freqlock: bool = True,
    use_analytical_shadow: bool = True,
    spatial_conditioner: Optional[Any] = None,
    spatial_cond_scale: float = 1.0,
    seed: int = 42,
) -> Dict[str, Any]:
    """W1-2 Stage-1 Zero-Marketing-Text Product Fusion + Relighting + Analytical Contact Shadow.

    Key breakthroughs directly fixing W1-1 diagnostics:
      1. Sigma-Gated RePaint-Flow (locks interior down to sigma_t=0.18 & rim down to sigma_t=0.35,
         instead of legacy progress=0.78 which accidentally released at sigma=0.58 under Z-Image mu=1.15!).
      2. Hollow-safe minimal bleed (sigma=2.5px) + explicit support_type prompt hygiene (zero softboxes,
         zero wooden domes inside hollow chairs, zero tabletops under hanging apparel!).
      3. Pure batch=2 [clean_scene_prompt, uncond] with ZERO ControlNet text interference -> faster & clean!
      4. Premultiplied alpha decontamination + distance-transform Banded FreqLock + Analytical Contact/Cast Shadow.
    """
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )
    from ecom_render.inference.analytical_shadow import (
        apply_clean_banded_freqlock,
        build_clean_scene_prompt,
        classify_support_type,
        decontaminate_cutout_rgb,
        enforce_shadow_safe_layout,
        synthesize_analytical_shadow,
    )

    cfg = resolve_exp_config(exp_config)
    if cfg:
        num_inference_steps = int(cfg.get("num_inference_steps", num_inference_steps))
        guidance_bg = float(cfg.get("guidance_bg", guidance_bg))
        sigma_rim_release = float(cfg.get("sigma_rim_release", sigma_rim_release))
        sigma_core_release = float(cfg.get("sigma_core_release", sigma_core_release))
        num_candidates = int(cfg.get("num_candidates", num_candidates))
    early_stop_qa_thresh = float(cfg.get("early_stop_qa_thresh", 80.0))

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Preliminary placement to inspect alpha topology & classify support_type
    _, raw_alpha, _ = place_product_on_canvas(product_rgba, (width, height), product_bbox, bg_color=(128, 128, 128))
    support_info = classify_support_type(sample_id, fallback_scene_prompt, raw_alpha, item_name=item_name)
    stype = support_info["support_type"]

    # 2. Layout Shadow Clearance Guard (>=6.5% gap below grounded products)
    if enforce_layout_clearance:
        safe_pbox, safe_tbs = enforce_shadow_safe_layout(product_bbox, text_boxes, stype, min_shadow_clearance=0.065)
    else:
        safe_pbox, safe_tbs = tuple(product_bbox), list(text_boxes)

    placed_rgb, alpha_np, px_bbox = place_product_on_canvas(product_rgba, (width, height), safe_pbox, bg_color=(128, 128, 128))
    clean_scene = build_clean_scene_prompt(scene_tag, stype, fallback_scene_prompt)

    # 3. Decontaminated + hollow-safe minimal bleed (bleed_sigma=2.5 avoids smearing chair legs across holes!)
    decont_arr = decontaminate_cutout_rgb(placed_rgb, alpha_np, solid_thresh=0.88, bleed_sigma=3.0)
    decont_pil = Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")
    bleed_s = 2.5 if stype == "hollow" else 5.0
    halo_free = make_halo_free_product_canvas(decont_pil, alpha_np, bleed_sigma=bleed_s)

    prod_t = pipe.image_processor.preprocess(halo_free, height=height, width=width).to(device=device, dtype=pipe.vae.dtype)
    x0_prod = ((retrieve_latents(pipe.vae.encode(prod_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float()
    hl, wl = int(x0_prod.shape[2]), int(x0_prod.shape[3])

    # 4. Pure batch=2 [clean_scene, uncond] encoding (zero marketing text in Stage 1!)
    cap_in, _ = pipe.encode_prompt(
        prompt=[clean_scene, ""],
        do_classifier_free_guidance=False,
        device=device,
        max_sequence_length=256,
    )

    # 5. Hollow-accurate latent alpha mask (area-downsampled strictly from real alpha, preserving holes!)
    a_t = torch.from_numpy(alpha_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    a_lat = F.interpolate(a_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)
    # Higher threshold (0.45) for hollow items ensures holes stay 0.0 (pure background generation!)
    m_soft = (a_lat > (0.45 if stype == "hollow" else 0.30)).float()
    m_ero = (1.0 - F.max_pool2d(1.0 - m_soft, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)
    m_core_final = torch.maximum(m_ero, 0.85 * a_lat) * m_soft

    # 5b. Optional Route 2 V2 4-Channel Physical-Scene Conditioning Branch (computed ONCE -> <5ms overhead!)
    spatial_block_samples = None
    if spatial_conditioner is not None and abs(float(spatial_cond_scale)) > 1e-4:
        from ecom_render.models.route2_spatial_branch import (
            compute_zimage_unified_seq_len,
            prepare_route2_spatial_latents,
        )
        masked_x0_prod, phys_masks_lat = prepare_route2_spatial_latents(
            x0_prod=x0_prod, alpha_np=alpha_np, px_bbox=px_bbox, support_type=stype
        )
        unified_seq_len = compute_zimage_unified_seq_len(hl, wl, cap_in)
        spatial_block_samples = spatial_conditioner.compute_block_samples(
            masked_x0_prod=masked_x0_prod.repeat(2, 1, 1, 1),
            phys_masks_lat=phys_masks_lat.repeat(2, 1, 1, 1),
            unified_seq_len=unified_seq_len,
            conditioning_scale=float(spatial_cond_scale),
            out_dtype=dtype,
        )

    # 6. Sigma-Gated Consistent-Noise Flow-Matching Loop!
    eps_0 = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen)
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
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    for step_idx, t in enumerate(timesteps):
        sigma_t = float(pipe.scheduler.sigmas[step_idx].item())

        # SIGMA-GATED REPAINT-FLOW (fixes Z-Image mu=1.15 late low-sigma compression!)
        if sigma_t >= sigma_core_release:
            x_prod_t = (1.0 - sigma_t) * x0_prod + sigma_t * eps_0
            if sigma_t >= sigma_rim_release:
                anchor_m = m_soft
            else:
                # Smoothly release outer rim while keeping interior core tightly anchored down to sigma=0.18!
                frac = min(1.0, (sigma_rim_release - sigma_t) / max(1e-4, sigma_rim_release - sigma_core_release))
                anchor_m = (1.0 - frac) * m_soft + frac * m_core_final
            latents = anchor_m * x_prod_t + (1.0 - anchor_m) * latents

        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(2, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(2)

        out_list = pipe.transformer(lat_list, t_in, cap_in, controlnet_block_samples=spatial_block_samples, return_dict=False)[0]
        pos_scene = out_list[0].float()
        uncond = out_list[1].float()
        pred = pos_scene + guidance_bg * (pos_scene - uncond)
        latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    pure_diff_img = pipe.image_processor.postprocess(img, output_type="pil")[0]

    stage1_img = pure_diff_img
    if use_clean_freqlock:
        stage1_img = apply_clean_banded_freqlock(stage1_img, placed_rgb, alpha_np)
    if use_analytical_shadow:
        stage1_img, light_meta = synthesize_analytical_shadow(stage1_img, alpha_np, px_bbox, support_type=stype)
    else:
        from ecom_render.inference.analytical_shadow import estimate_scene_lighting
        light_meta = estimate_scene_lighting(stage1_img, alpha_np)

    return {
        "stage1_img": stage1_img,
        "pure_diff_img": pure_diff_img,
        "lighting_meta": light_meta,
        "support_info": support_info,
        "safe_pbox": safe_pbox,
        "safe_tbs": safe_tbs,
        "placed_ref": placed_rgb,
        "alpha": alpha_np,
        "px_bbox": px_bbox,
        "clean_scene_prompt": clean_scene,
    }


@torch.no_grad()
def generate_route2_w1_decoupled_poster(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    text_boxes: List[TextBoxSpec],
    sample_id: str = "",
    scene_tag: str = "warm_studio",
    fallback_scene_prompt: str = "",
    item_name: str = "",
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    enforce_layout_clearance: bool = True,
    spatial_conditioner: Optional[Any] = None,
    spatial_cond_scale: float = 1.0,
    seed: int = 42,
    use_v4_p0: bool = False,
    diversity_scheduler: Optional[Any] = None,
    dino_clone_detector: Optional[Any] = None,
    native_ocr_texts: Optional[List[str]] = None,
    use_v41_relighting: bool = False,
    fast_early_stop: bool = False,
    exp_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """W1-2 / V2 Full Decoupled 2-Stage Commercial Engine: Stage-1 Product+Shadow + Stage-2 Deterministic Vector Typography."""
    from ecom_render.inference.vector_text_layer import render_deterministic_typography

    out = generate_route2_w1_stage1_scene(
        pipe=pipe,
        product_rgba=product_rgba,
        product_bbox=product_bbox,
        text_boxes=text_boxes,
        sample_id=sample_id,
        scene_tag=scene_tag,
        fallback_scene_prompt=fallback_scene_prompt,
        item_name=item_name,
        height=height,
        width=width,
        num_inference_steps=num_inference_steps,
        enforce_layout_clearance=enforce_layout_clearance,
        use_clean_freqlock=True,
        use_analytical_shadow=True,
        spatial_conditioner=spatial_conditioner,
        spatial_cond_scale=spatial_cond_scale,
        seed=seed,
    )
    poster_img = render_deterministic_typography(out["stage1_img"], out["safe_tbs"], lighting_meta=out["lighting_meta"])
    out["poster_img"] = poster_img
    return out


@torch.no_grad()
def generate_route2_w1_unified_v4(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    full_prompt: str,
    text_boxes: List[TextBoxSpec],
    pb: Any,
    sample_id: str = "",
    scene_tag: str = "warm_studio",
    fallback_scene_prompt: str = "",
    item_name: str = "",
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    scale_fn: Optional[Callable[[float], float]] = None,
    sigma_rim_release: float = 0.35,
    sigma_core_release: float = 0.18,
    enforce_layout_clearance: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """W1-2 Single-Stage Unified V4-DPOP ControlNet + ALL W1-2 Hygiene/Sigma-Gate/AlphaClean/Shadow upgrades (ablation track)."""
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )
    from ecom_render.data import LayoutSpec
    from ecom_render.inference.analytical_shadow import (
        apply_clean_banded_freqlock,
        build_clean_scene_prompt,
        classify_support_type,
        decontaminate_cutout_rgb,
        enforce_shadow_safe_layout,
        synthesize_analytical_shadow,
    )

    cfg = resolve_exp_config(exp_config)
    if cfg:
        num_inference_steps = int(cfg.get("num_inference_steps", num_inference_steps))
        guidance_bg = float(cfg.get("guidance_bg", guidance_bg))
        sigma_rim_release = float(cfg.get("sigma_rim_release", sigma_rim_release))
        sigma_core_release = float(cfg.get("sigma_core_release", sigma_core_release))
        num_candidates = int(cfg.get("num_candidates", num_candidates))
    early_stop_qa_thresh = float(cfg.get("early_stop_qa_thresh", 80.0))

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    _, raw_alpha, _ = place_product_on_canvas(product_rgba, (width, height), product_bbox, bg_color=(128, 128, 128))
    support_info = classify_support_type(sample_id, fallback_scene_prompt, raw_alpha, item_name=item_name)
    stype = support_info["support_type"]

    if enforce_layout_clearance:
        safe_pbox, safe_tbs = enforce_shadow_safe_layout(product_bbox, text_boxes, stype, min_shadow_clearance=0.065)
    else:
        safe_pbox, safe_tbs = tuple(product_bbox), list(text_boxes)

    placed_rgb, alpha_np, px_bbox = place_product_on_canvas(product_rgba, (width, height), safe_pbox, bg_color=(128, 128, 128))
    clean_scene = build_clean_scene_prompt(scene_tag, stype, fallback_scene_prompt)
    text_str = "，".join(f"“{tb.text}”" for tb in safe_tbs if tb.text.strip())
    clean_full = f"{clean_scene}，海报精准展示文字：{text_str}" if text_str else clean_scene

    glyph_img = pb.compile(LayoutSpec(canvas_size=(width, height), text_boxes=safe_tbs)).glyph_canvas

    decont_arr = decontaminate_cutout_rgb(placed_rgb, alpha_np, solid_thresh=0.88, bleed_sigma=3.0)
    decont_pil = Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")
    bleed_s = 2.5 if stype == "hollow" else 5.0
    halo_free = make_halo_free_product_canvas(decont_pil, alpha_np, bleed_sigma=bleed_s)

    prod_t = pipe.image_processor.preprocess(halo_free, height=height, width=width).to(device=device, dtype=pipe.vae.dtype)
    x0_prod = ((retrieve_latents(pipe.vae.encode(prod_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float()
    hl, wl = int(x0_prod.shape[2]), int(x0_prod.shape[3])

    cap_in, _ = pipe.encode_prompt(prompt=[clean_full, clean_scene, ""], do_classifier_free_guidance=False, device=device, max_sequence_length=256)
    ctrl_t = pipe.prepare_image(image=glyph_img, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    ctrl_lat = ((retrieve_latents(pipe.vae.encode(ctrl_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(dtype=dtype).unsqueeze(2)
    ctrl_batch = ctrl_lat.repeat(3, 1, 1, 1, 1)

    m_text_lat = build_soft_text_mask_lat(safe_tbs, hl, wl, device=device, pad_cells=2, blur_iters=2)
    m_text_core = build_soft_text_mask_lat(safe_tbs, hl, wl, device=device, pad_cells=0, blur_iters=0)
    m_in_4d = m_text_lat.squeeze(0).unsqueeze(1)

    a_t = torch.from_numpy(alpha_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    a_lat = F.interpolate(a_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)
    m_soft = ((a_lat > (0.45 if stype == "hollow" else 0.30)).float()) * (1.0 - (m_text_core > 0.5).float())
    m_ero = (1.0 - F.max_pool2d(1.0 - m_soft, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)
    m_core_final = torch.maximum(m_ero, 0.85 * a_lat) * m_soft

    eps_0 = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen)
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
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    for step_idx, t in enumerate(timesteps):
        progress = step_idx / max(1, len(timesteps) - 1)
        sigma_t = float(pipe.scheduler.sigmas[step_idx].item())

        if sigma_t >= sigma_core_release:
            x_prod_t = (1.0 - sigma_t) * x0_prod + sigma_t * eps_0
            if sigma_t >= sigma_rim_release:
                anchor_m = m_soft
            else:
                frac = min(1.0, (sigma_rim_release - sigma_t) / max(1e-4, sigma_rim_release - sigma_core_release))
                anchor_m = (1.0 - frac) * m_soft + frac * m_core_final
            latents = anchor_m * x_prod_t + (1.0 - anchor_m) * latents

        cur_scale = float(scale_fn(progress)) if scale_fn is not None else 0.90
        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(3, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(3)

        cn_samples = pipe.controlnet(lat_list, t_in, cap_in, ctrl_batch, conditioning_scale=cur_scale) if cur_scale > 1e-4 else None
        out_list = pipe.transformer(lat_list, t_in, cap_in, controlnet_block_samples=cn_samples, return_dict=False)[0]
        pos_full, pos_scene, uncond = out_list[0].float(), out_list[1].float(), out_list[2].float()
        pred = m_in_4d * (pos_full + 4.0 * (pos_full - uncond)) + (1.0 - m_in_4d) * (pos_scene + 3.5 * (pos_scene - uncond))
        latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    pure_diff_img = pipe.image_processor.postprocess(img, output_type="pil")[0]

    final_img = apply_clean_banded_freqlock(pure_diff_img, placed_rgb, alpha_np)
    final_img, light_meta = synthesize_analytical_shadow(final_img, alpha_np, px_bbox, support_type=stype)
    return {
        "poster_img": final_img,
        "pure_diff_img": pure_diff_img,
        "lighting_meta": light_meta,
        "support_info": support_info,
        "safe_pbox": safe_pbox,
        "safe_tbs": safe_tbs,
        "placed_ref": placed_rgb,
        "alpha": alpha_np,
        "px_bbox": px_bbox,
    }


@torch.no_grad()
def generate_route2_v3_editorial_poster(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    text_boxes: List[TextBoxSpec],
    sample_id: str = "",
    item_name: str = "",
    fallback_scene_prompt: str = "",
    preferred_theme: Optional[str] = None,
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    guidance_bg: float = 4.2,
    sigma_rim_release: float = 0.35,
    sigma_core_release: float = 0.18,
    enforce_layout_clearance: bool = True,
    spatial_conditioner: Optional[Any] = None,
    spatial_cond_scale: float = 1.0,
    use_refined_sizing: bool = True,
    seed: int = 42,
) -> Dict[str, Any]:
    """Route 2 V3 Luxury Editorial Studio Engine:
      1. Product-Aware Commercial Art Director (architectural materials + gobo natural light + color harmony)
      2. V2 4-Channel Physical-Scene Branch (exact horizon, hollow bg, contact feet) + Sigma-Gated RePaint-Flow
      3. Optical Rim Light-Wrap + Ambient WB Relighting + Anti-Double-Shadow Contact AO + Hasselblad Film Grade
      4. Multi-Font Luxury Editorial Typography (Songti SC + Hiragino Sans W3/W6 + Didot/Avenir Numerals)
    """
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )
    from ecom_render.inference.analytical_shadow import (
        classify_support_type,
        decontaminate_cutout_rgb,
        enforce_shadow_safe_layout,
        estimate_scene_lighting,
    )
    from ecom_render.inference.art_director import select_editorial_art_direction
    from ecom_render.inference.editorial_finish import (
        apply_editorial_film_grade,
        apply_editorial_relighting,
        apply_v43_boundary_separation_guard,
        synthesize_smart_editorial_shadow,
    )
    from ecom_render.inference.editorial_typography import render_editorial_typography

    cfg = resolve_exp_config(exp_config)
    if cfg:
        num_inference_steps = int(cfg.get("num_inference_steps", num_inference_steps))
        guidance_bg = float(cfg.get("guidance_bg", guidance_bg))
        sigma_rim_release = float(cfg.get("sigma_rim_release", sigma_rim_release))
        sigma_core_release = float(cfg.get("sigma_core_release", sigma_core_release))
        num_candidates = int(cfg.get("num_candidates", num_candidates))
    early_stop_qa_thresh = float(cfg.get("early_stop_qa_thresh", 80.0))

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    # 1. Support classification & Product-Aware Art Direction
    _, raw_alpha, _ = place_product_on_canvas(product_rgba, (width, height), product_bbox, bg_color=(128, 128, 128))
    support_info = classify_support_type(sample_id, fallback_scene_prompt, raw_alpha, item_name=item_name)
    stype = support_info["support_type"]

    art_plan = select_editorial_art_direction(
        product_rgba=product_rgba,
        support_type=stype,
        item_name=item_name,
        hint_prompt=fallback_scene_prompt,
        preferred_theme=preferred_theme,
    )

    if enforce_layout_clearance:
        safe_pbox, safe_tbs = enforce_shadow_safe_layout(product_bbox, text_boxes, stype, min_shadow_clearance=0.070)
    else:
        safe_pbox, safe_tbs = tuple(product_bbox), list(text_boxes)

    placed_rgb, alpha_np, px_bbox = place_product_on_canvas(product_rgba, (width, height), safe_pbox, bg_color=(128, 128, 128))
    editorial_scene_prompt = art_plan.scene_prompt

    # 2. Halo-free product canvas encoding + 4-channel physical branch conditioning
    decont_arr = decontaminate_cutout_rgb(placed_rgb, alpha_np, solid_thresh=0.88, bleed_sigma=3.0)
    decont_pil = Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")
    bleed_s = 2.5 if stype == "hollow" else 5.0
    halo_free = make_halo_free_product_canvas(decont_pil, alpha_np, bleed_sigma=bleed_s)

    prod_t = pipe.image_processor.preprocess(halo_free, height=height, width=width).to(device=device, dtype=pipe.vae.dtype)
    x0_prod = ((retrieve_latents(pipe.vae.encode(prod_t), generator=gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float()
    hl, wl = int(x0_prod.shape[2]), int(x0_prod.shape[3])

    cap_in, _ = pipe.encode_prompt(
        prompt=[editorial_scene_prompt, ""],
        do_classifier_free_guidance=False,
        device=device,
        max_sequence_length=256,
    )

    a_t = torch.from_numpy(alpha_np).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    a_lat = F.interpolate(a_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)
    m_soft = (a_lat > (0.45 if stype == "hollow" else 0.30)).float()
    m_ero = (1.0 - F.max_pool2d(1.0 - m_soft, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)
    m_core_final = torch.maximum(m_ero, 0.85 * a_lat) * m_soft

    spatial_block_samples = None
    if spatial_conditioner is not None and abs(float(spatial_cond_scale)) > 1e-4:
        from ecom_render.models.route2_spatial_branch import (
            compute_zimage_unified_seq_len,
            prepare_route2_spatial_latents,
        )
        masked_x0_prod, phys_masks_lat = prepare_route2_spatial_latents(
            x0_prod=x0_prod, alpha_np=alpha_np, px_bbox=px_bbox, support_type=stype
        )
        unified_seq_len = compute_zimage_unified_seq_len(hl, wl, cap_in)
        spatial_block_samples = spatial_conditioner.compute_block_samples(
            masked_x0_prod=masked_x0_prod.repeat(2, 1, 1, 1),
            phys_masks_lat=phys_masks_lat.repeat(2, 1, 1, 1),
            unified_seq_len=unified_seq_len,
            conditioning_scale=float(spatial_cond_scale),
            out_dtype=dtype,
        )

    # 3. Sigma-Gated RePaint-Flow Diffusion (24 steps)
    eps_0 = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen)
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
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    for step_idx, t in enumerate(timesteps):
        sigma_t = float(pipe.scheduler.sigmas[step_idx].item())
        if sigma_t >= sigma_core_release:
            x_prod_t = (1.0 - sigma_t) * x0_prod + sigma_t * eps_0
            if sigma_t >= sigma_rim_release:
                anchor_m = m_soft
            else:
                frac = min(1.0, (sigma_rim_release - sigma_t) / max(1e-4, sigma_rim_release - sigma_core_release))
                anchor_m = (1.0 - frac) * m_soft + frac * m_core_final
            latents = anchor_m * x_prod_t + (1.0 - anchor_m) * latents

        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(2, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(2)

        out_list = pipe.transformer(lat_list, t_in, cap_in, controlnet_block_samples=spatial_block_samples, return_dict=False)[0]
        pos_scene = out_list[0].float()
        uncond = out_list[1].float()
        pred = pos_scene + guidance_bg * (pos_scene - uncond)
        latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    pure_diff_img = pipe.image_processor.postprocess(img, output_type="pil")[0]

    # 4. Film-Grade Relighting + Rim Light-Wrap + Anti-Double-Shadow + Hasselblad Finish
    raw_light_meta = estimate_scene_lighting(pure_diff_img, alpha_np)
    relit_img = apply_editorial_relighting(pure_diff_img, placed_rgb, alpha_np, raw_light_meta)
    shadow_img, light_meta = synthesize_smart_editorial_shadow(relit_img, alpha_np, px_bbox, support_type=stype)
    stage1_img = apply_editorial_film_grade(shadow_img, alpha_np, grade_preset=art_plan.grade_preset)

    # 5. Luxury Editorial Typography (Songti SC + Hiragino Sans W3/W6 + Didot/Avenir Numerals!)
    poster_img = render_editorial_typography(
        stage1_img,
        safe_tbs,
        lighting_meta=light_meta,
        typo_style=art_plan.typo_style,
        accent_hint=art_plan.accent_hint,
        use_refined_sizing=use_refined_sizing,
    )

    return {
        "poster_img": poster_img,
        "stage1_img": stage1_img,
        "pure_diff_img": pure_diff_img,
        "art_plan": art_plan,
        "lighting_meta": light_meta,
        "support_info": support_info,
        "safe_pbox": safe_pbox,
        "safe_tbs": safe_tbs,
        "placed_ref": placed_rgb,
        "alpha": alpha_np,
        "px_bbox": px_bbox,
        "clean_scene_prompt": editorial_scene_prompt,
    }


def compute_commercial_hero_bbox(
    display_mode: str,
    aspect_ratio_hw: float,
    canvas_aspect_hw: float = 1.0,
) -> Tuple[float, float, float, float]:
    """Layout-First Commercial Hero Framing matched to physical display mode & 8.2% bottom platform safe zone."""
    if canvas_aspect_hw > 1.50:
        if display_mode in ("worn_full_body", "hollow_floor"):
            return (0.07, 0.21, 0.93, 0.76)
        if display_mode == "macro_tabletop":
            return (0.08, 0.24, 0.92, 0.74)
        return (0.07, 0.22, 0.93, 0.75)
    if canvas_aspect_hw > 1.15:
        if display_mode in ("worn_full_body", "hollow_floor"):
            return (0.10, 0.20, 0.90, 0.76)
        if display_mode == "macro_tabletop":
            return (0.12, 0.23, 0.88, 0.74)
        return (0.11, 0.22, 0.89, 0.75)
    if display_mode == "worn_full_body":
        # Tall centered editorial model standing cleanly on ground plane y=0.79 (above bottom price/UI band!)
        return (0.20, 0.20, 0.80, 0.79)
    if display_mode == "hanging_with_rail":
        # Centered coat on hanger with clear top margin for horizontal hanging rail + calm headline zone
        return (0.18, 0.23, 0.82, 0.78)
    if display_mode == "ghost_mannequin_studio":
        # Crisp 3D ghost-mannequin studio garment with generous breathing room
        return (0.18, 0.22, 0.82, 0.78)
    if display_mode == "macro_tabletop":
        # Close-up macro tabletop still life keeping strong 48-55% hero presence for high CTR
        return (0.22, 0.25, 0.78, 0.76)
    if display_mode == "hollow_floor":
        # Furniture hero seated solidly on floor plane with strong presence (not shrunk in giant room!)
        return (0.16, 0.24, 0.84, 0.78)
    # Standard tabletop hero (55-68% long-edge presence + calm top 22% negative space + shadow zone 0.78..0.83)
    if aspect_ratio_hw > 1.45:
        return (0.22, 0.22, 0.78, 0.78)
    return (0.17, 0.24, 0.83, 0.78)


def _should_trigger_adaptive_cand1(
    prev_hard_pass: bool,
    prev_qa_score: float,
    prev_l_sep: Optional[float],
    early_stop_qa_thresh: float,
    use_v446_low_qa_adapt: bool = False,
    use_v464_honest_adapt: bool = False,
    prev_honest_hard_pass: bool = True,
    prev_honest_qa: float = 100.0,
    early_stop_honest_qa_thresh: float = 65.0,
) -> bool:
    """Return True if cand-1 should invoke `_build_v441_adaptive_cand1`."""
    if not prev_hard_pass:
        return True
    if use_v464_honest_adapt and ((not prev_honest_hard_pass) or (float(prev_honest_qa) < float(early_stop_honest_qa_thresh))):
        return True
    if not use_v446_low_qa_adapt:
        return False
    try:
        lsep_f = float(prev_l_sep) if prev_l_sep is not None else float("nan")
    except (TypeError, ValueError):
        lsep_f = float("nan")
    return bool(
        math.isfinite(lsep_f)
        and float(prev_qa_score) < float(early_stop_qa_thresh)
        and lsep_f < 5.2
    )


def run_route2_stage1_finish_chain(
    pure_diff: Image.Image,
    placed_rgb: Image.Image,
    alpha_clean: np.ndarray,
    px_bbox: Tuple[int, int, int, int],
    forensics: CutoutForensicsCard,
    art_plan: EditorialArtPlan,
    fact_contract: ProductFactContract,
    halo_tel: Dict[str, Any],
    stype: str,
    dm: str,
    enforce_lowkey_flag: bool,
    use_p1_matlock: bool,
    force_p1_matlock: bool,
    strict_pixel_lock: bool,
    use_v41_relighting: bool,
    cfg: Dict[str, Any],
    dino_clone_detector: Optional[Any] = None,
    optical_maps: Optional[Dict[str, Any]] = None,
    decont_arr: Optional[np.ndarray] = None,
) -> Tuple[Image.Image, Dict[str, Any], Dict[str, Any], Optional[Dict[str, Any]], Dict[str, float]]:
    """Shared deterministic Stage-1 post-VAE finish, shadow, contour guard, optical composite & QA chain."""
    import time as _time
    from ecom_render.inference.alpha_decontam import decontaminate_alpha_halo
    from ecom_render.inference.analytical_shadow import estimate_scene_lighting
    from ecom_render.inference.editorial_finish import (
        apply_editorial_film_grade,
        apply_editorial_relighting,
        apply_v43_boundary_separation_guard,
        apply_v454_p15_contour_polish,
        synthesize_smart_editorial_shadow,
    )
    from ecom_render.inference.material_optical_lock import (
        apply_p1_material_optical_composite,
        build_transparent_optical_maps,
    )
    from ecom_render.inference.qa_gates import (
        check_figure_ground_separation,
        detect_outer_frame_artifact,
        evaluate_stage1_hard_qa,
    )
    from ecom_render.inference.relighting_v41 import apply_bounded_diffuse_relighting

    local_timing = {"finish_ms": 0.0, "qa_ms": 0.0}
    t_fn0 = _time.perf_counter()
    raw_lm = estimate_scene_lighting(pure_diff, alpha_clean)
    key_dir = forensics.product_light_dir_x if forensics.light_confidence >= 0.25 else raw_lm["light_dir_x"]
    raw_lm["light_dir_x"] = key_dir

    if use_v41_relighting:
        lw_strong = float(cfg.get("light_wrap_strong", 0.06))
        lw_std = float(cfg.get("light_wrap_std", 0.08))
        relit, relight_rep = apply_bounded_diffuse_relighting(
            pure_diff,
            placed_rgb,
            alpha_clean,
            px_bbox,
            fact_contract=fact_contract,
            light_meta=raw_lm,
            light_wrap_strength=lw_strong if halo_tel.get("applied_strong", False) else lw_std,
            enable_relighting=True,
            s_min=float(cfg.get("relight_s_min", 0.85)),
            s_max=float(cfg.get("relight_s_max", 1.15)),
            dir_gain=float(cfg.get("relight_dir_gain", 0.55)),
            global_gain=float(cfg.get("relight_global_gain", 0.22)),
            bot_ao=float(cfg.get("relight_bot_ao", 0.045)),
            wb_strength=float(cfg.get("relight_wb_strength", 0.12)),
            feather_model=float(cfg.get("relight_feather_model", 2.5)),
            feather_std=float(cfg.get("relight_feather_std", 1.8)),
            opaque_diffuse_wrap_scale=float(cfg.get("opaque_diffuse_wrap_scale", 0.28)),
            compat_grounding_enable=bool(cfg.get("compat_grounding_enable", False)),
            compat_bot_ao=float(cfg.get("compat_bot_ao", 0.050)),
            compat_transparent_ao_scale=float(cfg.get("compat_transparent_ao_scale", 0.60)),
            compat_light_wrap=float(cfg.get("compat_light_wrap", 0.015)),
            rim_feather_unclamped=bool(cfg.get("rim_feather_unclamped", False)),
            dark_shadow_floor_enable=bool(cfg.get("dark_shadow_floor_enable", False)),
            use_v453_intrinsic_wb_clamp=bool(cfg.get("use_v453_intrinsic_wb_clamp", False)),
        )
    else:
        relit = apply_editorial_relighting(
            pure_diff,
            placed_rgb,
            alpha_clean,
            raw_lm,
            strict_pixel_lock=strict_pixel_lock,
            light_wrap_strength=0.06 if halo_tel.get("applied_strong", False) else (0.09 if strict_pixel_lock else 0.14),
        )
        relight_rep = {"relight_applied": False, "skip_reason": "disabled", "identity_pass": True, "intrinsic_de00_p95": 0.0, "chroma_delta_ab": 0.0, "fusion_delta_e": 0.0}
    if cfg.get("use_v43_p0_cv_guardrails", False):
        relit, sep_guard_tel = apply_v43_boundary_separation_guard(
            relit,
            alpha_clean,
            min_ring_dl=float(cfg.get("v43_min_ring_dl", 14.0)),
            max_nudge=float(cfg.get("v43_ring_max_nudge", 0.16)),
            display_mode=dm,
            px_bbox=px_bbox,
            use_v451_norm_contour_sep=bool(cfg.get("use_v451_norm_contour_sep", False)),
        )
    else:
        sep_guard_tel = None
    if bool(cfg.get("use_v454_p15_contour_polish", False)):
        relit, p15_polish_tel = apply_v454_p15_contour_polish(
            relit,
            alpha_clean,
            display_mode=dm,
            px_bbox=px_bbox,
            material_tier=fact_contract.material_tier,
        )
    else:
        p15_polish_tel = None
    sh_img, lm_out = synthesize_smart_editorial_shadow(
        relit,
        alpha_clean,
        px_bbox,
        support_type=stype,
        display_mode=dm,
        has_baked_reflection=forensics.has_baked_reflection,
        contact_seam_y_frac=forensics.contact_seam_y_frac,
        forced_light_dir_x=key_dir,
        use_v43_contact_ao=bool(cfg.get("use_v43_p0_cv_guardrails", False)),
        light_confidence=float(forensics.light_confidence),
        use_v432_wall_shadow=bool(cfg.get("use_v432_wall_shadow", False)),
        use_v450_overhang_ambient_ao=bool(cfg.get("use_v450_overhang_ambient_ao", False)),
        use_v452_deficit_ambient_ao=bool(cfg.get("use_v452_deficit_ambient_ao", False)),
        use_v453_calibrated_deficit_ao=bool(cfg.get("use_v453_calibrated_deficit_ao", False)),
        use_v464_micro_floor_ao=bool(cfg.get("use_v464_honest_early_stop_and_copy_tail", False)),
    )
    active_matlock = bool(use_p1_matlock or force_p1_matlock)
    if active_matlock and fact_contract.material_tier == "transparent_liquid":
        if optical_maps is None:
            if decont_arr is None:
                decont_arr, _, _ = decontaminate_alpha_halo(placed_rgb, alpha_clean, force=False, tighten_mist_alpha=True)
            optical_maps = build_transparent_optical_maps(
                Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB"),
                alpha_clean,
            )
        sh_img, p1_opt_tel = apply_p1_material_optical_composite(
            sh_img,
            pure_diff,
            placed_rgb,
            alpha_clean,
            px_bbox,
            material_tier=fact_contract.material_tier,
            light_meta=lm_out,
            optical_maps=optical_maps,
            trans_blend_strength=float(cfg.get("p1_trans_blend_strength", 0.12)),
            caustic_strength=float(cfg.get("p1_caustic_strength", 0.045)),
            max_trans_de=float(cfg.get("p1_max_trans_de", 3.2)),
            support_type=stype,
        )
    else:
        p1_opt_tel = {"p1_optical_applied": False, "skip_reason": "disabled_or_non_transparent"}
    st1 = apply_editorial_film_grade(
        sh_img,
        alpha_clean,
        grade_preset=art_plan.grade_preset,
        strict_pixel_lock=strict_pixel_lock,
        add_subtle_grain=True,
        light_dir_x=key_dir,
        enforce_lowkey=enforce_lowkey_flag,
    )
    local_timing["finish_ms"] = round((_time.perf_counter() - t_fn0) * 1000.0, 2)

    t_qa0 = _time.perf_counter()
    qa = evaluate_stage1_hard_qa(
        st1,
        alpha_clean,
        px_bbox,
        forensics,
        theme_id=art_plan.theme_id,
        placed_ref=placed_rgb,
        fact_contract=fact_contract,
        dino_clone_detector=dino_clone_detector,
        exp_config=cfg,
    )
    qa["relight"] = relight_rep
    qa["p1_optical"] = p1_opt_tel
    qa["used_cond_p1_matlock"] = bool(force_p1_matlock)
    if sep_guard_tel is not None:
        qa["sep_guard"] = sep_guard_tel
    if p15_polish_tel is not None:
        qa["p15_polish"] = p15_polish_tel
    local_timing["qa_ms"] = round((_time.perf_counter() - t_qa0) * 1000.0, 2)
    return st1, lm_out, qa, optical_maps, local_timing


@torch.no_grad()
def generate_route2_v35_commercial_poster(
    pipe: Any,
    product_rgba: Image.Image,
    product_bbox: Tuple[float, float, float, float],
    text_boxes: List[TextBoxSpec],
    sample_id: str = "",
    item_name: str = "",
    fallback_scene_prompt: str = "",
    preferred_theme: Optional[str] = None,
    use_commercial_hero_framing: bool = False,
    use_v38_skeleton_framing: bool = False,
    strict_pixel_lock: bool = True,
    num_candidates: int = 2,
    height: int = 1024,
    width: int = 1024,
    num_inference_steps: int = 24,
    guidance_bg: float = 4.2,
    sigma_rim_release: float = 0.35,
    sigma_core_release: float = 0.18,
    enforce_layout_clearance: bool = True,
    spatial_conditioner: Optional[Any] = None,
    spatial_cond_scale: float = 1.0,
    seed: int = 42,
    use_v4_p0: bool = False,
    diversity_scheduler: Optional[Any] = None,
    dino_clone_detector: Optional[Any] = None,
    native_ocr_texts: Optional[List[str]] = None,
    use_v41_relighting: bool = False,
    fast_early_stop: bool = False,
    exp_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Route 2 V3.5 Forensics-Driven Commercial Engine (5-Model Converged Architecture):

      1. CutoutForensicsCard BEFORE Stage-1: detects baked mirror reflections, hanger vs ghost-mannequin vs
         full-body model, macro small items (<100mm), dark-crush / white-clip risks, and baked key-light azimuth.
      2. Forensics-Driven Art Director: full-bleed edge-to-edge prompt + explicit V35 negative prompt suppressing
         white frames/borders/softboxes/mullions + light direction aligned to product + calm top 22% negative space.
      3. Multi-Candidate Stage-1 Diffusion (N=2 + clean studio fallback if both hit hard physical/frame failure!)
         screened by deterministic Hard QA Gates (outer-frame reject, silhouette tangent check, LAB L* separation,
         calm top negative space, light direction match).
      4. Mode-A Strict Pixel-Lock Finish: interior product RGB untouched (`DeltaE00 ~ 0`, `DINO >= 0.996`),
         key-light-facing directional rim light-wrap, two-layer Contact AO + adaptive cast shadow, and
         background-only Hasselblad grading with black-shoulder protection.
      5. Layout-First WCAG Contrast-Aware Typography (zero fake `d_veil` halos!).
    """
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )
    import time as _time
    from ecom_render.inference.alpha_decontam import (
        decontaminate_alpha_halo,
        sanitize_rgba_studio_debris,
    )
    from ecom_render.inference.analytical_shadow import (
        decontaminate_cutout_rgb,
        enforce_shadow_safe_layout,
        estimate_scene_lighting,
    )
    from ecom_render.inference.art_director import select_editorial_art_direction
    from ecom_render.inference.cutout_forensics import run_cutout_forensics
    from ecom_render.inference.editorial_finish import (
        apply_editorial_film_grade,
        apply_editorial_relighting,
        apply_v43_boundary_separation_guard,
        synthesize_smart_editorial_shadow,
    )
    from ecom_render.inference.editorial_typography import render_editorial_typography
    from ecom_render.inference.fact_contract import build_product_fact_contract
    from ecom_render.inference.material_optical_lock import (
        apply_p1_material_optical_composite,
        build_transparent_optical_maps,
    )
    from ecom_render.inference.qa_gates import (
        check_figure_ground_separation,
        detect_outer_frame_artifact,
        evaluate_stage1_hard_qa,
        measure_interior_color_delta,
    )
    from ecom_render.inference.relighting_v41 import apply_bounded_diffuse_relighting
    from ecom_render.inference.scene_diversity import STUDIO_COMPAT_BACKDROPS, V40_NEGATIVE_PROMPT

    cfg = resolve_exp_config(exp_config)
    if cfg:
        num_inference_steps = int(cfg.get("num_inference_steps", num_inference_steps))
        guidance_bg = float(cfg.get("guidance_bg", guidance_bg))
        sigma_rim_release = float(cfg.get("sigma_rim_release", sigma_rim_release))
        sigma_core_release = float(cfg.get("sigma_core_release", sigma_core_release))
        num_candidates = int(cfg.get("num_candidates", num_candidates))
    early_stop_qa_thresh = float(cfg.get("early_stop_qa_thresh", 80.0))

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    t_all0 = _time.perf_counter()
    timing_ms: Dict[str, float] = {
        "forensics_contract_ms": 0.0,
        "alpha_decontam_ms": 0.0,
        "vae_encode_ms": 0.0,
        "prompt_encode_ms": 0.0,
        "spatial_cond_ms": 0.0,
        "dit_denoise_ms": 0.0,
        "vae_decode_ms": 0.0,
        "finish_ms": 0.0,
        "qa_ms": 0.0,
        "total_stage1_ms": 0.0,
    }

    # 1. Cutout Forensics Card, Fact Contract & Art Direction (V4.0-P0 Diversity / Studio-Compat Router)
    t_fc0 = _time.perf_counter()
    use_v445_forensics = bool(
        cfg.get("use_v445_forensics_and_cand1_fix", False)
        or cfg.get("use_v445_forensics_fix", False)
    )
    use_v445_cand1_fix = bool(
        cfg.get("use_v445_forensics_and_cand1_fix", False)
        or cfg.get("use_v445_cand1_whiteframe_fix", False)
    )
    use_v460_p0 = bool(cfg.get("use_v460_p0_forensics_support_routing", False))
    use_v461 = bool(cfg.get("use_v461_residual_polish", False))
    use_v463 = bool(cfg.get("use_v463_semantic_and_full_skeleton_typo", False))
    use_v464 = bool(cfg.get("use_v464_honest_early_stop_and_copy_tail", False))
    early_stop_honest_qa_thresh = float(cfg.get("early_stop_honest_qa_thresh", 65.0))
    forensics = run_cutout_forensics(
        product_rgba=product_rgba,
        sample_id=sample_id,
        item_name=item_name,
        hint_prompt=fallback_scene_prompt,
        use_v445_forensics_fix=use_v445_forensics,
        use_v449_wide_concave_floor_keep=bool(cfg.get("use_v449_wide_concave_floor_keep", False)),
        use_v460_p0_forensics_support_routing=use_v460_p0,
        use_v463_semantic_and_full_skeleton_typo=use_v463,
    )
    rgba_debris_tel: Dict[str, Any] = {"applied": False, "removed_count": 0, "reason": "disabled"}
    if bool(cfg.get("use_v444_rgba_debris_guard", False)):
        cleaned_rgba, rgba_debris_tel = sanitize_rgba_studio_debris(
            product_rgba=product_rgba,
            display_mode=forensics.display_mode,
            category=forensics.category,
        )
        if rgba_debris_tel.get("applied", False):
            product_rgba = cleaned_rgba
            forensics = run_cutout_forensics(
                product_rgba=product_rgba,
                sample_id=sample_id,
                item_name=item_name,
                hint_prompt=fallback_scene_prompt,
                use_v445_forensics_fix=use_v445_forensics,
                use_v449_wide_concave_floor_keep=bool(cfg.get("use_v449_wide_concave_floor_keep", False)),
                use_v460_p0_forensics_support_routing=use_v460_p0,
                use_v463_semantic_and_full_skeleton_typo=use_v463,
            )
    if cfg.get("_probe_flip_light_dir", False):
        forensics.product_light_dir_x = -float(forensics.product_light_dir_x)
    dm = forensics.display_mode
    stype = forensics.legacy_support_type
    support_info = {
        "support_type": stype,
        "display_mode": dm,
        "hole_to_fg": forensics.hole_to_fg,
        "convex_gap_ratio": forensics.convex_gap_ratio,
    }

    fact_contract = build_product_fact_contract(
        product_rgba=product_rgba,
        sample_id=sample_id,
        item_name=item_name,
        hint_prompt=fallback_scene_prompt,
        forensics=forensics,
        native_ocr_texts=native_ocr_texts,
    )

    art_plan = select_editorial_art_direction(
        product_rgba=product_rgba,
        support_type=stype,
        item_name=item_name,
        hint_prompt=fallback_scene_prompt,
        preferred_theme=preferred_theme,
        sample_id=sample_id,
        forensics=forensics,
    )

    diverse_plan = None
    enforce_lowkey_flag = (art_plan.theme_id == "obsidian_lowkey_mirror")
    if diversity_scheduler is not None:
        diverse_plan = diversity_scheduler.schedule(
            forensics,
            fact_contract,
            sample_id=sample_id,
            use_v44_clean_prompts=bool(cfg.get("use_v44_clean_prompts", False)),
            use_v441_clean_prompts=bool(cfg.get("use_v441_clean_prompts", False)),
            use_v441_proactive_contrast=bool(cfg.get("use_v441_proactive_contrast", False)),
            use_v442_positive_clean_wall=bool(cfg.get("use_v442_positive_clean_wall", False)),
            use_v442_glass_neutral_first=bool(cfg.get("use_v442_glass_neutral_first", False)),
            use_v447_general_bright_routing=bool(cfg.get("use_v447_general_bright_routing", False)),
            use_v448_clean_general_routing=bool(cfg.get("use_v448_clean_general_routing", False)),
            use_v449_general_prop_ao_guard=bool(cfg.get("use_v449_general_prop_ao_guard", False)),
            use_v450_clean_arch_general_routing=bool(cfg.get("use_v450_clean_arch_general_routing", False)),
            use_v460_p0_forensics_support_routing=use_v460_p0,
            use_v461_residual_polish=use_v461,
            force_backdrop=cfg.get("_probe_force_backdrop"),
            force_lighting=cfg.get("_probe_force_lighting"),
        )
        art_plan.scene_prompt = diverse_plan.scene_prompt
        art_plan.negative_prompt = diverse_plan.negative_prompt
        art_plan.grade_preset = diverse_plan.grade_preset
        art_plan.accent_hint = diverse_plan.accent_hint
        enforce_lowkey_flag = diverse_plan.enforce_lowkey
    elif use_v4_p0:
        art_plan.negative_prompt = V40_NEGATIVE_PROMPT

    def _append_scandi_transparent_bg_suffix(prompt: str, neg: str) -> Tuple[str, str]:
        """Inject calm low-contrast matte background clauses strictly on `transparent_liquid x scandi_highkey_clean`."""
        lid = diverse_plan.lighting_id if diverse_plan is not None else art_plan.theme_id
        if fact_contract.material_tier == "transparent_liquid" and lid == "scandi_highkey_clean":
            suffix = str(cfg.get("scandi_transparent_bg_suffix", "")).strip()
            if suffix:
                prompt = f"{prompt}；{suffix}"
            extra_neg = str(cfg.get("scandi_transparent_bg_neg", "")).strip()
            if extra_neg:
                neg = f"{neg}，{extra_neg}"
        return prompt, neg

    def _build_scoped_negative_prompt(base_neg: str) -> str:
        """Apply fruit-prop, vessel, and apparel anti-clone negative clauses scoped by category/material tier."""
        neg = base_neg
        if cfg.get("ban_fruit_props_for_nonfood", False) and forensics.category not in ("fresh_macro", "beverage_glass"):
            neg = f"{neg}，水果，苹果，梨，葡萄，芒果，柠檬，草莓，樱桃，水果摆件，食物装饰"
        is_fresh = forensics.category == "fresh_macro" or dm == "macro_tabletop"
        if cfg.get("scope_vessel_negatives", False):
            if is_fresh and cfg.get("fresh_macro_extra_neg"):
                neg = f"{neg}，{cfg['fresh_macro_extra_neg']}"
            elif (not is_fresh) and fact_contract.material_tier != "transparent_liquid" and dm != "worn_full_body":
                if cfg.get("extra_negative_prompt"):
                    neg = f"{neg}，{cfg['extra_negative_prompt']}"
        elif cfg.get("extra_negative_prompt"):
            neg = f"{neg}，{cfg['extra_negative_prompt']}"
        if forensics.category in ("apparel_fashion", "fashion_apparel") or dm in ("ghost_mannequin_studio", "hanging_with_rail"):
            neg = (
                f"{neg}，多余衣物，第二件衣服，多余外套，多余羽绒服，西装外套，夹克，衬衫，"
                "墙挂服装，衣架，服装陈列架，买手店货架，额外服装，人台模特，重复服装，"
                "柔光箱，柔光灯板，影棚灯，补光灯，LED灯板，白灯箱，灯架，摄影灯，壁灯，墙面灯具，方形白灯"
            )
            if cfg.get("use_v441_clean_prompts", False):
                neg = f"{neg}，可见灯具，发光面板，矩形发光面板，射灯，灯带，墙角灯影，摄影器材，窗户，窗框，明亮窗口，玻璃窗"
            elif cfg.get("use_v44_clean_prompts", False):
                neg = f"{neg}，可见灯具，发光面板，矩形发光面板，射灯，灯带，墙角灯影，摄影器材"
        if cfg.get("use_v441_clean_prompts", False):
            is_terrazzo_glass = (diverse_plan is not None and diverse_plan.compat_id == "compat_cool_studio_terrazzo")
            if is_terrazzo_glass or forensics.category == "beverage_glass":
                neg = f"{neg}，长虹玻璃竖纹，竖纹玻璃隔断"
        elif cfg.get("use_v44_clean_prompts", False) and (forensics.category == "beverage_glass" or fact_contract.material_tier == "transparent_liquid"):
            neg = f"{neg}，长虹玻璃竖纹，竖纹玻璃隔断"
        return neg

    art_plan.scene_prompt, art_plan.negative_prompt = _append_scandi_transparent_bg_suffix(
        art_plan.scene_prompt, _build_scoped_negative_prompt(art_plan.negative_prompt)
    )
    if bool(cfg.get("use_v441_ratio_framing", False)) and float(height) > float(width) * 1.15:
        art_plan.scene_prompt = (
            f"{art_plan.scene_prompt}；竖构图全出血满幅实拍，背景石材台面与墙面垂直连续延展至画面上下左右四条边缘，"
            "绝无上下留白边、黑边、拍立得白框或卡片边框"
        )
        art_plan.negative_prompt = (
            f"{art_plan.negative_prompt}，上下白边，左右白边，白框卡片，拍立得留白，竖版相框，上下留白边框"
        )
    timing_ms["forensics_contract_ms"] = round((_time.perf_counter() - t_fc0) * 1000.0, 2)

    # 2. Layout-First Product Framing
    canvas_aspect_hw = (float(height) / max(1.0, float(width))) if cfg.get("use_v441_ratio_framing", False) else 1.0
    if use_v38_skeleton_framing:
        from ecom_render.inference.editorial_typography_v38 import compute_v38_hero_bbox
        safe_pbox = compute_v38_hero_bbox(
            dm,
            art_plan.layout_skeleton,
            forensics.aspect_ratio_hw,
            canvas_aspect_hw=canvas_aspect_hw,
            category=forensics.category,
            use_v461_residual_polish=use_v461,
        )
        safe_tbs = list(text_boxes)
    elif use_commercial_hero_framing:
        safe_pbox = compute_commercial_hero_bbox(
            dm,
            forensics.aspect_ratio_hw,
            canvas_aspect_hw=canvas_aspect_hw,
        )
        safe_tbs = list(text_boxes)
    elif enforce_layout_clearance:
        safe_pbox, safe_tbs = enforce_shadow_safe_layout(product_bbox, text_boxes, stype, min_shadow_clearance=0.072)
    else:
        safe_pbox, safe_tbs = tuple(product_bbox), list(text_boxes)

    placed_rgb, alpha_np, px_bbox = place_product_on_canvas(product_rgba, (width, height), safe_pbox, bg_color=(128, 128, 128))

    # 3. V4.0-P0 Multi-Scale Alpha Halo Decontamination BEFORE VAE Encoding!
    t_dc0 = _time.perf_counter()
    decont_arr, alpha_clean, halo_tel = decontaminate_alpha_halo(placed_rgb, alpha_np, force=False, tighten_mist_alpha=True)
    decont_pil = Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB")
    px1_t, py1_t, px2_t, py2_t = px_bbox
    crop_a_t = alpha_clean[max(0, py1_t) : max(1, py2_t), max(0, px1_t) : max(1, px2_t)]
    tight_fill = float((crop_a_t > 0.50).mean()) if crop_a_t.size > 0 else 1.0
    is_thin_compat_sil = bool(
        cfg.get("use_v448_thin_silhouette_lock", False)
        and stype != "hollow"
        and fact_contract.scene_compatibility_policy == "studio_compatible_only"
        and float(forensics.convex_gap_ratio) >= 0.45
        and tight_fill < 0.42
    )
    has_p0_interior_holes = bool(use_v460_p0 and stype != "hollow" and float(forensics.hole_to_fg) >= 0.08)
    use_tight_edge = (stype == "hollow") or is_thin_compat_sil or has_p0_interior_holes
    if use_v461 and forensics.category == "flatlay_tabletop":
        bleed_s = 6.0
    else:
        bleed_s = 2.5 if use_tight_edge else 4.5
    halo_free = make_halo_free_product_canvas(decont_pil, alpha_clean, bleed_sigma=bleed_s)
    timing_ms["alpha_decontam_ms"] = round((_time.perf_counter() - t_dc0) * 1000.0, 2)

    t_ve0 = _time.perf_counter()
    enc_gen = torch.Generator(device=device).manual_seed(seed)
    prod_t = pipe.image_processor.preprocess(halo_free, height=height, width=width).to(device=device, dtype=pipe.vae.dtype)
    x0_prod = ((retrieve_latents(pipe.vae.encode(prod_t), generator=enc_gen, sample_mode="argmax") - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float()
    hl, wl = int(x0_prod.shape[2]), int(x0_prod.shape[3])

    a_t = torch.from_numpy(alpha_clean).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
    a_lat = F.interpolate(a_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)
    # Tighter latent threshold on hair/fur halo cutouts so Z-Image paints clean wall right up to hair tips!
    soft_thr = 0.55 if halo_tel.get("applied_strong", False) else (0.45 if use_tight_edge else 0.30)
    m_soft = (a_lat > soft_thr).float()
    m_ero = (1.0 - F.max_pool2d(1.0 - m_soft, kernel_size=3, stride=1, padding=1)).clamp(0.0, 1.0)
    m_core_final = torch.maximum(m_ero, 0.85 * a_lat) * m_soft

    # V4.4 P1 Material-Tiered Optical Lock precomputation (deterministic offline map for transparent glass!)
    use_p1_matlock = bool(cfg.get("use_p1_material_lock", False))
    p1_trans_release = float(cfg.get("p1_trans_latent_release", 0.0)) if use_p1_matlock else 0.0
    optical_maps = None
    trans_lat_mask = None
    if use_p1_matlock and fact_contract.material_tier == "transparent_liquid":
        optical_maps = build_transparent_optical_maps(
            Image.fromarray(decont_arr.clip(0, 255).astype(np.uint8), mode="RGB"),
            alpha_clean,
        )
        if optical_maps.get("valid", False) and p1_trans_release > 1e-4:
            tr_t = torch.from_numpy(optical_maps["trans_body_mask"]).unsqueeze(0).unsqueeze(0).to(device=device, dtype=torch.float32)
            trans_lat_mask = F.interpolate(tr_t, size=(hl, wl), mode="area").clamp(0.0, 1.0)

    timing_ms["vae_encode_ms"] = round((_time.perf_counter() - t_ve0) * 1000.0, 2)

    # Free Latency Optimization: cache prompt encoding & spatial conditioning across multi-candidate retries!
    prompt_cache: Dict[Tuple[str, str], Any] = {}
    spatial_cache: Dict[int, Any] = {}

    def _run_stage1_once(
        scene_prompt_str: str,
        neg_prompt_str: str,
        cand_seed: int,
        force_p1_matlock: bool = False,
        allow_midstep_abort: bool = False,
    ) -> Tuple[Optional[Image.Image], Optional[Image.Image], Dict[str, Any], Dict[str, Any]]:
        nonlocal optical_maps
        gen_c = torch.Generator(device=device).manual_seed(cand_seed)
        pkey = (scene_prompt_str, neg_prompt_str)
        if pkey not in prompt_cache:
            t_pe0 = _time.perf_counter()
            cap_val, _ = pipe.encode_prompt(
                prompt=[scene_prompt_str, neg_prompt_str],
                do_classifier_free_guidance=False,
                device=device,
                max_sequence_length=256,
            )
            prompt_cache[pkey] = cap_val
            timing_ms["prompt_encode_ms"] += round((_time.perf_counter() - t_pe0) * 1000.0, 2)
        cap_in = prompt_cache[pkey]

        spatial_block_samples = None
        if spatial_conditioner is not None and abs(float(spatial_cond_scale)) > 1e-4:
            from ecom_render.models.route2_spatial_branch import (
                compute_zimage_unified_seq_len,
                prepare_route2_spatial_latents,
            )
            unified_seq_len = compute_zimage_unified_seq_len(hl, wl, cap_in)
            if unified_seq_len not in spatial_cache:
                t_sc0 = _time.perf_counter()
                masked_x0_prod, phys_masks_lat = prepare_route2_spatial_latents(
                    x0_prod=x0_prod, alpha_np=alpha_clean, px_bbox=px_bbox, support_type=stype
                )
                spatial_cache[unified_seq_len] = spatial_conditioner.compute_block_samples(
                    masked_x0_prod=masked_x0_prod.repeat(2, 1, 1, 1),
                    phys_masks_lat=phys_masks_lat.repeat(2, 1, 1, 1),
                    unified_seq_len=unified_seq_len,
                    conditioning_scale=float(spatial_cond_scale),
                    out_dtype=dtype,
                )
                timing_ms["spatial_cond_ms"] += round((_time.perf_counter() - t_sc0) * 1000.0, 2)
            spatial_block_samples = spatial_cache[unified_seq_len]

        t_dn0 = _time.perf_counter()
        eps_0 = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen_c)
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

        cond_lora_scale = float(cfg.get("conditional_p1_lora_scale", 0.0))
        cfg_skip_sigma_raw = float(cfg.get("cfg_skip_sigma", 0.0))
        if cfg_skip_sigma_raw > 1e-4 and bool(cfg.get("cfg_skip_material_aware", True)) and fact_contract.material_tier in ("reflective_metal", "transparent_liquid"):
            cfg_skip_sigma_eff = min(cfg_skip_sigma_raw, 0.20)
        else:
            cfg_skip_sigma_eff = cfg_skip_sigma_raw
        min_skip_step = int(float(cfg.get("cfg_skip_min_step_frac", 0.65)) * max(1, len(timesteps)))
        spatial_pos = None
        cap_pos = [cap_in[0]]
        if cfg_skip_sigma_eff > 1e-4 and spatial_block_samples is not None:
            from ecom_render.models.route2_spatial_branch import compute_zimage_unified_seq_len as _cu_seq
            pos_seq_len = _cu_seq(hl, wl, cap_pos)
            spatial_pos = {k: v[:1, :pos_seq_len, :] for k, v in spatial_block_samples.items()}

        lora_bak: List[Tuple[Any, bool, float]] = []
        if force_p1_matlock and cond_lora_scale > 1e-4:
            from ecom_render.models.route2_lora import Route2LoRALinear
            for mod in pipe.transformer.modules():
                if isinstance(mod, Route2LoRALinear):
                    lora_bak.append((mod, bool(mod.enabled), float(mod.scale)))
                    mod.enabled = True
                    mod.scale = (mod.alpha * cond_lora_scale) / float(max(1, mod.rank))
        midstep_eligible = bool(
            allow_midstep_abort
            and (not enforce_lowkey_flag)
            and fact_contract.material_tier != "transparent_liquid"
            and fact_contract.scene_compatibility_policy != "studio_compatible_only"
            and float((alpha_clean > 0.50).mean()) >= 0.01
        )
        alpha_256 = None
        placed_256 = None
        if midstep_eligible:
            alpha_256 = cv2.resize(alpha_clean.astype(np.float32), (256, 256), interpolation=cv2.INTER_AREA)
            placed_256 = np.array(placed_rgb.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
        flg_streak = 0
        abort_info: Optional[Dict[str, Any]] = None
        try:
            for step_idx, t in enumerate(timesteps):
                sigma_t = float(pipe.scheduler.sigmas[step_idx].item())
                if sigma_t >= sigma_core_release:
                    x_prod_t = (1.0 - sigma_t) * x0_prod + sigma_t * eps_0
                    if sigma_t >= sigma_rim_release:
                        anchor_m = m_soft
                    else:
                        frac = min(1.0, (sigma_rim_release - sigma_t) / max(1e-4, sigma_rim_release - sigma_core_release))
                        anchor_m = (1.0 - frac) * m_soft + frac * m_core_final
                        if trans_lat_mask is not None and p1_trans_release > 1e-4:
                            anchor_m = anchor_m * (1.0 - min(0.35, p1_trans_release) * frac * trans_lat_mask)
                    latents = anchor_m * x_prod_t + (1.0 - anchor_m) * latents

                t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
                if cfg_skip_sigma_eff > 1e-4 and step_idx >= min_skip_step and sigma_t < cfg_skip_sigma_eff:
                    lat_pos = [latents.to(dtype=dtype).squeeze(0).unsqueeze(1)]
                    out_list = pipe.transformer(lat_pos, t_z, cap_pos, controlnet_block_samples=spatial_pos, return_dict=False)[0]
                    pred = out_list[0].float()
                else:
                    lat_in = latents.to(dtype=dtype).repeat(2, 1, 1, 1).unsqueeze(2)
                    lat_list = list(lat_in.unbind(dim=0))
                    t_in = t_z.repeat(2)

                    out_list = pipe.transformer(lat_list, t_in, cap_in, controlnet_block_samples=spatial_block_samples, return_dict=False)[0]
                    pos_scene = out_list[0].float()
                    uncond = out_list[1].float()
                    pred = pos_scene + guidance_bg * (pos_scene - uncond)

                if midstep_eligible and step_idx in (5, 6):
                    try:
                        x0_hat = latents + sigma_t * pred.squeeze(1).unsqueeze(0)
                        z_sm = (F.interpolate(x0_hat, size=(32, 32), mode="area").to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
                        im_sm = np.array(
                            pipe.image_processor.postprocess(pipe.vae.decode(z_sm, return_dict=False)[0], output_type="pil")[0].resize((256, 256), Image.Resampling.BILINEAR),
                            dtype=np.float32,
                        )
                        a3 = alpha_256[..., None]
                        comp_im = Image.fromarray(np.clip(a3 * placed_256 + (1.0 - a3) * im_sm, 0, 255).astype(np.uint8), mode="RGB")
                        frm_p = detect_outer_frame_artifact(comp_im)
                        flg_streak = (flg_streak + 1) if int(frm_p.get("flagged_sides", 0)) >= 1 else 0
                        if step_idx == 6:
                            sep_p = check_figure_ground_separation(comp_im, alpha_256)
                            l_sep_6 = float(sep_p["l_sep"])
                            rdl25_6 = float(sep_p["ring_delta_l_p25"])
                            severe_abort = (l_sep_6 < 5.5) and (rdl25_6 < 8.0)
                            flagged_abort = (l_sep_6 < 8.5) and (flg_streak >= 2)
                            if severe_abort or flagged_abort:
                                abort_info = {
                                    "aborted_midstep": True,
                                    "abort_step": 6,
                                    "abort_reason": "preview_severe_low_sep" if severe_abort else "preview_low_sep_flagged_edge",
                                    "preview_l_sep": round(l_sep_6, 2),
                                    "preview_rdl25": round(rdl25_6, 2),
                                    "preview_flg_streak": int(flg_streak),
                                    "fg_l": round(float(sep_p.get("fg_l", forensics.lab_l_mean)), 2),
                                }
                                break
                    except Exception:
                        pass

                latents = pipe.scheduler.step(-pred.squeeze(1).unsqueeze(0), t, latents, return_dict=False)[0]
        finally:
            for mod, was_en, prev_sc in lora_bak:
                mod.enabled = was_en
                mod.scale = prev_sc
        timing_ms["dit_denoise_ms"] += round((_time.perf_counter() - t_dn0) * 1000.0, 2)
        if abort_info is not None:
            return None, None, {}, abort_info

        t_vd0 = _time.perf_counter()
        z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
        img = pipe.vae.decode(z_dec, return_dict=False)[0]
        pure_diff = pipe.image_processor.postprocess(img, output_type="pil")[0]
        timing_ms["vae_decode_ms"] += round((_time.perf_counter() - t_vd0) * 1000.0, 2)

        st1, lm_out, qa, optical_maps, f_tm = run_route2_stage1_finish_chain(
            pure_diff=pure_diff,
            placed_rgb=placed_rgb,
            alpha_clean=alpha_clean,
            px_bbox=px_bbox,
            forensics=forensics,
            art_plan=art_plan,
            fact_contract=fact_contract,
            halo_tel=halo_tel,
            stype=stype,
            dm=dm,
            enforce_lowkey_flag=enforce_lowkey_flag,
            use_p1_matlock=use_p1_matlock,
            force_p1_matlock=force_p1_matlock,
            strict_pixel_lock=strict_pixel_lock,
            use_v41_relighting=use_v41_relighting,
            cfg=cfg,
            dino_clone_detector=dino_clone_detector,
            optical_maps=optical_maps,
            decont_arr=decont_arr,
        )
        timing_ms["finish_ms"] += f_tm["finish_ms"]
        timing_ms["qa_ms"] += f_tm["qa_ms"]
        return st1, pure_diff, lm_out, qa

    use_v446_low_qa_adapt = bool(cfg.get("use_v446_low_qa_adaptive_cand1", False))

    def _build_v441_adaptive_cand1(prev_qa: Dict[str, Any]) -> Tuple[str, str, str]:
        """Adapt cand-1 prompt & negatives directly from cand-0 hard-fail mode instead of repeating blindly."""
        reasons = set(prev_qa.get("hard_fail_reasons", []))
        slot = "wall" if dm == "ghost_mannequin_studio" else ("floor" if dm in ("hollow_floor", "worn_full_body", "floor_showcase") else "tabletop")
        cspec = STUDIO_COMPAT_BACKDROPS["compat_neutral_stone"]
        base_slot_txt = cspec.get(slot, cspec["tabletop"])
        tail_tags: List[str] = []
        v442_inherit = bool(cfg.get("use_v442_cand1_inherit", False))
        cand_neg = _build_scoped_negative_prompt(V40_NEGATIVE_PROMPT) if v442_inherit else art_plan.negative_prompt

        try:
            _pl = float(prev_qa.get("l_sep", 99.0))
        except (TypeError, ValueError):
            _pl = 99.0
        honest_reasons = set(prev_qa.get("honest_fail_reasons", []))
        honest_low_hqa = bool(use_v464 and float(prev_qa.get("honest_qa_score", 100.0)) < early_stop_honest_qa_thresh)
        honest_ao_miss = bool(use_v464 and ("missing_contact_ao" in honest_reasons))
        low_sep_hit = (
            "severe_low_sep" in reasons
            or "low_figure_ground_sep" in reasons
            or (use_v446_low_qa_adapt and math.isfinite(_pl) and _pl < 5.2)
            or (honest_low_hqa and math.isfinite(_pl) and _pl < 10.5)
        )
        if low_sep_hit:
            prev_fg_l = float(prev_qa.get("fg_l", forensics.lab_l_mean))
            if prev_fg_l < 52.0:
                if v442_inherit:
                    if slot == "wall":
                        scene_txt = "中浅冷灰哑光天然矿物灰泥建筑素墙，细腻微肌理连续平滑延展至画面边缘，5500K 柔和均匀漫射天光，深色前景主体与中浅灰墙面清晰分离"
                    elif slot == "floor":
                        scene_txt = "中浅冷灰哑光天然石灰石平坦地坪与同色系连续哑光微肌理墙面，自然细颗粒纹理延伸至画面四边，5500K 柔和均匀漫射天光，深色前景主体边缘与地面清晰分离"
                    else:
                        scene_txt = "中浅冷灰哑光天然石灰石台面与连续同色系哑光微肌理墙面，自然细颗粒纹理延伸至画面四边，5500K 柔和均匀漫射天光，深色前景主体与背景明度清晰分离"
                    tail_tags.append("low_sep_midbright_v442")
                else:
                    if slot == "wall":
                        scene_txt = "极简高调明亮浅米白哑光建筑微水泥素墙，5500K 柔和漫射自然光均匀照亮背景，深色前景主体与明亮浅色素墙边缘明度清晰分离"
                    elif slot == "floor":
                        use_v447_sifter = (
                            bool(cfg.get("use_v447_cand1_sifter_polish", False))
                            and use_v445_cand1_fix
                            and (fact_contract.scene_compatibility_policy != "studio_compatible_only")
                        )
                        use_v448_floor = (
                            bool(cfg.get("use_v448_cand1_uniform_overhead_floor", False))
                            and use_v445_cand1_fix
                            and (fact_contract.scene_compatibility_policy != "studio_compatible_only")
                        )
                        if use_v447_sifter:
                            scene_txt = (
                                "明亮浅暖灰米白天然微孔洞石平坦地坪与整面连贯平直的浅暖灰手工批刀矿物灰泥素墙，"
                                "自然细腻石材微孔与手工批刀颗粒肌理无缝延续至画面上下左右四条边缘，"
                                "5500K 均匀漫射自然天光平铺全幅（左右边缘至画面中央受光均匀一致，绝无建筑拱门、凹槽壁龛、柱边阴影或光滑亮白侧边条），"
                                "前景主体与明亮浅暖灰墙面清晰分离"
                            )
                            cand_neg = (
                                f"{cand_neg}，建筑拱门，拱形门洞，凹槽壁龛，门柱边框，左右亮白边条，墙角硬阴影分割，光滑纯色侧边"
                            )
                        elif use_v448_floor:
                            scene_txt = (
                                "温润中浅暖灰哑光石灰石平坦地坪与整面连续单一的柔和浅暖灰微肌理平直素墙，"
                                "自然材质纹理无缝延展至四边边缘，"
                                "5200K 均匀柔和画廊漫射顶光平铺全幅（画面左右受光对称均匀、绝无左侧亮窗光带、侧向强光或垂直墙角转折），"
                                "深色主体与背景清晰分离"
                            )
                            cand_neg = (
                                f"{cand_neg}，左侧亮光带，侧窗光斑，垂直墙角转折，竖向墙柱，建筑拱门，凹槽壁龛"
                            )
                        elif use_v445_cand1_fix:
                            scene_txt = "温润中浅暖灰哑光石灰石平坦地坪与柔和浅暖灰微肌理素墙，自然材质连续延展至四边边缘，5500K 柔和漫射自然天光，深色主体与背景清晰分离"
                        else:
                            scene_txt = "极简高调明亮浅米白天然石灰岩平坦地坪与极净浅暖白哑光墙面，5500K 柔和漫射自然天光，深色主体与明亮地面边缘清晰分离"
                    else:
                        scene_txt = "极简高调明亮浅米白哑光天然石灰岩台面与极净浅暖白微肌理素墙，5500K 柔和漫射自然天光，深色前景主体边缘与明亮浅色背景明度清晰分离"
                    if use_v445_cand1_fix:
                        cand_neg = f"{cand_neg}，上下白边，左右白边，白框卡片，拍立得留白，内嵌相框"
                    if (
                        bool(cfg.get("use_v447_cand1_sifter_polish", False))
                        and use_v445_cand1_fix
                        and slot == "floor"
                        and (fact_contract.scene_compatibility_policy != "studio_compatible_only")
                    ):
                        tail_tags.append("low_sep_bright_v447")
                    elif (
                        bool(cfg.get("use_v448_cand1_uniform_overhead_floor", False))
                        and use_v445_cand1_fix
                        and slot == "floor"
                        and (fact_contract.scene_compatibility_policy != "studio_compatible_only")
                    ):
                        tail_tags.append("low_sep_bright_v448")
                    else:
                        tail_tags.append(
                            "low_sep_bright_v446"
                            if (use_v445_cand1_fix and use_v446_low_qa_adapt)
                            else "low_sep_bright"
                        )
            else:
                if slot == "wall":
                    scene_txt = "极简沉稳中深暖灰哑光微肌理建筑素墙，5200K 柔和漫射侧光，浅色前景主体与中深灰素墙边缘清晰立现绝不融边"
                elif slot == "floor":
                    scene_txt = "极简沉稳中深暖灰天然石灰石地坪与中深灰哑光素墙，5200K 柔和漫射光，浅色前景主体与中深灰背景清晰分离"
                else:
                    scene_txt = "极简沉稳中深暖灰哑光微肌理石材台面与柔和中深灰建筑素墙，5200K 均匀漫射侧光，浅色主体边缘与中深灰背景清晰立现绝不融边"
                tail_tags.append("low_sep_dark")
        else:
            scene_txt = base_slot_txt

        if "quantity_drift" in reasons:
            tail_tags.append("qty_drift")
            if v442_inherit:
                scene_txt = (
                    f"{scene_txt}；全出血满幅实拍，绝无白边相框，严格仅保留前景既有商品本体，"
                    "背景环境与台面完全空旷干净无多余物件，8k 顶级商业棚拍"
                )
            else:
                scene_txt = (
                    f"{scene_txt}；全出血满幅实拍，绝无白边相框；严格仅保留前景既有商品本体（含其原始附属配饰），"
                    "台面与背景完全空旷纯净，严禁额外生成第二件相似商品、多余瓶杯或散落水果"
                )
            if forensics.category == "beverage_glass" or fact_contract.material_tier == "transparent_liquid":
                cand_neg = f"{cand_neg}，第二个玻璃杯，第二瓶饮品，多余杯瓶，桌面额外水果，散落青柠，多出的水果片，长虹玻璃竖纹"
        elif "outer_white_frame" in reasons or "ghost_silhouette" in reasons:
            tail_tags.append("frame_ghost")
            scene_txt = (
                f"{scene_txt}；全出血满幅直拍，自然石材纹理与墙面连续无缝延展至画幅四边边缘，"
                "绝无白边相框、卡片白边或内嵌边框，无人空景绝无背影人影"
            )
            cand_neg = f"{cand_neg}，上下白边，左右白边，白框卡片，拍立得留白，内嵌相框"
        elif "severe_tangent_conflict" in reasons:
            tail_tags.append("tangent_clean")
            scene_txt = (
                f"{scene_txt}；全出血满幅直拍，极简干净素雅连续背景墙与平坦哑光台面，完全空旷纯净无多余物品，"
                "绝无树枝、绿叶、杂乱竖线、小石块或窗框线条，8k 顶级商业棚拍"
            )
            cand_neg = f"{cand_neg}，杂乱背景竖线，树枝，杂物，窗框竖条，植物枝叶，微缩石块底座"
        elif honest_ao_miss:
            tail_tags.append("honest_ao_retry")
            scene_txt = (
                f"{scene_txt}；全出血满幅实拍，绝无白边相框，平整细腻哑光台面与地坪承托前景主体，"
                "底部呈现清晰柔和的自然接触阴影与环境光遮蔽（AO），严禁漂浮感或台面发白反光，8k 顶级商业棚拍"
            )
            cand_neg = f"{cand_neg}，漂浮悬空，无投影，台面过曝发白，强反光底面"
        elif honest_low_hqa:
            tail_tags.append("honest_hqa_retry")
            scene_txt = (
                f"{scene_txt}；全出血满幅直拍，极简干净素雅连续背景墙与平整哑光承托面，"
                "自然柔和底部接触阴影清晰落地，严格仅保留唯一前景商品无杂物，8k 顶级商业棚拍"
            )
            cand_neg = f"{cand_neg}，杂乱背景竖线，窗框竖条，漂浮悬空，浑浊色块"
        else:
            tail_tags.append("sep_clean")
            scene_txt = f"{scene_txt}；全出血满幅实拍，绝无白边相框，严格仅保留唯一前景商品无杂物，8k 顶级商业棚拍"

        if bool(cfg.get("use_v444_retry_vessel_guard", False)) and (
            dm == "macro_tabletop" or forensics.category == "fresh_macro"
        ):
            scene_txt = (
                f"{scene_txt}，台面与背景除前景既有商品外完全空无一物，果梗/枝叶自然舒展，"
                "严禁任何花瓶、陶罐、透明玻璃杯、玻璃容器、瓶口或餐具摆件"
            )
            extra_macro_neg = str(cfg.get("fresh_macro_extra_neg", "")).strip()
            if extra_macro_neg:
                cand_neg = f"{cand_neg}，{extra_macro_neg}"
            tail_tags.append("macro_vessel_guard")

        if bool(cfg.get("use_v441_ratio_framing", False)) and float(height) > float(width) * 1.15:
            scene_txt = f"{scene_txt}；竖构图全出血满幅延展至上下四边，严禁上下留白"
        mode_tag = "+".join(tail_tags) if tail_tags else "compat_stone"
        return scene_txt, cand_neg, mode_tag

    # 4. Generate up to N candidates with Smart Dynamic Early-Stop (cuts GPU cost >=30% on clean SKUs!)
    candidates = []
    cand_trace = []
    n_cands = max(1, int(num_candidates))
    use_v43_retry = bool(cfg.get("use_v43_p0_retry", False))
    strict_low_sep_retry = bool(cfg.get("use_v443_strict_hardpass_retry", False))
    use_v441_adapt = bool(cfg.get("use_v441_adaptive_retry", False)) or bool(cfg.get("use_v442_cand1_inherit", False))
    GENERATIVE_REDLINES = {"outer_white_frame", "ghost_silhouette", "quantity_drift", "severe_low_sep"}
    if use_v460_p0:
        GENERATIVE_REDLINES = GENERATIVE_REDLINES | {"severe_tangent_conflict"}
    EARLY_STOP_REDLINES = (GENERATIVE_REDLINES | {"low_figure_ground_sep"}) if strict_low_sep_retry else GENERATIVE_REDLINES
    aborted_prev_info: Optional[Dict[str, Any]] = None
    for ci in range(n_cands):
        c_seed = seed + ci * 101
        cand_prompt = art_plan.scene_prompt
        cand_neg = art_plan.negative_prompt
        adapt_mode = "base"
        if ci > 0 and use_v441_adapt and aborted_prev_info is not None:
            if bool(cfg.get("use_v442_cand1_inherit", False)) and ci == 1:
                c_seed = seed + 313
            proxy_prev = {
                "hard_fail_reasons": ["low_figure_ground_sep"],
                "l_sep": float(aborted_prev_info["preview_l_sep"]),
                "fg_l": float(aborted_prev_info["fg_l"]),
            }
            cand_prompt, cand_neg, adapt_mode = _build_v441_adaptive_cand1(proxy_prev)
            aborted_prev_info = None
        elif ci > 0 and use_v441_adapt and candidates and _should_trigger_adaptive_cand1(
            prev_hard_pass=bool(candidates[-1][0]),
            prev_qa_score=float(candidates[-1][1]),
            prev_l_sep=candidates[-1][6].get("l_sep", None),
            early_stop_qa_thresh=early_stop_qa_thresh,
            use_v446_low_qa_adapt=use_v446_low_qa_adapt,
            use_v464_honest_adapt=use_v464,
            prev_honest_hard_pass=bool(candidates[-1][6].get("honest_hard_pass", True)),
            prev_honest_qa=float(candidates[-1][6].get("honest_qa_score", 100.0)),
            early_stop_honest_qa_thresh=early_stop_honest_qa_thresh,
        ):
            if bool(cfg.get("use_v442_cand1_inherit", False)) and ci == 1:
                c_seed = seed + 313
            cand_prompt, cand_neg, adapt_mode = _build_v441_adaptive_cand1(candidates[-1][6])
        want_cond_p1 = bool(
            ci > 0
            and cfg.get("conditional_p1_glass_fallback", False)
            and fact_contract.material_tier == "transparent_liquid"
            and candidates
            and ({"low_figure_ground_sep", "severe_low_sep"} & set(candidates[-1][6].get("hard_fail_reasons", [])))
            and ("quantity_drift" not in candidates[-1][6].get("hard_fail_reasons", []))
        )
        st1, p_diff, lm_c, qa_c = _run_stage1_once(
            cand_prompt,
            cand_neg,
            c_seed,
            force_p1_matlock=want_cond_p1,
            allow_midstep_abort=bool(ci == 0 and n_cands > 1 and cfg.get("use_v454_midstep_cand0_abort", False)),
        )
        if st1 is None and qa_c.get("aborted_midstep", False):
            cand_trace.append({
                "cand": ci,
                "cand_seed": int(c_seed),
                "hard_pass": False,
                "qa_score": None,
                "hard_fail_reasons": ["low_figure_ground_sep"],
                "l_sep": float(qa_c["preview_l_sep"]),
                "dup_reason": "midstep_aborted",
                "dino_max_ext_sim": 0.0,
                "adaptive_mode": adapt_mode,
                "aborted_midstep": True,
                "abort_step": int(qa_c["abort_step"]),
                "abort_reason": str(qa_c["abort_reason"]),
                "preview_rdl25": float(qa_c["preview_rdl25"]),
                "preview_flg_streak": int(qa_c["preview_flg_streak"]),
            })
            aborted_prev_info = qa_c
            continue
        aborted_prev_info = None
        cand_trace.append({
            "cand": ci,
            "cand_seed": int(c_seed),
            "hard_pass": bool(qa_c["hard_pass"]),
            "qa_score": float(qa_c["qa_score"]),
            "honest_hard_pass": bool(qa_c.get("honest_hard_pass", True)),
            "honest_qa_score": float(qa_c.get("honest_qa_score", qa_c["qa_score"])),
            "contact_shadow_score": float(qa_c.get("contact_shadow_score", 60.0)),
            "hard_fail_reasons": list(qa_c.get("hard_fail_reasons", [])),
            "l_sep": float(qa_c.get("l_sep", 0.0)),
            "dup_reason": str(qa_c.get("dup_reason", "clean")),
            "dino_max_ext_sim": float(qa_c.get("dino_max_ext_sim", 0.0)),
            "adaptive_mode": adapt_mode,
        })
        candidates.append((qa_c["hard_pass"], qa_c["qa_score"], ci, st1, p_diff, lm_c, qa_c, cand_prompt, False))
        honest_es_ok = (
            (not use_v464)
            or (
                bool(qa_c.get("honest_hard_pass", True))
                and float(qa_c.get("honest_qa_score", 100.0)) >= early_stop_honest_qa_thresh
            )
        )
        if use_v43_retry:
            has_gen_redline = bool(set(qa_c.get("hard_fail_reasons", [])) & EARLY_STOP_REDLINES)
            if (not has_gen_redline) and (not qa_c.get("is_plastic_gradient", False)) and qa_c["qa_score"] >= early_stop_qa_thresh and honest_es_ok:
                break
        elif fast_early_stop:
            if (
                qa_c["hard_pass"]
                and (not qa_c.get("is_plastic_gradient", False))
                and (not qa_c.get("has_quantity_drift", False))
                and qa_c["qa_score"] >= early_stop_qa_thresh
                and honest_es_ok
            ):
                break
        else:
            if qa_c["hard_pass"] and (not qa_c["has_tangent_conflict"]) and (not qa_c.get("is_plastic_gradient", False)) and qa_c["qa_score"] >= 94.0:
                break

    # Safe Fallback if ALL candidates hit a hard physical/frame/quantity-drift failure!
    used_fallback = False
    need_fallback = (
        (not any((not (set(c[6].get("hard_fail_reasons", [])) & GENERATIVE_REDLINES)) and c[1] >= 62.0 for c in candidates))
        if use_v43_retry
        else (not any(c[0] for c in candidates))
    )
    if need_fallback:
        if use_v4_p0 or diversity_scheduler is not None:
            cspec = STUDIO_COMPAT_BACKDROPS["compat_neutral_stone"]
            if dm == "ghost_mannequin_studio":
                slot = "wall"
            elif dm in ("hollow_floor", "worn_full_body", "floor_showcase"):
                slot = "floor"
            else:
                slot = "tabletop"
            fb_prompt = (
                f"{cspec.get(slot, cspec['tabletop'])}；全出血满幅实拍，绝无白边相框，严格仅保留前景既有商品本体，"
                "背景环境完全空旷干净无多余同类商品、无额外人物、无杂物、无文字，8k 顶级商业棚拍"
            )
            if dm == "macro_tabletop":
                fb_prompt += "，纯空白素雅哑光浅色石材台面与极简空墙，果梗自然悬空，严禁任何花瓶、陶罐、透明玻璃杯、细颈瓶、果盘或额外水果"
            elif dm == "ghost_mannequin_studio":
                fb_prompt += "，极简纯净单一浅灰/浅白哑光墙面，绝对禁止出现第二件衣服、外套、西装、衣架、挂杆或配饰"
            if bool(cfg.get("use_v444_retry_vessel_guard", False)) and (
                forensics.category == "beverage_glass" or fact_contract.material_tier == "transparent_liquid"
            ):
                fb_prompt += "，纯空白素雅台面与极简纯净墙面，仅保留前景这一杯饮品，严禁第二个玻璃杯、第二瓶饮品、多余杯瓶或散落水果"
            fb_neg = _build_scoped_negative_prompt(V40_NEGATIVE_PROMPT)
            if bool(cfg.get("use_v444_retry_vessel_guard", False)) and (
                forensics.category == "beverage_glass" or fact_contract.material_tier == "transparent_liquid"
            ):
                fb_neg = f"{fb_neg}，第二个玻璃杯，第二瓶饮品，多余杯瓶，桌面额外水果，散落青柠，多出的水果片，长虹玻璃竖纹"
        else:
            fb_plan = select_editorial_art_direction(
                product_rgba=product_rgba,
                support_type=stype,
                item_name=item_name,
                hint_prompt=fallback_scene_prompt,
                preferred_theme="neutral_daylight_concrete" if dm not in ("ghost_mannequin_studio", "hanging_with_rail", "worn_full_body", "macro_tabletop") else None,
                sample_id=sample_id,
                forensics=forensics,
            )
            fb_prompt, fb_neg = fb_plan.scene_prompt, fb_plan.negative_prompt
        st1_fb, pd_fb, lm_fb, qa_fb = _run_stage1_once(fb_prompt, fb_neg, seed + 997)
        cand_trace.append({
            "cand": 99,
            "hard_pass": bool(qa_fb["hard_pass"]),
            "qa_score": float(qa_fb["qa_score"]),
            "hard_fail_reasons": list(qa_fb.get("hard_fail_reasons", [])),
            "l_sep": float(qa_fb.get("l_sep", 0.0)),
            "dup_reason": str(qa_fb.get("dup_reason", "clean")),
            "dino_max_ext_sim": float(qa_fb.get("dino_max_ext_sim", 0.0)),
        })
        candidates.append((qa_fb["hard_pass"], qa_fb["qa_score"], 99, st1_fb, pd_fb, lm_fb, qa_fb, fb_prompt, True))

    # Rank candidates cleanly (when v432_rerank=True, guard against mild tonal warnings discarding 85+ clean shots!)
    first_pass_ok = bool(cand_trace[0]["hard_pass"]) if cand_trace else False
    if cfg.get("v432_rerank", False):
        hp_cands = [c for c in candidates if c[0]]
        soft_clean = [c for c in candidates if (not (set(c[6].get("hard_fail_reasons", [])) & GENERATIVE_REDLINES))]
        if use_v464:
            _honest_key = lambda x: (1 if bool(x[6].get("honest_hard_pass", True)) else 0, float(x[6].get("honest_qa_score", x[1])), float(x[1]))
            if hp_cands:
                best_hp = max(hp_cands, key=_honest_key)
                best_soft = max(soft_clean, key=_honest_key) if soft_clean else None
                if (
                    best_soft is not None
                    and (not best_soft[0])
                    and bool(best_soft[6].get("honest_hard_pass", True))
                    and (not bool(best_hp[6].get("honest_hard_pass", True)) or (best_soft[1] >= 82.0 and (best_soft[1] - best_hp[1]) >= 5.0))
                ):
                    chosen_cand = best_soft
                else:
                    chosen_cand = best_hp
            else:
                chosen_cand = max(soft_clean, key=_honest_key) if soft_clean else max(candidates, key=_honest_key)
        elif hp_cands:
            best_hp = max(hp_cands, key=lambda x: x[1])
            best_soft = max(soft_clean, key=lambda x: x[1]) if soft_clean else None
            if best_soft is not None and (not best_soft[0]) and best_soft[1] >= 82.0 and (best_soft[1] - best_hp[1]) >= 5.0:
                chosen_cand = best_soft
            else:
                chosen_cand = best_hp
        else:
            chosen_cand = max(soft_clean, key=lambda x: x[1]) if soft_clean else max(candidates, key=lambda x: x[1])
        _, _, best_idx, stage1_img, pure_diff_img, light_meta, best_qa, used_prompt, used_fallback = chosen_cand
    else:
        candidates.sort(key=lambda x: (1 if x[0] else 0, x[1]), reverse=True)
        _, _, best_idx, stage1_img, pure_diff_img, light_meta, best_qa, used_prompt, used_fallback = candidates[0]

    color_fid = measure_interior_color_delta(stage1_img, placed_rgb, alpha_clean)
    best_qa["selected_cand"] = best_idx
    best_qa["num_candidates_tried"] = len(cand_trace)
    best_qa["midstep_aborted_count"] = sum(1 for ct in cand_trace if ct.get("aborted_midstep", False))
    best_qa["first_pass"] = first_pass_ok
    best_qa["used_fallback"] = used_fallback
    best_qa["cand_trace"] = cand_trace
    best_qa["rgba_debris_guard"] = rgba_debris_tel
    best_qa.update(color_fid)
    timing_ms["total_stage1_ms"] = round((_time.perf_counter() - t_all0) * 1000.0, 2)

    # 5. Benchmark-Box Contrast-Aware Typography (for direct V2/V3/V3.5 metric parity when text_boxes given)
    poster_img = render_editorial_typography(
        stage1_img,
        safe_tbs,
        lighting_meta=light_meta,
        typo_style=art_plan.typo_style,
        accent_hint=art_plan.accent_hint,
        use_refined_sizing=False,
        allow_backing_plate=True,
    )

    return {
        "poster_img": poster_img,
        "stage1_img": stage1_img,
        "pure_diff_img": pure_diff_img,
        "art_plan": art_plan,
        "diverse_plan": diverse_plan,
        "fact_contract": fact_contract,
        "halo_telemetry": halo_tel,
        "timing_ms": timing_ms,
        "forensics": forensics,
        "qa_report": best_qa,
        "lighting_meta": light_meta,
        "support_info": support_info,
        "safe_pbox": safe_pbox,
        "safe_tbs": safe_tbs,
        "placed_ref": placed_rgb,
        "alpha": alpha_clean,
        "px_bbox": px_bbox,
        "clean_scene_prompt": used_prompt,
        "finish_ctx": {
            "enforce_lowkey_flag": enforce_lowkey_flag,
            "use_p1_matlock": use_p1_matlock,
            "force_p1_matlock": bool(best_qa.get("used_cond_p1_matlock", False)),
            "decont_arr": decont_arr,
            "optical_maps": optical_maps,
        },
    }
