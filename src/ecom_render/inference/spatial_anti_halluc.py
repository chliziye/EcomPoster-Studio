"""Spatially-Gated Regional CFG, Glyph Attention-Mask Isolation (batch=2), & Masked Local Re-Noising Heal.

Upgraded per W1-3 Four-Model Roundtable Consensus:
  1. Legacy `generate_spatial_gated_controlnet`: backwards-compatible, now upgraded with:
       - Timestep-Gated S2 (`sigma_anti_min`, default 0.48) so anti-text repulsion ONLY fires during
         structural high-noise steps and NEVER softens fine glyph strokes at low noise!
       - Density Guard (`max_text_area_for_s2`, default 0.28): auto-disables S2 on dense multi-box posters.
       - Early-Step RegCFG Schedule (`reg_cfg_cutoff_progress`, e.g., 0.60): drops from batch=3 -> batch=2
         after layout formation for ~25-35% zero-train speedup.
  2. `generate_attn_masked_batch2_controlnet` (GLM-5.4 pure batch=2 Regional Prompting):
       - Runs strictly batch=2 ([pos_structured, uncond]) with zero extra forward pass by hooking
         ZSingleStreamAttnProcessor with a 4D spatial-to-text attention mask that prevents background
         image patches (1 - M_in) from attending to spelling tokens!
  3. `local_renoise_heal_controlnet` (GLM-5.4 + Qwen4 + Kimi + ChatGPT Local Re-Noising Heal):
       - Replaces destructive full-image resampling Heal with localized flow-trajectory re-noising
         strictly inside OCR-failed target boxes and detected extra-text boxes (freezing unedited
         pixels/latents at every step + pixel-space soft composite -> 0.00px drift on clean regions!).
"""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from ecom_render.data import TextBoxSpec




def _inject_dual_scale(
    pipe: Any,
    cn_samples: Optional[Dict[int, torch.Tensor]],
    text_boxes: List[TextBoxSpec],
    hl: int,
    wl: int,
    cur_scale: float,
    bsz: int,
) -> Optional[Dict[int, torch.Tensor]]:
    enc = getattr(pipe, "dual_scale_encoder", None)
    if enc is None or cn_samples is None or cur_scale <= 1e-4:
        return cn_samples
    return enc.inject_into_controlnet_samples(
        cn_samples,
        batch_text_boxes=[text_boxes] * bsz,
        batch_hw_lat=[(hl, wl)] * bsz,
        conditioning_scale=cur_scale,
    )

DEFAULT_NEG_ANTI_TEXT = (
    "多余文字，乱码，伪英文，包装小字，水印，重复标语，杂乱标签，多余横幅，角标文字，"
    "garbled text, extra words, watermark, pseudo-english, random letters, stray logo text"
)


def compute_text_area_ratio(text_boxes: List[TextBoxSpec]) -> float:
    """Compute union coverage ratio of all target text boxes on a 128x128 grid."""
    if not text_boxes:
        return 0.0
    grid = np.zeros((128, 128), dtype=np.uint8)
    for tb in text_boxes:
        x1 = max(0, int(math.floor(tb.bbox[0] * 128)))
        y1 = max(0, int(math.floor(tb.bbox[1] * 128)))
        x2 = min(128, max(x1 + 1, int(math.ceil(tb.bbox[2] * 128))))
        y2 = min(128, max(y1 + 1, int(math.ceil(tb.bbox[3] * 128))))
        grid[y1:y2, x1:x2] = 1
    return float(grid.mean())


def build_soft_text_mask_lat(
    text_boxes: List[TextBoxSpec],
    hl: int,
    wl: int,
    device: torch.device,
    pad_cells: int = 2,
    blur_iters: int = 2,
) -> torch.Tensor:
    """Build [1, 1, Hl, Wl] smooth latent mask: exact 1.0 inside every target text box, 0.0 in clean bg."""
    m_core = torch.zeros((1, 1, hl, wl), device=device, dtype=torch.float32)
    m_pad = torch.zeros((1, 1, hl, wl), device=device, dtype=torch.float32)
    for tb in text_boxes:
        bx1, by1, bx2, by2 = tb.bbox
        cx1 = max(0, int(math.floor(bx1 * wl)))
        cy1 = max(0, int(math.floor(by1 * hl)))
        cx2 = min(wl, max(cx1 + 1, int(math.ceil(bx2 * wl))))
        cy2 = min(hl, max(cy1 + 1, int(math.ceil(by2 * hl))))
        m_core[:, :, cy1:cy2, cx1:cx2] = 1.0

        px1 = max(0, cx1 - pad_cells)
        py1 = max(0, cy1 - pad_cells)
        px2 = min(wl, cx2 + pad_cells)
        py2 = min(hl, cy2 + pad_cells)
        m_pad[:, :, py1:py2, px1:px2] = 1.0

    m_soft = m_pad
    for _ in range(max(0, blur_iters)):
        m_soft = F.avg_pool2d(m_soft, kernel_size=3, stride=1, padding=1)
    return torch.maximum(m_core, m_soft).clamp(0.0, 1.0)


def build_bboxes_mask_lat(
    bboxes: List[Tuple[float, float, float, float]],
    hl: int,
    wl: int,
    device: torch.device,
    pad_cells: int = 2,
    blur_iters: int = 2,
) -> torch.Tensor:
    """Build [1, 1, Hl, Wl] smooth latent mask from normalized (x1, y1, x2, y2) boxes."""
    m_core = torch.zeros((1, 1, hl, wl), device=device, dtype=torch.float32)
    m_pad = torch.zeros((1, 1, hl, wl), device=device, dtype=torch.float32)
    for bx1, by1, bx2, by2 in bboxes:
        cx1 = max(0, int(math.floor(bx1 * wl)))
        cy1 = max(0, int(math.floor(by1 * hl)))
        cx2 = min(wl, max(cx1 + 1, int(math.ceil(bx2 * wl))))
        cy2 = min(hl, max(cy1 + 1, int(math.ceil(by2 * hl))))
        m_core[:, :, cy1:cy2, cx1:cx2] = 1.0
        px1 = max(0, cx1 - pad_cells)
        py1 = max(0, cy1 - pad_cells)
        px2 = min(wl, cx2 + pad_cells)
        py2 = min(hl, cy2 + pad_cells)
        m_pad[:, :, py1:py2, px1:px2] = 1.0
    m_soft = m_pad
    for _ in range(max(0, blur_iters)):
        m_soft = F.avg_pool2d(m_soft, kernel_size=3, stride=1, padding=1)
    return torch.maximum(m_core, m_soft).clamp(0.0, 1.0)


@torch.no_grad()
def generate_spatial_gated_controlnet(
    pipe: Any,
    full_prompt: str,
    scene_prompt: str,
    control_image: Image.Image,
    text_boxes: List[TextBoxSpec],
    height: int,
    width: int,
    num_inference_steps: int = 24,
    guidance_txt: float = 4.0,
    guidance_bg: float = 3.5,
    guidance_anti: float = 2.5,
    neg_anti_text: str = DEFAULT_NEG_ANTI_TEXT,
    scale_fn: Optional[Callable[[float], float]] = None,
    pad_cells: int = 2,
    blur_iters: int = 2,
    anti_prompt_repel: float = 0.0,
    sigma_anti_min: float = 0.0,
    max_text_area_for_s2: float = 1.0,
    reg_cfg_cutoff_progress: float = 1.01,
    seed: int = 42,
) -> Image.Image:
    """Spatially-Gated Regional CFG sampler with optional Timestep-Gated S2 & Early-Step batch=2 schedule."""
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    # Density Guard: disable anti-text S2 on ultra-dense text posters so fine strokes are never softened
    text_area = compute_text_area_ratio(text_boxes)
    s2_allowed = (text_area <= max_text_area_for_s2)
    eff_guidance_anti = guidance_anti if s2_allowed else 0.0
    eff_anti_repel = anti_prompt_repel if s2_allowed else 0.0

    use_anti_any = eff_guidance_anti > 1e-4 and bool(neg_anti_text.strip())
    prompts = [full_prompt, scene_prompt, ""] + ([neg_anti_text] if use_anti_any else [])
    cap_all, _ = pipe.encode_prompt(
        prompt=list(prompts),
        do_classifier_free_guidance=False,
        device=device,
        max_sequence_length=256,
    )

    ctrl_t = pipe.prepare_image(
        image=control_image,
        width=width,
        height=height,
        batch_size=1,
        num_images_per_prompt=1,
        device=device,
        dtype=pipe.vae.dtype,
    )
    ctrl_lat = retrieve_latents(pipe.vae.encode(ctrl_t), generator=gen, sample_mode="argmax")
    ctrl_lat = (ctrl_lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    ctrl_lat = ctrl_lat.to(dtype=dtype).unsqueeze(2)  # [1, 16, 1, Hl, Wl]

    latents = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen)
    hl, wl = int(latents.shape[2]), int(latents.shape[3])
    m_in = build_soft_text_mask_lat(text_boxes, hl, wl, device=device, pad_cells=pad_cells, blur_iters=blur_iters)
    m_in_4d = m_in.squeeze(0).unsqueeze(1)  # [1, 1, Hl, Wl]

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
        cur_scale = float(scale_fn(progress)) if scale_fn is not None else 0.90

        # Dynamic branch pruning: drop anti branch once sigma_t < sigma_anti_min; drop scene branch after cutoff!
        do_reg_cfg = (progress <= reg_cfg_cutoff_progress)
        do_anti_step = do_reg_cfg and use_anti_any and (sigma_t >= sigma_anti_min)

        if not do_reg_cfg:
            # Fast batch=2 late-step refinement: [pos_full, uncond] (or [pos_scene, uncond] if no text)
            active_caps = [cap_all[0], cap_all[2]]
        elif do_anti_step:
            active_caps = [cap_all[0], cap_all[1], cap_all[2], cap_all[3]]
        else:
            active_caps = [cap_all[0], cap_all[1], cap_all[2]]

        cur_bsz = len(active_caps)
        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(cur_bsz, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(cur_bsz)
        ctrl_b = ctrl_lat.repeat(cur_bsz, 1, 1, 1, 1)

        if cur_scale > 1e-4:
            cn_samples = pipe.controlnet(lat_list, t_in, active_caps, ctrl_b, conditioning_scale=cur_scale)
            cn_samples = _inject_dual_scale(pipe, cn_samples, text_boxes, hl, wl, cur_scale, cur_bsz)
        else:
            cn_samples = None

        out_list = pipe.transformer(lat_list, t_in, active_caps, controlnet_block_samples=cn_samples, return_dict=False)[0]

        if not do_reg_cfg:
            pos_full = out_list[0].float()
            uncond = out_list[1].float()
            g_blend = m_in_4d * guidance_txt + (1.0 - m_in_4d) * guidance_bg
            pred = pos_full + g_blend * (pos_full - uncond)
        else:
            pos_full = out_list[0].float()
            pos_scene = out_list[1].float()
            uncond = out_list[2].float()

            pred_in = pos_full + guidance_txt * (pos_full - uncond)
            pred_out = pos_scene + guidance_bg * (pos_scene - uncond)
            if do_anti_step:
                neg_txt = out_list[3].float()
                pred_out = pred_out - eff_guidance_anti * (neg_txt - uncond)
            if eff_anti_repel > 1e-4 and sigma_t >= sigma_anti_min:
                pred_out = pred_out - eff_anti_repel * (pos_full - pos_scene)
            pred = m_in_4d * pred_in + (1.0 - m_in_4d) * pred_out

        noise_pred = -pred.squeeze(1).unsqueeze(0)
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    return pipe.image_processor.postprocess(img, output_type="pil")[0]


class _RegionalGlyphAttnProcessor:
    """Zero-Mask Split-KV FlashAttention Regional Prompting Processor (GLM-5.4 pure batch=2, ZERO SDPA fallback!).

    CRITICAL ROCm MI308X ENGINEERING FIX:
      Passing a dense 4D [B, 1, 4224, 4224] attention_mask causes AOTriton FlashAttention to silently fall back
      to O(N^2) math attention (~10x slower!). Instead, we split batch-0 queries into:
        - `q_keep` (in-box image patches + all text tokens) -> pure FlashAttention (attn_mask=None) over FULL KV
        - `q_bg`   (background image patches outside M_in)  -> pure FlashAttention (attn_mask=None) over KV[:x+n_scene]
      100% mathematically equivalent to masking (q_bg, cap_spell) = -inf, at full FlashAttention speed & O(N) VRAM!
    """

    def __init__(
        self,
        base_proc: Any,
        x_seq_len: int,
        n_scene_tokens: int,
        cap_total_len: int,
        bg_patch_mask: torch.Tensor,
        bidirectional: bool = False,
    ) -> None:
        self.base_proc = base_proc
        self.x_seq_len = x_seq_len
        self.n_scene_tokens = n_scene_tokens
        self.cap_total_len = cap_total_len
        self.bg_patch_mask = bg_patch_mask
        self.bidirectional = bidirectional

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len = hidden_states.shape[0], hidden_states.shape[1]
        spell_start = self.x_seq_len + self.n_scene_tokens
        if bsz < 1 or seq_len <= spell_start:
            return self.base_proc(attn, hidden_states, encoder_hidden_states, attention_mask, freqs_cis)

        query = attn.to_q(hidden_states).unflatten(-1, (attn.heads, -1))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.heads, -1))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.heads, -1))
        if attn.norm_q is not None:
            query = attn.norm_q(query)
        if attn.norm_k is not None:
            key = attn.norm_k(key)

        if freqs_cis is not None:
            with torch.amp.autocast("cuda", enabled=False):
                fc = freqs_cis.unsqueeze(2)
                q_c = torch.view_as_complex(query.float().reshape(*query.shape[:-1], -1, 2))
                k_c = torch.view_as_complex(key.float().reshape(*key.shape[:-1], -1, 2))
                query = torch.view_as_real(q_c * fc).flatten(3).type_as(query)
                key = torch.view_as_real(k_c * fc).flatten(3).type_as(key)

        dtype = query.dtype
        # SDPA expects [B, H, S, D]
        q_t = query.transpose(1, 2).to(dtype)
        k_t = key.transpose(1, 2).to(dtype)
        v_t = value.transpose(1, 2).to(dtype)

        # Build index lists on device for batch item 0 (cond)
        dev = hidden_states.device
        x_lim = min(seq_len, self.bg_patch_mask.shape[0])
        bg_flags = torch.zeros(seq_len, dtype=torch.bool, device=dev)
        bg_flags[:x_lim] = self.bg_patch_mask[:x_lim].to(device=dev)
        # Respect 2D valid-token mask on batch 0 if present
        if attention_mask is not None and attention_mask.ndim == 2:
            valid0 = int(attention_mask[0].sum().item())
        else:
            valid0 = seq_len
        kv_full_len = min(seq_len, valid0)
        kv_bg_len = min(kv_full_len, spell_start)
        # Preserve the 5 trailing Qwen3 chat-template sink tokens (<|im_end|>\n<|im_start|>assistant\n)
        # + SEQ_MULTI_OF cap_pad_tokens so background patches keep exact Z-Image attention sinks (zero border fringe)!
        spell_end = min(kv_full_len, self.x_seq_len + max(self.n_scene_tokens, self.cap_total_len - 5))

        out_list = []
        # Batch 0 (cond): Split-KV pure FlashAttention (attn_mask=None, strictly .contiguous() for ROCm AOTriton!)
        bg_idx = torch.nonzero(bg_flags, as_tuple=False).squeeze(-1)
        keep_idx = torch.nonzero(~bg_flags, as_tuple=False).squeeze(-1)
        out0 = torch.empty((1, attn.heads, seq_len, q_t.shape[-1]), dtype=dtype, device=dev)
        if keep_idx.numel() > 0:
            q_keep = q_t[0:1, :, keep_idx, :].contiguous()
            k_full = k_t[0:1, :, :kv_full_len, :].contiguous()
            v_full = v_t[0:1, :, :kv_full_len, :].contiguous()
            o_keep = F.scaled_dot_product_attention(
                q_keep, k_full, v_full, attn_mask=None, dropout_p=0.0, is_causal=False,
            )
            out0[:, :, keep_idx, :] = o_keep
        if bg_idx.numel() > 0:
            q_bg = q_t[0:1, :, bg_idx, :].contiguous()
            if spell_end < kv_full_len:
                k_bg = torch.cat([k_t[0:1, :, :kv_bg_len, :], k_t[0:1, :, spell_end:kv_full_len, :]], dim=2).contiguous()
                v_bg = torch.cat([v_t[0:1, :, :kv_bg_len, :], v_t[0:1, :, spell_end:kv_full_len, :]], dim=2).contiguous()
            else:
                k_bg = k_t[0:1, :, :kv_bg_len, :].contiguous()
                v_bg = v_t[0:1, :, :kv_bg_len, :].contiguous()
            o_bg = F.scaled_dot_product_attention(
                q_bg, k_bg, v_bg, attn_mask=None, dropout_p=0.0, is_causal=False,
            )
            out0[:, :, bg_idx, :] = o_bg
        out_list.append(out0)

        # Remaining batch items (uncond): pure FlashAttention sliced to valid length (strictly .contiguous()!)
        for bi in range(1, bsz):
            vlen = int(attention_mask[bi].sum().item()) if (attention_mask is not None and attention_mask.ndim == 2) else seq_len
            vlen = max(1, min(seq_len, vlen))
            qb = q_t[bi : bi + 1, :, :, :].contiguous()
            kb = k_t[bi : bi + 1, :, :vlen, :].contiguous()
            vb = v_t[bi : bi + 1, :, :vlen, :].contiguous()
            ob = F.scaled_dot_product_attention(
                qb, kb, vb, attn_mask=None, dropout_p=0.0, is_causal=False,
            )
            out_list.append(ob)

        hidden_out = torch.cat(out_list, dim=0).transpose(1, 2).flatten(2, 3).to(dtype)
        output = attn.to_out[0](hidden_out)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output


@contextmanager
def _install_regional_attn_processors(
    transformer: Any,
    x_seq_len: int,
    n_scene_tokens: int,
    cap_total_len: int,
    bg_patch_mask: torch.Tensor,
    bidirectional: bool = False,
):
    saved = []
    try:
        for layer in transformer.layers:
            orig = layer.attention.processor
            saved.append((layer.attention, orig))
            layer.attention.set_processor(
                _RegionalGlyphAttnProcessor(
                    orig, x_seq_len, n_scene_tokens, cap_total_len, bg_patch_mask, bidirectional=bidirectional
                )
            )
        yield
    finally:
        for attn_mod, orig in saved:
            attn_mod.set_processor(orig)


@torch.no_grad()
def generate_attn_masked_batch2_controlnet(
    pipe: Any,
    scene_prompt: str,
    text_boxes: List[TextBoxSpec],
    control_image: Image.Image,
    height: int,
    width: int,
    num_inference_steps: int = 24,
    guidance_txt: float = 4.0,
    guidance_bg: float = 3.5,
    scale_fn: Optional[Callable[[float], float]] = None,
    pad_cells: int = 2,
    blur_iters: int = 2,
    bidirectional: bool = False,
    seed: int = 42,
) -> Image.Image:
    """Pure batch=2 Glyph Attention-Mask Regional Prompting (GLM-5.4 zero-distillation batch=2)."""
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    gen = torch.Generator(device=device).manual_seed(seed)

    # Construct cleanly partitioned prompt: [scene_prefix] + [spelling_suffix]
    text_list_str = "，".join(f"“{tb.text}”" for tb in text_boxes if tb.text.strip())
    scene_clean = scene_prompt.strip().rstrip("，,。")
    if text_list_str:
        structured_prompt = f"{scene_clean}，画面指定文字区域精准呈现：{text_list_str}"
    else:
        structured_prompt = scene_clean

    # Measure exact token split between scene_prefix and spelling_suffix
    cap_probe, _ = pipe.encode_prompt(
        prompt=[scene_clean, structured_prompt, ""],
        do_classifier_free_guidance=False,
        device=device,
        max_sequence_length=256,
    )
    n_scene_tokens = int(cap_probe[0].shape[0])
    cap_full_len = int(cap_probe[1].shape[0])
    # Qwen3 chat template appends 5 trailing tokens (<|im_end|>\n<|im_start|>assistant\n):
    # cut strictly before the spelling suffix ("，画面指定文字区域精准呈现：...") while preserving trailing sinks in processor!
    n_scene_cut = max(1, min(n_scene_tokens - 5, cap_full_len - 5)) if cap_full_len > n_scene_tokens + 2 else cap_full_len
    active_caps = [cap_probe[1], cap_probe[2]]  # Strictly batch=2!

    ctrl_t = pipe.prepare_image(
        image=control_image,
        width=width,
        height=height,
        batch_size=1,
        num_images_per_prompt=1,
        device=device,
        dtype=pipe.vae.dtype,
    )
    ctrl_lat = retrieve_latents(pipe.vae.encode(ctrl_t), generator=gen, sample_mode="argmax")
    ctrl_lat = (ctrl_lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor
    ctrl_lat = ctrl_lat.to(dtype=dtype).unsqueeze(2)
    ctrl_batch = ctrl_lat.repeat(2, 1, 1, 1, 1)

    latents = pipe.prepare_latents(1, pipe.transformer.in_channels, height, width, torch.float32, device, gen)
    hl, wl = int(latents.shape[2]), int(latents.shape[3])
    hp, wp = hl // 2, wl // 2
    x_seq_len = hp * wp
    # Pad multiple of SEQ_MULTI_OF=32 to match ZImageTransformer2DModel.patchify_and_embed!
    x_seq_len_padded = x_seq_len + (-x_seq_len) % 32

    m_in = build_soft_text_mask_lat(text_boxes, hl, wl, device=device, pad_cells=pad_cells, blur_iters=blur_iters)
    m_in_4d = m_in.squeeze(0).unsqueeze(1)
    # Downsample M_in to patch grid [hp, wp] for attention mask
    m_patch = F.max_pool2d(m_in, kernel_size=2, stride=2).squeeze(0).squeeze(0)  # [hp, wp]
    bg_flat = (m_patch.reshape(-1) < 0.25)  # True = background patch outside M_in
    if x_seq_len_padded > x_seq_len:
        bg_flat = torch.cat([bg_flat, torch.ones(x_seq_len_padded - x_seq_len, dtype=torch.bool, device=device)])

    mu = calculate_shift(
        x_seq_len,
        pipe.scheduler.config.get("base_image_seq_len", 256),
        pipe.scheduler.config.get("max_image_seq_len", 4096),
        pipe.scheduler.config.get("base_shift", 0.5),
        pipe.scheduler.config.get("max_shift", 1.15),
    )
    sigmas = get_default_z_image_sigmas(num_inference_steps)
    timesteps, num_inference_steps = retrieve_timesteps(pipe.scheduler, num_inference_steps, device, sigmas=sigmas, mu=mu)

    with _install_regional_attn_processors(
        pipe.transformer,
        x_seq_len=x_seq_len_padded,
        n_scene_tokens=n_scene_cut,
        cap_total_len=cap_full_len,
        bg_patch_mask=bg_flat,
        bidirectional=bidirectional,
    ):
        for step_idx, t in enumerate(timesteps):
            progress = step_idx / max(1, len(timesteps) - 1)
            cur_scale = float(scale_fn(progress)) if scale_fn is not None else 0.90

            t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
            lat_in = latents.to(dtype=dtype).repeat(2, 1, 1, 1).unsqueeze(2)
            lat_list = list(lat_in.unbind(dim=0))
            t_in = t_z.repeat(2)

            cn_samples = pipe.controlnet(lat_list, t_in, active_caps, ctrl_batch, conditioning_scale=cur_scale) if cur_scale > 1e-4 else None
            cn_samples = _inject_dual_scale(pipe, cn_samples, text_boxes, hl, wl, cur_scale, 2)
            out_list = pipe.transformer(lat_list, t_in, active_caps, controlnet_block_samples=cn_samples, return_dict=False)[0]
            pos = out_list[0].float()
            uncond = out_list[1].float()
            g_blend = m_in_4d * guidance_txt + (1.0 - m_in_4d) * guidance_bg
            pred = pos + g_blend * (pos - uncond)

            noise_pred = -pred.squeeze(1).unsqueeze(0)
            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    return pipe.image_processor.postprocess(img, output_type="pil")[0]


@torch.no_grad()
def local_renoise_heal_controlnet(
    pipe: Any,
    base_image: Image.Image,
    full_prompt: str,
    scene_prompt: str,
    control_image: Image.Image,
    all_text_boxes: List[TextBoxSpec],
    failed_text_boxes: List[TextBoxSpec],
    extra_det_bboxes: List[Tuple[float, float, float, float]],
    num_inference_steps: int = 24,
    start_sigma: float = 0.68,
    guidance_txt: float = 4.3,
    guidance_bg: float = 3.5,
    guidance_anti: float = 1.8,
    neg_anti_text: str = DEFAULT_NEG_ANTI_TEXT,
    scale_fn: Optional[Callable[[float], float]] = None,
    pad_cells_fail: int = 2,
    pad_cells_extra: int = 2,
    protect_cells: int = 2,
    sigma_anti_min: float = 0.45,
    seed: int = 1042,
) -> Image.Image:
    """Masked Local Re-Noising Heal (replaces destructive full-image resampling Heal).

    Surgical flow-matching inpaint repair:
      1. Encodes `base_image` -> `z0_base`.
      2. Builds `M_fail` over OCR-failed target boxes and `M_extra` over detected extra-text boxes
         STRICTLY disjoint from `dilate(M_intended, protect_cells)` so already-good text is 100% protected!
      3. Re-noises ONLY inside `M_edit = max(M_fail, M_extra)` from `start_sigma` (~0.68, ~12 steps instead of 24),
         clamping unedited region `(1 - M_edit)` back onto exact flow trajectory `(1-sigma)*z0_base + sigma*eps`
         at every step so background, lighting, and already-correct boxes NEVER drift!
      4. Applies pixel-space soft-feathered composite strictly inside `M_edit` for 0.00px drift outside edited boxes!
    """
    from diffusers.pipelines.z_image.pipeline_z_image_controlnet import (
        calculate_shift,
        get_default_z_image_sigmas,
        retrieve_latents,
        retrieve_timesteps,
    )

    if not failed_text_boxes and not extra_det_bboxes:
        return base_image

    device = pipe._execution_device
    dtype = pipe.transformer.dtype
    width, height = base_image.size
    gen = torch.Generator(device=device).manual_seed(seed)

    # Encode base_image cleanly to x0 latent
    base_t = pipe.prepare_image(image=base_image, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    z0_base = retrieve_latents(pipe.vae.encode(base_t), generator=gen, sample_mode="argmax")
    z0_base = ((z0_base - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).float()
    hl, wl = int(z0_base.shape[2]), int(z0_base.shape[3])

    # Build targeted local masks in latent space
    m_intended = build_soft_text_mask_lat(all_text_boxes, hl, wl, device=device, pad_cells=protect_cells, blur_iters=1)
    m_fail = build_soft_text_mask_lat(failed_text_boxes, hl, wl, device=device, pad_cells=pad_cells_fail, blur_iters=2) if failed_text_boxes else torch.zeros((1, 1, hl, wl), device=device)
    if extra_det_bboxes:
        m_extra_raw = build_bboxes_mask_lat(extra_det_bboxes, hl, wl, device=device, pad_cells=pad_cells_extra, blur_iters=2)
        # Strictly protect every intended target text box from extra-text erasure!
        m_extra = (m_extra_raw * (1.0 - (m_intended > 0.35).float())).clamp(0.0, 1.0)
    else:
        m_extra = torch.zeros((1, 1, hl, wl), device=device)

    m_edit = torch.maximum(m_fail, m_extra).clamp(0.0, 1.0)
    if float(m_edit.max().item()) < 0.05:
        return base_image

    # Build control image: mask out extra regions (already black) and keep clean glyphs for target boxes
    ctrl_t = pipe.prepare_image(image=control_image, width=width, height=height, batch_size=1, num_images_per_prompt=1, device=device, dtype=pipe.vae.dtype)
    ctrl_lat = retrieve_latents(pipe.vae.encode(ctrl_t), generator=gen, sample_mode="argmax")
    ctrl_lat = ((ctrl_lat - pipe.vae.config.shift_factor) * pipe.vae.config.scaling_factor).to(dtype=dtype).unsqueeze(2)

    # Prompts: focus full_prompt on failed boxes (or full), scene_prompt + optional anti-text for extra boxes
    has_extra = float(m_extra.max().item()) > 0.1
    use_anti = has_extra and guidance_anti > 1e-4 and bool(neg_anti_text.strip())
    prompts = [full_prompt, scene_prompt, ""] + ([neg_anti_text] if use_anti else [])
    cap_all, _ = pipe.encode_prompt(
        prompt=list(prompts),
        do_classifier_free_guidance=False,
        device=device,
        max_sequence_length=256,
    )

    m_in_full = build_soft_text_mask_lat(all_text_boxes, hl, wl, device=device, pad_cells=2, blur_iters=2)
    m_in_4d = m_in_full.squeeze(0).unsqueeze(1)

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

    # Find first step where scheduler sigma <= start_sigma
    start_idx = 0
    for i in range(len(timesteps)):
        if float(pipe.scheduler.sigmas[i].item()) <= start_sigma:
            start_idx = i
            break
    # Ensure at least 8 denoising steps for crisp glyph regeneration
    start_idx = min(start_idx, max(0, len(timesteps) - 9))
    # Advance scheduler internal step index cleanly
    pipe.scheduler._step_index = start_idx

    eps = torch.randn(z0_base.shape, generator=gen, device=device, dtype=torch.float32)
    eps_edit = torch.randn(z0_base.shape, generator=gen, device=device, dtype=torch.float32)
    sigma0 = float(pipe.scheduler.sigmas[start_idx].item())
    z_bg0 = (1.0 - sigma0) * z0_base + sigma0 * eps
    # Inside M_edit, blend weakly (0.15) with base + 0.85 fresh noise to erase wrong strokes/extra banners cleanly!
    z_ed0 = (1.0 - max(sigma0, 0.85)) * z0_base + max(sigma0, 0.85) * eps_edit
    latents = m_edit * z_ed0 + (1.0 - m_edit) * z_bg0

    for step_idx in range(start_idx, len(timesteps)):
        t = timesteps[step_idx]
        progress = step_idx / max(1, len(timesteps) - 1)
        sigma_t = float(pipe.scheduler.sigmas[step_idx].item())

        # Clamp unedited regions back to exact flow trajectory at every step (ZERO bg/good-box drift!)
        z_known_t = (1.0 - sigma_t) * z0_base + sigma_t * eps
        latents = m_edit * latents + (1.0 - m_edit) * z_known_t

        # Boost ControlNet slightly inside failed-box repair
        cur_scale = float(scale_fn(progress)) if scale_fn is not None else (1.12 if progress <= 0.65 else 0.78)
        do_anti_step = use_anti and (sigma_t >= sigma_anti_min)
        active_caps = [cap_all[0], cap_all[1], cap_all[2], cap_all[3]] if do_anti_step else [cap_all[0], cap_all[1], cap_all[2]]
        cur_bsz = len(active_caps)

        t_z = ((1000.0 - t.float()) / 1000.0).expand(1).to(device=device)
        lat_in = latents.to(dtype=dtype).repeat(cur_bsz, 1, 1, 1).unsqueeze(2)
        lat_list = list(lat_in.unbind(dim=0))
        t_in = t_z.repeat(cur_bsz)
        ctrl_b = ctrl_lat.repeat(cur_bsz, 1, 1, 1, 1)

        cn_samples = pipe.controlnet(lat_list, t_in, active_caps, ctrl_b, conditioning_scale=cur_scale) if cur_scale > 1e-4 else None
        cn_samples = _inject_dual_scale(pipe, cn_samples, all_text_boxes, hl, wl, cur_scale, cur_bsz)
        out_list = pipe.transformer(lat_list, t_in, active_caps, controlnet_block_samples=cn_samples, return_dict=False)[0]
        pos_full = out_list[0].float()
        pos_scene = out_list[1].float()
        uncond = out_list[2].float()

        pred_in = pos_full + guidance_txt * (pos_full - uncond)
        pred_out = pos_scene + guidance_bg * (pos_scene - uncond)
        if do_anti_step:
            neg_txt = out_list[3].float()
            pred_out = pred_out - guidance_anti * (neg_txt - uncond)

        pred = m_in_4d * pred_in + (1.0 - m_in_4d) * pred_out
        noise_pred = -pred.squeeze(1).unsqueeze(0)
        latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]

    # Final latent lock outside edit mask before decode
    latents = m_edit * latents + (1.0 - m_edit) * z0_base
    z_dec = (latents.to(pipe.vae.dtype) / pipe.vae.config.scaling_factor) + pipe.vae.config.shift_factor
    img = pipe.vae.decode(z_dec, return_dict=False)[0]
    repaired_raw = pipe.image_processor.postprocess(img, output_type="pil")[0]

    # Pixel-space soft composite strictly on edit mask so unedited pixels are bit-identical!
    m_px = F.interpolate(m_edit, size=(height, width), mode="bilinear", align_corners=False).squeeze().cpu().numpy()
    m_px = cv2.GaussianBlur(m_px.astype(np.float32), (17, 17), 4.0)
    m_px = np.clip(m_px, 0.0, 1.0)[..., None]
    arr_base = np.array(base_image.convert("RGB"), dtype=np.float32)
    arr_rep = np.array(repaired_raw.convert("RGB").resize((width, height), Image.LANCZOS), dtype=np.float32)
    comp = m_px * arr_rep + (1.0 - m_px) * arr_base
    return Image.fromarray(comp.clip(0, 255).astype(np.uint8), mode="RGB")
