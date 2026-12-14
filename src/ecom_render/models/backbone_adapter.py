"""Unified backbone adapter registry with real Z-Image (diffusers 0.41+) integration on MI308X."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from PIL import Image


@dataclass(frozen=True)
class BackboneSpec:
    name: str
    default_repo_id: str
    params_b: float
    license: str
    architecture: str
    latent_channels: int
    spatial_downsample: int
    recommended_dtype: str = "bf16"


BACKBONE_REGISTRY: Dict[str, BackboneSpec] = {
    "z_image_6b": BackboneSpec(
        name="z_image_6b",
        default_repo_id="Tongyi-MAI/Z-Image",
        params_b=6.0,
        license="Apache-2.0",
        architecture="S3-DiT (Single-Stream Diffusion Transformer)",
        latent_channels=16,
        spatial_downsample=8,
    ),
    "z_image_turbo_6b": BackboneSpec(
        name="z_image_turbo_6b",
        default_repo_id="Tongyi-MAI/Z-Image-Turbo",
        params_b=6.0,
        license="Apache-2.0",
        architecture="S3-DiT Distilled (8-step)",
        latent_channels=16,
        spatial_downsample=8,
    ),
    "flux2_klein_4b": BackboneSpec(
        name="flux2_klein_4b",
        default_repo_id="black-forest-labs/FLUX.2-klein-4B",
        params_b=4.0,
        license="BFL-Open-Weight",
        architecture="MMDiT / Single-Stream Hybrid",
        latent_channels=16,
        spatial_downsample=8,
    ),
    "qwen_image_2_1": BackboneSpec(
        name="qwen_image_2_1",
        default_repo_id="Qwen/Qwen-Image-2.1",
        params_b=7.0,
        license="Qwen-Restricted",
        architecture="Single-Stream DiT + Qwen-VL Encoder",
        latent_channels=16,
        spatial_downsample=8,
    ),
}


class BaseBackboneAdapter(ABC):
    """Abstract interface decoupling EcomGenRender algorithms from a specific DiT checkpoint."""

    def __init__(self, spec: BackboneSpec, model_id: Optional[str] = None) -> None:
        self.spec = spec
        self.model_id = model_id or spec.default_repo_id

    @abstractmethod
    def load(self, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        """Load pretrained transformer, VAE, and text encoder onto MI308X."""

    @abstractmethod
    def attach_lora(self, rank: int, alpha: int, target_modules: List[str], dropout: float = 0.05) -> None:
        """Inject LoRA adapters into the DiT blocks."""

    @abstractmethod
    def encode_prompt(self, prompts: List[str], max_sequence_length: int = 512) -> List[torch.Tensor]:
        """Encode text prompts into backbone conditioning feature sequences."""

    @abstractmethod
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode RGB tensors [B, 3, H, W] in [-1, 1] into scaled/shifted latents."""

    @abstractmethod
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back into RGB tensors [B, 3, H, W] in [-1, 1]."""

    @abstractmethod
    def predict_velocity(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        proxy_latents: Optional[torch.Tensor] = None,
        ref_latents: Optional[List[torch.Tensor]] = None,
        attn_bias: Optional[torch.Tensor] = None,
        proxy_scale: float = 1.0,
    ) -> torch.Tensor:
        """Forward Flow-Matching velocity prediction (v = eps - x_0, t in [0=clean, 1=noise])."""


class _EntityMaskedZImageAttnProcessor:
    """Drop-in replacement for ZSingleStreamAttnProcessor with optional entity-binding attention bias."""

    _attention_backend = None
    _parallel_config = None

    def __init__(self, state_holder: Dict[str, Any]) -> None:
        self._state = state_holder

    def __call__(
        self,
        attn: Any,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        freqs_cis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from diffusers.models.attention_dispatch import dispatch_attention_fn

        query = attn.to_q(hidden_states)
        key = attn.to_k(hidden_states)
        value = attn.to_v(hidden_states)

        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))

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
        query, key = query.to(dtype), key.to(dtype)

        if attention_mask is not None and attention_mask.ndim == 2:
            attention_mask = attention_mask[:, None, None, :]

        # Optional additive entity-binding bias injected on target->ref slices
        extra_bias: Optional[torch.Tensor] = self._state.get("attn_bias")
        target_slice: Optional[Tuple[int, int]] = self._state.get("target_slice")
        ref_slice: Optional[Tuple[int, int]] = self._state.get("ref_slice")
        if extra_bias is not None and target_slice is not None and ref_slice is not None:
            b, seq_len = hidden_states.shape[0], hidden_states.shape[1]
            t0, t1 = target_slice
            r0, r1 = ref_slice
            if t1 <= seq_len and r1 <= seq_len and extra_bias.shape[-2] == (t1 - t0) and extra_bias.shape[-1] == (r1 - r0):
                additive = torch.zeros((b, 1, seq_len, seq_len), device=query.device, dtype=dtype)
                if attention_mask is not None:
                    if attention_mask.dtype == torch.bool:
                        additive = additive.masked_fill(~attention_mask, float("-inf"))
                    else:
                        additive = additive + attention_mask.to(dtype=dtype)
                additive[:, :, t0:t1, r0:r1] = additive[:, :, t0:t1, r0:r1] + extra_bias.to(
                    device=query.device, dtype=dtype
                )
                attention_mask = additive

        hidden_states = dispatch_attention_fn(
            query,
            key,
            value,
            attn_mask=attention_mask,
            dropout_p=0.0,
            is_causal=False,
            backend=self._attention_backend,
            parallel_config=self._parallel_config,
        )
        hidden_states = hidden_states.flatten(2, 3).to(dtype)
        output = attn.to_out[0](hidden_states)
        if len(attn.to_out) > 1:
            output = attn.to_out[1](output)
        return output


class ZImageBackboneAdapter(BaseBackboneAdapter):
    """Real Tongyi-MAI/Z-Image adapter built on diffusers 0.41+ ZImagePipeline for MI308X."""

    def __init__(self, spec: BackboneSpec, model_id: Optional[str] = None) -> None:
        super().__init__(spec, model_id)
        self.pipe: Any = None
        self.transformer: Optional[nn.Module] = None
        self.vae: Optional[nn.Module] = None
        self.device: torch.device = torch.device("cpu")
        self.dtype: torch.dtype = torch.bfloat16
        self._attn_state: Dict[str, Any] = {}

    def _resolve_model_path(self) -> str:
        # Prefer a local model directory under ECOM_MODEL_ROOT before falling back to Hub repo_id
        from ecom_render.utils.paths import get_model_root

        p = Path(self.model_id)
        if p.exists():
            return str(p)
        local_candidate = get_model_root() / self.model_id
        if local_candidate.exists():
            return str(local_candidate)
        return self.model_id

    def load(self, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        from diffusers import ZImagePipeline

        self.device = device
        self.dtype = dtype
        model_path = self._resolve_model_path()
        self.pipe = ZImagePipeline.from_pretrained(model_path, torch_dtype=dtype)
        self.pipe.to(device)
        self.transformer = self.pipe.transformer
        self.vae = self.pipe.vae
        # Freeze VAE & text encoder by default for memory-efficient LoRA/SFT training
        self.vae.requires_grad_(False)
        if getattr(self.pipe, "text_encoder", None) is not None:
            self.pipe.text_encoder.requires_grad_(False)
        self.transformer.requires_grad_(False)

    def install_entity_binding_processors(self) -> int:
        """Install EcomGenRender entity-masked attention processors on all main Z-Image blocks."""
        if self.transformer is None:
            raise RuntimeError("Call load() before install_entity_binding_processors().")
        base_model = self.transformer.get_base_model() if hasattr(self.transformer, "get_base_model") else self.transformer
        count = 0
        for layer in getattr(base_model, "layers", []):
            if hasattr(layer, "attention") and hasattr(layer.attention, "set_processor"):
                layer.attention.set_processor(_EntityMaskedZImageAttnProcessor(self._attn_state))
                count += 1
        return count

    def attach_lora(
        self,
        rank: int = 64,
        alpha: int = 64,
        target_modules: Optional[List[str]] = None,
        dropout: float = 0.05,
    ) -> None:
        if self.transformer is None:
            raise RuntimeError("Call load() before attach_lora().")
        from peft import LoraConfig, get_peft_model

        targets = target_modules or ["to_q", "to_k", "to_v", "to_out.0", "w1", "w2", "w3"]
        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=targets,
            init_lora_weights="gaussian",
        )
        self.transformer = get_peft_model(self.transformer, lora_cfg)
        self.pipe.transformer = self.transformer

    def enable_gradient_checkpointing(self) -> None:
        if self.transformer is not None and hasattr(self.transformer, "enable_gradient_checkpointing"):
            self.transformer.enable_gradient_checkpointing()

    @torch.no_grad()
    def encode_prompt(self, prompts: List[str], max_sequence_length: int = 512) -> List[torch.Tensor]:
        assert self.pipe is not None
        if not hasattr(self, "_prompt_embed_cache"):
            self._prompt_embed_cache: Dict[Tuple[str, int], torch.Tensor] = {}
        results: List[Optional[torch.Tensor]] = [None] * len(prompts)
        missing_idx: List[int] = []
        missing_prompts: List[str] = []
        for i, p in enumerate(prompts):
            key = (p, max_sequence_length)
            if key in self._prompt_embed_cache:
                results[i] = self._prompt_embed_cache[key].to(device=self.device)
            else:
                missing_idx.append(i)
                missing_prompts.append(p)
        if missing_prompts:
            encoded, _ = self.pipe.encode_prompt(
                prompt=missing_prompts,
                device=self.device,
                do_classifier_free_guidance=False,
                max_sequence_length=max_sequence_length,
            )
            for idx, p, emb in zip(missing_idx, missing_prompts, encoded):
                self._prompt_embed_cache[(p, max_sequence_length)] = emb.detach().cpu()
                results[idx] = emb
        return [r for r in results if r is not None]

    @torch.no_grad()
    def encode_images(self, images: torch.Tensor) -> torch.Tensor:
        """Encode RGB [B, 3, H, W] in [-1, 1] using exact Z-Image VAE shift + scaling factors."""
        assert self.vae is not None
        dist = self.vae.encode(images.to(device=self.device, dtype=self.vae.dtype)).latent_dist
        latents = dist.sample()
        shift = getattr(self.vae.config, "shift_factor", 0.0) or 0.0
        scale = getattr(self.vae.config, "scaling_factor", 1.0) or 1.0
        return ((latents - shift) * scale).to(dtype=self.dtype)

    @torch.no_grad()
    def decode_latents(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents [B, C, H_l, W_l] back to RGB [-1, 1]."""
        assert self.vae is not None
        shift = getattr(self.vae.config, "shift_factor", 0.0) or 0.0
        scale = getattr(self.vae.config, "scaling_factor", 1.0) or 1.0
        z = (latents.to(device=self.device, dtype=self.vae.dtype) / scale) + shift
        return self.vae.decode(z, return_dict=False)[0]

    def predict_velocity(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        prompt_embeds: List[torch.Tensor],
        proxy_latents: Optional[torch.Tensor] = None,
        ref_latents: Optional[List[torch.Tensor]] = None,
        role_prompt_embeds: Optional[List[torch.Tensor]] = None,
        attn_bias: Optional[torch.Tensor] = None,
        proxy_scale: float = 1.0,
    ) -> torch.Tensor:
        """Flow-Matching forward pass honoring Z-Image's exact (1-t) & sign conventions.

        Convention alignment:
          - EcomGenRender uses standard FM: t=0 (clean), t=1 (noise), x_t=(1-t)*x_0 + t*eps, v=eps-x_0.
          - Z-Image expects t_z = 1 - t (0=noise, 1=clean) and outputs -v (= x_0 - eps).
        """
        assert self.transformer is not None
        b = noisy_latents.shape[0]
        t_z = (1.0 - timesteps.float()).to(device=self.device)
        noisy_5d = noisy_latents.to(device=self.device, dtype=self.dtype).unsqueeze(2)  # [B, C, 1, H_l, W_l]

        use_omni = (proxy_latents is not None) or (ref_latents is not None and len(ref_latents) > 0)
        self._attn_state.clear()

        if not use_omni:
            x_list = list(noisy_5d.unbind(dim=0))
            out_list = self.transformer(x_list, t_z, prompt_embeds, return_dict=False)[0]
            pred_neg_v = torch.stack([o.squeeze(1) for o in out_list], dim=0)
            return -pred_neg_v

        # Native Z-Image Omni multi-image In-Context mode:
        # Each sample receives [ref_1, ..., proxy, noisy_target] with image_noise_mask [0, ..., 0, 1]
        # and matching per-image cap_feats [role_0, ..., target_prompt]
        x_omni: List[List[torch.Tensor]] = []
        cap_omni: List[List[torch.Tensor]] = []
        noise_masks: List[List[int]] = []

        for i in range(b):
            sample_imgs: List[torch.Tensor] = []
            sample_caps: List[torch.Tensor] = []
            sample_mask: List[int] = []
            default_role_cap = (
                role_prompt_embeds[i]
                if (role_prompt_embeds is not None and i < len(role_prompt_embeds))
                else prompt_embeds[i][:4]
            )
            if ref_latents:
                for rl in ref_latents:
                    sample_imgs.append(rl[i].to(device=self.device, dtype=self.dtype).unsqueeze(1))
                    sample_caps.append(default_role_cap)
                    sample_mask.append(0)
            if proxy_latents is not None:
                p_in = (proxy_latents[i] * float(proxy_scale)).to(device=self.device, dtype=self.dtype).unsqueeze(1)
                sample_imgs.append(p_in)
                sample_caps.append(default_role_cap)
                sample_mask.append(0)
            sample_imgs.append(noisy_5d[i])
            sample_caps.append(prompt_embeds[i])
            sample_mask.append(1)

            x_omni.append(sample_imgs)
            cap_omni.append(sample_caps)
            noise_masks.append(sample_mask)

        out_list = self.transformer(
            x_omni,
            t_z,
            cap_omni,
            siglip_feats=[None] * b,
            image_noise_mask=noise_masks,
            return_dict=False,
        )[0]
        self._attn_state.clear()
        pred_neg_v = torch.stack([o.squeeze(1) for o in out_list], dim=0)
        return -pred_neg_v

    @torch.no_grad()
    def generate_omni_image(
        self,
        prompt: str,
        cond_image: Image.Image,
        role_prompt: str = "结构参考草图，严格遵循内容与布局，忽略粗糙底色",
        height: int = 512,
        width: int = 512,
        num_inference_steps: int = 20,
        guidance_scale: float = 4.0,
        cond_guidance_scale: Optional[float] = None,
        decoupled_cfg: bool = False,
        proxy_cutoff_t: float = 0.0,
        proxy_decay_mode: str = "hard",
        seed: int = 42,
    ) -> Image.Image:
        """Generate an image conditioned on an Omni proxy/reference image.

        Supports two key anti-leakage inference mechanisms:
          1. No-Scaling Hard Cutoff (proxy_decay_mode='hard'): keeps cond_latent at exact 1.0
             scale for t_fm >= proxy_cutoff_t, then cleanly drops cond_latent for t_fm < proxy_cutoff_t
             (avoiding out-of-distribution fractional latent scaling).
          2. Decoupled Dual-CFG (decoupled_cfg=True):
               v = v_uncond + s_cond * (v_cond_only - v_uncond) + s_text * (v_full - v_cond_only)
             allowing strong text/scene rendering (s_text=4.0) with gentle structural/ref guidance
             (s_cond=1.5), eliminating 4x gray-proxy background extrapolation.
        """
        import numpy as np
        from ecom_render.models.schedule import ConditionScheduleConfig, ConditionStrengthScheduler

        assert self.pipe is not None and self.transformer is not None
        self.transformer.eval()

        cond_arr = (
            torch.from_numpy(np.array(cond_image.convert("RGB").resize((width, height), Image.BICUBIC)))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            / 127.5
            - 1.0
        )
        cond_latent = self.encode_images(cond_arr)

        pos_embeds = self.encode_prompt([prompt])
        neg_embeds = self.encode_prompt([""])
        role_embeds = self.encode_prompt([role_prompt])

        sched_cfg = ConditionScheduleConfig(
            proxy_cutoff_t=proxy_cutoff_t,
            proxy_decay_mode=proxy_decay_mode,
        )
        cond_sched = ConditionStrengthScheduler(sched_cfg)

        hl, wl = height // self.spec.spatial_downsample, width // self.spec.spatial_downsample
        gen = torch.Generator(device=self.device).manual_seed(seed)
        latents = torch.randn((1, self.spec.latent_channels, hl, wl), generator=gen, device=self.device, dtype=torch.float32)

        scheduler = self.pipe.scheduler
        try:
            scheduler.set_timesteps(num_inference_steps, device=self.device)
        except TypeError:
            scheduler.set_timesteps(num_inference_steps, device=self.device, mu=0.5)

        s_text = float(guidance_scale)
        s_cond = float(cond_guidance_scale) if cond_guidance_scale is not None else s_text

        for t_step in scheduler.timesteps:
            # Z-Image scheduler timesteps go 1000 -> 0; FM t_fm = t_step / 1000 (1=noise -> 0=clean)
            t_fm = (t_step.float() / 1000.0).clamp(0.0, 1.0).view(1)
            if proxy_decay_mode == "hard":
                cond_active = float(t_fm.item()) >= float(proxy_cutoff_t)
                p_scale = 1.0
            else:
                p_w = float(cond_sched.proxy_weight(t_fm).item())
                cond_active = p_w > 1e-3
                p_scale = p_w

            if cond_active:
                if decoupled_cfg and s_text > 1.0:
                    # Three-way decoupled Dual-CFG: separate condition strength from text guidance
                    v_uncond = self.predict_velocity(
                        noisy_latents=latents,
                        timesteps=t_fm,
                        prompt_embeds=neg_embeds,
                    )
                    v_cond_only = self.predict_velocity(
                        noisy_latents=latents,
                        timesteps=t_fm,
                        prompt_embeds=neg_embeds,
                        proxy_latents=cond_latent,
                        role_prompt_embeds=role_embeds,
                        proxy_scale=p_scale,
                    )
                    v_full = self.predict_velocity(
                        noisy_latents=latents,
                        timesteps=t_fm,
                        prompt_embeds=pos_embeds,
                        proxy_latents=cond_latent,
                        role_prompt_embeds=role_embeds,
                        proxy_scale=p_scale,
                    )
                    v_pred = v_uncond + s_cond * (v_cond_only - v_uncond) + s_text * (v_full - v_cond_only)
                else:
                    v_cond = self.predict_velocity(
                        noisy_latents=latents,
                        timesteps=t_fm,
                        prompt_embeds=pos_embeds,
                        proxy_latents=cond_latent,
                        role_prompt_embeds=role_embeds,
                        proxy_scale=p_scale,
                    )
                    if s_text > 1.0:
                        v_uncond = self.predict_velocity(
                            noisy_latents=latents,
                            timesteps=t_fm,
                            prompt_embeds=neg_embeds,
                        )
                        v_pred = v_uncond + s_text * (v_cond - v_uncond)
                    else:
                        v_pred = v_cond
            else:
                # Post-cutoff refinement: clean text-only CFG without any scaled/noisy proxy latents
                v_text = self.predict_velocity(
                    noisy_latents=latents,
                    timesteps=t_fm,
                    prompt_embeds=pos_embeds,
                )
                if s_text > 1.0:
                    v_uncond = self.predict_velocity(
                        noisy_latents=latents,
                        timesteps=t_fm,
                        prompt_embeds=neg_embeds,
                    )
                    v_pred = v_uncond + s_text * (v_text - v_uncond)
                else:
                    v_pred = v_text

            latents = scheduler.step(v_pred.to(torch.float32), t_step, latents, return_dict=False)[0]

        decoded = self.decode_latents(latents)
        img_np = ((decoded[0].float().clamp(-1.0, 1.0) + 1.0) * 127.5).permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        return Image.fromarray(img_np)

    @torch.no_grad()
    def generate_image(
        self,
        prompt: str,
        height: int = 1024,
        width: int = 1024,
        num_inference_steps: int = 28,
        guidance_scale: float = 4.0,
        negative_prompt: Optional[str] = None,
        seed: int = 42,
    ) -> Image.Image:
        assert self.pipe is not None
        gen = torch.Generator(device=self.device).manual_seed(seed)
        kwargs: Dict[str, Any] = {
            "prompt": prompt,
            "height": height,
            "width": width,
            "num_inference_steps": num_inference_steps,
            "guidance_scale": guidance_scale,
            "generator": gen,
        }
        if negative_prompt and guidance_scale > 1.0:
            kwargs["negative_prompt"] = negative_prompt
        return self.pipe(**kwargs).images[0]


def build_backbone_adapter(backbone_name: str, model_id: Optional[str] = None) -> BaseBackboneAdapter:
    if backbone_name not in BACKBONE_REGISTRY:
        raise ValueError(f"Unknown backbone '{backbone_name}'. Available: {list(BACKBONE_REGISTRY)}")
    spec = BACKBONE_REGISTRY[backbone_name]
    if backbone_name.startswith("z_image"):
        return ZImageBackboneAdapter(spec, model_id=model_id)
    return ZImageBackboneAdapter(spec, model_id=model_id)
