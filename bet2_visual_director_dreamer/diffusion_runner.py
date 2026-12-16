"""SDXL DDIM Dreamer with Tweedie previews, PPAD global baseline, and Localized Director."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from director import build_latent_mask_tensor


def tweedie_x0_scalar(z_t: float, eps: float, alpha_bar: float) -> float:
    """Pure-Python scalar Tweedie estimate x0 = (z_t - sqrt(1 - a) * eps) / sqrt(a)."""
    if alpha_bar <= 0.0 or alpha_bar > 1.0:
        raise ValueError(f"alpha_bar must be in (0, 1], got {alpha_bar}")
    return (z_t - math.sqrt(1.0 - alpha_bar) * eps) / math.sqrt(alpha_bar)


def tweedie_x0(z_t: Any, noise_pred: Any, alpha_bar: Any) -> Any:
    """Tensor Tweedie clean latent estimate x0 from noisy latent z_t and noise prediction."""
    import torch

    sqrt_alpha = torch.sqrt(alpha_bar)
    sqrt_one_minus = torch.sqrt(1.0 - alpha_bar)
    return (z_t - sqrt_one_minus * noise_pred) / sqrt_alpha


@dataclass
class MockImage:
    """Lightweight placeholder image for zero-GPU local testing."""

    method: str
    prompt_id: str
    seed_val: int
    intervened: bool = False
    bbox: Optional[List[float]] = None


class SDXLDreamer:
    """Frozen SDXL DDIM pipeline supporting global and localized mid-trajectory steering."""

    def __init__(
        self,
        model_name: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        resolution: int = 1024,
    ):
        import torch
        from diffusers import DDIMScheduler, StableDiffusionXLPipeline

        self.model_name = model_name
        self.device = device
        self.resolution = int(resolution)

        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16",
        ).to(device)
        # Cast VAE to fp32 to prevent SDXL fp16 NaN black images
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.unet.eval()
        self.pipe.vae.eval()

        self.latent_h = self.resolution // self.pipe.vae_scale_factor
        self.latent_w = self.resolution // self.pipe.vae_scale_factor
        self.latent_channels = int(self.pipe.unet.config.in_channels)

    def _encode_cfg_prompt(self, prompt: str) -> Tuple[Any, Any, Any]:
        import torch

        with torch.no_grad():
            (
                prompt_embeds,
                neg_prompt_embeds,
                pooled_prompt_embeds,
                neg_pooled_prompt_embeds,
            ) = self.pipe.encode_prompt(
                prompt=prompt,
                negative_prompt="",
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
            )
            text_embeds = torch.cat([neg_pooled_prompt_embeds, pooled_prompt_embeds], dim=0)
            enc_embeds = torch.cat([neg_prompt_embeds, prompt_embeds], dim=0)

            proj_dim = getattr(self.pipe.text_encoder_2.config, "projection_dim", None)
            if hasattr(self.pipe, "_get_add_time_ids") and proj_dim is not None:
                add_time_ids = self.pipe._get_add_time_ids(
                    (self.resolution, self.resolution),
                    (0, 0),
                    (self.resolution, self.resolution),
                    dtype=prompt_embeds.dtype,
                    text_encoder_projection_dim=proj_dim,
                ).to(self.device)
            else:
                add_time_ids = torch.tensor(
                    [[self.resolution, self.resolution, 0, 0, self.resolution, self.resolution]],
                    device=self.device,
                    dtype=prompt_embeds.dtype,
                )
            add_time_ids_cfg = torch.cat([add_time_ids, add_time_ids], dim=0)
            return enc_embeds, text_embeds, add_time_ids_cfg

    def make_initial_latent(self, seed: int) -> Any:
        import torch

        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        latents = torch.randn(
            (1, self.latent_channels, self.latent_h, self.latent_w),
            generator=gen,
            dtype=self.pipe.unet.dtype,
        ).to(self.device)
        return latents * self.pipe.scheduler.init_noise_sigma

    def _predict_cfg_noise(
        self,
        latents: Any,
        t: Any,
        enc_embeds: Any,
        text_embeds: Any,
        time_ids: Any,
        guidance_scale: float,
    ) -> Any:
        import torch

        latent_in = torch.cat([latents] * 2, dim=0)
        latent_in = self.pipe.scheduler.scale_model_input(latent_in, t)
        with torch.no_grad():
            noise_pred = self.pipe.unet(
                latent_in,
                t,
                encoder_hidden_states=enc_embeds,
                added_cond_kwargs={"text_embeds": text_embeds, "time_ids": time_ids},
                return_dict=False,
            )[0]
        noise_uncond, noise_text = noise_pred.chunk(2)
        return noise_uncond + float(guidance_scale) * (noise_text - noise_uncond)

    def decode_latent(self, z0: Any) -> Any:
        import torch

        with torch.no_grad():
            z0_scaled = z0.to(torch.float32) / float(self.pipe.vae.config.scaling_factor)
            image_tensor = self.pipe.vae.decode(z0_scaled, return_dict=False)[0]
            return self.pipe.image_processor.postprocess(image_tensor, output_type="pil")[0]

    def run_sdxl(
        self, prompt: str, seed: int, guidance_scale: float = 5.0, steps: int = 30
    ) -> Dict[str, Any]:
        enc, txt, tids = self._encode_cfg_prompt(prompt)
        sched = self.pipe.scheduler
        sched.set_timesteps(steps, device=self.device)
        latents = self.make_initial_latent(seed)

        for t in sched.timesteps:
            eps = self._predict_cfg_noise(latents, t, enc, txt, tids, guidance_scale)
            latents = sched.step(eps, t, latents, return_dict=True).prev_sample

        image = self.decode_latent(latents)
        return {
            "image": image,
            "seed": seed,
            "intervened": False,
            "violation": "",
            "fix_prompt": "",
            "bbox": None,
        }

    def run_best_of_n(
        self,
        prompt: str,
        item: Dict[str, Any],
        seeds_2k: Sequence[int],
        director: Any,
        k: int,
        guidance_scale: float = 5.0,
        steps: int = 30,
    ) -> List[Dict[str, Any]]:
        candidates: List[Tuple[float, Dict[str, Any]]] = []
        for s in seeds_2k:
            res = self.run_sdxl(prompt, seed=s, guidance_scale=guidance_scale, steps=steps)
            score = float(director.score_candidate(res["image"], item))
            res["director_score"] = score
            candidates.append((score, res))
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in candidates[:k]]

    def run_ppad_global(
        self,
        prompt: str,
        item: Dict[str, Any],
        seed: int,
        director: Any,
        guidance_scale: float = 5.0,
        steps: int = 30,
        split_frac: float = 0.4,
        rewind_steps: int = 3,
    ) -> Dict[str, Any]:
        import torch

        enc_base, txt_base, tids_base = self._encode_cfg_prompt(prompt)
        sched = self.pipe.scheduler
        sched.set_timesteps(steps, device=self.device)
        timesteps = sched.timesteps
        s_mid = max(1, min(steps - 2, int(round(split_frac * steps))))

        latents = self.make_initial_latent(seed)
        pred_x0 = None
        for idx in range(s_mid + 1):
            t = timesteps[idx]
            eps = self._predict_cfg_noise(latents, t, enc_base, txt_base, tids_base, guidance_scale)
            out = sched.step(eps, t, latents, return_dict=True)
            latents = out.prev_sample
            pred_x0 = out.pred_original_sample

        preview_img = self.decode_latent(pred_x0)
        directive = director.inspect_preview(preview_img, item)

        if directive["satisfied"]:
            for idx in range(s_mid + 1, steps):
                t = timesteps[idx]
                eps = self._predict_cfg_noise(latents, t, enc_base, txt_base, tids_base, guidance_scale)
                latents = sched.step(eps, t, latents, return_dict=True).prev_sample
            return {
                "image": self.decode_latent(latents),
                "seed": seed,
                "intervened": False,
                "violation": "",
                "fix_prompt": "",
                "bbox": None,
            }

        s_rew = max(0, s_mid - rewind_steps)
        t_rew = timesteps[s_rew]
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 100000)
        eta_noise = torch.randn(pred_x0.shape, generator=gen, dtype=latents.dtype).to(self.device)
        latents = sched.add_noise(pred_x0.to(latents.dtype), eta_noise, t_rew.unsqueeze(0))

        global_fix_prompt = f"{prompt}, {directive['fix_prompt']}"
        enc_fix, txt_fix, tids_fix = self._encode_cfg_prompt(global_fix_prompt)
        for idx in range(s_rew, steps):
            t = timesteps[idx]
            eps = self._predict_cfg_noise(latents, t, enc_fix, txt_fix, tids_fix, guidance_scale)
            latents = sched.step(eps, t, latents, return_dict=True).prev_sample

        return {
            "image": self.decode_latent(latents),
            "seed": seed,
            "intervened": True,
            "violation": directive["violation"],
            "fix_prompt": directive["fix_prompt"],
            "bbox": [0.0, 0.0, 1.0, 1.0],
        }

    def run_localized_director(
        self,
        prompt: str,
        item: Dict[str, Any],
        seed: int,
        director: Any,
        guidance_scale: float = 5.0,
        steps: int = 30,
        split_frac: float = 0.40,
        rewind_steps: int = 4,
        fix_guidance_scale: float = 7.5,
        mask_sigma: float = 4.0,
    ) -> Dict[str, Any]:
        import torch

        enc_base, txt_base, tids_base = self._encode_cfg_prompt(prompt)
        sched = self.pipe.scheduler
        sched.set_timesteps(steps, device=self.device)
        timesteps = sched.timesteps
        s_mid = max(1, min(steps - 2, int(round(split_frac * steps))))

        latents = self.make_initial_latent(seed)
        z_traj: List[Any] = [latents.clone()]
        pred_x0 = None

        for idx in range(s_mid + 1):
            t = timesteps[idx]
            eps = self._predict_cfg_noise(latents, t, enc_base, txt_base, tids_base, guidance_scale)
            out = sched.step(eps, t, latents, return_dict=True)
            latents = out.prev_sample
            pred_x0 = out.pred_original_sample
            z_traj.append(latents.clone())

        preview_img = self.decode_latent(pred_x0)
        directive = director.inspect_preview(preview_img, item)

        if directive["satisfied"] or directive["bbox"] is None:
            for idx in range(s_mid + 1, steps):
                t = timesteps[idx]
                eps = self._predict_cfg_noise(latents, t, enc_base, txt_base, tids_base, guidance_scale)
                latents = sched.step(eps, t, latents, return_dict=True).prev_sample
            return {
                "image": self.decode_latent(latents),
                "seed": seed,
                "intervened": False,
                "violation": "",
                "fix_prompt": "",
                "bbox": None,
            }

        bbox = directive["bbox"]
        mask = build_latent_mask_tensor(
            bbox=bbox,
            latent_h=self.latent_h,
            latent_w=self.latent_w,
            device=self.device,
            dtype=latents.dtype,
            sigma=mask_sigma,
        )

        s_rew = max(1, s_mid - rewind_steps)
        t_rew = timesteps[s_rew]
        gen = torch.Generator(device="cpu").manual_seed(int(seed) + 100000)
        eta_noise = torch.randn(pred_x0.shape, generator=gen, dtype=latents.dtype).to(self.device)
        z_rew_fix = sched.add_noise(pred_x0.to(latents.dtype), eta_noise, t_rew.unsqueeze(0))
        latents = (1.0 - mask) * z_traj[s_rew] + mask * z_rew_fix

        fix_prompt = directive["fix_prompt"]
        enc_fix, txt_fix, tids_fix = self._encode_cfg_prompt(fix_prompt)
        for idx in range(s_rew, steps):
            t = timesteps[idx]
            eps_base = self._predict_cfg_noise(latents, t, enc_base, txt_base, tids_base, guidance_scale)
            eps_fix = self._predict_cfg_noise(latents, t, enc_fix, txt_fix, tids_fix, fix_guidance_scale)
            eps = (1.0 - mask) * eps_base + mask * eps_fix
            latents = sched.step(eps, t, latents, return_dict=True).prev_sample

        return {
            "image": self.decode_latent(latents),
            "seed": seed,
            "intervened": True,
            "violation": directive["violation"],
            "fix_prompt": fix_prompt,
            "bbox": bbox,
        }


class MockDreamer:
    """Zero-GPU simulator of all 5 visual diffusion methods for local testing."""

    def run_sdxl(
        self, prompt: str, seed: int, guidance_scale: float = 5.0, steps: int = 30
    ) -> Dict[str, Any]:
        method = "sdxl_cfg9" if guidance_scale >= 7.0 else "sdxl_cfg5"
        return {
            "image": MockImage(method=method, prompt_id=prompt[:16], seed_val=seed),
            "seed": seed,
            "intervened": False,
            "violation": "",
            "fix_prompt": "",
            "bbox": None,
        }

    def run_best_of_n(
        self,
        prompt: str,
        item: Dict[str, Any],
        seeds_2k: Sequence[int],
        director: Any,
        k: int,
        guidance_scale: float = 5.0,
        steps: int = 30,
    ) -> List[Dict[str, Any]]:
        scored = []
        for s in seeds_2k:
            img = MockImage(method="best_of_n", prompt_id=item["id"], seed_val=s)
            sc = float(director.score_candidate(img, item))
            scored.append(
                (
                    sc,
                    {
                        "image": img,
                        "seed": s,
                        "intervened": False,
                        "violation": "",
                        "fix_prompt": "",
                        "bbox": None,
                        "director_score": sc,
                    },
                )
            )
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [pair[1] for pair in scored[:k]]

    def run_ppad_global(
        self,
        prompt: str,
        item: Dict[str, Any],
        seed: int,
        director: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        preview = MockImage(method="ppad_global", prompt_id=item["id"], seed_val=seed)
        d = director.inspect_preview(preview, item)
        intervened = not d["satisfied"]
        return {
            "image": MockImage(
                method="ppad_global",
                prompt_id=item["id"],
                seed_val=seed,
                intervened=intervened,
                bbox=[0.0, 0.0, 1.0, 1.0] if intervened else None,
            ),
            "seed": seed,
            "intervened": intervened,
            "violation": d["violation"],
            "fix_prompt": d["fix_prompt"],
            "bbox": [0.0, 0.0, 1.0, 1.0] if intervened else None,
        }

    def run_localized_director(
        self,
        prompt: str,
        item: Dict[str, Any],
        seed: int,
        director: Any,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        preview = MockImage(method="localized_director", prompt_id=item["id"], seed_val=seed)
        d = director.inspect_preview(preview, item)
        intervened = (not d["satisfied"]) and (d["bbox"] is not None)
        return {
            "image": MockImage(
                method="localized_director",
                prompt_id=item["id"],
                seed_val=seed,
                intervened=intervened,
                bbox=d["bbox"] if intervened else None,
            ),
            "seed": seed,
            "intervened": intervened,
            "violation": d["violation"],
            "fix_prompt": d["fix_prompt"],
            "bbox": d["bbox"] if intervened else None,
        }
