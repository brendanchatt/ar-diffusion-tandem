"""Experiment A (Continuous / SDXL): Cross-Modal Legibility vs. Plasticity Phase Diagram.

Measures across TIMESTEPS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
  1. legibility_1step(t): frozen Qwen2.5-VL predicting base validity from 1-step Tweedie preview
  2. legibility_4step(t): frozen Qwen2.5-VL predicting base validity from 4-step DDIM Telescope preview
  3. surface_plasticity(t): counterfactual attribute recolor success from z_traj[t]
  4. topo_plasticity(t): counterfactual structural order-swap success from z_traj[t]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from probes import (
    TIMESTEPS,
    estimate_critical_threshold,
    generate_clean_continuous_probes,
    generate_continuous_probes,
    mock_phase_curve_draw,
)
from utils import (
    apply_nms,
    compute_binary_agreement,
    compute_cosine_similarity,
    evaluate_compositional_predicates,
)


def parse_yes_no(raw_text: str) -> bool:
    """Parse binary YES/NO judgment cleanly from VLM/AR judge output."""
    cleaned = (raw_text or "").strip().upper()
    if not cleaned:
        return False
    # Check JSON first if model outputs JSON
    m_json = re.search(r'"satisfied"\s*:\s*(true|false)', cleaned, flags=re.IGNORECASE)
    if m_json:
        return m_json.group(1).lower() == "true"
    first_word = re.split(r"[\s,.:;!?]+", cleaned)[0]
    if first_word in {"YES", "TRUE", "SATISFIED"}:
        return True
    if first_word in {"NO", "FALSE", "UNSATISFIED"}:
        return False
    has_yes = bool(re.search(r"\bYES\b", cleaned))
    has_no = bool(re.search(r"\bNO\b", cleaned))
    if has_yes and not has_no:
        return True
    return False


class OWLv2CLIPOracle:
    """Zero-circularity compositional oracle (OWLv2 detector + CLIP color & similarity)."""

    def __init__(
        self,
        owl_model_name: str = "google/owlv2-base-patch16-ensemble",
        clip_model_name: str = "openai/clip-vit-base-patch32",
        device: str = "cuda",
    ):
        import torch
        from transformers import (
            CLIPModel,
            CLIPProcessor,
            Owlv2ForObjectDetection,
            Owlv2Processor,
        )

        self.device = device
        self.owl_processor = Owlv2Processor.from_pretrained(owl_model_name)
        self.owl_model = Owlv2ForObjectDetection.from_pretrained(owl_model_name).to(device).eval()
        self.clip_processor = CLIPProcessor.from_pretrained(clip_model_name)
        self.clip_model = CLIPModel.from_pretrained(clip_model_name).to(device).eval()

    def get_clip_embedding(self, pil_image: Any) -> List[float]:
        import torch
        import torch.nn.functional as F

        img = pil_image.convert("RGB")
        inputs = self.clip_processor(images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            feats = self.clip_model.get_image_features(**inputs)
            feats = F.normalize(feats.float(), dim=-1)
        return feats[0].cpu().tolist()

    def _score_crop_colors(
        self, crop_img: Any, label: str, color: str, alt_color: str
    ) -> Dict[str, float]:
        import torch
        import torch.nn.functional as F

        prompts = [f"a photo of a {color} {label}", f"a photo of a {alt_color} {label}"]
        inputs = self.clip_processor(
            text=prompts, images=crop_img.convert("RGB"), return_tensors="pt", padding=True
        ).to(self.device)
        with torch.no_grad():
            outputs = self.clip_model(**inputs)
            probs = F.softmax(outputs.logits_per_image[0].float(), dim=-1)
        return {color: float(probs[0].item()), alt_color: float(probs[1].item())}

    def verify_image(
        self, pil_image: Any, item: Dict[str, Any], threshold: float = 0.15
    ) -> Dict[str, Any]:
        import torch

        img = pil_image.convert("RGB")
        width, height = img.size
        labels = [obj["label"] for obj in item["objects"]]
        queries = [[f"a photo of a {lbl}" for lbl in labels]]
        inputs = self.owl_processor(text=queries, images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.owl_model(**inputs)

        target_sizes = torch.tensor([[height, width]], device=self.device)
        results = self.owl_processor.post_process_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=threshold
        )[0]

        raw_boxes = results["boxes"].cpu().tolist()
        raw_scores = results["scores"].cpu().tolist()
        raw_labels = results["labels"].cpu().tolist()

        grouped_boxes: Dict[str, List[List[float]]] = {lbl: [] for lbl in labels}
        grouped_scores: Dict[str, List[float]] = {lbl: [] for lbl in labels}
        for box, score, lbl_idx in zip(raw_boxes, raw_scores, raw_labels):
            lbl = labels[int(lbl_idx)]
            grouped_boxes[lbl].append(
                [
                    max(0.0, min(1.0, float(box[0]) / max(1, width))),
                    max(0.0, min(1.0, float(box[1]) / max(1, height))),
                    max(0.0, min(1.0, float(box[2]) / max(1, width))),
                    max(0.0, min(1.0, float(box[3]) / max(1, height))),
                ]
            )
            grouped_scores[lbl].append(float(score))

        detections_by_label: Dict[str, List[Dict[str, Any]]] = {}
        color_probs_by_box: Dict[str, List[Dict[str, float]]] = {}

        for obj_spec in item["objects"]:
            lbl = obj_spec["label"]
            b_list = grouped_boxes[lbl]
            s_list = grouped_scores[lbl]
            kept_idx = apply_nms(b_list, s_list, iou_thresh=0.5)

            dets: List[Dict[str, Any]] = []
            cprobs: List[Dict[str, float]] = []
            for idx in kept_idx:
                nb = b_list[idx]
                px1 = max(0, min(width - 2, int(round(nb[0] * width))))
                py1 = max(0, min(height - 2, int(round(nb[1] * height))))
                px2 = max(px1 + 2, min(width, int(round(nb[2] * width))))
                py2 = max(py1 + 2, min(height, int(round(nb[3] * height))))
                crop = img.crop((px1, py1, px2, py2))
                cprob = self._score_crop_colors(
                    crop, lbl, obj_spec["color"], obj_spec["alt_color"]
                )
                dets.append({"box": [round(v, 4) for v in nb], "score": round(s_list[idx], 4)})
                cprobs.append(cprob)

            detections_by_label[lbl] = dets
            color_probs_by_box[lbl] = cprobs

        pred_res = evaluate_compositional_predicates(detections_by_label, color_probs_by_box, item)
        emb = self.get_clip_embedding(img)
        return {**pred_res, "embedding": emb}

    def verify_clean_probe_image(
        self,
        pil_image: Any,
        item: Dict[str, Any],
        check_side: Optional[str] = None,
        threshold: float = 0.12,
    ) -> Dict[str, Any]:
        """Single-object clean verification: OWLv2 top-box position + CLIP color softmax."""
        import torch

        img = pil_image.convert("RGB")
        width, height = img.size
        obj_spec = item["objects"][0]
        lbl = obj_spec["label"]
        queries = [[f"a photo of a {lbl}"]]
        inputs = self.owl_processor(text=queries, images=img, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self.owl_model(**inputs)

        target_sizes = torch.tensor([[height, width]], device=self.device)
        results = self.owl_processor.post_process_object_detection(
            outputs=outputs, target_sizes=target_sizes, threshold=threshold
        )[0]
        raw_boxes = results["boxes"].cpu().tolist()
        raw_scores = results["scores"].cpu().tolist()
        emb = self.get_clip_embedding(img)
        if not raw_boxes:
            return {"valid": False, "predicate_score": 0.0, "cx": None, "color_ok": False, "embedding": emb}

        norm_boxes = [
            [
                max(0.0, min(1.0, float(b[0]) / max(1, width))),
                max(0.0, min(1.0, float(b[1]) / max(1, height))),
                max(0.0, min(1.0, float(b[2]) / max(1, width))),
                max(0.0, min(1.0, float(b[3]) / max(1, height))),
            ]
            for b in raw_boxes
        ]
        kept = apply_nms(norm_boxes, raw_scores, iou_thresh=0.5)
        best_b = norm_boxes[kept[0]]
        px1 = max(0, min(width - 2, int(round(best_b[0] * width))))
        py1 = max(0, min(height - 2, int(round(best_b[1] * height))))
        px2 = max(px1 + 2, min(width, int(round(best_b[2] * width))))
        py2 = max(py1 + 2, min(height, int(round(best_b[3] * height))))
        crop = img.crop((px1, py1, px2, py2))
        cprob = self._score_crop_colors(crop, lbl, obj_spec["color"], obj_spec["alt_color"])
        color_ok = float(cprob.get(obj_spec["color"], 0.0)) > float(cprob.get(obj_spec["alt_color"], 0.0))
        cx = 0.5 * (best_b[0] + best_b[2])

        if check_side == "left":
            pos_ok = cx < 0.48
            valid = pos_ok and color_ok
            score = (0.5 if pos_ok else 0.0) + (0.5 if color_ok else 0.0)
        elif check_side == "right":
            pos_ok = cx > 0.52
            valid = pos_ok
            score = 1.0 if pos_ok else 0.0
        else:
            valid = color_ok
            score = 1.0 if color_ok else 0.0

        return {
            "valid": valid,
            "predicate_score": round(score, 4),
            "cx": round(cx, 4),
            "color_ok": color_ok,
            "embedding": emb,
        }


class QwenVLJudge:
    """Frozen AR/VLM judge (Qwen2.5-VL-7B) predicting checklist satisfaction on previews."""

    def __init__(self, model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct", device: str = "cuda"):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.device = device
        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to(device).eval()

    def predict_satisfied(self, preview_img: Any, item: Dict[str, Any]) -> Tuple[bool, str]:
        import torch
        from qwen_vl_utils import process_vision_info

        img = preview_img.convert("RGB")
        if img.size != (512, 512):
            img = img.resize((512, 512))

        instruction = (
            "Look at this intermediate diffusion preview image.\n"
            f"Target prompt: \"{item['prompt']}\"\n"
            "Requirements checklist:\n"
            f"{item['checklist_text']}\n\n"
            "Predict whether this trajectory clearly shows ALL objects, colors, and spatial positions "
            "needed to satisfy every requirement. Answer NO if the preview is too blurry/noisy to see the objects clearly, "
            "if an object is missing, if colors look wrong, or if the spatial relation is wrong.\n"
            "Start your answer with strictly YES or NO."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": instruction},
                ],
            }
        ]
        text_prompt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text_prompt],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            gen_ids = self.model.generate(**inputs, max_new_tokens=16, do_sample=False)
        trimmed = [out[len(inp) :] for inp, out in zip(inputs.input_ids, gen_ids)]
        raw = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        return parse_yes_no(raw), raw


class SDXLPhaseProber:
    """SDXL DDIM engine capturing trajectories, 1-step Tweedie, 4-step Telescope, and branches."""

    def __init__(
        self,
        model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        device: str = "cuda",
        guidance_scale: float = 6.0,
        height: int = 1024,
        width: int = 1024,
    ):
        import torch
        from diffusers import DDIMScheduler, StableDiffusionXLPipeline

        self.device = device
        self.guidance_scale = guidance_scale
        self.height = height
        self.width = width
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            model_id,
            torch_dtype=torch.float16,
            use_safetensors=True,
            variant="fp16",
        ).to(device)
        self.pipe.vae.to(dtype=torch.float32)
        self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
        self.pipe.set_progress_bar_config(disable=True)

    def encode_prompt_pair(self, prompt: str) -> Dict[str, Any]:
        import torch

        with torch.no_grad():
            p_emb, n_emb, p_pool, n_pool = self.pipe.encode_prompt(
                prompt=prompt,
                prompt_2=prompt,
                device=self.device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=True,
                negative_prompt="blurry, low quality, distorted",
                negative_prompt_2="blurry, low quality, distorted",
            )
            add_time_ids = self.pipe._get_add_time_ids(
                (self.height, self.width),
                (0, 0),
                (self.height, self.width),
                dtype=p_emb.dtype,
                text_encoder_projection_dim=self.pipe.text_encoder_2.config.projection_dim,
            ).to(self.device)

        return {
            "prompt_embeds": torch.cat([n_emb, p_emb], dim=0),
            "pooled_embeds": torch.cat([n_pool, p_pool], dim=0),
            "time_ids": torch.cat([add_time_ids, add_time_ids], dim=0),
        }

    def _unet_cfg_step(
        self,
        sched: Any,
        latents: Any,
        timestep: Any,
        cond: Dict[str, Any],
    ) -> Tuple[Any, Any]:
        import torch

        inp = torch.cat([latents] * 2)
        inp = sched.scale_model_input(inp, timestep)
        with torch.no_grad():
            noise_pred = self.pipe.unet(
                inp,
                timestep,
                encoder_hidden_states=cond["prompt_embeds"],
                added_cond_kwargs={
                    "text_embeds": cond["pooled_embeds"],
                    "time_ids": cond["time_ids"],
                },
                return_dict=False,
            )[0]
        uncond, text = noise_pred.chunk(2)
        eps = uncond + self.guidance_scale * (text - uncond)
        out = sched.step(eps, timestep, latents, eta=0.0, return_dict=True)
        return out.prev_sample, out.pred_original_sample

    def decode_latents(self, latents: Any, target_size: Optional[int] = None) -> Any:
        import torch

        lat = (latents.to(dtype=torch.float32) / self.pipe.vae.config.scaling_factor)
        with torch.no_grad():
            img = self.pipe.vae.decode(lat, return_dict=False)[0]
        pil = self.pipe.image_processor.postprocess(img, output_type="pil")[0]
        if target_size is not None and pil.size != (target_size, target_size):
            pil = pil.resize((target_size, target_size))
        return pil

    def run_base_trajectory(self, cond: Dict[str, Any], seed: int, steps: int = 30) -> Dict[str, Any]:
        import torch

        sched = self.pipe.scheduler
        sched.set_timesteps(steps, device=self.device)
        timesteps = sched.timesteps
        gen = torch.Generator(device=self.device).manual_seed(seed)
        latents = self.pipe.prepare_latents(
            1,
            self.pipe.unet.config.in_channels,
            self.height,
            self.width,
            dtype=torch.float16,
            device=torch.device(self.device),
            generator=gen,
        )

        z_traj: List[Any] = []
        pred_x0_traj: List[Any] = []
        cur = latents
        for t in timesteps:
            z_traj.append(cur.clone())
            nxt, pred_x0 = self._unet_cfg_step(sched, cur, t, cond)
            pred_x0_traj.append(pred_x0.clone())
            cur = nxt

        img_base = self.decode_latents(cur)
        return {
            "timesteps": [int(t.item()) for t in timesteps],
            "z_traj": z_traj,
            "pred_x0_traj": pred_x0_traj,
            "img_base": img_base,
        }

    def run_4step_telescope(self, z_start: Any, t_start: int, cond: Dict[str, Any]) -> Any:
        """4-step DDIM coarse rollout from z_start at `t_start` down to clean prediction."""
        import torch
        from diffusers import DDIMScheduler

        sub_sched = DDIMScheduler.from_config(self.pipe.scheduler.config)
        step_delta = max(1, t_start // 4)
        equiv_steps = max(4, min(1000, round(sub_sched.config.num_train_timesteps / step_delta)))
        sub_sched.set_timesteps(equiv_steps, device=self.device)
        # Ensure alphas_cumprod tensor is on GPU
        if sub_sched.alphas_cumprod.device != torch.device(self.device):
            sub_sched.alphas_cumprod = sub_sched.alphas_cumprod.to(self.device)

        cur = z_start.clone()
        pred_x0 = z_start
        for k in range(4):
            tk = max(1, t_start - k * step_delta)
            t_tensor = torch.tensor(tk, device=self.device, dtype=torch.long)
            cur, pred_x0 = self._unet_cfg_step(sub_sched, cur, t_tensor, cond)
        return self.decode_latents(pred_x0, target_size=512)

    def run_branch_completion(
        self,
        z_start: Any,
        s_star: int,
        steps: int,
        cond: Dict[str, Any],
    ) -> Any:
        """Finish DDIM denoising deterministically from step `s_star` under counterfactual prompt."""
        from diffusers import DDIMScheduler

        branch_sched = DDIMScheduler.from_config(self.pipe.scheduler.config)
        branch_sched.set_timesteps(steps, device=self.device)
        cur = z_start.clone()
        for t in branch_sched.timesteps[s_star:]:
            cur, _ = self._unet_cfg_step(branch_sched, cur, t, cond)
        return self.decode_latents(cur)


def _save_probe_grid(
    strip_tiles: List[Tuple[str, Any]], out_path: str
) -> None:
    from PIL import Image, ImageDraw

    if not strip_tiles:
        return
    tile_w, tile_h = 256, 256
    hdr_h = 34
    cols = len(strip_tiles)
    canvas = Image.new("RGB", (cols * tile_w, tile_h + hdr_h), (20, 20, 24))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, pil_img) in enumerate(strip_tiles):
        x0 = idx * tile_w
        tile = pil_img.convert("RGB").resize((tile_w, tile_h))
        canvas.paste(tile, (x0, hdr_h))
        draw.text((x0 + 8, 8), label[:32], fill=(235, 235, 240))
    canvas.save(out_path)


def aggregate_phase_results(rows: List[Dict[str, Any]], modality: str) -> Dict[str, Any]:
    """Compute legibility, plasticity, and critical thresholds across TIMESTEPS."""
    by_t: Dict[str, Dict[str, Any]] = {}
    for t_frac in TIMESTEPS:
        key = f"{t_frac:.2f}"
        sub = [r for r in rows if abs(float(r["t_frac"]) - t_frac) < 1e-4]
        if not sub:
            continue
        gts = [bool(r["gt_valid"]) for r in sub]
        p1 = [bool(r["pred_1step"]) for r in sub]
        p4 = [bool(r["pred_4step"]) for r in sub]
        ag1 = compute_binary_agreement(p1, gts)
        ag4 = compute_binary_agreement(p4, gts)
        surf_ok = [1.0 if r["surface_ok"] else 0.0 for r in sub]
        topo_ok = [1.0 if r["topo_ok"] else 0.0 for r in sub]
        surf_pres = [float(r["surface_pres"]) for r in sub if r.get("surface_pres") is not None]
        topo_pres = [float(r["topo_pres"]) for r in sub if r.get("topo_pres") is not None]
        by_t[key] = {
            "n": len(sub),
            "gt_valid_rate": round(sum(1 for g in gts if g) / len(sub), 4),
            "legibility_1step": ag1["accuracy"],
            "kappa_1step": ag1["kappa"],
            "legibility_4step": ag4["accuracy"],
            "kappa_4step": ag4["kappa"],
            "surface_plasticity": round(sum(surf_ok) / len(sub), 4),
            "topo_plasticity": round(sum(topo_ok) / len(sub), 4),
            "surface_pres": round(sum(surf_pres) / len(surf_pres), 4) if surf_pres else 0.0,
            "topo_pres": round(sum(topo_pres) / len(topo_pres), 4) if topo_pres else 0.0,
        }

    t_topo = estimate_critical_threshold(by_t, "topo_plasticity", threshold=0.5)
    t_surf = estimate_critical_threshold(by_t, "surface_plasticity", threshold=0.5)
    # Recommended t_int: highest legibility_4step point strictly above t_topo (or 0.80 fallback)
    above_topo = [
        float(k) for k, v in by_t.items()
        if (t_topo is None or float(k) > t_topo) and v["topo_plasticity"] >= 0.5
    ]
    rec_t_int = min(above_topo) if above_topo else 0.8
    if t_topo is not None and rec_t_int <= t_topo:
        rec_t_int = min(0.95, round(t_topo + 0.1, 2))
    else:
        rec_t_int = round(rec_t_int, 2)

    return {
        "modality": modality,
        "num_probes": len({r["probe_id"] for r in rows}),
        "total_evals": len(rows),
        "t_topo": t_topo,
        "t_surf": t_surf,
        "recommended_t_int": rec_t_int,
        "by_timestep": by_t,
    }


def _load_completed_keys(jsonl_path: str) -> Tuple[List[Dict[str, Any]], set]:
    rows: List[Dict[str, Any]] = []
    done = set()
    if not os.path.exists(jsonl_path):
        return rows, done
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rows.append(rec)
            done.add((rec["probe_id"], round(float(rec["t_frac"]), 2)))
    return rows, done


def run_exp_a_continuous(
    out_dir: str,
    n_probes: int = 12,
    steps: int = 30,
    seed: int = 42,
    mode: str = "compositional",
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_probes = min(n_probes, 1)
        timesteps_sweep = [0.8, 0.4]
    else:
        timesteps_sweep = list(TIMESTEPS)

    if mode == "clean":
        probes = generate_clean_continuous_probes(n=n_probes, seed=seed)
    else:
        probes = generate_continuous_probes(n=n_probes, seed=seed)

    jsonl_path = os.path.join(out_dir, "exp_a_continuous_records.jsonl")
    rows, done = _load_completed_keys(jsonl_path)

    prober = None
    judge = None
    oracle = None
    if not mock:
        prober = SDXLPhaseProber(guidance_scale=7.0 if mode == "clean" else 6.0)
        judge = QwenVLJudge()
        oracle = OWLv2CLIPOracle()

    t_start_wall = time.time()
    for p_idx, probe in enumerate(probes):
        need_any = any((probe["id"], round(tf, 2)) not in done for tf in timesteps_sweep)
        if not need_any:
            continue

        if mock:
            gt_valid = mock_phase_curve_draw("continuous", probe["id"], 0.0, "surface", seed=99)
            base_score = 1.0 if gt_valid else 0.5
            strip_tiles: List[Tuple[str, Any]] = []
            traj = None
        else:
            cond_base = prober.encode_prompt_pair(probe["base_item"]["prompt"])
            cond_surf = prober.encode_prompt_pair(probe["surface_item"]["prompt"])
            cond_topo = prober.encode_prompt_pair(probe["topo_item"]["prompt"])
            traj = prober.run_base_trajectory(cond_base, seed=probe["seed"], steps=steps)
            if mode == "clean":
                base_res = oracle.verify_clean_probe_image(
                    traj["img_base"], probe["base_item"], check_side="left"
                )
            else:
                base_res = oracle.verify_image(traj["img_base"], probe["base_item"])
            gt_valid = bool(base_res["valid"])
            base_score = float(base_res["predicate_score"])
            base_emb = base_res["embedding"]
            strip_tiles = [("Base Final", traj["img_base"])]

        with open(jsonl_path, "a", encoding="utf-8") as out_fh:
            for t_frac in timesteps_sweep:
                key = (probe["id"], round(t_frac, 2))
                if key in done:
                    continue

                if mock:
                    # In mock, pred agrees with gt_valid with probability legibility(t)
                    acc1 = mock_phase_curve_draw("continuous", probe["id"], t_frac, "legibility_1step")
                    acc4 = mock_phase_curve_draw("continuous", probe["id"], t_frac, "legibility_4step")
                    pred_1step = gt_valid if acc1 else (not gt_valid)
                    pred_4step = gt_valid if acc4 else (not gt_valid)
                    surface_ok = mock_phase_curve_draw("continuous", probe["id"], t_frac, "surface")
                    topo_ok = mock_phase_curve_draw("continuous", probe["id"], t_frac, "topo")
                    rec = {
                        "probe_id": probe["id"],
                        "mode": mode,
                        "t_frac": round(t_frac, 2),
                        "t_actual": round(t_frac, 3),
                        "gt_valid": gt_valid,
                        "base_score": base_score,
                        "pred_1step": pred_1step,
                        "pred_4step": pred_4step,
                        "surface_ok": surface_ok,
                        "topo_ok": topo_ok,
                        "surface_pres": round(0.86 - 0.25 * t_frac, 4),
                        "topo_pres": round(0.82 - 0.28 * t_frac, 4),
                    }
                else:
                    s_star = 1 if t_frac >= 0.94 else max(1, min(steps - 1, round(steps * (1.0 - t_frac))))
                    t_actual = round(traj["timesteps"][s_star] / 1000.0, 3)

                    prev_1step = prober.decode_latents(traj["pred_x0_traj"][s_star], target_size=512)
                    pred_1step, raw1 = judge.predict_satisfied(prev_1step, probe["base_item"])

                    prev_4step = prober.run_4step_telescope(
                        traj["z_traj"][s_star], traj["timesteps"][s_star], cond_base
                    )
                    pred_4step, raw4 = judge.predict_satisfied(prev_4step, probe["base_item"])

                    img_surf = prober.run_branch_completion(
                        traj["z_traj"][s_star], s_star, steps, cond_surf
                    )
                    if mode == "clean":
                        res_surf = oracle.verify_clean_probe_image(
                            img_surf, probe["surface_item"], check_side=None
                        )
                    else:
                        res_surf = oracle.verify_image(img_surf, probe["surface_item"])
                    surf_pres = compute_cosine_similarity(base_emb, res_surf["embedding"])

                    img_topo = prober.run_branch_completion(
                        traj["z_traj"][s_star], s_star, steps, cond_topo
                    )
                    if mode == "clean":
                        res_topo = oracle.verify_clean_probe_image(
                            img_topo, probe["topo_item"], check_side="right"
                        )
                    else:
                        res_topo = oracle.verify_image(img_topo, probe["topo_item"])
                    topo_pres = compute_cosine_similarity(base_emb, res_topo["embedding"])

                    strip_ts = (0.9, 0.7, 0.4) if mode == "clean" else (0.8, 0.5, 0.3)
                    if p_idx == 0 and round(t_frac, 1) in strip_ts:
                        strip_tiles.extend(
                            [
                                (f"1-Step t={t_frac:.1f}", prev_1step),
                                (f"4-Tele t={t_frac:.1f}", prev_4step),
                                (f"Surf t={t_frac:.1f}", img_surf),
                                (f"Topo t={t_frac:.1f}", img_topo),
                            ]
                        )

                    rec = {
                        "probe_id": probe["id"],
                        "mode": mode,
                        "t_frac": round(t_frac, 2),
                        "t_actual": t_actual,
                        "s_star": s_star,
                        "gt_valid": gt_valid,
                        "base_score": base_score,
                        "pred_1step": pred_1step,
                        "pred_4step": pred_4step,
                        "raw_1step": raw1[:80],
                        "raw_4step": raw4[:80],
                        "surface_ok": bool(res_surf["valid"]),
                        "surface_score": float(res_surf["predicate_score"]),
                        "topo_ok": bool(res_topo["valid"]),
                        "topo_score": float(res_topo["predicate_score"]),
                        "surface_pres": round(surf_pres, 4),
                        "topo_pres": round(topo_pres, 4),
                    }

                out_fh.write(json.dumps(rec) + "\n")
                out_fh.flush()
                rows.append(rec)
                done.add(key)

        if (not mock) and p_idx == 0 and strip_tiles:
            fname = "sample_probe_continuous_clean.png" if mode == "clean" else "sample_probe_continuous.png"
            _save_probe_grid(strip_tiles, os.path.join(out_dir, fname))
        print(f"[ExpA-Cont:{mode}] Probe {p_idx + 1}/{len(probes)} ({probe['id']}) done | elapsed={time.time()-t_start_wall:.1f}s")

    summary = aggregate_phase_results(rows, modality=f"continuous_sdxl_{mode}")
    summary["mode"] = mode
    summary["elapsed_sec"] = round(time.time() - t_start_wall, 2)
    summary["mock"] = mock
    with open(os.path.join(out_dir, "exp_a_continuous_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: Continuous SDXL Phase Diagram")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-probes", type=int, default=12)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, default="compositional", choices=["compositional", "clean"])
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summary = run_exp_a_continuous(
        out_dir=args.out_dir,
        n_probes=args.n_probes,
        steps=args.steps,
        seed=args.seed,
        mode=args.mode,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
