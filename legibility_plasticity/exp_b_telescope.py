"""Experiment B: Telescoped Pre-Bifurcation + Regime-Routed Steering Benchmark.

Evaluates 4 arms on 25 compositional prompts (k=4, steps=30, 1024x1024):
  1. sdxl_base: baseline SDXL DDIM (CFG=5.5, 30 NFE/candidate)
  2. post_bifurcation_patch: late-trajectory rewinding/patching at t=0.60 (Bet 2 reference)
  3. best_of_n_matched: 6 base candidates (180 NFE) ranked by frozen Qwen2.5-VL -> top k=4
  4. telescoped_routed_director: 4-step Telescope + Qwen2.5-VL regime routing at `--t-int`
     (pre-bifurcation structural steering when failure_mode=='topological';
      deferred localized masked edit when failure_mode=='surface'; zero intervention when satisfied)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from exp_a_continuous import OWLv2CLIPOracle, SDXLPhaseProber, _save_probe_grid
from probes import generate_compositional_dataset
from utils import clamp01, compute_cosine_similarity, compute_vendi_score


def normalize_bbox(
    raw_bbox: Any, image_size: int = 512, pad: float = 0.04, min_span: float = 0.20
) -> Optional[List[float]]:
    """Normalize [x1, y1, x2, y2] from [0..1], [0..image_size], or [0..1000] to padded [0, 1]."""
    if not isinstance(raw_bbox, (list, tuple)) or len(raw_bbox) != 4:
        return None
    try:
        vals = [float(v) for v in raw_bbox]
    except (TypeError, ValueError):
        return None
    max_v = max(vals)
    if max_v > image_size + 5.0:
        vals = [v / 1000.0 for v in vals]
    elif max_v > 1.0:
        vals = [v / float(image_size) for v in vals]
    x1, y1, x2, y2 = (clamp01(v) for v in vals)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    x1, y1 = clamp01(x1 - pad), clamp01(y1 - pad)
    x2, y2 = clamp01(x2 + pad), clamp01(y2 + pad)
    for lo, hi, axis in ((x1, x2, "x"), (y1, y2, "y")):
        if (hi - lo) < min_span:
            cx = 0.5 * (lo + hi)
            n_lo = max(0.0, min(1.0 - min_span, cx - 0.5 * min_span))
            n_hi = min(1.0, n_lo + min_span)
            if axis == "x":
                x1, x2 = n_lo, n_hi
            else:
                y1, y2 = n_lo, n_hi
    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def parse_routed_director_json(raw_text: str, image_size: int = 512) -> Dict[str, Any]:
    """Parse structured JSON returned by Qwen2.5-VL regime-routing Director."""
    fallback = {
        "satisfied": True,
        "failure_mode": "none",
        "fix_prompt": "",
        "bbox": None,
        "score_est": 0.5,
        "parse_ok": False,
    }
    if not raw_text or not raw_text.strip():
        return fallback
    cleaned = raw_text.strip()
    m_fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    json_str = m_fence.group(1) if m_fence else None
    if json_str is None:
        s_idx, e_idx = cleaned.find("{"), cleaned.rfind("}")
        if s_idx != -1 and e_idx > s_idx:
            json_str = cleaned[s_idx : e_idx + 1]
    if json_str is None:
        return fallback
    try:
        data = json.loads(json_str)
    except Exception:
        return fallback

    satisfied = bool(data.get("satisfied", True))
    mode = str(data.get("failure_mode", "none")).strip().lower()
    if mode not in {"none", "topological", "surface"}:
        mode = "none" if satisfied else "topological"
    if satisfied:
        mode = "none"
    fix_prompt = str(data.get("fix_prompt", "")).strip()
    bbox = normalize_bbox(data.get("bbox"), image_size=image_size)
    try:
        score_est = clamp01(float(data.get("score_est", 1.0 if satisfied else 0.3)))
    except (TypeError, ValueError):
        score_est = 1.0 if satisfied else 0.3
    return {
        "satisfied": satisfied,
        "failure_mode": mode,
        "fix_prompt": fix_prompt,
        "bbox": bbox,
        "score_est": round(score_est, 4),
        "parse_ok": True,
    }


def build_latent_mask(
    bbox: Optional[Sequence[float]], latent_h: int = 128, latent_w: int = 128, feather: int = 3
) -> Any:
    """Create feathered [1, 1, H, W] float32 spatial mask for latent blending."""
    import torch
    import torch.nn.functional as F

    mask = torch.zeros((1, 1, latent_h, latent_w), dtype=torch.float32)
    if bbox is None:
        return torch.ones_like(mask)
    x1 = max(0, min(latent_w - 1, int(round(clamp01(bbox[0]) * latent_w))))
    y1 = max(0, min(latent_h - 1, int(round(clamp01(bbox[1]) * latent_h))))
    x2 = max(x1 + 1, min(latent_w, int(round(clamp01(bbox[2]) * latent_w))))
    y2 = max(y1 + 1, min(latent_h, int(round(clamp01(bbox[3]) * latent_h))))
    mask[:, :, y1:y2, x1:x2] = 1.0
    if feather > 1:
        k = feather * 2 + 1
        mask = F.avg_pool2d(mask, kernel_size=k, stride=1, padding=feather)
        mmax = float(mask.max().item())
        if mmax > 1e-6:
            mask = (mask / mmax).clamp(0.0, 1.0)
    return mask


class QwenVLRoutedDirector:
    """Frozen Qwen2.5-VL-7B Director supporting regime classification & candidate ranking."""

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

    def _query_image_json(self, img: Any, prompt_text: str) -> str:
        import torch
        from qwen_vl_utils import process_vision_info

        rgb = img.convert("RGB")
        if rgb.size != (512, 512):
            rgb = rgb.resize((512, 512))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": rgb},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        txt = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        img_in, vid_in = process_vision_info(messages)
        inputs = self.processor(
            text=[txt], images=img_in, videos=vid_in, padding=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            gen = self.model.generate(**inputs, max_new_tokens=192, do_sample=False)
        trimmed = [o[len(i) :] for i, o in zip(inputs.input_ids, gen)]
        return self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

    def route_preview(self, preview_img: Any, item: Dict[str, Any]) -> Dict[str, Any]:
        """Classify preview trajectory into none / topological / surface failure modes."""
        prompt = (
            "You are inspecting a coarse 4-step rollout preview of an image being generated.\n"
            f"Target prompt: \"{item['prompt']}\"\n"
            f"Requirements:\n{item['checklist_text']}\n\n"
            "Classify the current trajectory strictly in JSON:\n"
            "- \"satisfied\": true if ALL objects, exact counts, spatial layout, and colors match; else false.\n"
            "- \"failure_mode\": \"none\" if satisfied; \"topological\" if ANY object is missing, wrong count, "
            "or spatial relation (left/above) is wrong; \"surface\" ONLY if all objects and positions are right "
            "and ONLY an object color/attribute needs changing.\n"
            "- \"fix_prompt\": descriptive noun phrase reinforcing the corrected full scene (for topological) "
            "or just the corrected object phrase (for surface). Never use edit verbs like 'add', 'move', 'replace'.\n"
            "- \"bbox\": null for topological/none, or [x1, y1, x2, y2] in 0..512 around the miscolored object for surface.\n"
            "- \"score_est\": float 0.0 to 1.0 estimating how close the preview is to satisfying the prompt.\n"
            "Output ONLY valid JSON."
        )
        raw = self._query_image_json(preview_img, prompt)
        parsed = parse_routed_director_json(raw, image_size=512)
        if not parsed["fix_prompt"]:
            parsed["fix_prompt"] = item["prompt"]
        return parsed

    def score_final_candidate(self, pil_img: Any, item: Dict[str, Any]) -> Dict[str, Any]:
        """Rank final Best-of-N images with VLM (zero OWLv2/CLIP oracle leakage)."""
        prompt = (
            "Evaluate this final generated image strictly against the requirements:\n"
            f"Target prompt: \"{item['prompt']}\"\n"
            f"Requirements:\n{item['checklist_text']}\n\n"
            "Return ONLY valid JSON: "
            "{\"satisfied\": true/false, \"score_est\": float between 0.0 and 1.0}."
        )
        raw = self._query_image_json(pil_img, prompt)
        return parse_routed_director_json(raw, image_size=512)


class SDXLSteeredRunner(SDXLPhaseProber):
    """Extends SDXLPhaseProber with base CFG=5.5, post-bifurcation patch, and routed steering."""

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.guidance_scale = 5.5

    def _step_with_cfg(
        self, sched: Any, latents: Any, t: Any, cond: Dict[str, Any], cfg: float
    ) -> Tuple[Any, Any]:
        old = self.guidance_scale
        self.guidance_scale = cfg
        try:
            return self._unet_cfg_step(sched, latents, t, cond)
        finally:
            self.guidance_scale = old

    def generate_base_candidate(
        self, cond_base: Dict[str, Any], seed: int, steps: int = 30
    ) -> Dict[str, Any]:
        traj = self.run_base_trajectory(cond_base, seed=seed, steps=steps)
        traj["nfe"] = steps
        return traj

    def run_post_bifurcation_patch(
        self,
        item: Dict[str, Any],
        cond_base: Dict[str, Any],
        seed: int,
        director: QwenVLRoutedDirector,
        steps: int = 30,
        t_patch: float = 0.60,
    ) -> Dict[str, Any]:
        """Reproduce Bet 2 post-bifurcation Tweedie check + localized patch at t=0.60."""
        import torch
        from diffusers import DDIMScheduler

        s_patch = max(1, min(steps - 2, round(steps * (1.0 - t_patch))))
        sched = DDIMScheduler.from_config(self.pipe.scheduler.config)
        sched.set_timesteps(steps, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        cur = self.pipe.prepare_latents(
            1, self.pipe.unet.config.in_channels, self.height, self.width,
            dtype=torch.float16, device=torch.device(self.device), generator=gen,
        )

        nfe = 0
        pred_x0_patch = None
        for idx, t in enumerate(sched.timesteps[: s_patch + 1]):
            cur, pred_x0_patch = self._step_with_cfg(sched, cur, t, cond_base, cfg=5.5)
            nfe += 1

        preview = self.decode_latents(pred_x0_patch, target_size=512)
        verdict = director.route_preview(preview, item)
        if verdict["satisfied"]:
            for t in sched.timesteps[s_patch + 1 :]:
                cur, _ = self._step_with_cfg(sched, cur, t, cond_base, cfg=5.5)
                nfe += 1
            return {
                "image": self.decode_latents(cur),
                "nfe": nfe,
                "intervened": False,
                "failure_mode": "none",
                "bbox": None,
            }

        # Post-bifurcation patch from s_patch+1 -> end
        cond_fix = self.encode_prompt_pair(verdict["fix_prompt"])
        if verdict["bbox"] is not None:
            mask = build_latent_mask(
                verdict["bbox"], cur.shape[2], cur.shape[3]
            ).to(device=self.device, dtype=cur.dtype)
            cur_base = cur.clone()
            cur_fix = cur.clone()
            for t in sched.timesteps[s_patch + 1 :]:
                nxt_b, _ = self._step_with_cfg(sched, cur_base, t, cond_base, cfg=5.5)
                nxt_f, _ = self._step_with_cfg(sched, cur_fix, t, cond_fix, cfg=8.5)
                nfe += 2
                cur_base = nxt_b
                cur_fix = mask * nxt_f + (1.0 - mask) * nxt_b
            cur = cur_fix
        else:
            for t in sched.timesteps[s_patch + 1 :]:
                cur, _ = self._step_with_cfg(sched, cur, t, cond_fix, cfg=8.5)
                nfe += 1

        return {
            "image": self.decode_latents(cur),
            "nfe": nfe,
            "intervened": True,
            "failure_mode": verdict["failure_mode"],
            "bbox": verdict["bbox"],
        }

    def run_telescoped_routed(
        self,
        item: Dict[str, Any],
        cond_base: Dict[str, Any],
        seed: int,
        director: QwenVLRoutedDirector,
        steps: int = 30,
        t_int: float = 0.80,
        t_surf: float = 0.55,
        max_topo_retries: int = 2,
    ) -> Dict[str, Any]:
        """4-step Telescope at t_int + basin rejection on topological failures + deferred surface edit."""
        import torch
        from diffusers import DDIMScheduler

        s_int = 1 if t_int >= 0.94 else max(1, min(steps - 4, round(steps * (1.0 - t_int))))
        s_surf = max(s_int + 1, min(steps - 2, round(steps * (1.0 - t_surf))))
        sched = DDIMScheduler.from_config(self.pipe.scheduler.config)
        sched.set_timesteps(steps, device=self.device)

        nfe = 0
        cond_fix = cond_base
        cond_active = cond_base
        cur = None
        verdict: Dict[str, Any] = {"satisfied": True, "failure_mode": "none", "fix_prompt": item["prompt"], "bbox": None}
        used_retries = 0

        for attempt in range(max_topo_retries + 1):
            attempt_seed = seed if attempt == 0 else (seed + 10000 * attempt)
            gen = torch.Generator(device=self.device).manual_seed(attempt_seed)
            cur = self.pipe.prepare_latents(
                1, self.pipe.unet.config.in_channels, self.height, self.width,
                dtype=torch.float16, device=torch.device(self.device), generator=gen,
            )
            cond_active = cond_base if attempt == 0 else cond_fix
            cfg_probe = 5.5 if attempt == 0 else 7.5
            for t in sched.timesteps[:s_int]:
                cur, _ = self._step_with_cfg(sched, cur, t, cond_active, cfg=cfg_probe)
                nfe += 1

            preview_4step = self.run_4step_telescope(cur, int(sched.timesteps[s_int].item()), cond_active)
            nfe += 4
            verdict = director.route_preview(preview_4step, item)
            used_retries = attempt

            if verdict["satisfied"] or verdict["failure_mode"] != "topological":
                break
            cond_fix = self.encode_prompt_pair(verdict["fix_prompt"])

        if verdict["satisfied"] or verdict["failure_mode"] == "none":
            for t in sched.timesteps[s_int:]:
                cur, _ = self._step_with_cfg(sched, cur, t, cond_active, cfg=5.5)
                nfe += 1
            return {
                "image": self.decode_latents(cur),
                "nfe": nfe,
                "intervened": used_retries > 0,
                "failure_mode": "none" if used_retries == 0 else "topological",
                "bbox": None,
                "topo_retries": used_retries,
            }

        if verdict["failure_mode"] == "topological":
            # Final attempt after retries exhausted: finish pre-bifurcation with reinforced cond_fix
            mid_stop = max(s_int + 1, steps // 2)
            for idx, t in enumerate(sched.timesteps[s_int:], start=s_int):
                cfg = 7.5 if idx <= mid_stop else 5.5
                cur, _ = self._step_with_cfg(sched, cur, t, cond_fix, cfg=cfg)
                nfe += 1
            return {
                "image": self.decode_latents(cur),
                "nfe": nfe,
                "intervened": True,
                "failure_mode": "topological",
                "bbox": None,
                "topo_retries": used_retries,
            }

        # Regime 2: Deferred localized surface edit at s_surf (preserves background structure)
        cond_surf = self.encode_prompt_pair(verdict["fix_prompt"])
        for t in sched.timesteps[s_int:s_surf]:
            cur, _ = self._step_with_cfg(sched, cur, t, cond_active, cfg=5.5)
            nfe += 1
        mask = build_latent_mask(verdict["bbox"], cur.shape[2], cur.shape[3]).to(
            device=self.device, dtype=cur.dtype
        )
        cur_base = cur.clone()
        cur_fix = cur.clone()
        for t in sched.timesteps[s_surf:]:
            nxt_b, _ = self._step_with_cfg(sched, cur_base, t, cond_active, cfg=5.5)
            nxt_f, _ = self._step_with_cfg(sched, cur_fix, t, cond_surf, cfg=8.0)
            nfe += 2
            cur_base = nxt_b
            cur_fix = mask * nxt_f + (1.0 - mask) * nxt_b

        return {
            "image": self.decode_latents(cur_fix),
            "nfe": nfe,
            "intervened": True,
            "failure_mode": "surface",
            "bbox": verdict["bbox"],
            "topo_retries": used_retries,
        }


class MockExpBEngine:
    """Deterministic pure-Python simulator for testing Experiment B end-to-end."""

    def __init__(self, seed: int = 321):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def eval_arm_candidate(
        self, arm: str, item_id: str, cand_idx: int, t_int: float = 0.80
    ) -> Dict[str, Any]:
        r = self._rng(arm, item_id, cand_idx, t_int)
        if arm == "sdxl_base":
            p_val, pres, nfe, spread = 0.28, 1.0, 30, 1.0
        elif arm == "post_bifurcation_patch":
            p_val, pres, nfe, spread = 0.30, 0.88 + r.uniform(-0.04, 0.04), 38, 0.90
        elif arm == "best_of_n_matched":
            p_val, pres, nfe, spread = 0.42, 0.72 + r.uniform(-0.05, 0.05), 30, 0.65
        else:  # telescoped_routed_director
            # Realistic pre-bifurcation gain if t_int >= 0.70
            p_val = 0.54 if t_int >= 0.70 else 0.32
            pres = 0.79 + r.uniform(-0.05, 0.05)
            nfe = 34 if r.random() < 0.75 else 50
            spread = 0.85
        valid = r.random() < p_val
        pred_score = 1.0 if valid else round(r.uniform(0.35, 0.75), 4)
        base_vec = [r.gauss(0.0, 1.0) for _ in range(8)]
        anchor = [1.0 if i == (hash(item_id) % 8) else 0.0 for i in range(8)]
        emb = [(1.0 - spread) * anchor[i] + spread * base_vec[i] for i in range(8)]
        norm = math.sqrt(sum(v * v for v in emb)) or 1.0
        emb = [round(v / norm, 5) for v in emb]
        vlm_score = clamp01(pred_score + r.uniform(-0.12, 0.12))
        return {
            "valid": valid,
            "predicate_score": pred_score,
            "vlm_score_est": round(vlm_score, 4),
            "embedding": emb,
            "pres": round(pres, 4),
            "nfe": nfe,
            "intervened": arm != "sdxl_base" and r.random() < 0.65,
            "failure_mode": "topological" if arm == "telescoped_routed_director" else "none",
            "topo_retries": r.randint(0, 2) if arm == "telescoped_routed_director" else 0,
        }


def aggregate_exp_b(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute per-arm summary metrics: Pass@1, Pass@k, PredScore, Vendi(Valid), Pres, MeanNFE."""
    arms = ["sdxl_base", "post_bifurcation_patch", "best_of_n_matched", "telescoped_routed_director"]
    out: Dict[str, Any] = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        n_prompts = len(sub)
        pass_1_mean = sum(float(r["pass_at_1_mean"]) for r in sub) / n_prompts
        pass_1_top = sum(1.0 if r["pass_at_1_top"] else 0.0 for r in sub) / n_prompts
        pass_k = sum(1.0 if r["pass_at_k"] else 0.0 for r in sub) / n_prompts
        pred_score = sum(float(r["mean_pred_score"]) for r in sub) / n_prompts
        nfe_prompt = sum(float(r["total_nfe"]) for r in sub) / n_prompts
        pres_vals = [float(r["mean_pres"]) for r in sub if r.get("mean_pres") is not None]
        valid_vendis = [float(r["vendi_valid"]) for r in sub if r.get("vendi_valid") is not None]
        all_vendis = [float(r["vendi_all"]) for r in sub if r.get("vendi_all") is not None]

        # Breakdown by family
        fam_stats: Dict[str, Dict[str, float]] = {}
        for fam in ("spatial_binding", "counting"):
            f_sub = [r for r in sub if r["family"] == fam]
            if f_sub:
                fam_stats[fam] = {
                    "n": len(f_sub),
                    "pass_at_1": round(sum(float(r["pass_at_1_mean"]) for r in f_sub) / len(f_sub), 4),
                    "pass_at_k": round(sum(1.0 if r["pass_at_k"] else 0.0 for r in f_sub) / len(f_sub), 4),
                }

        out[arm] = {
            "num_prompts": n_prompts,
            "pass_at_1_mean": round(pass_1_mean, 4),
            "pass_at_1_top": round(pass_1_top, 4),
            "pass_at_k": round(pass_k, 4),
            "mean_pred_score": round(pred_score, 4),
            "vendi_valid": round(sum(valid_vendis) / len(valid_vendis), 4) if valid_vendis else 0.0,
            "vendi_all": round(sum(all_vendis) / len(all_vendis), 4) if all_vendis else 0.0,
            "mean_pres": round(sum(pres_vals) / len(pres_vals), 4) if pres_vals else 0.0,
            "mean_nfe_per_prompt": round(nfe_prompt, 2),
            "mean_topo_retries": round(sum(float(r.get("topo_retries_total", 0)) for r in sub) / n_prompts, 2),
            "by_family": fam_stats,
        }
    return out


def _load_completed_prompts(jsonl_path: str) -> Tuple[List[Dict[str, Any]], set]:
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
            done.add((rec["item_id"], rec["arm"]))
    return rows, done


def run_exp_b(
    out_dir: str,
    n_prompts: int = 25,
    k: int = 4,
    bon_n: int = 6,
    steps: int = 30,
    t_int: float = 0.80,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_prompts = min(n_prompts, 2)
        k = min(k, 2)
        bon_n = max(k, min(bon_n, 3))

    dataset = generate_compositional_dataset(n=n_prompts, seed=seed)
    jsonl_path = os.path.join(out_dir, "exp_b_records.jsonl")
    rows, done = _load_completed_prompts(jsonl_path)

    runner = None
    director = None
    oracle = None
    mock_eng = None
    if mock:
        mock_eng = MockExpBEngine(seed=seed + 100)
    else:
        runner = SDXLSteeredRunner()
        director = QwenVLRoutedDirector()
        oracle = OWLv2CLIPOracle()

    t_wall = time.time()
    grid_tiles: List[Tuple[str, Any]] = []

    for p_idx, item in enumerate(dataset):
        arms_needed = [
            arm for arm in ("sdxl_base", "post_bifurcation_patch", "best_of_n_matched", "telescoped_routed_director")
            if (item["id"], arm) not in done
        ]
        if not arms_needed:
            continue

        base_imgs: List[Any] = []
        base_embs: List[List[float]] = []
        base_records: List[Dict[str, Any]] = []

        if not mock:
            cond_base = runner.encode_prompt_pair(item["prompt"])
            # Generate bon_n base candidates (first k belong to sdxl_base; all bon_n belong to best_of_n_matched)
            for c_idx in range(bon_n):
                c_seed = 3000 + p_idx * 100 + c_idx
                traj = runner.generate_base_candidate(cond_base, seed=c_seed, steps=steps)
                img = traj["img_base"]
                ver = oracle.verify_image(img, item)
                vlm_sc = director.score_final_candidate(img, item)
                base_imgs.append(img)
                base_embs.append(ver["embedding"])
                base_records.append(
                    {
                        "cand_idx": c_idx,
                        "valid": bool(ver["valid"]),
                        "predicate_score": float(ver["predicate_score"]),
                        "vlm_score_est": float(vlm_sc["score_est"]),
                        "embedding": ver["embedding"],
                        "nfe": traj["nfe"],
                    }
                )
        else:
            for c_idx in range(bon_n):
                rec = mock_eng.eval_arm_candidate("sdxl_base", item["id"], c_idx, t_int=t_int)
                base_records.append(rec)
                base_embs.append(rec["embedding"])

        def _summarize_arm(arm_name: str, cand_recs: List[Dict[str, Any]], total_nfe: int) -> Dict[str, Any]:
            ordered_vlm = sorted(cand_recs, key=lambda r: float(r.get("vlm_score_est", 0.0)), reverse=True)
            val_embs = [r["embedding"] for r in cand_recs if r["valid"]]
            all_embs = [r["embedding"] for r in cand_recs]
            pres_list = [float(r["pres"]) for r in cand_recs if r.get("pres") is not None]
            return {
                "item_id": item["id"],
                "family": item["family"],
                "arm": arm_name,
                "k": len(cand_recs),
                "pass_at_1_mean": round(sum(1.0 if r["valid"] else 0.0 for r in cand_recs) / max(1, len(cand_recs)), 4),
                "pass_at_1_top": bool(ordered_vlm[0]["valid"]) if ordered_vlm else False,
                "pass_at_k": any(bool(r["valid"]) for r in cand_recs),
                "mean_pred_score": round(sum(float(r["predicate_score"]) for r in cand_recs) / max(1, len(cand_recs)), 4),
                "vendi_valid": compute_vendi_score(val_embs) if len(val_embs) >= 2 else (1.0 if len(val_embs) == 1 else 0.0),
                "vendi_all": compute_vendi_score(all_embs),
                "mean_pres": round(sum(pres_list) / len(pres_list), 4) if pres_list else 1.0,
                "total_nfe": total_nfe,
                "intervened_count": sum(1 for r in cand_recs if r.get("intervened")),
                "topo_count": sum(1 for r in cand_recs if r.get("failure_mode") == "topological"),
                "surface_count": sum(1 for r in cand_recs if r.get("failure_mode") == "surface"),
                "topo_retries_total": sum(int(r.get("topo_retries", 0)) for r in cand_recs),
            }

        with open(jsonl_path, "a", encoding="utf-8") as out_fh:
            # 1. sdxl_base (first k candidates)
            if (item["id"], "sdxl_base") not in done:
                cands = [{**r, "pres": 1.0, "intervened": False, "failure_mode": "none"} for r in base_records[:k]]
                rec = _summarize_arm("sdxl_base", cands, total_nfe=sum(r["nfe"] for r in cands))
                out_fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((item["id"], "sdxl_base"))
                if (not mock) and p_idx < 3 and base_imgs:
                    grid_tiles.append((f"{item['id']} Base", base_imgs[0]))

            # 2. best_of_n_matched (all bon_n candidates scored by VLM -> pick top k)
            if (item["id"], "best_of_n_matched") not in done:
                ranked = sorted(base_records, key=lambda r: float(r["vlm_score_est"]), reverse=True)[:k]
                cands = []
                for r_idx, r in enumerate(ranked):
                    pres = compute_cosine_similarity(base_embs[0], r["embedding"]) if base_embs else 1.0
                    cands.append({**r, "pres": pres, "intervened": False, "failure_mode": "none"})
                rec = _summarize_arm(
                    "best_of_n_matched", cands, total_nfe=sum(r["nfe"] for r in base_records)
                )
                out_fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((item["id"], "best_of_n_matched"))
                if (not mock) and p_idx < 3 and ranked:
                    best_idx = ranked[0]["cand_idx"]
                    grid_tiles.append((f"{item['id']} Bo{bon_n}", base_imgs[best_idx]))

            # 3. post_bifurcation_patch
            if (item["id"], "post_bifurcation_patch") not in done:
                cands = []
                total_nfe = 0
                for c_idx in range(k):
                    c_seed = 3000 + p_idx * 100 + c_idx
                    if mock:
                        c = mock_eng.eval_arm_candidate("post_bifurcation_patch", item["id"], c_idx, t_int=t_int)
                        cands.append(c)
                        total_nfe += c["nfe"]
                    else:
                        res_p = runner.run_post_bifurcation_patch(
                            item, cond_base, c_seed, director, steps=steps, t_patch=0.60
                        )
                        ver = oracle.verify_image(res_p["image"], item)
                        vlm_sc = director.score_final_candidate(res_p["image"], item)
                        pres = compute_cosine_similarity(base_embs[c_idx], ver["embedding"])
                        cands.append(
                            {
                                "valid": bool(ver["valid"]),
                                "predicate_score": float(ver["predicate_score"]),
                                "vlm_score_est": float(vlm_sc["score_est"]),
                                "embedding": ver["embedding"],
                                "pres": round(pres, 4),
                                "nfe": res_p["nfe"],
                                "intervened": res_p["intervened"],
                                "failure_mode": res_p["failure_mode"],
                            }
                        )
                        total_nfe += res_p["nfe"]
                        if p_idx < 3 and c_idx == 0:
                            grid_tiles.append((f"{item['id']} Patch0.6", res_p["image"]))
                rec = _summarize_arm("post_bifurcation_patch", cands, total_nfe=total_nfe)
                out_fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((item["id"], "post_bifurcation_patch"))

            # 4. telescoped_routed_director
            if (item["id"], "telescoped_routed_director") not in done:
                cands = []
                total_nfe = 0
                for c_idx in range(k):
                    c_seed = 3000 + p_idx * 100 + c_idx
                    if mock:
                        c = mock_eng.eval_arm_candidate("telescoped_routed_director", item["id"], c_idx, t_int=t_int)
                        cands.append(c)
                        total_nfe += c["nfe"]
                    else:
                        res_t = runner.run_telescoped_routed(
                            item, cond_base, c_seed, director, steps=steps, t_int=t_int
                        )
                        ver = oracle.verify_image(res_t["image"], item)
                        vlm_sc = director.score_final_candidate(res_t["image"], item)
                        pres = compute_cosine_similarity(base_embs[c_idx], ver["embedding"])
                        cands.append(
                            {
                                "valid": bool(ver["valid"]),
                                "predicate_score": float(ver["predicate_score"]),
                                "vlm_score_est": float(vlm_sc["score_est"]),
                                "embedding": ver["embedding"],
                                "pres": round(pres, 4),
                                "nfe": res_t["nfe"],
                                "intervened": res_t["intervened"],
                                "failure_mode": res_t["failure_mode"],
                                "topo_retries": res_t.get("topo_retries", 0),
                            }
                        )
                        total_nfe += res_t["nfe"]
                        if p_idx < 3 and c_idx == 0:
                            grid_tiles.append((f"{item['id']} Tele@{t_int:.2f}", res_t["image"]))
                rec = _summarize_arm("telescoped_routed_director", cands, total_nfe=total_nfe)
                out_fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((item["id"], "telescoped_routed_director"))
            out_fh.flush()

        print(f"[ExpB] Prompt {p_idx + 1}/{len(dataset)} ({item['id']}) done | elapsed={time.time()-t_wall:.1f}s")

    if (not mock) and grid_tiles:
        _save_probe_grid(grid_tiles[:12], os.path.join(out_dir, "exp_b_comparison_grid.png"))

    summary = {
        "t_int": t_int,
        "num_prompts": len(dataset),
        "k": k,
        "bon_n": bon_n,
        "steps": steps,
        "mock": mock,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "arms": aggregate_exp_b(rows),
    }
    with open(os.path.join(out_dir, "exp_b_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment B: Telescoped Pre-Bifurcation Steering")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-prompts", type=int, default=25)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--bon-n", type=int, default=6)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--t-int", type=float, default=0.80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summary = run_exp_b(
        out_dir=args.out_dir,
        n_prompts=args.n_prompts,
        k=args.k,
        bon_n=args.bon_n,
        steps=args.steps,
        t_int=args.t_int,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
