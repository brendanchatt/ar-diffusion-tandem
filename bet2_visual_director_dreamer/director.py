"""VLM Director (Qwen2.5-VL-7B), spatial mask builders, and MockDirector for Bet 2."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def _normalize_bbox(
    raw_bbox: Any, image_size: int = 512, pad: float = 0.04, min_span: float = 0.20
) -> Optional[List[float]]:
    """Normalize [x1, y1, x2, y2] from 0..1, 0..image_size, or 0..1000 to padded [0, 1]."""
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

    x1, y1, x2, y2 = (_clamp01(v) for v in vals)
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1

    # Pad slightly for natural blending
    x1 = _clamp01(x1 - pad)
    y1 = _clamp01(y1 - pad)
    x2 = _clamp01(x2 + pad)
    y2 = _clamp01(y2 + pad)

    # Enforce minimum span centered on predicted box
    for lo, hi, set_pair in ((x1, x2, "x"), (y1, y2, "y")):
        span = hi - lo
        if span < min_span:
            cx = 0.5 * (lo + hi)
            half = 0.5 * min_span
            n_lo = cx - half
            n_hi = cx + half
            if n_lo < 0.0:
                n_hi = min(1.0, n_hi - n_lo)
                n_lo = 0.0
            if n_hi > 1.0:
                n_lo = max(0.0, n_lo - (n_hi - 1.0))
                n_hi = 1.0
            if set_pair == "x":
                x1, x2 = n_lo, n_hi
            else:
                y1, y2 = n_lo, n_hi

    if x2 <= x1 or y2 <= y1:
        return None
    return [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]


def parse_director_response(raw_text: str, image_size: int = 512) -> Dict[str, Any]:
    """Extract structured Director JSON (`satisfied`, `violation`, `fix_prompt`, `bbox`).

    Falls back safely to `satisfied=True` if JSON cannot be parsed so broken
    model outputs never trigger destructive blind edits.
    """
    fallback = {
        "satisfied": True,
        "violation": "",
        "fix_prompt": "",
        "bbox": None,
        "parse_ok": False,
    }
    if not raw_text or not raw_text.strip():
        return fallback

    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    json_str = fence_match.group(1) if fence_match else None

    if json_str is None:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            json_str = cleaned[start : end + 1]

    if json_str is None:
        return fallback

    try:
        data = json.loads(json_str)
    except json.JSONDecodeError:
        return fallback

    if not isinstance(data, dict):
        return fallback

    raw_sat = data.get("satisfied", True)
    if isinstance(raw_sat, str):
        satisfied = raw_sat.strip().lower() in ("true", "yes", "1")
    else:
        satisfied = bool(raw_sat)

    violation = str(data.get("violation", "") or "").strip()
    fix_prompt = str(data.get("fix_prompt", "") or "").strip()
    bbox = _normalize_bbox(data.get("bbox"), image_size=image_size)

    if not satisfied and (not fix_prompt or bbox is None):
        # Incomplete intervention directive -> safely treat as satisfied
        return {
            "satisfied": True,
            "violation": violation,
            "fix_prompt": "",
            "bbox": None,
            "parse_ok": True,
        }

    return {
        "satisfied": satisfied,
        "violation": violation,
        "fix_prompt": fix_prompt if not satisfied else "",
        "bbox": bbox if not satisfied else None,
        "parse_ok": True,
    }


def _gaussian_kernel_1d(sigma: float) -> List[float]:
    if sigma <= 0.0:
        return [1.0]
    radius = max(1, int(math.ceil(3.0 * sigma)))
    vals = [math.exp(-0.5 * (x / sigma) ** 2) for x in range(-radius, radius + 1)]
    total = sum(vals)
    return [v / total for v in vals]


def build_soft_mask_2d(
    bbox: Sequence[float], height: int, width: int, sigma: float = 3.5
) -> List[List[float]]:
    """Pure-Python separable Gaussian feathered mask in [0, 1] of shape (height, width)."""
    x1, y1, x2, y2 = (_clamp01(v) for v in bbox)
    ix1 = max(0, min(width - 1, int(math.floor(x1 * width))))
    ix2 = max(ix1 + 1, min(width, int(math.ceil(x2 * width))))
    iy1 = max(0, min(height - 1, int(math.floor(y1 * height))))
    iy2 = max(iy1 + 1, min(height, int(math.ceil(y2 * height))))

    hard = [[0.0] * width for _ in range(height)]
    for r in range(iy1, iy2):
        for c in range(ix1, ix2):
            hard[r][c] = 1.0

    if sigma <= 0.0:
        return hard

    kernel = _gaussian_kernel_1d(sigma)
    rad = len(kernel) // 2

    # Horizontal pass
    horiz = [[0.0] * width for _ in range(height)]
    for r in range(height):
        row = hard[r]
        for c in range(width):
            acc = 0.0
            for k_idx, w in enumerate(kernel):
                sc = min(width - 1, max(0, c + k_idx - rad))
                acc += w * row[sc]
            horiz[r][c] = acc

    # Vertical pass
    out = [[0.0] * width for _ in range(height)]
    max_val = 0.0
    for r in range(height):
        for c in range(width):
            acc = 0.0
            for k_idx, w in enumerate(kernel):
                sr = min(height - 1, max(0, r + k_idx - rad))
                acc += w * horiz[sr][c]
            out[r][c] = acc
            if acc > max_val:
                max_val = acc

    # Keep interior peak at 1.0 so core box receives full delta conditioning
    if max_val > 1e-8:
        scale = 1.0 / max_val
        for r in range(height):
            for c in range(width):
                out[r][c] = min(1.0, max(hard[r][c], out[r][c] * scale))
    return out


def build_latent_mask_tensor(
    bbox: Sequence[float],
    latent_h: int,
    latent_w: int,
    device: Any,
    dtype: Any,
    sigma: float = 4.0,
) -> Any:
    """Build smooth [1, 1, latent_h, latent_w] Gaussian-feathered mask tensor on GPU."""
    import torch
    import torch.nn.functional as F

    x1, y1, x2, y2 = (_clamp01(v) for v in bbox)
    ix1 = max(0, min(latent_w - 1, int(math.floor(x1 * latent_w))))
    ix2 = max(ix1 + 1, min(latent_w, int(math.ceil(x2 * latent_w))))
    iy1 = max(0, min(latent_h - 1, int(math.floor(y1 * latent_h))))
    iy2 = max(iy1 + 1, min(latent_h, int(math.ceil(y2 * latent_h))))

    hard = torch.zeros((1, 1, latent_h, latent_w), device=device, dtype=torch.float32)
    hard[:, :, iy1:iy2, ix1:ix2] = 1.0

    if sigma <= 0.0:
        return hard.to(dtype=dtype)

    k1d = torch.tensor(_gaussian_kernel_1d(sigma), device=device, dtype=torch.float32)
    rad = k1d.numel() // 2
    kx = k1d.view(1, 1, 1, -1)
    ky = k1d.view(1, 1, -1, 1)

    blurred = F.pad(hard, (rad, rad, 0, 0), mode="replicate")
    blurred = F.conv2d(blurred, kx)
    blurred = F.pad(blurred, (0, 0, rad, rad), mode="replicate")
    blurred = F.conv2d(blurred, ky)

    max_v = float(blurred.max().item())
    if max_v > 1e-8:
        blurred = blurred / max_v
    mask = torch.maximum(hard, blurred).clamp(0.0, 1.0)
    return mask.to(dtype=dtype)


class QwenVLDirector:
    """Frozen AR VLM Director using Qwen/Qwen2.5-VL-7B-Instruct."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda",
        preview_size: int = 512,
    ):
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self.model_name = model_name
        self.device = device
        self.preview_size = preview_size

        self.processor = AutoProcessor.from_pretrained(model_name)
        self.model = (
            Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
            )
            .to(device)
            .eval()
        )

    def _query_vlm(self, pil_image: Any, prompt_text: str, max_new_tokens: int = 160) -> str:
        import torch
        from qwen_vl_utils import process_vision_info

        img = pil_image.convert("RGB").resize((self.preview_size, self.preview_size))
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        decoded = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        return decoded[0].strip()

    def inspect_preview(self, pil_image: Any, item: Dict[str, Any]) -> Dict[str, Any]:
        """Inspect a mid-trajectory Tweedie preview and return minimal fix + bbox if needed."""
        sz = self.preview_size
        prompt_text = (
            f"You are a visual composition director inspecting a {sz}x{sz} intermediate image.\n"
            f"Target prompt: \"{item['prompt']}\"\n"
            f"Required checklist:\n{item['checklist_text']}\n\n"
            f"Check carefully if ALL required objects, colors, exact counts, and spatial relations "
            f"are already satisfied in this image.\n"
            f"- If everything is satisfied, reply with JSON: "
            f"{{\"satisfied\": true, \"violation\": \"\", \"fix_prompt\": \"\", \"bbox\": [0, 0, {sz}, {sz}]}}\n"
            f"- If something is missing, miscolored, miscounted, or in the wrong position:\n"
            f"  1. Choose a target bounding box [x1, y1, x2, y2] in pixel coordinates (0 to {sz}) where the "
            f"corrected or missing object should appear (for wrong color, box the object; for missing or "
            f"misplaced object, pick a region that satisfies the required spatial relation).\n"
            f"  2. Write `fix_prompt` as a SHORT VISUAL DESCRIPTION (noun phrase only, NO verbs like "
            f"'Add', 'Replace', or 'Move'!) of what should be painted inside that box, e.g. "
            f"'a round red wall clock', 'a bright orange open umbrella', or 'a vivid blue ceramic mug'.\n"
            f"Reply ONLY with valid JSON: "
            f"{{\"satisfied\": false, \"violation\": \"...\", \"fix_prompt\": \"...\", \"bbox\": [x1, y1, x2, y2]}}"
        )
        raw = self._query_vlm(pil_image, prompt_text, max_new_tokens=160)
        parsed = parse_director_response(raw, image_size=sz)
        parsed["raw_text"] = raw
        return parsed

    def score_candidate(self, pil_image: Any, item: Dict[str, Any]) -> float:
        """Score a finished image from 0..10 for Best-of-N baseline selection."""
        prompt_text = (
            f"Target prompt: \"{item['prompt']}\"\n"
            f"Checklist:\n{item['checklist_text']}\n\n"
            f"Score how strictly this image satisfies every object, color, count, and spatial "
            f"relation on an integer scale from 0 (none) to 10 (all satisfied). "
            f"Reply ONLY with JSON: {{\"score\": <int>}}"
        )
        raw = self._query_vlm(pil_image, prompt_text, max_new_tokens=32)
        m = re.search(r"(\d+(?:\.\d+)?)", raw)
        if m:
            return min(10.0, max(0.0, float(m.group(1))))
        return 0.0


class MockDirector:
    """Deterministic zero-GPU simulator for testing Director workflows locally."""

    def __init__(self, seed: int = 123):
        self.seed = seed

    def inspect_preview(self, pil_image: Any, item: Dict[str, Any]) -> Dict[str, Any]:
        key = f"{self.seed}:{item['id']}:{getattr(pil_image, 'seed_val', 0)}"
        digest = hashlib.sha256(key.encode()).hexdigest()
        rng = random.Random(int(digest[:16], 16))
        # Trigger intervention ~65% of the time in mock runs
        if rng.random() < 0.35:
            return {
                "satisfied": True,
                "violation": "",
                "fix_prompt": "",
                "bbox": None,
                "parse_ok": True,
            }
        obj_b = item["objects"][1]
        return {
            "satisfied": False,
            "violation": f"Missing or miscolored {obj_b['color']} {obj_b['label']}",
            "fix_prompt": f"a vivid {obj_b['color']} {obj_b['label']}",
            "bbox": [0.52, 0.25, 0.90, 0.78],
            "parse_ok": True,
        }

    def score_candidate(self, pil_image: Any, item: Dict[str, Any]) -> float:
        seed_val = getattr(pil_image, "seed_val", 0)
        digest = hashlib.sha256(f"{self.seed}:score:{item['id']}:{seed_val}".encode()).hexdigest()
        return round((int(digest[:8], 16) % 100) / 10.0, 2)
