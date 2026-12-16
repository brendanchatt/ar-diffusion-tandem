"""Independent OWLv2 + CLIP compositional verifier and MockVerifier for Bet 2."""

from __future__ import annotations

import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Sequence

from metrics import compute_cosine_similarity
from tasks import apply_nms, evaluate_compositional_predicates


class OWLv2CLIPVerifier:
    """Zero-circularity evaluator using OWLv2 detection + CLIP color & Vendi embeddings."""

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
        return {
            color: float(probs[0].item()),
            alt_color: float(probs[1].item()),
        }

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
            norm_box = [
                max(0.0, min(1.0, float(box[0]) / max(1, width))),
                max(0.0, min(1.0, float(box[1]) / max(1, height))),
                max(0.0, min(1.0, float(box[2]) / max(1, width))),
                max(0.0, min(1.0, float(box[3]) / max(1, height))),
            ]
            grouped_boxes[lbl].append(norm_box)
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

        pred_res = evaluate_compositional_predicates(
            detections_by_label, color_probs_by_box, item
        )
        embedding = self.get_clip_embedding(img)
        return {
            **pred_res,
            "detections": detections_by_label,
            "embedding": embedding,
        }

    def compute_out_of_box_preservation(
        self, img_base: Any, img_steered: Any, bbox: Optional[Sequence[float]]
    ) -> float:
        """Compute CLIP cosine similarity outside `bbox` between base and steered images."""
        from PIL import ImageDraw

        base_rgb = img_base.convert("RGB").copy()
        steered_rgb = img_steered.convert("RGB").copy()

        if bbox is not None:
            for im in (base_rgb, steered_rgb):
                w, h = im.size
                x1 = int(round(max(0.0, min(1.0, float(bbox[0]))) * w))
                y1 = int(round(max(0.0, min(1.0, float(bbox[1]))) * h))
                x2 = int(round(max(0.0, min(1.0, float(bbox[2]))) * w))
                y2 = int(round(max(0.0, min(1.0, float(bbox[3]))) * h))
                if x2 > x1 and y2 > y1:
                    draw = ImageDraw.Draw(im)
                    draw.rectangle([x1, y1, x2, y2], fill=(128, 128, 128))

        emb_a = self.get_clip_embedding(base_rgb)
        emb_b = self.get_clip_embedding(steered_rgb)
        return round(compute_cosine_similarity(emb_a, emb_b), 4)


class MockVerifier:
    """Deterministic pure-Python simulator for testing Bet 2 pipeline locally."""

    def __init__(self, seed: int = 123):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def verify_image(self, mock_img: Any, item: Dict[str, Any]) -> Dict[str, Any]:
        method = getattr(mock_img, "method", "sdxl_cfg5")
        seed_val = getattr(mock_img, "seed_val", 0)
        intervened = getattr(mock_img, "intervened", False)
        rng = self._rng("verify", method, item["id"], seed_val)

        if method == "sdxl_cfg5":
            pass_p, mode_spread = 0.25, 1.0
        elif method == "sdxl_cfg9":
            pass_p, mode_spread = 0.45, 0.35
        elif method == "best_of_n":
            pass_p, mode_spread = 0.55, 0.45
        elif method == "ppad_global":
            pass_p, mode_spread = 0.65, 0.40
        else:  # localized_director
            pass_p, mode_spread = 0.78 if intervened else 0.72, 0.95

        valid = rng.random() < pass_p
        n_checks = len(item["objects"]) * 2 + (1 if item.get("relation") else 0)
        if valid:
            score = 1.0
        else:
            ok_cnt = rng.randint(1, max(1, n_checks - 1))
            score = round(ok_cnt / max(1, n_checks), 4)

        # Build deterministic 8D embedding reflecting mode diversity
        base_vec = [rng.gauss(0.0, 1.0) for _ in range(8)]
        anchor = [1.0 if i == (hash(item["id"]) % 8) else 0.0 for i in range(8)]
        emb = [
            (1.0 - mode_spread) * anchor[i] + mode_spread * base_vec[i]
            for i in range(8)
        ]
        norm = math.sqrt(sum(v * v for v in emb)) or 1.0
        emb = [round(v / norm, 5) for v in emb]

        return {
            "valid": valid,
            "predicate_score": score,
            "checks": {},
            "detections": {},
            "embedding": emb,
        }

    def compute_out_of_box_preservation(
        self, img_base: Any, img_steered: Any, bbox: Optional[Sequence[float]]
    ) -> float:
        method = getattr(img_steered, "method", "sdxl_cfg5")
        if method == "sdxl_cfg5":
            return 1.0
        rng = self._rng("pres", method, getattr(img_steered, "seed_val", 0))
        if method == "localized_director":
            return round(0.92 + rng.uniform(-0.03, 0.04), 4)
        if method == "ppad_global":
            return round(0.71 + rng.uniform(-0.05, 0.05), 4)
        if method == "sdxl_cfg9":
            return round(0.81 + rng.uniform(-0.04, 0.04), 4)
        return round(0.65 + rng.uniform(-0.05, 0.05), 4)
