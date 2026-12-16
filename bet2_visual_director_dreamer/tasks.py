"""Compositional benchmark dataset and predicate evaluator for Bet 2.

Pure Python stdlib implementation so tasks, NMS, and predicate evaluation run
locally without GPU or third-party dependencies.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


_OBJECTS: List[Tuple[str, str]] = [
    ("teapot", "teapots"),
    ("lantern", "lanterns"),
    ("bicycle", "bicycles"),
    ("umbrella", "umbrellas"),
    ("backpack", "backpacks"),
    ("guitar", "guitars"),
    ("chair", "chairs"),
    ("mug", "mugs"),
    ("suitcase", "suitcases"),
    ("clock", "clocks"),
    ("vase", "vases"),
    ("hat", "hats"),
    ("book", "books"),
    ("apple", "apples"),
    ("boat", "boats"),
    ("lamp", "lamps"),
]

_COLORS: List[str] = ["red", "blue", "yellow", "green", "purple", "orange"]

_SETTINGS: List[str] = [
    "in a richly detailed atmospheric scene",
    "in an evocative painterly setting",
    "in dramatic natural lighting",
    "in a cinematic environment with soft shadows",
    "in a vivid, richly textured outdoor world",
]


def _box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    x1 = max(float(box_a[0]), float(box_b[0]))
    y1 = max(float(box_a[1]), float(box_b[1]))
    x2 = min(float(box_a[2]), float(box_b[2]))
    y2 = min(float(box_a[3]), float(box_b[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(0.0, float(box_a[3]) - float(box_a[1]))
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(0.0, float(box_b[3]) - float(box_b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 1e-9 else 0.0


def apply_nms(
    boxes: Sequence[Sequence[float]],
    scores: Sequence[float],
    iou_thresh: float = 0.5,
) -> List[int]:
    """Standard greedy Non-Maximum Suppression returning kept indices."""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda idx: float(scores[idx]), reverse=True)
    kept: List[int] = []
    for idx in order:
        keep = True
        for k_idx in kept:
            if _box_iou(boxes[idx], boxes[k_idx]) > iou_thresh:
                keep = False
                break
        if keep:
            kept.append(idx)
    return kept


def generate_compositional_dataset(n: int = 30, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically generate `n` compositional prompts (2/3 spatial_binding, 1/3 counting)."""
    rng = random.Random(seed)
    n_spatial = round(n * 2 / 3)
    n_counting = n - n_spatial

    dataset: List[Dict[str, Any]] = []
    seen_keys = set()

    # Family 1: Spatial Relation + Dual Color Binding
    while len(dataset) < n_spatial:
        (obj_a, _), (obj_b, _) = rng.sample(_OBJECTS, 2)
        color_a, color_b = rng.sample(_COLORS, 2)
        rel_type = "left_of" if (len(dataset) % 2 == 0) else "above"
        key = ("spatial", obj_a, obj_b, color_a, color_b, rel_type)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        setting = _SETTINGS[len(dataset) % len(_SETTINGS)]
        rel_phrase = "to the left of" if rel_type == "left_of" else "above"
        prompt = f"A {color_a} {obj_a} {rel_phrase} a {color_b} {obj_b}, {setting}"
        checklist = (
            f"- 1 {color_a} {obj_a}\n"
            f"- 1 {color_b} {obj_b}\n"
            f"- Spatial relation: the {color_a} {obj_a} is {rel_phrase} the {color_b} {obj_b}"
        )
        idx = len(dataset)
        dataset.append(
            {
                "id": f"comp_{idx:03d}",
                "family": "spatial_binding",
                "prompt": prompt,
                "objects": [
                    {
                        "label": obj_a,
                        "color": color_a,
                        "alt_color": color_b,
                        "expected_count": 1,
                        "exact_count": False,
                    },
                    {
                        "label": obj_b,
                        "color": color_b,
                        "alt_color": color_a,
                        "expected_count": 1,
                        "exact_count": False,
                    },
                ],
                "relation": {
                    "type": rel_type,
                    "subject": obj_a,
                    "object": obj_b,
                },
                "checklist_text": checklist,
            }
        )

    # Family 2: Exact Counting + Coexistence
    while len(dataset) < n_spatial + n_counting:
        (obj_a, obj_a_pl), (obj_b, _) = rng.sample(_OBJECTS, 2)
        color_a, color_b = rng.sample(_COLORS, 2)
        count_a = 2 if ((len(dataset) - n_spatial) % 2 == 0) else 3
        key = ("counting", obj_a, obj_b, color_a, color_b, count_a)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        setting = _SETTINGS[len(dataset) % len(_SETTINGS)]
        prompt = f"Exactly {count_a} {color_a} {obj_a_pl} next to a single {color_b} {obj_b}, {setting}"
        checklist = (
            f"- Exactly {count_a} distinct {color_a} {obj_a_pl}\n"
            f"- Exactly 1 {color_b} {obj_b}"
        )
        idx = len(dataset)
        dataset.append(
            {
                "id": f"comp_{idx:03d}",
                "family": "counting",
                "prompt": prompt,
                "objects": [
                    {
                        "label": obj_a,
                        "color": color_a,
                        "alt_color": color_b,
                        "expected_count": count_a,
                        "exact_count": True,
                    },
                    {
                        "label": obj_b,
                        "color": color_b,
                        "alt_color": color_a,
                        "expected_count": 1,
                        "exact_count": True,
                    },
                ],
                "relation": None,
                "checklist_text": checklist,
            }
        )

    return dataset


def evaluate_compositional_predicates(
    detections_by_label: Dict[str, List[Dict[str, Any]]],
    color_probs_by_box: Dict[str, List[Dict[str, float]]],
    item: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate presence/count, color binding, and spatial relation predicates.

    `detections_by_label[label]` should be sorted descending by `score`, with
    each entry containing `box` in normalized [0, 1] coordinates `[x1, y1, x2, y2]`
    and `score` (`float`).
    `color_probs_by_box[label]` mirrors `detections_by_label[label]` with dicts
    mapping color name -> probability.
    """
    checks: Dict[str, bool] = {}
    top_boxes: Dict[str, Optional[Sequence[float]]] = {}

    for obj_spec in item["objects"]:
        label = obj_spec["label"]
        color = obj_spec["color"]
        alt_color = obj_spec["alt_color"]
        expected = int(obj_spec["expected_count"])
        exact = bool(obj_spec.get("exact_count", False))

        dets = detections_by_label.get(label, [])
        cprobs = color_probs_by_box.get(label, [])
        count = len(dets)

        count_ok = (count == expected) if exact else (count >= expected)
        checks[f"count_{label}"] = count_ok

        if dets and cprobs:
            # Verify color binding on the highest-confidence box (and matched count boxes if exact)
            n_check = min(expected, len(cprobs)) if exact else 1
            color_ok = all(
                float(cprobs[i].get(color, 0.0)) > float(cprobs[i].get(alt_color, 0.0))
                for i in range(n_check)
            )
            top_boxes[label] = dets[0]["box"]
        else:
            color_ok = False
            top_boxes[label] = None
        checks[f"color_{label}"] = color_ok

    rel = item.get("relation")
    if rel is not None:
        subj_box = top_boxes.get(rel["subject"])
        obj_box = top_boxes.get(rel["object"])
        if subj_box is not None and obj_box is not None:
            scx = 0.5 * (float(subj_box[0]) + float(subj_box[2]))
            scy = 0.5 * (float(subj_box[1]) + float(subj_box[3]))
            ocx = 0.5 * (float(obj_box[0]) + float(obj_box[2]))
            ocy = 0.5 * (float(obj_box[1]) + float(obj_box[3]))
            if rel["type"] == "left_of":
                rel_ok = (scx + 0.03) < ocx
            elif rel["type"] == "above":
                rel_ok = (scy + 0.03) < ocy
            else:
                rel_ok = False
        else:
            rel_ok = False
        checks[f"relation_{rel['type']}"] = rel_ok

    total = len(checks)
    score = (sum(1 for v in checks.values() if v) / total) if total > 0 else 0.0
    valid = all(checks.values()) if total > 0 else False
    return {
        "valid": valid,
        "predicate_score": round(score, 4),
        "checks": checks,
    }
