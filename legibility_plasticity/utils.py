"""Shared metrics, NMS, compositional predicate evaluators, and DDIM helpers."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


TIMESTEPS: List[float] = [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]


def clamp01(val: float) -> float:
    return max(0.0, min(1.0, float(val)))


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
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
    """Greedy Non-Maximum Suppression returning kept indices."""
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda idx: float(scores[idx]), reverse=True)
    kept: List[int] = []
    for idx in order:
        if all(box_iou(boxes[idx], boxes[k_idx]) <= iou_thresh for k_idx in kept):
            kept.append(idx)
    return kept


def evaluate_compositional_predicates(
    detections_by_label: Dict[str, List[Dict[str, Any]]],
    color_probs_by_box: Dict[str, List[Dict[str, float]]],
    item: Dict[str, Any],
) -> Dict[str, Any]:
    """Evaluate count, color binding, and spatial relation predicates."""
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


def compute_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    na = math.sqrt(sum(float(x) * float(x) for x in vec_a))
    nb = math.sqrt(sum(float(x) * float(x) for x in vec_b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    dot = sum(float(a) * float(b) for a, b in zip(vec_a, vec_b))
    return max(-1.0, min(1.0, dot / (na * nb)))


def _jacobi_eigenvalues(matrix: List[List[float]], max_iters: int = 200) -> List[float]:
    n = len(matrix)
    if n == 0:
        return []
    if n == 1:
        return [matrix[0][0]]
    a = [row[:] for row in matrix]
    for _ in range(max_iters * n * n):
        p, q = 0, 1
        max_val = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(a[i][j])
                if v > max_val:
                    max_val = v
                    p, q = i, j
        if max_val < 1e-12:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        if apq == 0.0:
            continue
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(n):
            if r == p or r == q:
                continue
            arp, arq = a[r][p], a[r][q]
            a[r][p] = c * arp - s * arq
            a[p][r] = a[r][p]
            a[r][q] = s * arp + c * arq
            a[q][r] = a[r][q]
    return [a[i][i] for i in range(n)]


def compute_vendi_score(embeddings: Sequence[Sequence[float]]) -> float:
    """Pure-Python + optional numpy Vendi Score exp(H(lambda))."""
    rows: List[List[float]] = []
    for vec in embeddings:
        row = [float(x) for x in vec]
        norm = math.sqrt(sum(x * x for x in row))
        if norm > 1e-12:
            rows.append([x / norm for x in row])
    n = len(rows)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            dot = sum(a * b for a, b in zip(rows[i], rows[j]))
            sim[i][j] = dot
            sim[j][i] = dot
    eigvals = [max(0.0, ev) for ev in _jacobi_eigenvalues(sim)]
    total = sum(eigvals)
    if total <= 1e-12:
        return 0.0
    entropy = 0.0
    for ev in eigvals:
        p = ev / total
        if p > 1e-12:
            entropy -= p * math.log(p)
    return round(math.exp(entropy), 4)


def build_sub_timesteps(base_timesteps: Sequence[int], start_idx: int, n_sub: int = 4) -> List[int]:
    """Select `n_sub` monotonically descending timesteps spanning `base_timesteps[start_idx]` -> end."""
    tail = [int(t) for t in base_timesteps[start_idx:]]
    if not tail:
        return [0]
    if len(tail) <= n_sub:
        return tail
    indices = [round(i * (len(tail) - 1) / max(1, n_sub - 1)) for i in range(n_sub)]
    dedup: List[int] = []
    for idx in indices:
        val = tail[idx]
        if not dedup or val < dedup[-1]:
            dedup.append(val)
    return dedup


def compute_binary_agreement(preds: Sequence[bool], gts: Sequence[bool]) -> Dict[str, float]:
    """Compute accuracy and Cohen's kappa between binary AR predictions and ground truth."""
    n = min(len(preds), len(gts))
    if n == 0:
        return {"n": 0, "accuracy": 0.0, "kappa": 0.0, "tpr": 0.0, "tnr": 0.0}
    tp = sum(1 for p, g in zip(preds, gts) if p and g)
    tn = sum(1 for p, g in zip(preds, gts) if (not p) and (not g))
    fp = sum(1 for p, g in zip(preds, gts) if p and (not g))
    fn = sum(1 for p, g in zip(preds, gts) if (not p) and g)
    acc = (tp + tn) / n
    p_yes = ((tp + fp) / n) * ((tp + fn) / n)
    p_no = ((tn + fn) / n) * ((tn + fp) / n)
    pe = p_yes + p_no
    kappa = (acc - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-9 else 0.0
    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    tnr = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "n": n,
        "accuracy": round(acc, 4),
        "kappa": round(kappa, 4),
        "tpr": round(tpr, 4),
        "tnr": round(tnr, 4),
    }
