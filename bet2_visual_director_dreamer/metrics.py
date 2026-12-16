"""Validity, Vendi abundance, and out-of-box preservation metrics for Bet 2."""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Sequence


try:
    import numpy as np  # type: ignore

    _HAS_NUMPY = True
except ImportError:
    np = None  # type: ignore
    _HAS_NUMPY = False


def _jacobi_eigenvalues(matrix: List[List[float]], max_iters: int = 200) -> List[float]:
    """Compute eigenvalues of a small real symmetric matrix using Jacobi rotations."""
    n = len(matrix)
    if n == 0:
        return []
    if n == 1:
        return [matrix[0][0]]

    a = [row[:] for row in matrix]
    limit = max_iters * n * n
    for _ in range(limit):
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

        app = a[p][p]
        aqq = a[q][q]
        apq = a[p][q]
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
            arp = a[r][p]
            arq = a[r][q]
            a[r][p] = c * arp - s * arq
            a[p][r] = a[r][p]
            a[r][q] = s * arp + c * arq
            a[q][r] = a[r][q]

    return [a[i][i] for i in range(n)]


def compute_vendi_score(embeddings: Any) -> float:
    """Compute Vendi Score exp(H(lambda)) from embedding rows."""
    if _HAS_NUMPY:
        arr = np.asarray(embeddings, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0:
            return 0.0
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        keep = norms[:, 0] > 1e-12
        arr = arr[keep]
        if arr.shape[0] == 0:
            return 0.0
        if arr.shape[0] == 1:
            return 1.0
        arr = arr / norms[keep]
        sim = arr @ arr.T
        sim = 0.5 * (sim + sim.T)
        eigvals = np.clip(np.linalg.eigvalsh(sim), 0.0, None)
        total = float(eigvals.sum())
        if total <= 1e-12:
            return 0.0
        probs = eigvals / total
        probs = probs[probs > 1e-12]
        return float(math.exp(-float(np.sum(probs * np.log(probs)))))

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

    dim = len(rows[0])
    sim: List[List[float]] = [[0.0] * n for _ in range(n)]
    for i in range(n):
        sim[i][i] = 1.0
        ri = rows[i]
        for j in range(i + 1, n):
            rj = rows[j]
            dot = sum(ri[d] * rj[d] for d in range(dim))
            sim[i][j] = dot
            sim[j][i] = dot

    eigvals = [max(0.0, lam) for lam in _jacobi_eigenvalues(sim)]
    total = sum(eigvals)
    if total <= 1e-12:
        return 0.0
    entropy = 0.0
    for lam in eigvals:
        p = lam / total
        if p > 1e-12:
            entropy -= p * math.log(p)
    return math.exp(entropy)


def compute_cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two 1D vectors."""
    if _HAS_NUMPY:
        a = np.asarray(vec_a, dtype=np.float64)
        b = np.asarray(vec_b, dtype=np.float64)
        na = float(np.linalg.norm(a))
        nb = float(np.linalg.norm(b))
        if na <= 1e-12 or nb <= 1e-12:
            return 0.0
        return float(np.dot(a, b) / (na * nb))

    a_list = [float(x) for x in vec_a]
    b_list = [float(x) for x in vec_b]
    na = math.sqrt(sum(x * x for x in a_list))
    nb = math.sqrt(sum(x * x for x in b_list))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    dot = sum(x * y for x, y in zip(a_list, b_list))
    return dot / (na * nb)


def summarize_bet2_results(prompt_records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-prompt Bet 2 generations into Pareto & preservation metrics."""
    if not prompt_records:
        return {
            "num_prompts": 0,
            "k": 0,
            "pass_at_1": 0.0,
            "pass_at_k": 0.0,
            "mean_predicate_score": 0.0,
            "vendi_valid": 0.0,
            "vendi_all": 0.0,
            "mean_preservation": 0.0,
            "intervention_rate": 0.0,
            "mean_box_area": 0.0,
        }

    pass1_vals: List[float] = []
    passk_vals: List[float] = []
    pred_scores: List[float] = []
    vendi_valid_vals: List[float] = []
    vendi_all_vals: List[float] = []
    preservations: List[float] = []
    interventions: List[float] = []
    box_areas: List[float] = []
    k_val = 0

    for rec in prompt_records:
        samples = rec.get("samples", [])
        if not samples:
            continue
        k_val = max(k_val, len(samples))

        valids = [bool(s.get("valid", False)) for s in samples]
        pass1_vals.append(1.0 if valids[0] else 0.0)
        passk_vals.append(1.0 if any(valids) else 0.0)

        embs_all: List[Any] = []
        embs_valid: List[Any] = []

        for s in samples:
            pred_scores.append(float(s.get("predicate_score", 1.0 if s.get("valid") else 0.0)))
            if s.get("preservation") is not None:
                preservations.append(float(s["preservation"]))
            intervened = bool(s.get("intervened", False))
            interventions.append(1.0 if intervened else 0.0)
            if intervened and s.get("bbox") is not None:
                bx = s["bbox"]
                area = max(0.0, float(bx[2]) - float(bx[0])) * max(0.0, float(bx[3]) - float(bx[1]))
                box_areas.append(area)
            if s.get("embedding") is not None:
                embs_all.append(s["embedding"])
                if s.get("valid"):
                    embs_valid.append(s["embedding"])

        vendi_all_vals.append(compute_vendi_score(embs_all))
        vendi_valid_vals.append(compute_vendi_score(embs_valid) if embs_valid else 0.0)

    def _mean(xs: Iterable[float]) -> float:
        vals = list(xs)
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "num_prompts": len(prompt_records),
        "k": k_val,
        "pass_at_1": round(_mean(pass1_vals), 4),
        "pass_at_k": round(_mean(passk_vals), 4),
        "mean_predicate_score": round(_mean(pred_scores), 4),
        "vendi_valid": round(_mean(vendi_valid_vals), 4),
        "vendi_all": round(_mean(vendi_all_vals), 4),
        "mean_preservation": round(_mean(preservations), 4),
        "intervention_rate": round(_mean(interventions), 4),
        "mean_box_area": round(_mean(box_areas), 4),
    }
