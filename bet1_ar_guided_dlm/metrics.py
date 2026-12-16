"""Diversity, validity, and Pareto summary metrics for Bet 1.

Supports numpy / sentence-transformers on cloud GPUs while providing exact
pure-Python fallbacks (Jacobi eigensolver + TF-IDF) for local CPU testing.
"""

from __future__ import annotations

from collections import Counter
import math
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence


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
    """Compute the Vendi Score (effective number of distinct modes) from embeddings.

    Given unit-normalized embeddings E of shape (n, d), forms the cosine
    similarity kernel K = E @ E.T, normalizes eigenvalues of K / n, and returns
    exp(H(lambda)). Returns 0.0 if empty and 1.0 for a single valid vector.
    """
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
        eigvals = np.linalg.eigvalsh(sim)
        eigvals = np.clip(eigvals, 0.0, None)
        total = float(eigvals.sum())
        if total <= 1e-12:
            return 0.0
        probs = eigvals / total
        probs = probs[probs > 1e-12]
        entropy = -float(np.sum(probs * np.log(probs)))
        return float(math.exp(entropy))

    # Pure-Python path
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


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"\b[\w']+\b", text.lower())


def compute_distinct_n(texts: Sequence[str], n: int = 2) -> float:
    """Compute unique n-gram ratio across a sequence of texts."""
    if not texts:
        return 0.0
    ngrams: List[tuple] = []
    for t in texts:
        tokens = _tokenize_words(t)
        if len(tokens) >= n:
            for i in range(len(tokens) - n + 1):
                ngrams.append(tuple(tokens[i : i + n]))
    if not ngrams:
        return 0.0
    return len(set(ngrams)) / len(ngrams)


def compute_tfidf_embeddings(texts: Sequence[str]) -> List[List[float]]:
    """Lightweight pure-Python TF-IDF embeddings (1- and 2-grams) for CPU fallback."""
    if not texts:
        return []
    docs: List[List[str]] = []
    df: Counter = Counter()
    for t in texts:
        words = _tokenize_words(t)
        feats = list(words)
        if len(words) >= 2:
            feats.extend(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        docs.append(feats)
        for tok in set(feats):
            df[tok] += 1

    vocab = sorted(df.keys())
    if not vocab:
        return [[0.0] for _ in texts]
    vocab_idx = {tok: i for i, tok in enumerate(vocab)}
    n_docs = len(docs)
    dim = len(vocab)

    embeddings: List[List[float]] = []
    for feats in docs:
        vec = [0.0] * dim
        if feats:
            tf = Counter(feats)
            inv_len = 1.0 / len(feats)
            for tok, cnt in tf.items():
                idf = math.log((1.0 + n_docs) / (1.0 + df[tok])) + 1.0
                vec[vocab_idx[tok]] = (cnt * inv_len) * idf
        norm = math.sqrt(sum(v * v for v in vec))
        if norm > 1e-12:
            vec = [v / norm for v in vec]
        embeddings.append(vec)
    return embeddings


class SentenceEmbedder:
    """Lazy wrapper around sentence-transformers for semantic Vendi scoring."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        self.model_name = model_name
        self.device = device
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._model = SentenceTransformer(self.model_name, device=self.device)

    def encode(self, texts: Sequence[str]) -> Any:
        if not texts:
            return []
        self._ensure_loaded()
        return self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )


def summarize_method_results(
    prompt_records: Sequence[Dict[str, Any]],
    task_name: str,
    embed_fn: Optional[Callable[[Sequence[str]], Any]] = None,
) -> Dict[str, Any]:
    """Aggregate per-prompt completions & verifier outputs into Pareto metrics."""
    if not prompt_records:
        return {
            "num_prompts": 0,
            "k": 0,
            "pass_at_1": 0.0,
            "pass_at_k": 0.0,
            "unique_valid_at_k": 0.0,
            "mean_constraint_score": 0.0,
            "vendi_all": 0.0,
            "vendi_valid": 0.0,
            "distinct_2": 0.0,
            "mean_ar_surprisal": 0.0,
            "mean_remask_frac": 0.0,
        }

    scorer = embed_fn if embed_fn is not None else compute_tfidf_embeddings

    pass1_vals: List[float] = []
    passk_vals: List[float] = []
    unique_valid_counts: List[int] = []
    constraint_scores: List[float] = []
    vendi_all_vals: List[float] = []
    vendi_valid_vals: List[float] = []
    distinct2_vals: List[float] = []
    surprisals: List[float] = []
    remask_fracs: List[float] = []
    k_val = 0

    for rec in prompt_records:
        completions = rec.get("completions", [])
        if not completions:
            continue
        k_val = max(k_val, len(completions))

        valids = [bool(c.get("valid", False)) for c in completions]
        pass1_vals.append(1.0 if valids[0] else 0.0)
        passk_vals.append(1.0 if any(valids) else 0.0)

        for c in completions:
            constraint_scores.append(float(c.get("constraint_score", 1.0 if c.get("valid") else 0.0)))
            if c.get("mean_ar_surprisal") is not None:
                surprisals.append(float(c["mean_ar_surprisal"]))
            if c.get("remask_frac") is not None:
                remask_fracs.append(float(c["remask_frac"]))

        if task_name == "countdown":
            distinct_valid = {
                c["canonical_expr"]
                for c in completions
                if c.get("valid") and c.get("canonical_expr")
            }
            unique_valid_counts.append(len(distinct_valid))
        else:
            distinct_valid = {
                re.sub(r"\s+", " ", c.get("text", "").strip().lower())
                for c in completions
                if c.get("valid") and c.get("text", "").strip()
            }
            unique_valid_counts.append(len(distinct_valid))

        texts_all = [c.get("text", "") for c in completions]
        texts_valid = [c.get("text", "") for c in completions if c.get("valid")]

        distinct2_vals.append(compute_distinct_n(texts_all, n=2))

        emb_all = scorer(texts_all)
        vendi_all_vals.append(compute_vendi_score(emb_all))

        if texts_valid:
            emb_valid = scorer(texts_valid)
            vendi_valid_vals.append(compute_vendi_score(emb_valid))
        else:
            vendi_valid_vals.append(0.0)

    def _mean(xs: Iterable[float]) -> float:
        vals = list(xs)
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "num_prompts": len(prompt_records),
        "k": k_val,
        "pass_at_1": round(_mean(pass1_vals), 4),
        "pass_at_k": round(_mean(passk_vals), 4),
        "unique_valid_at_k": round(_mean(unique_valid_counts), 4),
        "mean_constraint_score": round(_mean(constraint_scores), 4),
        "vendi_all": round(_mean(vendi_all_vals), 4),
        "vendi_valid": round(_mean(vendi_valid_vals), 4),
        "distinct_2": round(_mean(distinct2_vals), 4),
        "mean_ar_surprisal": round(_mean(surprisals), 4),
        "mean_remask_frac": round(_mean(remask_fracs), 4),
    }
