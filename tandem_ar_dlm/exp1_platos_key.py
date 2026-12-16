"""Experiment 1: Cross-Paradigm 'Plato's Key' Alignment & Causal Key-Swap (Qwen2.5-7B -> Dream-7B).

Phase 1A: Collects layerwise (layers 0..27) residual-stream activations across 120 train + 40 test
          sequences at t=0.0 (clean) and t=0.4 (40% masked in Dream), fits closed-form Orthogonal
          Procrustes + scale maps W_l = (s_l, R_l), and evaluates CKA & cosine alignment.
Phase 1B: Functional Causal Key-Swap across 20 factual pairs comparing Procrustes vs Identity vs
          Random Orthogonal maps across layers [10, 14, 18, 22] and alphas [0.5, 0.8, 1.0].
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from tasks import generate_alignment_corpus, generate_keyswap_probes


def get_transformer_layers(model: Any) -> Any:
    """Safely locate transformer block ModuleList across Qwen2 / Dream wrappers."""
    for path in (("model", "layers"), ("layers",), ("transformer", "h")):
        cur = model
        ok = True
        for attr in path:
            cur = getattr(cur, attr, None)
            if cur is None:
                ok = False
                break
        if ok:
            return cur
    raise AttributeError(f"Could not locate transformer layers on {type(model).__name__}")


def compute_linear_cka(x: Any, y: Any) -> float:
    """Compute centered Linear CKA on [N, D] float32 matrices (GPU or CPU torch tensor)."""
    import torch

    x_c = x.float() - x.float().mean(dim=0, keepdim=True)
    y_c = y.float() - y.float().mean(dim=0, keepdim=True)
    # Using feature covariance since N ~ 3000-4500 ~ D=3584 (fast in D x D or N x N)
    xty = x_c.T @ y_c
    xtx = x_c.T @ x_c
    yty = y_c.T @ y_c
    num = (xty * xty).sum()
    denom = torch.sqrt((xtx * xtx).sum() * (yty * yty).sum()).clamp_min(1e-12)
    return float((num / denom).item())


def fit_procrustes_map(h_src: Any, h_dst: Any) -> Tuple[Any, float]:
    """Fit closed-form Unit-Sphere Orthogonal Procrustes rotation R aligning normalized directions."""
    import torch
    import torch.nn.functional as F

    a_u = F.normalize(h_src.float(), dim=-1)
    b_u = F.normalize(h_dst.float(), dim=-1)
    cov = a_u.T @ b_u
    u, _, vt = torch.linalg.svd(cov, full_matrices=False)
    r = u @ vt
    return r, 1.0


def _extract_layer_activations(
    model: Any,
    input_ids: Any,
    is_dream: bool,
) -> List[Any]:
    """Capture outputs of every transformer layer [0..L-1] using forward hooks."""
    import torch

    layers = get_transformer_layers(model)
    captured: List[Optional[Any]] = [None] * len(layers)
    hooks = []

    def _make_hook(idx: int):
        def _fn(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            captured[idx] = hs.detach()
        return _fn

    for idx, layer in enumerate(layers):
        hooks.append(layer.register_forward_hook(_make_hook(idx)))
    try:
        with torch.no_grad():
            if is_dream:
                model(input_ids, attention_mask="full")
            else:
                model(input_ids, attention_mask=torch.ones_like(input_ids))
    finally:
        for h in hooks:
            h.remove()

    return [c for c in captured if c is not None]


def _check_word_match(text: str, target_word: str) -> bool:
    return bool(re.search(rf"\b{re.escape(target_word.lower())}\w*\b", (text or "").lower()))


def run_exp1(
    out_dir: str,
    n_corpus: int = 200,
    n_swaps: int = 20,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_corpus = 16
        n_swaps = 2

    corpus = generate_alignment_corpus(n=n_corpus, seed=seed)
    probes = generate_keyswap_probes(n=n_swaps)
    t_wall = time.time()

    if mock:
        return _run_mock_exp1(out_dir, corpus, probes, seed, t_wall, smoke_test)

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    device = "cuda"
    qwen_id = "Qwen/Qwen2.5-7B-Instruct"
    dream_id = "Dream-org/Dream-v0-Instruct-7B"

    tok_q = AutoTokenizer.from_pretrained(qwen_id)
    qwen = AutoModelForCausalLM.from_pretrained(qwen_id, torch_dtype=torch.bfloat16).to(device).eval()

    tok_d = AutoTokenizer.from_pretrained(dream_id, trust_remote_code=True)
    dream = AutoModel.from_pretrained(dream_id, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

    mask_id = int(
        getattr(dream.generation_config, "mask_token_id", None)
        or getattr(tok_d, "mask_token_id", None)
        or 151666
    )
    bos_id = 151643
    n_layers = len(get_transformer_layers(dream))

    def _collect_split(texts: List[str], mask_frac: float, split_seed: int) -> Tuple[List[Any], List[Any]]:
        import random

        rng = random.Random(split_seed)
        ar_by_l: List[List[Any]] = [[] for _ in range(n_layers)]
        diff_by_l: List[List[Any]] = [[] for _ in range(n_layers)]

        for txt in texts:
            ids_raw = tok_d.encode(txt, add_special_tokens=False)
            seq = [bos_id] + ids_raw
            q_ids = torch.tensor([seq], dtype=torch.long, device=device)

            d_seq = seq[:]
            keep_pos: List[int] = []
            for p in range(1, len(d_seq)):
                if mask_frac > 0.0 and rng.random() < mask_frac:
                    d_seq[p] = mask_id
                else:
                    keep_pos.append(p)
            if not keep_pos:
                continue
            d_ids = torch.tensor([d_seq], dtype=torch.long, device=device)

            h_q = _extract_layer_activations(qwen, q_ids, is_dream=False)
            h_d = _extract_layer_activations(dream, d_ids, is_dream=True)

            idx_t = torch.tensor(keep_pos, dtype=torch.long, device=device)
            for l in range(n_layers):
                ar_by_l[l].append(h_q[l][0, idx_t].cpu())
                diff_by_l[l].append(h_d[l][0, idx_t].cpu())

        return (
            [torch.cat(chunks, dim=0) for chunks in ar_by_l],
            [torch.cat(chunks, dim=0) for chunks in diff_by_l],
        )

    print("[Exp1] Collecting train & test layerwise activations...")
    ar_tr_0, df_tr_0 = _collect_split(corpus["train"], mask_frac=0.0, split_seed=seed + 1)
    ar_te_0, df_te_0 = _collect_split(corpus["test"], mask_frac=0.0, split_seed=seed + 2)
    ar_te_4, df_te_4 = _collect_split(corpus["test"], mask_frac=0.4, split_seed=seed + 3)

    layer_metrics: List[Dict[str, Any]] = []
    maps_to_save: Dict[int, Dict[str, Any]] = {}
    cand_layers = [8, 10, 12, 14, 16, 18, 20, 22, 24]

    for l in range(n_layers):
        r_mat, scale = fit_procrustes_map(ar_tr_0[l].to(device), df_tr_0[l].to(device))

        # Evaluate clean t=0.0 held-out alignment (raw CKA vs unit-sphere CKA + Procrustes cosine)
        a0 = ar_te_0[l].to(device).float()
        b0 = df_te_0[l].to(device).float()
        a0_u = F.normalize(a0, dim=-1)
        b0_u = F.normalize(b0, dim=-1)
        raw_cos_0 = float(F.cosine_similarity(a0_u, b0_u, dim=-1).mean().item())
        mapped_0_u = F.normalize(a0_u @ r_mat, dim=-1)
        proc_cos_0 = float(F.cosine_similarity(mapped_0_u, b0_u, dim=-1).mean().item())
        raw_cka_0 = compute_linear_cka(a0, b0)
        unit_cka_0 = compute_linear_cka(a0_u, b0_u)
        rel_mse_0 = float((((mapped_0_u - b0_u) ** 2).sum() / (b0_u ** 2).sum().clamp_min(1e-9)).item())

        # Evaluate masked t=0.4 cross-noise transfer using clean unit-sphere map
        a4 = ar_te_4[l].to(device).float()
        b4 = df_te_4[l].to(device).float()
        a4_u = F.normalize(a4, dim=-1)
        b4_u = F.normalize(b4, dim=-1)
        raw_cos_4 = float(F.cosine_similarity(a4_u, b4_u, dim=-1).mean().item())
        mapped_4_u = F.normalize(a4_u @ r_mat, dim=-1)
        proc_cos_4 = float(F.cosine_similarity(mapped_4_u, b4_u, dim=-1).mean().item())
        raw_cka_4 = compute_linear_cka(a4, b4)
        unit_cka_4 = compute_linear_cka(a4_u, b4_u)

        row = {
            "layer": l,
            "scale": 1.0,
            "max_norm_q": round(float(a0.abs().max().item()), 2),
            "max_norm_d": round(float(b0.abs().max().item()), 2),
            "raw_cos_t0": round(raw_cos_0, 4),
            "procrustes_cos_t0": round(proc_cos_0, 4),
            "raw_cka_t0": round(raw_cka_0, 4),
            "unit_cka_t0": round(unit_cka_0, 4),
            "rel_mse_t0": round(rel_mse_0, 4),
            "raw_cos_t4": round(raw_cos_4, 4),
            "procrustes_cos_t4": round(proc_cos_4, 4),
            "raw_cka_t4": round(raw_cka_4, 4),
            "unit_cka_t4": round(unit_cka_4, 4),
        }
        layer_metrics.append(row)
        if l in cand_layers or (10 <= l <= 24):
            maps_to_save[l] = {
                "R": r_mat.half().cpu(),
                "scale": 1.0,
                "procrustes_cos_t0": proc_cos_0,
                "unit_cka_t0": unit_cka_0,
            }

    # Pick best middle reasoning layer [10..20] by unit-sphere Procrustes cosine at t=0.4
    mid_rows = [r for r in layer_metrics if 10 <= r["layer"] <= 20]
    best_mid_layer = max(mid_rows, key=lambda r: r["procrustes_cos_t4"])["layer"]
    torch.save({"best_layer": best_mid_layer, "maps": maps_to_save}, os.path.join(out_dir, "procrustes_maps.pt"))
    print(f"[Exp1] Saved unit-sphere Procrustes maps. Best mid layer={best_mid_layer} (cos_t0={layer_metrics[best_mid_layer]['procrustes_cos_t0']:.4f}, cos_t4={layer_metrics[best_mid_layer]['procrustes_cos_t4']:.4f})")

    # Helper to generate Dream completion with norm-preserving directional blending across one or many layers
    def _dream_complete(
        prompt_text: str,
        n_mask: int = 4,
        steps: int = 8,
        hook_vecs_by_layer: Optional[Dict[int, Any]] = None,
        alpha: float = 0.0,
    ) -> str:
        p_ids = [bos_id] + tok_d.encode(prompt_text, add_special_tokens=False)
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        cur = torch.full((1, n_mask), mask_id, dtype=torch.long, device=device)
        inject_pos = len(p_ids) - 1

        handles = []
        if hook_vecs_by_layer and alpha > 0.0:
            layers = get_transformer_layers(dream)

            def _make_norm_hook(vec_l: Any):
                v_dir = F.normalize(vec_l.to(device=device, dtype=torch.float32), dim=-1)

                def _inject_hook(_mod, _inp, out):
                    is_tup = isinstance(out, tuple)
                    hs = out[0] if is_tup else out
                    hs_mod = hs.clone()
                    h_cur = hs_mod[:, inject_pos, :].float()
                    h_norm = h_cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    h_new = F.normalize((1.0 - alpha) * F.normalize(h_cur, dim=-1) + alpha * v_dir, dim=-1) * h_norm
                    hs_mod[:, inject_pos, :] = h_new.to(hs_mod.dtype)
                    return (hs_mod,) + out[1:] if is_tup else hs_mod

                return _inject_hook

            for l_idx, vec_l in hook_vecs_by_layer.items():
                handles.append(layers[l_idx].register_forward_hook(_make_norm_hook(vec_l)))

        try:
            for s in range(steps):
                avail = int(cur.eq(mask_id).sum().item())
                if avail == 0:
                    break
                full = torch.cat([prompt_t, cur], dim=1)
                with torch.no_grad():
                    raw = dream(full, attention_mask="full").logits
                shifted = torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
                logits_gen = shifted[:, prompt_t.shape[1] :, :].float().clone()
                logits_gen[:, :, mask_id] = -1e9
                for sid in (151643, 151645):
                    logits_gen[:, :, sid] = -1e9

                probs = F.softmax(logits_gen / 0.1, dim=-1)
                neg_ent = (probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                mask_pos = cur[0].eq(mask_id)
                n_pick = avail if s == steps - 1 else max(1, avail // max(1, steps - s))
                scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
                pick = torch.topk(scores, k=min(avail, n_pick)).indices
                tok_pick = probs[0, pick].argmax(dim=-1)
                cur[0, pick] = tok_pick
        finally:
            for h in handles:
                h.remove()

        return tok_d.decode(cur[0], skip_special_tokens=True).strip()

    # Phase 1B: Baseline sanity + Causal Key-Swap Sweep
    base_results: Dict[str, Dict[str, Any]] = {}
    qwen_src_vecs: Dict[str, List[Any]] = {}
    base_dream_old_ok = 0
    base_qwen_new_ok = 0

    for pr in probes:
        dst_out = _dream_complete(pr["dst_prompt"])
        dst_ok = _check_word_match(dst_out, pr["old_ans"])
        base_dream_old_ok += int(dst_ok)

        s_ids = torch.tensor([[bos_id] + tok_q.encode(pr["src_prompt"], add_special_tokens=False)], dtype=torch.long, device=device)
        with torch.no_grad():
            q_out = qwen.generate(s_ids, attention_mask=torch.ones_like(s_ids), max_new_tokens=4, do_sample=False, pad_token_id=tok_q.eos_token_id)
        q_ans = tok_q.decode(q_out[0, s_ids.shape[1] :], skip_special_tokens=True).strip()
        src_ok = _check_word_match(q_ans, pr["new_ans"])
        base_qwen_new_ok += int(src_ok)

        h_src = _extract_layer_activations(qwen, s_ids, is_dream=False)
        qwen_src_vecs[pr["id"]] = [h[0, -1].detach() for h in h_src]
        base_results[pr["id"]] = {
            "dst_out": dst_out,
            "dst_old_ok": dst_ok,
            "qwen_src_out": q_ans,
            "qwen_new_ok": src_ok,
        }

    print(
        f"[Exp1] Baseline sanity: Dream old_ans={base_dream_old_ok}/{len(probes)}, "
        f"Qwen new_ans={base_qwen_new_ok}/{len(probes)}"
    )

    sweep_specs: List[Tuple[str, List[int]]] = (
        [("14", [14]), ("12-22", list(range(12, 23)))]
        if smoke_test
        else [("10", [10]), ("14", [14]), ("18", [18]), ("22", [22]), ("12-22", list(range(12, 23)))]
    )
    sweep_alphas = [0.8] if smoke_test else [0.6, 1.0]
    map_types = ["procrustes", "identity", "random_ortho"]

    # Deterministic random orthogonal baseline matrices for all candidate layers 10..22
    rand_ortho: Dict[int, Any] = {}
    g_cpu = torch.Generator(device="cpu").manual_seed(seed + 999)
    d_dim = qwen_src_vecs[probes[0]["id"]][10].shape[0]
    for l in range(10, 23):
        q_rand, _ = torch.linalg.qr(torch.randn((d_dim, d_dim), generator=g_cpu))
        rand_ortho[l] = q_rand.to(device=device, dtype=torch.float32)

    jsonl_path = os.path.join(out_dir, "exp1_keyswap_records.jsonl")
    swap_summary: List[Dict[str, Any]] = []
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for spec_name, layer_list in sweep_specs:
            for alpha in sweep_alphas:
                for mtype in map_types:
                    flips_all = 0
                    flips_cond = 0
                    cond_denom = 0
                    retains = 0
                    coherent = 0

                    for pr in probes:
                        hook_vecs: Dict[int, Any] = {}
                        for l in layer_list:
                            v_src = F.normalize(qwen_src_vecs[pr["id"]][l].float(), dim=-1)
                            if mtype == "procrustes":
                                r_mat = maps_to_save[l]["R"].to(device=device, dtype=torch.float32)
                                hook_vecs[l] = v_src @ r_mat
                            elif mtype == "identity":
                                hook_vecs[l] = v_src
                            else:
                                hook_vecs[l] = v_src @ rand_ortho[l]

                        out_txt = _dream_complete(
                            pr["dst_prompt"],
                            hook_vecs_by_layer=hook_vecs,
                            alpha=alpha,
                        )
                        has_new = _check_word_match(out_txt, pr["new_ans"])
                        has_old = _check_word_match(out_txt, pr["old_ans"])
                        flipped = has_new and (not has_old)
                        is_coh = bool(re.search(r"[A-Za-z]{2,}", out_txt))

                        flips_all += int(flipped)
                        retains += int(has_old and not has_new)
                        coherent += int(is_coh)
                        both_ok = base_results[pr["id"]]["dst_old_ok"] and base_results[pr["id"]]["qwen_new_ok"]
                        if both_ok:
                            cond_denom += 1
                            flips_cond += int(flipped)

                        fh.write(
                            json.dumps(
                                {
                                    "probe_id": pr["id"],
                                    "layer_spec": spec_name,
                                    "alpha": alpha,
                                    "map_type": mtype,
                                    "base_dst_out": base_results[pr["id"]]["dst_out"],
                                    "swapped_out": out_txt,
                                    "flipped": flipped,
                                    "retained_old": has_old and not has_new,
                                    "coherent": is_coh,
                                    "cond_eligible": both_ok,
                                }
                            )
                            + "\n"
                        )

                    n_p = len(probes)
                    swap_summary.append(
                        {
                            "layer_spec": spec_name,
                            "alpha": alpha,
                            "map_type": mtype,
                            "flip_rate_all": round(flips_all / n_p, 4),
                            "flip_rate_cond": round(flips_cond / max(1, cond_denom), 4),
                            "cond_denom": cond_denom,
                            "retain_old_rate": round(retains / n_p, 4),
                            "coherence_rate": round(coherent / n_p, 4),
                        }
                    )

    summary = {
        "n_corpus": len(corpus["train"]) + len(corpus["test"]),
        "n_swaps": len(probes),
        "best_mid_layer": best_mid_layer,
        "base_dream_old_rate": round(base_dream_old_ok / len(probes), 4),
        "base_qwen_new_rate": round(base_qwen_new_ok / len(probes), 4),
        "layer_alignment": layer_metrics,
        "keyswap_sweep": swap_summary,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": False,
    }
    with open(os.path.join(out_dir, "exp1_platos_key_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def _run_mock_exp1(
    out_dir: str,
    corpus: Dict[str, List[str]],
    probes: List[Dict[str, Any]],
    seed: int,
    t_wall: float,
    smoke_test: bool,
) -> Dict[str, Any]:
    layer_metrics: List[Dict[str, Any]] = []
    for l in range(28):
        x = abs(l - 14) / 14.0
        raw_c = round(max(0.05, 0.72 - 0.15 * x), 4)
        proc_c = round(min(0.95, 0.90 - 0.16 * x), 4)
        unit_cka = round(min(0.96, 0.92 - 0.14 * x), 4)
        raw_cka = round(0.15 if 12 <= l <= 24 else unit_cka * 0.95, 4)
        layer_metrics.append(
            {
                "layer": l,
                "scale": 1.0,
                "max_norm_q": 60.0,
                "max_norm_d": 320.0 if 12 <= l <= 24 else 40.0,
                "raw_cos_t0": raw_c,
                "procrustes_cos_t0": proc_c,
                "raw_cka_t0": raw_cka,
                "unit_cka_t0": unit_cka,
                "rel_mse_t0": round(2.0 * (1.0 - proc_c), 4),
                "raw_cos_t4": round(raw_c * 0.92, 4),
                "procrustes_cos_t4": round(proc_c * 0.92, 4),
                "raw_cka_t4": round(raw_cka * 0.9, 4),
                "unit_cka_t4": round(unit_cka * 0.92, 4),
            }
        )

    sweep_specs = ["14", "12-22"] if smoke_test else ["10", "14", "18", "22", "12-22"]
    sweep_alphas = [0.8] if smoke_test else [0.6, 1.0]
    swap_summary: List[Dict[str, Any]] = []
    jsonl_path = os.path.join(out_dir, "exp1_keyswap_records.jsonl")
    with open(jsonl_path, "w", encoding="utf-8") as fh:
        for spec in sweep_specs:
            for alpha in sweep_alphas:
                for mtype in ("procrustes", "identity", "random_ortho"):
                    p_flip = 0.70 if (mtype == "procrustes" and spec == "12-22") else (0.35 if mtype == "procrustes" else (0.15 if mtype == "identity" else 0.0))
                    flips = 0
                    for pr in probes:
                        u = int(hashlib.sha256(f"{seed}:{pr['id']}:{spec}:{alpha}:{mtype}".encode()).hexdigest()[:8], 16) / float(16**8)
                        fl = u < p_flip
                        flips += int(fl)
                        fh.write(json.dumps({"probe_id": pr["id"], "layer_spec": spec, "alpha": alpha, "map_type": mtype, "flipped": fl}) + "\n")
                    swap_summary.append(
                        {
                            "layer_spec": spec,
                            "alpha": alpha,
                            "map_type": mtype,
                            "flip_rate_all": round(flips / len(probes), 4),
                            "flip_rate_cond": round(flips / len(probes), 4),
                            "cond_denom": len(probes),
                            "retain_old_rate": round(max(0.0, 0.8 - flips / len(probes)), 4),
                            "coherence_rate": 0.95 if mtype != "random_ortho" else 0.45,
                        }
                    )

    summary = {
        "n_corpus": len(corpus["train"]) + len(corpus["test"]),
        "n_swaps": len(probes),
        "best_mid_layer": 14,
        "base_dream_old_rate": 0.9,
        "base_qwen_new_rate": 0.95,
        "layer_alignment": layer_metrics,
        "keyswap_sweep": swap_summary,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": True,
    }
    with open(os.path.join(out_dir, "exp1_platos_key_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 1: Cross-Paradigm Plato's Key")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-corpus", type=int, default=200)
    parser.add_argument("--n-swaps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summary = run_exp1(
        out_dir=args.out_dir,
        n_corpus=args.n_corpus,
        n_swaps=args.n_swaps,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "layer_alignment"}, indent=2))


if __name__ == "__main__":
    main()
