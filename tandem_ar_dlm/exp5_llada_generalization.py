"""Experiment 5: Cross-Family Generalization on From-Scratch Discrete Diffusion (LLaDA-8B + Llama-3-8B).

Tests whether the geometric and algorithmic findings from Dream-7B + Qwen2.5-7B generalize to
`GSAI-ML/LLaDA-8B-Instruct` (a Masked Diffusion LM trained from scratch rather than warm-started
from AR weights) paired with an ungated AR mate (`NousResearch/Meta-Llama-3-8B-Instruct`):
1. Preflight check: dynamically detects LLaDA's block ModuleList, forward signature, exact
   logit-shift convention (0 vs 1), mask_token_id (126336 fallback), and tokenizer vocabulary overlap.
2. Part 5A: 32-layer raw vs. unit-sphere CKA, Unit-Sphere Procrustes cosine, and factual causal
   key-swap (Procrustes vs. Identity R=I vs. Random Ortho across layers [12, 16, 20, 24, 26, 28]).
3. Part 5B: 40-task Reasoning-Anchored Bridges comparing prefix-clamped Llama-3 AR, compute-matched
   Llama-3 BoN-12, standalone LLaDA-8B, and Causal-Frontier Tempered PoE (LLaDA + Llama-3, beta=0.50).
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

from exp1_platos_key import _check_word_match, compute_linear_cka, fit_procrustes_map
from stats_utils import mcnemar_test, paired_bootstrap_ci
from tasks import (
    compute_vendi_score,
    generate_alignment_corpus,
    generate_keyswap_probes,
    generate_reasoning_bridge_benchmark,
    verify_reasoning_bridge,
)


ARMS_EXP5 = [
    "llama3_ar_clamped_t07",
    "llama3_ar_clamped_bon",
    "llada_dlm",
    "llada_frontier_poe",
]


def get_layers_any(model: Any) -> Any:
    """Locate transformer block ModuleList across LLaDA, Llama, Qwen, and Dream wrappers."""
    paths = (
        ("model", "transformer", "blocks"),
        ("transformer", "blocks"),
        ("model", "layers"),
        ("layers",),
        ("transformer", "h"),
    )
    for path in paths:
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


def _build_ar_prompt(task: Dict[str, Any]) -> str:
    return (
        f"Write a concise passage of strictly {task['word_min']} to {task['word_max']} words.\n"
        f"- Must START verbatim with: \"{task['start_anchor']}\"\n"
        f"- Must END verbatim with: \"{task['end_anchor']}\"\n"
        f"- In the middle, include the exact answers in order: {task['clue_text']}.\n"
        "Output ONLY the passage."
    )


def _build_dlm_instr(task: Dict[str, Any]) -> str:
    return (
        "Complete the concise narrative passage connecting the opening text smoothly into the closing text. "
        f"In the middle, state the exact answers cleanly in order: {task['clue_text']}."
    )


class Exp5LLaDAEngine:
    """LLaDA-8B-Instruct + Meta-Llama-3-8B-Instruct generalization engine."""

    def __init__(
        self,
        ar_model_id: str = "NousResearch/Meta-Llama-3-8B-Instruct",
        dlm_model_id: str = "GSAI-ML/LLaDA-8B-Instruct",
        device: str = "cuda",
        temperature: float = 0.5,
        beta_poe: float = 0.50,
    ):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.temperature = temperature
        self.beta_poe = beta_poe
        self.ar_model_id = ar_model_id
        self.dlm_model_id = dlm_model_id

        self.tok_a = AutoTokenizer.from_pretrained(ar_model_id)
        if self.tok_a.pad_token_id is None and self.tok_a.eos_token_id is not None:
            self.tok_a.pad_token_id = self.tok_a.eos_token_id
        self.ar = AutoModelForCausalLM.from_pretrained(ar_model_id, torch_dtype=torch.bfloat16).to(device).eval()

        self.tok_d = AutoTokenizer.from_pretrained(dlm_model_id, trust_remote_code=True)
        self.dlm = AutoModel.from_pretrained(dlm_model_id, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

        self.mask_id = int(
            getattr(self.dlm.generation_config, "mask_token_id", None)
            or getattr(self.tok_d, "mask_token_id", None)
            or 126336
        )
        self.bos_d = int(self.tok_d.bos_token_id if self.tok_d.bos_token_id is not None else 128000)
        self.bos_a = int(self.tok_a.bos_token_id if self.tok_a.bos_token_id is not None else 128000)

        self.stop_ids: List[int] = []
        for cand in (
            self.tok_d.eos_token_id,
            self.tok_d.convert_tokens_to_ids("<|eot_id|>"),
            self.tok_d.convert_tokens_to_ids("<|end_of_text|>"),
            128001,
            128009,
        ):
            if isinstance(cand, int) and cand >= 0 and cand not in self.stop_ids:
                self.stop_ids.append(cand)

        self.preflight = self._run_preflight()

    def _call_dlm_logits(self, input_ids: Any, prefer_mode: Optional[str] = None) -> Tuple[Any, str]:
        import torch

        mode = prefer_mode or getattr(self, "_dlm_fwd_mode", None)
        if mode == "ones_mask":
            with torch.no_grad():
                return self.dlm(input_ids, attention_mask=torch.ones_like(input_ids)).logits, "ones_mask"
        if mode == "no_mask":
            with torch.no_grad():
                return self.dlm(input_ids).logits, "no_mask"
        try:
            with torch.no_grad():
                logits = self.dlm(input_ids).logits
            return logits, "no_mask"
        except Exception:
            with torch.no_grad():
                logits = self.dlm(input_ids, attention_mask=torch.ones_like(input_ids)).logits
            return logits, "ones_mask"

    def _run_preflight(self) -> Dict[str, Any]:
        import torch

        probe_ids = [self.bos_d] + self.tok_d.encode("The capital city of France is", add_special_tokens=False) + [self.mask_id]
        inp = torch.tensor([probe_ids], dtype=torch.long, device=self.device)
        logits, fwd_mode = self._call_dlm_logits(inp)
        self._dlm_fwd_mode = fwd_mode
        mask_pos = len(probe_ids) - 1

        def _top_tok(row: Any) -> str:
            r = row.float().clone()
            if self.mask_id < r.shape[-1]:
                r[self.mask_id] = -1e9
            for sid in self.stop_ids:
                if sid < r.shape[-1]:
                    r[sid] = -1e9
            tid = int(r.argmax().item())
            return self.tok_d.decode([tid], skip_special_tokens=False).strip()

        pred_shift0 = _top_tok(logits[0, mask_pos])
        pred_shift1 = _top_tok(logits[0, max(0, mask_pos - 1)])
        if "paris" in pred_shift1.lower() and "paris" not in pred_shift0.lower():
            self.llada_logit_shift = 1
        else:
            # Masked Diffusion LLaDA predicts token i at position i (shift=0)
            self.llada_logit_shift = 0

        # Check tokenizer compatibility and build exact shared-vocab tensor index map
        test_strings = [
            "During early autumn in the northern valley, teams of astronomers measured shifts.",
            "The capital city of France is",
            "Starting with 14 crates of 6 jars, leaving 61 ready for the morning ferry.",
            "1234567890, . ; : ! ? - ' \"",
        ]
        exact_matches = 0
        for s in test_strings:
            if self.tok_d.encode(s, add_special_tokens=False) == self.tok_a.encode(s, add_special_tokens=False):
                exact_matches += 1
        enc_match_rate = exact_matches / len(test_strings)

        vocab_d = self.tok_d.get_vocab()
        vocab_a = self.tok_a.get_vocab()
        d_indices: List[int] = []
        a_indices: List[int] = []
        id_identical = 0
        for tok_str, d_id in vocab_d.items():
            a_id = vocab_a.get(tok_str)
            if a_id is not None:
                d_indices.append(int(d_id))
                a_indices.append(int(a_id))
                if int(d_id) == int(a_id):
                    id_identical += 1

        same_ratio = id_identical / max(1, len(d_indices))
        self.fast_identity_vocab = same_ratio >= 0.99
        self.d_shared_idx = torch.tensor(d_indices, dtype=torch.long, device=self.device)
        self.a_shared_idx = torch.tensor(a_indices, dtype=torch.long, device=self.device)
        self.n_layers_dlm = len(get_layers_any(self.dlm))
        self.n_layers_ar = len(get_layers_any(self.ar))

        info = {
            "ar_model_id": self.ar_model_id,
            "dlm_model_id": self.dlm_model_id,
            "n_layers_ar": self.n_layers_ar,
            "n_layers_dlm": self.n_layers_dlm,
            "mask_id": self.mask_id,
            "dlm_fwd_mode": fwd_mode,
            "llada_logit_shift": self.llada_logit_shift,
            "probe_pred_shift0": pred_shift0,
            "probe_pred_shift1": pred_shift1,
            "encode_match_rate": round(enc_match_rate, 4),
            "shared_vocab_tokens": len(d_indices),
            "vocab_identical_id_ratio": round(same_ratio, 4),
            "fast_identity_vocab": self.fast_identity_vocab,
        }
        print("[Exp5 Preflight]", json.dumps(info))
        return info

    def _align_logits(self, raw_logits: Any) -> Any:
        import torch

        if self.llada_logit_shift == 1:
            return torch.cat([raw_logits[:, :1], raw_logits[:, :-1]], dim=1)
        return raw_logits

    def _extract_layers(self, model: Any, input_ids: Any, is_dlm: bool) -> List[Any]:
        import torch

        layers = get_layers_any(model)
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
                if is_dlm:
                    self._call_dlm_logits(input_ids, prefer_mode=self._dlm_fwd_mode)
                else:
                    model(input_ids, attention_mask=torch.ones_like(input_ids))
        finally:
            for h in hooks:
                h.remove()
        return [c for c in captured if c is not None]

    def get_text_embedding(self, text: str) -> List[float]:
        import torch
        import torch.nn.functional as F

        ids = self.tok_a.encode((text or "").strip() or "empty", add_special_tokens=False) or [self.bos_a]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.ar(inp, attention_mask=torch.ones_like(inp), output_hidden_states=True)
            emb = F.normalize(out.hidden_states[-1][0].float().mean(dim=0), dim=-1)
        return emb.cpu().tolist()

    def compute_seq_nll(self, full_text: str) -> float:
        import torch
        import torch.nn.functional as F

        ids = self.tok_a.encode((full_text or "").strip() or "empty", add_special_tokens=False)
        if len(ids) < 2:
            return 10.0
        inp = torch.tensor([[self.bos_a] + ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.ar(inp, attention_mask=torch.ones_like(inp)).logits[0, :-1].float()
            loss = F.cross_entropy(logits, inp[0, 1:])
        return round(float(loss.item()), 4)

    def _dlm_complete_factual(
        self,
        prompt_text: str,
        hook_vecs_by_layer: Optional[Dict[int, Any]] = None,
        alpha: float = 0.0,
    ) -> str:
        import torch
        import torch.nn.functional as F

        p_ids = [self.bos_d] + self.tok_d.encode(prompt_text, add_special_tokens=False)
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        cur = torch.full((1, 4), self.mask_id, dtype=torch.long, device=self.device)
        inject_pos = len(p_ids) - 1 if self.llada_logit_shift == 1 else len(p_ids)

        handles = []
        if hook_vecs_by_layer and alpha > 0.0:
            layers = get_layers_any(self.dlm)

            def _make_hook(vec_l: Any):
                v_dir = F.normalize(vec_l.to(device=self.device, dtype=torch.float32), dim=-1)

                def _fn(_mod, _inp, out):
                    is_t = isinstance(out, tuple)
                    hs = out[0] if is_t else out
                    hs_m = hs.clone()
                    pos = min(inject_pos, hs_m.shape[1] - 1)
                    h_cur = hs_m[:, pos, :].float()
                    h_norm = h_cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    h_new = F.normalize((1.0 - alpha) * F.normalize(h_cur, dim=-1) + alpha * v_dir, dim=-1) * h_norm
                    hs_m[:, pos, :] = h_new.to(hs_m.dtype)
                    return (hs_m,) + out[1:] if is_t else hs_m

                return _fn

            for li, vl in hook_vecs_by_layer.items():
                if 0 <= li < len(layers):
                    handles.append(layers[li].register_forward_hook(_make_hook(vl)))

        try:
            for s in range(8):
                avail = int(cur.eq(self.mask_id).sum().item())
                if avail == 0:
                    break
                full = torch.cat([prompt_t, cur], dim=1)
                raw, _ = self._call_dlm_logits(full, prefer_mode=self._dlm_fwd_mode)
                aligned = self._align_logits(raw)
                logits_gen = aligned[:, prompt_t.shape[1] :, :].float().clone()
                logits_gen[:, :, self.mask_id] = -1e9
                for sid in self.stop_ids:
                    if sid < logits_gen.shape[-1]:
                        logits_gen[:, :, sid] = -1e9
                probs = F.softmax(logits_gen / 0.1, dim=-1)
                neg_ent = (probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
                mask_pos = cur[0].eq(self.mask_id)
                n_pick = avail if s == 7 else max(1, avail // max(1, 8 - s))
                scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
                pick = torch.topk(scores, k=min(avail, n_pick)).indices
                cur[0, pick] = probs[0, pick].argmax(dim=-1)
        finally:
            for h in handles:
                h.remove()
        return self.tok_d.decode(cur[0], skip_special_tokens=True).strip()

    def run_part5a_geometry_and_keyswap(
        self,
        out_dir: str,
        n_corpus: int = 120,
        n_swaps: int = 20,
        seed: int = 42,
        smoke_test: bool = False,
    ) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        if smoke_test:
            n_corpus = min(n_corpus, 16)
            n_swaps = min(n_swaps, 2)

        corpus = generate_alignment_corpus(n=n_corpus, seed=seed)
        probes = generate_keyswap_probes(n=n_swaps)
        n_layers = min(self.n_layers_ar, self.n_layers_dlm)
        t_wall = time.time()

        def _collect_split(texts: List[str], mask_frac: float, split_seed: int) -> Tuple[List[Any], List[Any]]:
            rng = random.Random(split_seed)
            ar_by_l: List[List[Any]] = [[] for _ in range(n_layers)]
            dlm_by_l: List[List[Any]] = [[] for _ in range(n_layers)]
            for txt in texts:
                ids_a = [self.bos_a] + self.tok_a.encode(txt, add_special_tokens=False)
                ids_d = [self.bos_d] + self.tok_d.encode(txt, add_special_tokens=False)
                # Only use texts with equal token count for exact per-token layerwise CKA
                if len(ids_a) != len(ids_d):
                    continue
                q_inp = torch.tensor([ids_a], dtype=torch.long, device=self.device)
                d_seq = ids_d[:]
                keep_pos: List[int] = []
                for p in range(1, len(d_seq)):
                    if mask_frac > 0.0 and rng.random() < mask_frac:
                        d_seq[p] = self.mask_id
                    else:
                        keep_pos.append(p)
                if not keep_pos:
                    continue
                d_inp = torch.tensor([d_seq], dtype=torch.long, device=self.device)
                h_a = self._extract_layers(self.ar, q_inp, is_dlm=False)
                h_d = self._extract_layers(self.dlm, d_inp, is_dlm=True)
                idx_t = torch.tensor(keep_pos, dtype=torch.long, device=self.device)
                for l in range(n_layers):
                    ar_by_l[l].append(h_a[l][0, idx_t].cpu())
                    dlm_by_l[l].append(h_d[l][0, idx_t].cpu())
            return (
                [torch.cat(ch, dim=0) for ch in ar_by_l],
                [torch.cat(ch, dim=0) for ch in dlm_by_l],
            )

        print("[Exp5 Part 5A] Collecting Llama-3 & LLaDA layerwise activations...")
        ar_tr0, dl_tr0 = _collect_split(corpus["train"], mask_frac=0.0, split_seed=seed + 1)
        ar_te0, dl_te0 = _collect_split(corpus["test"], mask_frac=0.0, split_seed=seed + 2)
        ar_te4, dl_te4 = _collect_split(corpus["test"], mask_frac=0.4, split_seed=seed + 3)

        layer_rows: List[Dict[str, Any]] = []
        r_mats: Dict[int, Any] = {}
        swap_layers = [12, 24] if smoke_test else [12, 16, 20, 24, 26, 28]
        swap_layers = [l for l in swap_layers if l < n_layers]

        for l in range(n_layers):
            r_mat, _ = fit_procrustes_map(ar_tr0[l].to(self.device), dl_tr0[l].to(self.device))
            a0 = ar_te0[l].to(self.device).float()
            b0 = dl_te0[l].to(self.device).float()
            a0_u = F.normalize(a0, dim=-1)
            b0_u = F.normalize(b0, dim=-1)
            raw_cos_0 = float(F.cosine_similarity(a0_u, b0_u, dim=-1).mean().item())
            map0 = F.normalize(a0_u @ r_mat, dim=-1)
            proc_cos_0 = float(F.cosine_similarity(map0, b0_u, dim=-1).mean().item())
            raw_cka_0 = compute_linear_cka(a0, b0)
            unit_cka_0 = compute_linear_cka(a0_u, b0_u)
            rel_mse_0 = float((((map0 - b0_u) ** 2).sum() / (b0_u ** 2).sum().clamp_min(1e-9)).item())

            a4 = ar_te4[l].to(self.device).float()
            b4 = dl_te4[l].to(self.device).float()
            a4_u = F.normalize(a4, dim=-1)
            b4_u = F.normalize(b4, dim=-1)
            proc_cos_4 = float(F.cosine_similarity(F.normalize(a4_u @ r_mat, dim=-1), b4_u, dim=-1).mean().item())

            layer_rows.append({
                "layer": l,
                "max_norm_ar": round(float(a0.abs().max().item()), 2),
                "max_norm_dlm": round(float(b0.abs().max().item()), 2),
                "raw_cos_t0": round(raw_cos_0, 4),
                "procrustes_cos_t0": round(proc_cos_0, 4),
                "raw_cka_t0": round(raw_cka_0, 4),
                "unit_cka_t0": round(unit_cka_0, 4),
                "rel_mse_t0": round(rel_mse_0, 4),
                "procrustes_cos_t4": round(proc_cos_4, 4),
            })
            if l in swap_layers:
                r_mats[l] = r_mat

        # Clean up large CPU activation tensors before keyswap
        del ar_tr0, dl_tr0, ar_te0, dl_te0, ar_te4, dl_te4

        base_results: Dict[str, Dict[str, Any]] = {}
        ar_vecs: Dict[str, List[Any]] = {}
        d_ok, a_ok = 0, 0
        for pr in probes:
            d_out = self._dlm_complete_factual(pr["dst_prompt"])
            ok_old = _check_word_match(d_out, pr["old_ans"])
            d_ok += int(ok_old)
            s_ids = torch.tensor([[self.bos_a] + self.tok_a.encode(pr["src_prompt"], add_special_tokens=False)], dtype=torch.long, device=self.device)
            with torch.no_grad():
                a_gen = self.ar.generate(
                    s_ids, attention_mask=torch.ones_like(s_ids), max_new_tokens=4, do_sample=False, pad_token_id=self.tok_a.eos_token_id
                )
            a_ans = self.tok_a.decode(a_gen[0, s_ids.shape[1] :], skip_special_tokens=True).strip()
            ok_new = _check_word_match(a_ans, pr["new_ans"])
            a_ok += int(ok_new)
            hs = self._extract_layers(self.ar, s_ids, is_dlm=False)
            ar_vecs[pr["id"]] = [h[0, -1].detach() for h in hs]
            base_results[pr["id"]] = {"dst_out": d_out, "dst_old_ok": ok_old, "ar_new_ok": ok_new}

        g_cpu = torch.Generator(device="cpu").manual_seed(seed + 555)
        d_dim = ar_vecs[probes[0]["id"]][0].shape[0]
        rand_ortho = {}
        for l in swap_layers:
            qr, _ = torch.linalg.qr(torch.randn((d_dim, d_dim), generator=g_cpu))
            rand_ortho[l] = qr.to(device=self.device, dtype=torch.float32)

        swap_rows: List[Dict[str, Any]] = []
        for l in swap_layers:
            for mtype in ("procrustes", "identity", "random_ortho"):
                fl_all, fl_cond, cond_den, ret, coh = 0, 0, 0, 0, 0
                for pr in probes:
                    vu = F.normalize(ar_vecs[pr["id"]][l].float(), dim=-1)
                    if mtype == "procrustes":
                        v_map = F.normalize(vu @ r_mats[l], dim=-1)
                    elif mtype == "identity":
                        v_map = vu
                    else:
                        v_map = F.normalize(vu @ rand_ortho[l], dim=-1)
                    out_txt = self._dlm_complete_factual(pr["dst_prompt"], hook_vecs_by_layer={l: v_map}, alpha=1.0)
                    has_n = _check_word_match(out_txt, pr["new_ans"])
                    has_o = _check_word_match(out_txt, pr["old_ans"])
                    fl = has_n and (not has_o)
                    is_c = bool(re.search(r"[A-Za-z]{2,}", out_txt))
                    fl_all += int(fl)
                    ret += int(has_o and (not has_n))
                    coh += int(is_c)
                    if base_results[pr["id"]]["dst_old_ok"] and base_results[pr["id"]]["ar_new_ok"]:
                        cond_den += 1
                        fl_cond += int(fl)
                swap_rows.append({
                    "layer": l,
                    "alpha": 1.0,
                    "map_type": mtype,
                    "flip_rate_all": round(fl_all / len(probes), 4),
                    "flip_rate_cond": round(fl_cond / max(1, cond_den), 4),
                    "cond_denom": cond_den,
                    "retain_old_rate": round(ret / len(probes), 4),
                    "coherence_rate": round(coh / len(probes), 4),
                })

        return {
            "n_corpus_pairs_aligned_toks": len(layer_rows),
            "layer_alignment": layer_rows,
            "base_dlm_old_rate": round(d_ok / len(probes), 4),
            "base_ar_new_rate": round(a_ok / len(probes), 4),
            "keyswap_sweep": swap_rows,
            "elapsed_sec": round(time.time() - t_wall, 2),
        }

    def run_llama3_clamped(self, task: Dict[str, Any], seed: int, temp: float = 0.7) -> Tuple[str, int]:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        hdr = self.tok_a.apply_chat_template(
            [{"role": "user", "content": _build_ar_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_str = task["start_anchor"].strip() + " "
        lead_ids = torch.tensor([self.tok_a.encode(lead_str, add_special_tokens=False)], dtype=torch.long, device=self.device)
        inp = torch.cat([hdr, lead_ids], dim=1)
        with torch.no_grad():
            out = self.ar.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=64,
                do_sample=True,
                temperature=temp,
                top_p=0.92,
                pad_token_id=self.tok_a.eos_token_id,
            )
        gen_toks = int(out.shape[1] - inp.shape[1])
        cont = self.tok_a.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()
        full_text = f"{task['start_anchor'].strip()} {cont}".strip()
        return full_text, max(1, gen_toks)

    def run_llada_reasoning(
        self,
        task: Dict[str, Any],
        use_poe: bool,
        seed: int,
        steps: int = 32,
        mid_len: int = 24,
    ) -> Tuple[str, int]:
        import torch
        import torch.nn.functional as F

        dlm_hdr = self.tok_d.apply_chat_template(
            [{"role": "user", "content": _build_dlm_instr(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_d = self.tok_d.encode(task["start_anchor"].strip() + " ", add_special_tokens=False)
        tail_d = self.tok_d.encode(" " + task["end_anchor"].strip(), add_special_tokens=False)
        prefix_d = torch.cat([dlm_hdr, torch.tensor([lead_d], dtype=torch.long, device=self.device)], dim=1)
        tail_dt = torch.tensor([tail_d], dtype=torch.long, device=self.device)

        a_hdr = self.tok_a.apply_chat_template(
            [{"role": "user", "content": _build_ar_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_a = self.tok_a.encode(task["start_anchor"].strip() + " ", add_special_tokens=False)
        a_prefix = torch.cat([a_hdr, torch.tensor([lead_a], dtype=torch.long, device=self.device)], dim=1)

        canvas = torch.full((1, mid_len), self.mask_id, dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        nfe = 0

        for s in range(steps):
            avail = int(canvas.eq(self.mask_id).sum().item())
            if avail == 0:
                break
            t_cur = float(timesteps[s].item())
            t_next = float(timesteps[s + 1].item())

            full_d = torch.cat([prefix_d, canvas, tail_dt], dim=1)
            raw_d, _ = self._call_dlm_logits(full_d, prefer_mode=self._dlm_fwd_mode)
            nfe += 1
            aligned = self._align_logits(raw_d)
            p_len = prefix_d.shape[1]
            logits_mid = aligned[:, p_len : p_len + mid_len, :].float().clone()
            logits_mid[:, :, self.mask_id] = -1e9
            for sid in self.stop_ids:
                if sid < logits_mid.shape[-1]:
                    logits_mid[:, :, sid] = -1e9
            logp_diff = F.log_softmax(logits_mid / max(self.temperature, 1e-4), dim=-1)

            if use_poe:
                f_idx = 0
                while f_idx < mid_len and int(canvas[0, f_idx].item()) != self.mask_id:
                    f_idx += 1
                if f_idx < mid_len:
                    if f_idx > 0:
                        if self.fast_identity_vocab and int(canvas[0, :f_idx].max().item()) < len(self.tok_a):
                            f_toks = canvas[0, :f_idx].unsqueeze(0)
                        else:
                            f_str = self.tok_d.decode(canvas[0, :f_idx], skip_special_tokens=True)
                            f_ids = self.tok_a.encode(f_str, add_special_tokens=False)
                            f_toks = torch.tensor([f_ids], dtype=torch.long, device=self.device) if f_ids else torch.empty((1, 0), dtype=torch.long, device=self.device)
                        a_inp = torch.cat([a_prefix, f_toks], dim=1)
                    else:
                        a_inp = a_prefix

                    with torch.no_grad():
                        a_logits = self.ar(a_inp, attention_mask=torch.ones_like(a_inp)).logits[0, -1].float()
                    nfe += 1
                    a_lp = F.log_softmax(a_logits / max(self.temperature, 1e-4), dim=-1).clone()
                    for sid in self.stop_ids:
                        if sid < a_lp.shape[-1]:
                            a_lp[sid] = -1e9
                    if self.mask_id < a_lp.shape[-1]:
                        a_lp[self.mask_id] = -1e9
                    a_lp = F.log_softmax(a_lp, dim=-1)

                    if self.fast_identity_vocab:
                        vmin = min(logp_diff.shape[-1], a_lp.shape[-1])
                        fused = (1.0 - self.beta_poe) * logp_diff[0, f_idx, :vmin] + self.beta_poe * a_lp[:vmin]
                        logp_diff[0, f_idx, :vmin] = F.log_softmax(fused, dim=-1)
                    else:
                        a_vals = a_lp[self.a_shared_idx]
                        fused_shared = (1.0 - self.beta_poe) * logp_diff[0, f_idx, self.d_shared_idx] + self.beta_poe * a_vals
                        logp_diff[0, f_idx, self.d_shared_idx] = fused_shared
                        logp_diff[0, f_idx] = F.log_softmax(logp_diff[0, f_idx], dim=-1)

            probs_mid = torch.exp(logp_diff)
            neg_ent = (probs_mid * logp_diff).sum(dim=-1)
            mask_pos = canvas[0].eq(self.mask_id)
            n_pick = avail if s == steps - 1 else max(1, int(avail * max(0.0, 1.0 - t_next / max(t_cur, 1e-6))))
            scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
            pick = torch.topk(scores, k=min(avail, n_pick)).indices
            sampled = torch.multinomial(probs_mid[0, pick], num_samples=1, generator=gen).squeeze(-1)
            canvas[0, pick] = sampled

        mid_text = self.tok_d.decode(canvas[0], skip_special_tokens=True).strip()
        full_text = f"{task['start_anchor'].strip()} {mid_text} {task['end_anchor'].strip()}"
        return full_text, nfe


class MockExp5Engine:
    """Deterministic pure-Python simulator for Exp 5 CPU testing."""

    def __init__(self, seed: int = 1505):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def run_mock_part5a(self, n_corpus: int, n_swaps: int, smoke_test: bool) -> Dict[str, Any]:
        layers_n = 32
        layer_rows = []
        for l in range(layers_n):
            frac = l / max(1, layers_n - 1)
            max_n_a = round(14.0 + 90.0 * frac, 2)
            max_n_d = round(16.0 + 480.0 * (frac ** 1.3), 2)
            raw_cka = round(max(0.06, 0.72 - 0.60 * min(1.0, frac * 2.5)), 4)
            unit_cka = round(0.75 + 0.16 * math.sin(frac * math.pi * 0.8), 4)
            proc_cos_0 = round(0.84 + 0.10 * math.sin(frac * math.pi * 0.75), 4)
            layer_rows.append({
                "layer": l,
                "max_norm_ar": max_n_a,
                "max_norm_dlm": max_n_d,
                "raw_cos_t0": round(0.02 + 0.03 * frac, 4),
                "procrustes_cos_t0": proc_cos_0,
                "raw_cka_t0": raw_cka,
                "unit_cka_t0": unit_cka,
                "rel_mse_t0": round(max(0.05, 1.0 - proc_cos_0), 4),
                "procrustes_cos_t4": round(proc_cos_0 - 0.07, 4),
            })

        swap_layers = [12, 24] if smoke_test else [12, 16, 20, 24, 26, 28]
        probes = generate_keyswap_probes(n=2 if smoke_test else n_swaps)
        swap_rows = []
        for l in swap_layers:
            for mt in ("procrustes", "identity", "random_ortho"):
                p_fl = 0.25 if (mt == "procrustes" and l in (20, 24)) else (0.05 if mt == "identity" else 0.0)
                fl = sum(1 for pr in probes if self._rng("p5a", l, mt, pr["id"]).random() < p_fl)
                swap_rows.append({
                    "layer": l,
                    "alpha": 1.0,
                    "map_type": mt,
                    "flip_rate_all": round(fl / len(probes), 4),
                    "flip_rate_cond": round(fl / len(probes), 4),
                    "cond_denom": len(probes),
                    "retain_old_rate": round(1.0 - fl / len(probes), 4),
                    "coherence_rate": 1.0,
                })
        return {
            "n_corpus_pairs_aligned_toks": layers_n,
            "layer_alignment": layer_rows,
            "base_dlm_old_rate": 0.90,
            "base_ar_new_rate": 0.95,
            "keyswap_sweep": swap_rows,
            "elapsed_sec": 0.01,
        }

    def eval_cand(self, arm: str, task: Dict[str, Any], cand_idx: int, n_bon: int) -> Dict[str, Any]:
        r = self._rng("exp5", arm, task["id"], cand_idx)
        prof = {
            "llama3_ar_clamped_t07": (0.68, 0.86, 0.84, 0.56, 2.8, 28.0, 0.7),
            "llama3_ar_clamped_bon": (0.76, 0.88, 0.86, 0.48, 2.5, 28.0 * (n_bon / 4.0), 2.1),
            "llada_dlm": (1.00, 0.42, 1.00, 0.82, 3.7, 32.0, 1.9),
            "llada_frontier_poe": (1.00, 0.74, 1.00, 0.84, 3.1, 62.0, 3.0),
        }[arm]
        pa, pr, pl, spread, nll, nfe, wsec = prof
        anchor_ok = r.random() < pa
        reas_ok = r.random() < pr
        len_ok = r.random() < pl
        valid = anchor_ok and reas_ok and len_ok
        vec = [r.gauss(0.0, 1.0) for _ in range(8)]
        anc = [1.0 if i == (hash(task["id"]) % 8) else 0.0 for i in range(8)]
        emb = [(1.0 - spread) * anc[i] + spread * vec[i] for i in range(8)]
        norm = math.sqrt(sum(v * v for v in emb)) or 1.0
        return {
            "valid": valid,
            "anchor_ok": anchor_ok,
            "reasoning_ok": reas_ok,
            "len_ok": len_ok,
            "seam_nll": round(max(0.5, nll + r.uniform(-0.25, 0.25)), 4),
            "nfe": float(nfe),
            "wall_sec": round(wsec, 4),
            "embedding": [round(v / norm, 5) for v in emb],
            "sample_text": f"{task['start_anchor']} mock {task['req_step1']} {task['req_step2']} {task['end_anchor']}",
        }


def aggregate_exp5(rows: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    out_arms: Dict[str, Any] = {}
    per_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS_EXP5:
        sub = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["task_id"])
        if not sub:
            continue
        per_arm[arm] = sub
        n = len(sub)
        p1_vals = [float(r["pass_at_1"]) for r in sub]
        pk_vals = [1.0 if r["pass_at_k"] else 0.0 for r in sub]
        vv = sum(float(r["vendi_valid"]) for r in sub) / n
        pk = sum(pk_vals) / n
        fam: Dict[str, Any] = {}
        for fm in ("arithmetic_bridge", "factual_anchored_bridge"):
            fs = [r for r in sub if r["family"] == fm]
            if fs:
                fam[fm] = {
                    "n": len(fs),
                    "pass_at_1": round(sum(float(r["pass_at_1"]) for r in fs) / len(fs), 4),
                    "pass_at_k": round(sum(1.0 if r["pass_at_k"] else 0.0 for r in fs) / len(fs), 4),
                    "anchor_rate": round(sum(float(r["anchor_rate"]) for r in fs) / len(fs), 4),
                    "reasoning_rate": round(sum(float(r["reasoning_rate"]) for r in fs) / len(fs), 4),
                }
        out_arms[arm] = {
            "num_tasks": n,
            "pass_at_1": round(sum(p1_vals) / n, 4),
            "pass_at_1_ci95": paired_bootstrap_ci(p1_vals, n_boot=2000, seed=seed),
            "pass_at_k": round(pk, 4),
            "pass_at_k_ci95": paired_bootstrap_ci(pk_vals, n_boot=2000, seed=seed + 1),
            "anchor_rate": round(sum(float(r["anchor_rate"]) for r in sub) / n, 4),
            "reasoning_rate": round(sum(float(r["reasoning_rate"]) for r in sub) / n, 4),
            "len_rate": round(sum(float(r["len_rate"]) for r in sub) / n, 4),
            "vendi_valid": round(vv, 4),
            "valid_x_diversity": round(pk * vv, 4),
            "mean_seam_nll": round(sum(float(r["mean_seam_nll"]) for r in sub) / n, 4),
            "mean_nfe": round(sum(float(r["mean_nfe"]) for r in sub) / n, 2),
            "mean_wall_sec": round(sum(float(r["mean_wall_sec"]) for r in sub) / n, 4),
            "by_family": fam,
        }

    stats_cmp: Dict[str, Any] = {}
    ref = "llada_frontier_poe"
    if ref in per_arm:
        ref_map = {r["task_id"]: r for r in per_arm[ref]}
        for opp in ("llama3_ar_clamped_t07", "llama3_ar_clamped_bon", "llada_dlm"):
            if opp not in per_arm:
                continue
            opp_map = {r["task_id"]: r for r in per_arm[opp]}
            common = sorted(set(ref_map) & set(opp_map))
            if not common:
                continue
            ref_pk = [bool(ref_map[t]["pass_at_k"]) for t in common]
            opp_pk = [bool(opp_map[t]["pass_at_k"]) for t in common]
            ref_p1 = [float(ref_map[t]["pass_at_1"]) for t in common]
            opp_p1 = [float(opp_map[t]["pass_at_1"]) for t in common]
            stats_cmp[f"{ref}_vs_{opp}"] = {
                "n_paired": len(common),
                "pass_at_k_mcnemar": mcnemar_test(ref_pk, opp_pk),
                "pass_at_k_diff_boot": paired_bootstrap_ci([1.0 if x else 0.0 for x in ref_pk], [1.0 if x else 0.0 for x in opp_pk], n_boot=2000, seed=seed),
                "pass_at_1_diff_boot": paired_bootstrap_ci(ref_p1, opp_p1, n_boot=2000, seed=seed + 2),
            }
    return {"arms": out_arms, "paired_comparisons": stats_cmp}


def _load_done(jsonl_path: str) -> Tuple[List[Dict[str, Any]], set]:
    rows, done = [], set()
    if not os.path.exists(jsonl_path):
        return rows, done
    with open(jsonl_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rec = json.loads(line)
                rows.append(rec)
                done.add((rec["task_id"], rec["arm"]))
    return rows, done


def run_exp5(
    out_dir: str,
    ar_model_id: str = "NousResearch/Meta-Llama-3-8B-Instruct",
    dlm_model_id: str = "GSAI-ML/LLaDA-8B-Instruct",
    n_corpus: int = 120,
    n_swaps: int = 20,
    n_tasks: int = 40,
    k: int = 4,
    n_bon: int = 12,
    steps: int = 32,
    mid_len: int = 24,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_tasks = min(n_tasks, 2)
        k = min(k, 2)
        n_bon = min(n_bon, 4)
        steps = min(steps, 12)

    engine = None if mock else Exp5LLaDAEngine(ar_model_id=ar_model_id, dlm_model_id=dlm_model_id)
    mock_eng = MockExp5Engine(seed=seed + 41) if mock else None

    part5a_path = os.path.join(out_dir, "exp5_part5a_summary.json")
    if os.path.exists(part5a_path) and not smoke_test:
        with open(part5a_path, "r", encoding="utf-8") as fh:
            part5a = json.load(fh)
    else:
        if mock:
            part5a = mock_eng.run_mock_part5a(n_corpus=n_corpus, n_swaps=n_swaps, smoke_test=smoke_test)
            preflight = {
                "ar_model_id": ar_model_id,
                "dlm_model_id": dlm_model_id,
                "n_layers_ar": 32,
                "n_layers_dlm": 32,
                "mask_id": 126336,
                "llada_logit_shift": 0,
                "probe_pred_shift0": "Paris",
                "encode_match_rate": 1.0,
                "vocab_identical_id_ratio": 1.0,
                "fast_identity_vocab": True,
                "mock": True,
            }
        else:
            part5a = engine.run_part5a_geometry_and_keyswap(
                out_dir=out_dir, n_corpus=n_corpus, n_swaps=n_swaps, seed=seed, smoke_test=smoke_test
            )
            preflight = engine.preflight
        part5a["preflight"] = preflight
        with open(part5a_path, "w", encoding="utf-8") as fh:
            json.dump(part5a, fh, indent=2)

    preflight = part5a.get("preflight", {} if mock else engine.preflight)
    tasks = generate_reasoning_bridge_benchmark(n=n_tasks, seed=seed)
    jsonl_path = os.path.join(out_dir, "exp5_records.jsonl")
    rows, done = _load_done(jsonl_path)
    t_wall = time.time()

    for idx, task in enumerate(tasks):
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            for arm in ARMS_EXP5:
                if (task["id"], arm) in done:
                    continue
                cands: List[Dict[str, Any]] = []
                if mock:
                    for c_idx in range(k):
                        cands.append(mock_eng.eval_cand(arm, task, c_idx, n_bon))
                elif arm in ("llama3_ar_clamped_t07", "llama3_ar_clamped_bon"):
                    n_draw = n_bon if arm == "llama3_ar_clamped_bon" else k
                    raw_cands = []
                    t0 = time.time()
                    for c_idx in range(n_draw):
                        txt, ar_steps = engine.run_llama3_clamped(task, seed=task["seed"] + c_idx * 19, temp=0.7)
                        nll = engine.compute_seq_nll(txt)
                        raw_cands.append({"txt": txt, "nll": nll, "nfe": float(ar_steps)})
                    el = time.time() - t0
                    if arm == "llama3_ar_clamped_bon":
                        raw_cands.sort(key=lambda x: x["nll"])
                    chosen = raw_cands[:k]
                    amort_nfe = sum(c["nfe"] for c in raw_cands) / max(1, k)
                    w_per = el / max(1, k)
                    for ch in chosen:
                        ver = verify_reasoning_bridge(ch["txt"], task)
                        emb = engine.get_text_embedding(ch["txt"])
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "anchor_ok": bool(ver["anchor_ok"]),
                            "reasoning_ok": bool(ver["reasoning_ok"]),
                            "len_ok": bool(ver["len_ok"]),
                            "seam_nll": ch["nll"],
                            "nfe": amort_nfe,
                            "wall_sec": w_per,
                            "embedding": emb,
                            "sample_text": ch["txt"][:200],
                        })
                else:
                    use_poe = arm == "llada_frontier_poe"
                    for c_idx in range(k):
                        t0 = time.time()
                        txt, nfe = engine.run_llada_reasoning(
                            task, use_poe=use_poe, seed=task["seed"] + c_idx * 19, steps=steps, mid_len=mid_len
                        )
                        w_c = time.time() - t0
                        ver = verify_reasoning_bridge(txt, task)
                        nll = engine.compute_seq_nll(txt)
                        emb = engine.get_text_embedding(txt)
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "anchor_ok": bool(ver["anchor_ok"]),
                            "reasoning_ok": bool(ver["reasoning_ok"]),
                            "len_ok": bool(ver["len_ok"]),
                            "seam_nll": nll,
                            "nfe": float(nfe),
                            "wall_sec": w_c,
                            "embedding": emb,
                            "sample_text": txt[:200],
                        })

                val_embs = [c["embedding"] for c in cands if c["valid"]]
                rec = {
                    "task_id": task["id"],
                    "family": task["family"],
                    "arm": arm,
                    "k": k,
                    "pass_at_1": round(sum(1.0 if c["valid"] else 0.0 for c in cands) / max(1, k), 4),
                    "pass_at_k": any(bool(c["valid"]) for c in cands),
                    "anchor_rate": round(sum(1.0 if c["anchor_ok"] else 0.0 for c in cands) / max(1, k), 4),
                    "reasoning_rate": round(sum(1.0 if c["reasoning_ok"] else 0.0 for c in cands) / max(1, k), 4),
                    "len_rate": round(sum(1.0 if c["len_ok"] else 0.0 for c in cands) / max(1, k), 4),
                    "vendi_valid": compute_vendi_score(val_embs) if len(val_embs) >= 2 else (1.0 if len(val_embs) == 1 else 0.0),
                    "mean_seam_nll": round(sum(float(c["seam_nll"]) for c in cands) / max(1, k), 4),
                    "mean_nfe": round(sum(float(c["nfe"]) for c in cands) / max(1, k), 2),
                    "mean_wall_sec": round(sum(float(c["wall_sec"]) for c in cands) / max(1, k), 4),
                    "sample_text": cands[0]["sample_text"] if cands else "",
                }
                fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((task["id"], arm))
            fh.flush()
        print(f"[Exp5 Part 5B] Task {idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time() - t_wall:.1f}s")

    agg = aggregate_exp5(rows, seed=seed)
    summary = {
        "num_tasks": len(tasks),
        "k": k,
        "n_bon": n_bon,
        "steps": steps,
        "mid_len": mid_len,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        "preflight": preflight,
        "part5a": part5a,
        **agg,
    }
    with open(os.path.join(out_dir, "exp5_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 5: LLaDA-8B + Llama-3-8B Generalization")
    parser.add_argument("--out-dir", type=str, default="results_levelup")
    parser.add_argument("--ar-model", type=str, default="NousResearch/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--dlm-model", type=str, default="GSAI-ML/LLaDA-8B-Instruct")
    parser.add_argument("--n-corpus", type=int, default=120)
    parser.add_argument("--n-swaps", type=int, default=20)
    parser.add_argument("--n-tasks", type=int, default=40)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-bon", type=int, default=12)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--mid-len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summ = run_exp5(
        out_dir=args.out_dir,
        ar_model_id=args.ar_model,
        dlm_model_id=args.dlm_model,
        n_corpus=args.n_corpus,
        n_swaps=args.n_swaps,
        n_tasks=args.n_tasks,
        k=args.k,
        n_bon=args.n_bon,
        steps=args.steps,
        mid_len=args.mid_len,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
