"""Experiment 3: Deep Identity Key-Swap (L20..L26) & Reasoning-Anchored Tandem Benchmark.

Tests whether fixing the two defects diagnosed in Exp 1 & Exp 2 -- using zero-rotation
(`R = I`) norm-preserving residual injection at the deep causal peak (`L22`, discovered to flip
31.6% of factual probes vs. 0% at L10 Procrustes) AND testing on bidirectional tasks that
genuinely require BOTH exact reasoning/facts AND strict backward anchors -- enables the
AR + DLM tandem to beat BOTH standalone baselines.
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

from exp1_platos_key import _check_word_match, _extract_layer_activations, get_transformer_layers
from tasks import (
    compute_vendi_score,
    generate_keyswap_probes,
    generate_reasoning_bridge_benchmark,
    verify_reasoning_bridge,
)


def _build_qwen_reasoning_prompt(task: Dict[str, Any]) -> str:
    return (
        f"Write a concise passage of strictly {task['word_min']} to {task['word_max']} words.\n"
        f"- Must START verbatim with: \"{task['start_anchor']}\"\n"
        f"- Must END verbatim with: \"{task['end_anchor']}\"\n"
        f"- In the middle, include the exact answers in order: {task['clue_text']}.\n"
        "Output ONLY the passage."
    )


def _build_dream_reasoning_instr(task: Dict[str, Any]) -> str:
    return (
        "Complete the concise narrative passage connecting the opening text smoothly into the closing text. "
        f"In the middle, state the exact answers cleanly in order: {task['clue_text']}."
    )


class Exp3TandemEngine:
    """Qwen2.5-7B-Instruct + Dream-7B deep-layer identity tandem engine."""

    def __init__(
        self,
        device: str = "cuda",
        temperature: float = 0.5,
        alpha_id: float = 0.45,
        beta_poe: float = 0.50,
    ):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.temperature = temperature
        self.alpha_id = alpha_id
        self.beta_poe = beta_poe

        qwen_id = "Qwen/Qwen2.5-7B-Instruct"
        dream_id = "Dream-org/Dream-v0-Instruct-7B"
        self.tok_q = AutoTokenizer.from_pretrained(qwen_id)
        self.qwen = AutoModelForCausalLM.from_pretrained(qwen_id, torch_dtype=torch.bfloat16).to(device).eval()

        self.tok_d = AutoTokenizer.from_pretrained(dream_id, trust_remote_code=True)
        self.dream = AutoModel.from_pretrained(dream_id, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
        self.mask_id = int(
            getattr(self.dream.generation_config, "mask_token_id", None)
            or getattr(self.tok_d, "mask_token_id", None)
            or 151666
        )
        self.bos_id = 151643
        self.stop_ids = [151643, 151645]
        if self.tok_d.eos_token_id is not None and self.tok_d.eos_token_id not in self.stop_ids:
            self.stop_ids.append(int(self.tok_d.eos_token_id))

    def get_text_embedding(self, text: str) -> List[float]:
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode(text or "empty", add_special_tokens=False) or [self.bos_id]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        hs = _extract_layer_activations(self.qwen, inp, is_dream=False)
        emb = F.normalize(hs[-1][0].float().mean(dim=0), dim=-1)
        return emb.cpu().tolist()

    def compute_seq_nll(self, full_text: str) -> float:
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode(full_text.strip() or "empty", add_special_tokens=False)
        if len(ids) < 2:
            return 10.0
        inp = torch.tensor([[self.bos_id] + ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, :-1].float()
            loss = F.cross_entropy(logits, inp[0, 1:])
        return round(float(loss.item()), 4)

    def _dream_complete_factual(
        self,
        prompt_text: str,
        hook_vecs_by_layer: Optional[Dict[int, Any]] = None,
        alpha: float = 0.0,
    ) -> str:
        import torch
        import torch.nn.functional as F

        p_ids = [self.bos_id] + self.tok_d.encode(prompt_text, add_special_tokens=False)
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        cur = torch.full((1, 4), self.mask_id, dtype=torch.long, device=self.device)
        inject_pos = len(p_ids) - 1

        handles = []
        if hook_vecs_by_layer and alpha > 0.0:
            layers = get_transformer_layers(self.dream)

            def _make_hook(vec_l: Any):
                v_dir = F.normalize(vec_l.to(device=self.device, dtype=torch.float32), dim=-1)

                def _fn(_mod, _inp, out):
                    is_t = isinstance(out, tuple)
                    hs = out[0] if is_t else out
                    hs_m = hs.clone()
                    h_cur = hs_m[:, inject_pos, :].float()
                    h_norm = h_cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    h_new = F.normalize((1.0 - alpha) * F.normalize(h_cur, dim=-1) + alpha * v_dir, dim=-1) * h_norm
                    hs_m[:, inject_pos, :] = h_new.to(hs_m.dtype)
                    return (hs_m,) + out[1:] if is_t else hs_m

                return _fn

            for l_idx, v_l in hook_vecs_by_layer.items():
                handles.append(layers[l_idx].register_forward_hook(_make_hook(v_l)))

        try:
            for s in range(8):
                avail = int(cur.eq(self.mask_id).sum().item())
                if avail == 0:
                    break
                full = torch.cat([prompt_t, cur], dim=1)
                with torch.no_grad():
                    raw = self.dream(full, attention_mask="full").logits
                shifted = torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
                logits_gen = shifted[:, prompt_t.shape[1] :, :].float().clone()
                logits_gen[:, :, self.mask_id] = -1e9
                for sid in self.stop_ids:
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

    def run_deep_keyswap_sweep(self, out_dir: str, n_swaps: int = 20, seed: int = 42, smoke_test: bool = False) -> Dict[str, Any]:
        import torch
        import torch.nn.functional as F

        probes = generate_keyswap_probes(n=2 if smoke_test else n_swaps)
        t_wall = time.time()

        base_results: Dict[str, Dict[str, Any]] = {}
        qwen_vecs: Dict[str, List[Any]] = {}
        d_ok, q_ok = 0, 0
        for pr in probes:
            d_out = self._dream_complete_factual(pr["dst_prompt"])
            ok_old = _check_word_match(d_out, pr["old_ans"])
            d_ok += int(ok_old)
            s_ids = torch.tensor([[self.bos_id] + self.tok_q.encode(pr["src_prompt"], add_special_tokens=False)], dtype=torch.long, device=self.device)
            with torch.no_grad():
                q_gen = self.qwen.generate(s_ids, attention_mask=torch.ones_like(s_ids), max_new_tokens=4, do_sample=False, pad_token_id=self.tok_q.eos_token_id)
            q_ans = self.tok_q.decode(q_gen[0, s_ids.shape[1] :], skip_special_tokens=True).strip()
            ok_new = _check_word_match(q_ans, pr["new_ans"])
            q_ok += int(ok_new)
            hs = _extract_layer_activations(self.qwen, s_ids, is_dream=False)
            qwen_vecs[pr["id"]] = [h[0, -1].detach() for h in hs]
            base_results[pr["id"]] = {"dst_out": d_out, "dst_old_ok": ok_old, "qwen_new_ok": ok_new}

        sweep_specs: List[Tuple[str, List[int]]] = (
            [("22", [22]), ("22-25", [22, 23, 24, 25])]
            if smoke_test
            else [(str(l), [l]) for l in range(20, 27)] + [("21-24", [21, 22, 23, 24]), ("22-25", [22, 23, 24, 25])]
        )
        alphas = [1.0] if smoke_test else [0.8, 1.0]

        rand_ortho: Dict[int, Any] = {}
        g_cpu = torch.Generator(device="cpu").manual_seed(seed + 333)
        d_dim = qwen_vecs[probes[0]["id"]][20].shape[0]
        for l in range(20, 27):
            qr, _ = torch.linalg.qr(torch.randn((d_dim, d_dim), generator=g_cpu))
            rand_ortho[l] = qr.to(device=self.device, dtype=torch.float32)

        sweep_rows: List[Dict[str, Any]] = []
        with open(os.path.join(out_dir, "exp3_deep_keyswap_records.jsonl"), "w", encoding="utf-8") as fh:
            for spec_name, layer_list in sweep_specs:
                for alpha in alphas:
                    for mtype in ("identity", "random_ortho"):
                        fl_all, fl_cond, cond_den, ret, coh = 0, 0, 0, 0, 0
                        for pr in probes:
                            vecs = {}
                            for l in layer_list:
                                vu = F.normalize(qwen_vecs[pr["id"]][l].float(), dim=-1)
                                vecs[l] = vu if mtype == "identity" else (vu @ rand_ortho[l])
                            out_txt = self._dream_complete_factual(pr["dst_prompt"], hook_vecs_by_layer=vecs, alpha=alpha)
                            has_n = _check_word_match(out_txt, pr["new_ans"])
                            has_o = _check_word_match(out_txt, pr["old_ans"])
                            fl = has_n and (not has_o)
                            is_c = bool(re.search(r"[A-Za-z]{2,}", out_txt))
                            fl_all += int(fl)
                            ret += int(has_o and not has_n)
                            coh += int(is_c)
                            elig = base_results[pr["id"]]["dst_old_ok"] and base_results[pr["id"]]["qwen_new_ok"]
                            if elig:
                                cond_den += 1
                                fl_cond += int(fl)
                            fh.write(json.dumps({
                                "probe_id": pr["id"], "layer_spec": spec_name, "alpha": alpha, "map_type": mtype,
                                "base_dst_out": base_results[pr["id"]]["dst_out"], "swapped_out": out_txt,
                                "flipped": fl, "retained_old": has_o and not has_n, "coherent": is_c,
                            }) + "\n")
                        sweep_rows.append({
                            "layer_spec": spec_name,
                            "layers": layer_list,
                            "alpha": alpha,
                            "map_type": mtype,
                            "flip_rate_all": round(fl_all / len(probes), 4),
                            "flip_rate_cond": round(fl_cond / max(1, cond_den), 4),
                            "cond_denom": cond_den,
                            "retain_old_rate": round(ret / len(probes), 4),
                            "coherence_rate": round(coh / len(probes), 4),
                        })

        id_cands = [r for r in sweep_rows if r["map_type"] == "identity" and r["coherence_rate"] >= 0.90]
        if id_cands:
            best = max(id_cands, key=lambda r: (r["flip_rate_cond"], r["coherence_rate"], 1 if len(r["layers"]) == 1 else 0))
            peak_spec, peak_layers = best["layer_spec"], best["layers"]
        else:
            peak_spec, peak_layers = "22", [22]

        summary = {
            "n_swaps": len(probes),
            "base_dream_old_rate": round(d_ok / len(probes), 4),
            "base_qwen_new_rate": round(q_ok / len(probes), 4),
            "peak_spec": peak_spec,
            "peak_layers": peak_layers,
            "keyswap_sweep": sweep_rows,
            "elapsed_sec": round(time.time() - t_wall, 2),
            "mock": False,
        }
        with open(os.path.join(out_dir, "exp3_deep_keyswap_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        return summary

    def run_qwen_ar(self, task: Dict[str, Any], seed: int, temp: float = 0.2) -> str:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        ids = self.tok_q.apply_chat_template(
            [{"role": "user", "content": _build_qwen_reasoning_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        with torch.no_grad():
            out = self.qwen.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=64,
                do_sample=True,
                temperature=temp,
                top_p=0.92,
                pad_token_id=self.tok_q.eos_token_id,
            )
        return self.tok_q.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()

    def _query_qwen_frontier(
        self,
        q_prefix_ids: Any,
        frontier_tokens: List[int],
        target_layers: Sequence[int],
        need_hidden: bool,
        need_logits: bool,
    ) -> Tuple[Dict[int, Any], Optional[Any]]:
        import torch
        import torch.nn.functional as F

        inp = torch.cat([q_prefix_ids, torch.tensor([frontier_tokens], dtype=torch.long, device=self.device)], dim=1) if frontier_tokens else q_prefix_ids
        vecs: Dict[int, Any] = {}
        logp_next = None

        if need_hidden:
            layers = get_transformer_layers(self.qwen)
            handles = []

            def _make_cap(li: int):
                def _fn(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    vecs[li] = F.normalize(hs[0, -1].detach().float(), dim=-1)
                return _fn

            for li in target_layers:
                handles.append(layers[li].register_forward_hook(_make_cap(li)))
            try:
                with torch.no_grad():
                    logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, -1].float()
            finally:
                for h in handles:
                    h.remove()
            if need_logits:
                logp_next = F.log_softmax(logits / max(self.temperature, 1e-4), dim=-1)
        elif need_logits:
            with torch.no_grad():
                logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, -1].float()
            logp_next = F.log_softmax(logits / max(self.temperature, 1e-4), dim=-1)

        return vecs, logp_next

    def run_dream_reasoning(
        self,
        task: Dict[str, Any],
        mode: str,
        peak_layers: Sequence[int],
        seed: int,
        steps: int = 32,
        mid_len: int = 24,
    ) -> str:
        import torch
        import torch.nn.functional as F

        use_id = mode in ("tandem_lpeak_identity", "tandem_lpeak_hybrid")
        use_poe = mode in ("tandem_frontier_poe", "tandem_lpeak_hybrid")
        alpha = self.alpha_id if mode == "tandem_lpeak_identity" else 0.35

        dream_hdr = self.tok_d.apply_chat_template(
            [{"role": "user", "content": _build_dream_reasoning_instr(task)}],
            add_generation_prompt=True, tokenize=True, return_tensors="pt",
        ).to(self.device)
        lead_ids_d = self.tok_d.encode(task["start_anchor"].strip() + " ", add_special_tokens=False)
        tail_ids_d = self.tok_d.encode(" " + task["end_anchor"].strip(), add_special_tokens=False)
        prefix_d = torch.cat([dream_hdr, torch.tensor([lead_ids_d], dtype=torch.long, device=self.device)], dim=1)
        tail_d = torch.tensor([tail_ids_d], dtype=torch.long, device=self.device)

        q_hdr = self.tok_q.apply_chat_template(
            [{"role": "user", "content": _build_qwen_reasoning_prompt(task)}],
            add_generation_prompt=True, tokenize=True, return_tensors="pt",
        ).to(self.device)
        lead_ids_q = self.tok_q.encode(task["start_anchor"].strip() + " ", add_special_tokens=False)
        q_prefix = torch.cat([q_hdr, torch.tensor([lead_ids_q], dtype=torch.long, device=self.device)], dim=1)

        canvas = torch.full((1, mid_len), self.mask_id, dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        layers_d = get_transformer_layers(self.dream)

        for s in range(steps):
            avail = int(canvas.eq(self.mask_id).sum().item())
            if avail == 0:
                break
            t_cur = float(timesteps[s].item())
            t_next = float(timesteps[s + 1].item())

            f_idx = 0
            while f_idx < mid_len and int(canvas[0, f_idx].item()) != self.mask_id:
                f_idx += 1

            vecs: Dict[int, Any] = {}
            q_lp = None
            need_res = use_id and (f_idx < mid_len)
            need_poe = use_poe and (f_idx < mid_len)
            if need_res or need_poe:
                f_toks = canvas[0, :f_idx].tolist() if f_idx > 0 else []
                vecs, q_lp = self._query_qwen_frontier(
                    q_prefix, f_toks, peak_layers, need_hidden=need_res, need_logits=need_poe
                )

            inject_pos = prefix_d.shape[1] + f_idx - 1
            handles = []
            if need_res and vecs and 0 <= inject_pos < (prefix_d.shape[1] + mid_len):
                def _make_inj(v_l: Any):
                    def _fn(_mod, _inp, out):
                        is_t = isinstance(out, tuple)
                        hs = out[0] if is_t else out
                        hs_m = hs.clone()
                        h_cur = hs_m[:, inject_pos, :].float()
                        h_norm = h_cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                        h_new = F.normalize((1.0 - alpha) * F.normalize(h_cur, dim=-1) + alpha * v_l, dim=-1) * h_norm
                        hs_m[:, inject_pos, :] = h_new.to(hs_m.dtype)
                        return (hs_m,) + out[1:] if is_t else hs_m
                    return _fn

                for li, vl in vecs.items():
                    handles.append(layers_d[li].register_forward_hook(_make_inj(vl)))

            full_d = torch.cat([prefix_d, canvas, tail_d], dim=1)
            try:
                with torch.no_grad():
                    raw = self.dream(full_d, attention_mask="full").logits
            finally:
                for h in handles:
                    h.remove()

            shifted = torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
            p_len = prefix_d.shape[1]
            logits_mid = shifted[:, p_len : p_len + mid_len, :].float().clone()
            logits_mid[:, :, self.mask_id] = -1e9
            for sid in self.stop_ids:
                logits_mid[:, :, sid] = -1e9

            logp_diff = F.log_softmax(logits_mid / max(self.temperature, 1e-4), dim=-1)
            if need_poe and q_lp is not None:
                q_clean = q_lp.clone()
                if self.mask_id < q_clean.shape[-1]:
                    q_clean[self.mask_id] = -1e9
                for sid in self.stop_ids:
                    if sid < q_clean.shape[-1]:
                        q_clean[sid] = -1e9
                q_clean = F.log_softmax(q_clean, dim=-1)
                vmin = min(logp_diff.shape[-1], q_clean.shape[-1])
                fused = (1.0 - self.beta_poe) * logp_diff[0, f_idx, :vmin] + self.beta_poe * q_clean[:vmin]
                logp_diff[0, f_idx, :vmin] = F.log_softmax(fused, dim=-1)

            probs_mid = torch.exp(logp_diff)
            neg_ent = (probs_mid * logp_diff).sum(dim=-1)
            mask_pos = canvas[0].eq(self.mask_id)
            n_pick = avail if s == steps - 1 else max(1, int(avail * max(0.0, 1.0 - t_next / max(t_cur, 1e-6))))
            scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
            pick = torch.topk(scores, k=min(avail, n_pick)).indices
            sampled = torch.multinomial(probs_mid[0, pick], num_samples=1, generator=gen).squeeze(-1)
            canvas[0, pick] = sampled

        mid_text = self.tok_d.decode(canvas[0], skip_special_tokens=True).strip()
        return f"{task['start_anchor'].strip()} {mid_text} {task['end_anchor'].strip()}"


class MockExp3Engine:
    """Deterministic pure-Python simulator for Exp 3 CPU testing."""

    def __init__(self, seed: int = 909):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def run_mock_keyswap(self, out_dir: str, n_swaps: int, smoke_test: bool) -> Dict[str, Any]:
        probes = generate_keyswap_probes(n=2 if smoke_test else n_swaps)
        specs = [("22", [22]), ("22-25", [22, 23, 24, 25])] if smoke_test else [(str(l), [l]) for l in range(20, 27)] + [("21-24", [21, 22, 23, 24]), ("22-25", [22, 23, 24, 25])]
        rows = []
        for sp, ls in specs:
            for alpha in ([1.0] if smoke_test else [0.8, 1.0]):
                for mtype in ("identity", "random_ortho"):
                    p_f = 0.45 if (mtype == "identity" and sp in ("22", "23", "22-25")) else (0.20 if mtype == "identity" else 0.0)
                    fl = sum(1 for pr in probes if self._rng("swap", sp, alpha, mtype, pr["id"]).random() < p_f)
                    rows.append({
                        "layer_spec": sp, "layers": ls, "alpha": alpha, "map_type": mtype,
                        "flip_rate_all": round(fl / len(probes), 4),
                        "flip_rate_cond": round(fl / len(probes), 4),
                        "cond_denom": len(probes),
                        "retain_old_rate": round(1.0 - fl / len(probes), 4),
                        "coherence_rate": 1.0,
                    })
        summ = {
            "n_swaps": len(probes), "base_dream_old_rate": 1.0, "base_qwen_new_rate": 0.95,
            "peak_spec": "22", "peak_layers": [22], "keyswap_sweep": rows, "elapsed_sec": 0.01, "mock": True,
        }
        with open(os.path.join(out_dir, "exp3_deep_keyswap_summary.json"), "w", encoding="utf-8") as fh:
            json.dump(summ, fh, indent=2)
        return summ

    def eval_cand(self, arm: str, task: Dict[str, Any], cand_idx: int) -> Dict[str, Any]:
        r = self._rng("exp3", arm, task["id"], cand_idx)
        # Simulated profile matching true hypothesis: AR fails anchors/len, Dream fails reasoning, Tandem solves both
        prof = {
            "qwen_ar_t02": (0.45, 0.92, 0.55, 0.35, 3.0),
            "qwen_ar_t07": (0.42, 0.85, 0.65, 0.60, 3.2),
            "dream_dlm": (1.00, 0.30, 0.92, 0.85, 3.8),
            "tandem_lpeak_identity": (1.00, 0.55, 0.92, 0.84, 3.5),
            "tandem_frontier_poe": (1.00, 0.72, 0.92, 0.78, 3.2),
            "tandem_lpeak_hybrid": (1.00, 0.78, 0.92, 0.80, 3.15),
        }[arm]
        pa, pr, pl, spread, nll = prof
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
            "seam_nll": round(max(0.5, nll + r.uniform(-0.3, 0.3)), 4),
            "embedding": [round(v / norm, 5) for v in emb],
            "sample_text": f"{task['start_anchor']} mock {task['req_step1']} {task['req_step2']} {task['end_anchor']}",
        }


def aggregate_exp3(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    arms = [
        "qwen_ar_t02", "qwen_ar_t07", "dream_dlm",
        "tandem_lpeak_identity", "tandem_frontier_poe", "tandem_lpeak_hybrid",
    ]
    out: Dict[str, Any] = {}
    for arm in arms:
        sub = [r for r in rows if r["arm"] == arm]
        if not sub:
            continue
        n = len(sub)
        p1 = sum(float(r["pass_at_1"]) for r in sub) / n
        pk = sum(1.0 if r["pass_at_k"] else 0.0 for r in sub) / n
        vv = sum(float(r["vendi_valid"]) for r in sub) / n
        fam = {}
        for fm in ("arithmetic_bridge", "factual_anchored_bridge"):
            fs = [r for r in sub if r["family"] == fm]
            if fs:
                fam[fm] = {
                    "n": len(fs),
                    "pass_at_1": round(sum(float(r["pass_at_1"]) for r in fs) / len(fs), 4),
                    "pass_at_k": round(sum(1.0 if r["pass_at_k"] else 0.0 for r in fs) / len(fs), 4),
                    "reasoning_rate": round(sum(float(r["reasoning_rate"]) for r in fs) / len(fs), 4),
                    "anchor_rate": round(sum(float(r["anchor_rate"]) for r in fs) / len(fs), 4),
                }
        out[arm] = {
            "num_tasks": n,
            "pass_at_1": round(p1, 4),
            "pass_at_k": round(pk, 4),
            "anchor_rate": round(sum(float(r["anchor_rate"]) for r in sub) / n, 4),
            "reasoning_rate": round(sum(float(r["reasoning_rate"]) for r in sub) / n, 4),
            "len_rate": round(sum(float(r["len_rate"]) for r in sub) / n, 4),
            "vendi_valid": round(vv, 4),
            "valid_x_diversity": round(pk * vv, 4),
            "mean_seam_nll": round(sum(float(r["mean_seam_nll"]) for r in sub) / n, 4),
            "by_family": fam,
        }
    return out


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


def run_exp3(
    out_dir: str,
    n_tasks: int = 40,
    k: int = 4,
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
        steps = min(steps, 16)

    engine = None
    mock_eng = None
    if mock:
        mock_eng = MockExp3Engine(seed=seed + 11)
        swap_summ = mock_eng.run_mock_keyswap(out_dir, n_swaps=20, smoke_test=smoke_test)
    else:
        engine = Exp3TandemEngine()
        swap_summ = engine.run_deep_keyswap_sweep(out_dir, n_swaps=20, seed=seed, smoke_test=smoke_test)

    peak_spec = swap_summ["peak_spec"]
    peak_layers = swap_summ["peak_layers"]
    print(f"[Exp3] Part 3A Peak Identity Locus: L{peak_spec} ({peak_layers})")

    tasks = generate_reasoning_bridge_benchmark(n=n_tasks, seed=seed)
    jsonl_path = os.path.join(out_dir, "exp3_tandem_records.jsonl")
    rows, done = _load_done(jsonl_path)

    arms = [
        "qwen_ar_t02", "qwen_ar_t07", "dream_dlm",
        "tandem_lpeak_identity", "tandem_frontier_poe", "tandem_lpeak_hybrid",
    ]
    t_wall = time.time()
    for idx, task in enumerate(tasks):
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            for arm in arms:
                if (task["id"], arm) in done:
                    continue
                cands = []
                for c_idx in range(k):
                    c_seed = task["seed"] + c_idx * 19
                    if mock:
                        cands.append(mock_eng.eval_cand(arm, task, c_idx))
                    else:
                        if arm == "qwen_ar_t02":
                            txt = engine.run_qwen_ar(task, seed=c_seed, temp=0.2)
                        elif arm == "qwen_ar_t07":
                            txt = engine.run_qwen_ar(task, seed=c_seed, temp=0.7)
                        else:
                            txt = engine.run_dream_reasoning(
                                task, mode=arm, peak_layers=peak_layers, seed=c_seed, steps=steps, mid_len=mid_len
                            )
                        ver = verify_reasoning_bridge(txt, task)
                        nll = engine.compute_seq_nll(txt)
                        emb = engine.get_text_embedding(txt)
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "anchor_ok": bool(ver["anchor_ok"]),
                            "reasoning_ok": bool(ver["reasoning_ok"]),
                            "len_ok": bool(ver["len_ok"]),
                            "seam_nll": nll,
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
                    "sample_text": cands[0]["sample_text"] if cands else "",
                }
                fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((task["id"], arm))
            fh.flush()
        print(f"[Exp3] Task {idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time()-t_wall:.1f}s")

    summary = {
        "num_tasks": len(tasks),
        "k": k,
        "steps": steps,
        "mid_len": mid_len,
        "peak_spec": peak_spec,
        "peak_layers": peak_layers,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        "arms": aggregate_exp3(rows),
    }
    with open(os.path.join(out_dir, "exp3_tandem_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: L22 Identity & Reasoning Tandem")
    parser.add_argument("--out-dir", type=str, default="results_exp3")
    parser.add_argument("--n-tasks", type=int, default=40)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--mid-len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summ = run_exp3(
        out_dir=args.out_dir,
        n_tasks=args.n_tasks,
        k=args.k,
        steps=args.steps,
        mid_len=args.mid_len,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
