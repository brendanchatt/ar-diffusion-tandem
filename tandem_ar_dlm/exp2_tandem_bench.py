"""Experiment 2: Bidirectional & Dual-Anchor Tandem Benchmark (Qwen2.5-7B + Dream-7B).

Compares 6 arms across 40 tasks (k=4, steps=48) measuring Validity x Vendi Diversity & Seam NLL:
  1. qwen_ar_t07       : Standalone Qwen2.5-7B-Instruct (temp=0.7)
  2. qwen_ar_t10       : Standalone Qwen2.5-7B-Instruct (temp=1.0)
  3. dream_dlm         : Standalone Dream-7B on bidirectional canvas
  4. opt1_residual_bridge : Procrustes-mapped Qwen hidden-state injection during Dream's t >= 0.40
  5. opt2_frontier_poe : Causal-Frontier Tempered Product-of-Experts (log-prob fusion at frontier f)
  6. hybrid_1_plus_2   : Option 1 (t >= 0.40) + Option 2 Causal-Frontier PoE combined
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

from exp1_platos_key import _extract_layer_activations, get_transformer_layers
from tasks import compute_vendi_score, generate_tandem_benchmark, tempered_poe_logprobs, verify_tandem_task


def _build_qwen_prompt(task: Dict[str, Any]) -> str:
    if task["family"] == "bidirectional_bridge":
        return (
            "Write a natural middle passage (22 to 45 words) that smoothly bridges the opening sentence "
            "and closing sentence below.\n"
            f"Opening sentence: \"{task['prefix_text']}\"\n"
            f"Closing sentence: \"{task['suffix_text']}\"\n"
            "Strict requirements for your middle passage:\n"
            f"- First mention '{task['ent_a']}', and strictly later mention '{task['ent_b']}'\n"
            f"- Include the descriptive word '{task['mod_a']}'\n"
            "- Do NOT repeat the opening or closing sentences; output ONLY the middle bridge."
        )
    return (
        "Write a single vivid narrative paragraph (24 to 45 words) obeying ALL anchors below.\n"
        f"- Must START verbatim with: \"{task['start_anchor']}\"\n"
        f"- Must END verbatim with: \"{task['end_anchor']}\"\n"
        f"- First mention '{task['ent_a']}', and strictly later mention '{task['ent_b']}'\n"
        f"- Include the word '{task['mod_a']}'\n"
        "Output ONLY the paragraph."
    )


def _build_dream_canvas_instruction(task: Dict[str, Any]) -> str:
    if task["family"] == "bidirectional_bridge":
        return (
            "Continue smoothly after the opening sentence to connect into the closing sentence. "
            f"First mention a {task['mod_a']} {task['ent_a']}, and later mention a {task['ent_b']}."
        )
    return (
        "Complete the vivid narrative paragraph spanning smoothly from the opening anchor to the closing anchor. "
        f"First mention a {task['mod_a']} {task['ent_a']}, and later mention a {task['ent_b']}."
    )


class TandemEngine:
    """Dual-model GPU engine for Qwen2.5-7B-Instruct + Dream-7B + Procrustes Residual Bridge."""

    def __init__(
        self,
        procrustes_path: Optional[str] = None,
        device: str = "cuda",
        temperature: float = 0.7,
        alpha_res: float = 0.25,
        beta_poe: float = 0.40,
    ):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.temperature = temperature
        self.alpha_res = alpha_res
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
        self.stop_ids = [151643, 151645]
        if self.tok_d.eos_token_id is not None and self.tok_d.eos_token_id not in self.stop_ids:
            self.stop_ids.append(int(self.tok_d.eos_token_id))

        self.best_layer = 14
        self.r_mat = None
        self.r_scale = 1.0
        if procrustes_path and os.path.exists(procrustes_path):
            ckpt = torch.load(procrustes_path, map_location="cpu", weights_only=False)
            self.best_layer = int(ckpt.get("best_layer", 14))
            l_data = ckpt["maps"][self.best_layer]
            self.r_mat = l_data["R"].to(device=device, dtype=torch.float32)
            self.r_scale = float(l_data["scale"])
        else:
            # Identity fallback if maps file absent
            d_dim = self.qwen.config.hidden_size
            self.r_mat = torch.eye(d_dim, device=device, dtype=torch.float32)
            self.r_scale = 1.0

    def get_text_embedding(self, text: str) -> List[float]:
        """Mean-pooled last-layer normalized representation from frozen Qwen2.5-7B for Vendi Score."""
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode(text or "empty", add_special_tokens=False)
        if not ids:
            ids = [151643]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        hs = _extract_layer_activations(self.qwen, inp, is_dream=False)
        emb = hs[-1][0].float().mean(dim=0)
        emb = F.normalize(emb, dim=-1)
        return emb.cpu().tolist()

    def compute_seam_nll(self, prefix: str, middle: str, suffix: str) -> float:
        """Measure NLL per token on `suffix` conditioned on `prefix + middle` under frozen Qwen2.5-7B."""
        import torch
        import torch.nn.functional as F

        if not suffix.strip():
            # Dual-anchor: evaluate full sequence fluency under Qwen2.5-7B
            ids = self.tok_q.encode(middle.strip() or "empty", add_special_tokens=False)
            if len(ids) < 2:
                return 10.0
            inp = torch.tensor([[151643] + ids], dtype=torch.long, device=self.device)
            with torch.no_grad():
                logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, :-1].float()
                targets = inp[0, 1:]
                loss = F.cross_entropy(logits, targets)
            return round(float(loss.item()), 4)

        ctx_ids = self.tok_q.encode((prefix.strip() + " " + middle.strip()).strip(), add_special_tokens=False)
        suf_ids = self.tok_q.encode(" " + suffix.strip(), add_special_tokens=False)
        if not suf_ids:
            return 0.0
        full = torch.tensor([ctx_ids + suf_ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.qwen(full, attention_mask=torch.ones_like(full)).logits[0]
            start = max(0, len(ctx_ids) - 1)
            end = start + len(suf_ids)
            sel_logits = logits[start:end].float()
            targets = torch.tensor(suf_ids, dtype=torch.long, device=self.device)
            loss = F.cross_entropy(sel_logits, targets)
        return round(float(loss.item()), 4)

    def run_qwen_ar(self, task: Dict[str, Any], seed: int, temp: float = 0.7) -> Tuple[str, str]:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        msgs = [{"role": "user", "content": _build_qwen_prompt(task)}]
        ids = self.tok_q.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt"
        ).to(self.device)
        attn = torch.ones_like(ids)
        with torch.no_grad():
            out = self.qwen.generate(
                input_ids=ids,
                attention_mask=attn,
                max_new_tokens=64,
                do_sample=True,
                temperature=temp,
                top_p=0.92,
                pad_token_id=self.tok_q.eos_token_id,
            )
        txt = self.tok_q.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
        if task["family"] == "bidirectional_bridge":
            full = f"{task['prefix_text']} {txt} {task['suffix_text']}"
            return txt, full
        return txt, txt

    def _query_qwen_frontier(
        self, prompt_ids_q: Any, frontier_tokens: List[int], need_hidden: bool, need_logits: bool
    ) -> Tuple[Optional[Any], Optional[Any]]:
        """Run Qwen2.5-7B on `[prompt_ids_q, frontier_tokens]` returning mapped hidden state & next-token logprobs."""
        import torch
        import torch.nn.functional as F

        if frontier_tokens:
            f_t = torch.tensor([frontier_tokens], dtype=torch.long, device=self.device)
            inp = torch.cat([prompt_ids_q, f_t], dim=1)
        else:
            inp = prompt_ids_q

        mapped_vec = None
        logp_next = None

        if need_hidden:
            layers = get_transformer_layers(self.qwen)
            cap: List[Optional[Any]] = [None]

            def _cap_hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                cap[0] = hs[0, -1].detach()

            handle = layers[self.best_layer].register_forward_hook(_cap_hook)
            try:
                with torch.no_grad():
                    logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, -1].float()
            finally:
                handle.remove()
            if cap[0] is not None:
                v_u = F.normalize(cap[0].float(), dim=-1)
                mapped_vec = F.normalize(v_u @ self.r_mat, dim=-1).to(dtype=torch.float32)
            if need_logits:
                logp_next = F.log_softmax(logits / max(self.temperature, 1e-4), dim=-1)
        elif need_logits:
            with torch.no_grad():
                logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, -1].float()
            logp_next = F.log_softmax(logits / max(self.temperature, 1e-4), dim=-1)

        return mapped_vec, logp_next

    def run_dream_tandem(
        self,
        task: Dict[str, Any],
        mode: str,
        seed: int,
        steps: int = 36,
        l_mid: int = 36,
    ) -> Tuple[str, str]:
        """Run Dream-7B (`dream_dlm`, `opt1_residual_bridge`, `opt2_frontier_poe`, `hybrid_1_plus_2`)."""
        import torch
        import torch.nn.functional as F

        use_res = mode in ("opt1_residual_bridge", "hybrid_1_plus_2")
        use_poe = mode in ("opt2_frontier_poe", "hybrid_1_plus_2")

        lead_str = task["prefix_text"] if task["family"] == "bidirectional_bridge" else task["start_anchor"]
        tail_str = task["suffix_text"] if task["family"] == "bidirectional_bridge" else task["end_anchor"]
        instr = _build_dream_canvas_instruction(task)

        # Build Dream prompt ending cleanly with space-padded opening context
        dream_hdr = self.tok_d.apply_chat_template(
            [{"role": "user", "content": instr}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_ids_d = self.tok_d.encode(lead_str.strip() + " ", add_special_tokens=False)
        tail_ids_d = self.tok_d.encode(" " + tail_str.strip(), add_special_tokens=False)
        lead_t_d = torch.tensor([lead_ids_d], dtype=torch.long, device=self.device)
        tail_t_d = torch.tensor([tail_ids_d], dtype=torch.long, device=self.device)
        prefix_full_d = torch.cat([dream_hdr, lead_t_d], dim=1)

        # Build matching Qwen causal context aligned right before [MASK]*mid_len
        q_prompt_ids = self.tok_q.apply_chat_template(
            [{"role": "user", "content": _build_qwen_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_ids_q = self.tok_q.encode(lead_str.strip() + " ", add_special_tokens=False)
        q_prefix_ids = torch.cat([q_prompt_ids, torch.tensor([lead_ids_q], dtype=torch.long, device=self.device)], dim=1)

        mid_len = l_mid if task["family"] == "bidirectional_bridge" else 36
        canvas_mid = torch.full((1, mid_len), self.mask_id, dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        layers_d = get_transformer_layers(self.dream)

        for s in range(steps):
            avail = int(canvas_mid.eq(self.mask_id).sum().item())
            if avail == 0:
                break
            t_cur = float(timesteps[s].item())
            t_next = float(timesteps[s + 1].item())

            # Find contiguous unmasked causal frontier index `f` in [0 .. mid_len]
            f_idx = 0
            while f_idx < mid_len and int(canvas_mid[0, f_idx].item()) != self.mask_id:
                f_idx += 1

            mapped_vec = None
            q_logp_frontier = None
            need_res_now = use_res and (t_cur >= 0.40) and (f_idx < mid_len)
            need_poe_now = use_poe and (f_idx < mid_len)

            if need_res_now or need_poe_now:
                frontier_toks = canvas_mid[0, :f_idx].tolist() if f_idx > 0 else []
                mapped_vec, q_logp_frontier = self._query_qwen_frontier(
                    q_prefix_ids, frontier_toks, need_hidden=need_res_now, need_logits=need_poe_now
                )

            # Hook injects AR hidden state right before `f_idx` in Dream's residual stream
            inject_seq_pos = prefix_full_d.shape[1] + f_idx - 1
            handle = None
            if need_res_now and mapped_vec is not None and 0 <= inject_seq_pos < (prefix_full_d.shape[1] + mid_len):
                alpha = self.alpha_res

                def _inject(_mod, _inp, out):
                    is_tup = isinstance(out, tuple)
                    hs = out[0] if is_tup else out
                    hs_mod = hs.clone()
                    h_cur = hs_mod[:, inject_seq_pos, :].float()
                    h_norm = h_cur.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    h_new = F.normalize((1.0 - alpha) * F.normalize(h_cur, dim=-1) + alpha * mapped_vec, dim=-1) * h_norm
                    hs_mod[:, inject_seq_pos, :] = h_new.to(hs_mod.dtype)
                    return (hs_mod,) + out[1:] if is_tup else hs_mod

                handle = layers_d[self.best_layer].register_forward_hook(_inject)

            full_d = torch.cat([prefix_full_d, canvas_mid, tail_t_d], dim=1)
            try:
                with torch.no_grad():
                    raw = self.dream(full_d, attention_mask="full").logits
            finally:
                if handle is not None:
                    handle.remove()

            shifted = torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
            p_len = prefix_full_d.shape[1]
            logits_mid = shifted[:, p_len : p_len + mid_len, :].float().clone()
            logits_mid[:, :, self.mask_id] = -1e9
            for sid in self.stop_ids:
                logits_mid[:, :, sid] = -1e9

            logp_diff = F.log_softmax(logits_mid / max(self.temperature, 1e-4), dim=-1)

            # Option 2: apply Tempered PoE strictly at the contiguous causal frontier position f_idx
            if need_poe_now and q_logp_frontier is not None:
                q_lp = q_logp_frontier.clone()
                if self.mask_id < q_lp.shape[-1]:
                    q_lp[self.mask_id] = -1e9
                for sid in self.stop_ids:
                    if sid < q_lp.shape[-1]:
                        q_lp[sid] = -1e9
                q_lp = F.log_softmax(q_lp, dim=-1)
                v_min = min(logp_diff.shape[-1], q_lp.shape[-1])
                fused = (
                    (1.0 - self.beta_poe) * logp_diff[0, f_idx, :v_min]
                    + self.beta_poe * q_lp[:v_min]
                )
                logp_diff[0, f_idx, :v_min] = F.log_softmax(fused, dim=-1)

            probs_mid = torch.exp(logp_diff)
            neg_ent = (probs_mid * logp_diff).sum(dim=-1)
            mask_pos = canvas_mid[0].eq(self.mask_id)
            n_pick = avail if s == steps - 1 else max(1, int(avail * max(0.0, 1.0 - t_next / max(t_cur, 1e-6))))
            scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
            pick_idx = torch.topk(scores, k=min(avail, n_pick)).indices
            sampled = torch.multinomial(probs_mid[0, pick_idx], num_samples=1, generator=gen).squeeze(-1)
            canvas_mid[0, pick_idx] = sampled

        mid_text = self.tok_d.decode(canvas_mid[0], skip_special_tokens=True).strip()
        full_text = f"{lead_str.strip()} {mid_text} {tail_str.strip()}".strip()
        return mid_text, full_text


class MockTandemEngine:
    """Deterministic pure-Python simulator for testing Experiment 2 locally."""

    def __init__(self, seed: int = 777):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def eval_candidate(self, arm: str, task: Dict[str, Any], cand_idx: int) -> Dict[str, Any]:
        r = self._rng(arm, task["id"], cand_idx)
        cfg = {
            "qwen_ar_t07": (0.42, 0.35, 3.6),
            "qwen_ar_t10": (0.35, 0.65, 3.9),
            "dream_dlm": (0.40, 0.90, 3.4),
            "opt1_residual_bridge": (0.58, 0.85, 2.9),
            "opt2_frontier_poe": (0.68, 0.80, 2.6),
            "hybrid_1_plus_2": (0.74, 0.86, 2.5),
        }[arm]
        p_val, spread, base_nll = cfg
        valid = r.random() < p_val
        base_vec = [r.gauss(0.0, 1.0) for _ in range(8)]
        anchor = [1.0 if i == (hash(task["id"]) % 8) else 0.0 for i in range(8)]
        emb = [(1.0 - spread) * anchor[i] + spread * base_vec[i] for i in range(8)]
        norm = math.sqrt(sum(v * v for v in emb)) or 1.0
        emb = [round(v / norm, 5) for v in emb]
        return {
            "valid": valid,
            "seam_nll": round(max(0.5, base_nll + r.uniform(-0.4, 0.4)), 4),
            "embedding": emb,
            "middle_snippet": f"Mock {arm} {task['mod_a']} {task['ent_a']} then {task['ent_b']}",
        }


def aggregate_exp2(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    arms = [
        "qwen_ar_t07",
        "qwen_ar_t10",
        "dream_dlm",
        "opt1_residual_bridge",
        "opt2_frontier_poe",
        "hybrid_1_plus_2",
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
        va = sum(float(r["vendi_all"]) for r in sub) / n
        nll = sum(float(r["mean_seam_nll"]) for r in sub) / n
        fam_stats = {}
        for fam in ("bidirectional_bridge", "dual_anchor_synthesis"):
            fsub = [r for r in sub if r["family"] == fam]
            if fsub:
                fam_stats[fam] = {
                    "n": len(fsub),
                    "pass_at_1": round(sum(float(r["pass_at_1"]) for r in fsub) / len(fsub), 4),
                    "pass_at_k": round(sum(1.0 if r["pass_at_k"] else 0.0 for r in fsub) / len(fsub), 4),
                    "vendi_valid": round(sum(float(r["vendi_valid"]) for r in fsub) / len(fsub), 4),
                }
        out[arm] = {
            "num_tasks": n,
            "pass_at_1": round(p1, 4),
            "pass_at_k": round(pk, 4),
            "vendi_valid": round(vv, 4),
            "vendi_all": round(va, 4),
            "valid_x_diversity": round(pk * vv, 4),
            "mean_seam_nll": round(nll, 4),
            "by_family": fam_stats,
        }
    return out


def _load_completed(jsonl_path: str) -> Tuple[List[Dict[str, Any]], set]:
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
            done.add((rec["task_id"], rec["arm"]))
    return rows, done


def run_exp2(
    out_dir: str,
    n_tasks: int = 40,
    k: int = 4,
    steps: int = 36,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_tasks = min(n_tasks, 2)
        k = min(k, 2)
        steps = min(steps, 12)

    tasks = generate_tandem_benchmark(n=n_tasks, seed=seed)
    jsonl_path = os.path.join(out_dir, "exp2_tandem_records.jsonl")
    rows, done = _load_completed(jsonl_path)

    engine = None
    mock_eng = None
    if mock:
        mock_eng = MockTandemEngine(seed=seed + 50)
    else:
        proc_path = os.path.join(out_dir, "procrustes_maps.pt")
        engine = TandemEngine(procrustes_path=proc_path if os.path.exists(proc_path) else None)

    arms = [
        "qwen_ar_t07",
        "qwen_ar_t10",
        "dream_dlm",
        "opt1_residual_bridge",
        "opt2_frontier_poe",
        "hybrid_1_plus_2",
    ]
    t_wall = time.time()

    for t_idx, task in enumerate(tasks):
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            for arm in arms:
                if (task["id"], arm) in done:
                    continue
                cands: List[Dict[str, Any]] = []
                for c_idx in range(k):
                    c_seed = task["seed"] + c_idx * 17
                    if mock:
                        cands.append(mock_eng.eval_candidate(arm, task, c_idx))
                    else:
                        if arm == "qwen_ar_t07":
                            mid_t, full_t = engine.run_qwen_ar(task, seed=c_seed, temp=0.7)
                        elif arm == "qwen_ar_t10":
                            mid_t, full_t = engine.run_qwen_ar(task, seed=c_seed, temp=1.0)
                        else:
                            mid_t, full_t = engine.run_dream_tandem(task, mode=arm, seed=c_seed, steps=steps)
                        ver = verify_tandem_task(mid_t, full_t, task)
                        nll = engine.compute_seam_nll(task["prefix_text"], mid_t if task["family"] == "bidirectional_bridge" else full_t, task["suffix_text"])
                        emb = engine.get_text_embedding(mid_t if task["family"] == "bidirectional_bridge" else full_t)
                        cands.append(
                            {
                                "valid": bool(ver["valid"]),
                                "checks": ver,
                                "seam_nll": nll,
                                "embedding": emb,
                                "middle_snippet": full_t[:160],
                            }
                        )

                val_embs = [c["embedding"] for c in cands if c["valid"]]
                all_embs = [c["embedding"] for c in cands]
                v_val = compute_vendi_score(val_embs) if len(val_embs) >= 2 else (1.0 if len(val_embs) == 1 else 0.0)
                v_all = compute_vendi_score(all_embs)
                rec = {
                    "task_id": task["id"],
                    "family": task["family"],
                    "arm": arm,
                    "k": k,
                    "pass_at_1": round(sum(1.0 if c["valid"] else 0.0 for c in cands) / max(1, k), 4),
                    "pass_at_k": any(bool(c["valid"]) for c in cands),
                    "vendi_valid": v_val,
                    "vendi_all": v_all,
                    "mean_seam_nll": round(sum(float(c["seam_nll"]) for c in cands) / max(1, k), 4),
                    "sample_text": cands[0]["middle_snippet"] if cands else "",
                }
                fh.write(json.dumps(rec) + "\n")
                rows.append(rec)
                done.add((task["id"], arm))
            fh.flush()

        print(f"[Exp2] Task {t_idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time()-t_wall:.1f}s")

    summary = {
        "num_tasks": len(tasks),
        "k": k,
        "steps": steps,
        "best_layer": 14 if mock else engine.best_layer,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        "arms": aggregate_exp2(rows),
    }
    with open(os.path.join(out_dir, "exp2_tandem_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 2: Tandem AR-DLM Benchmark")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-tasks", type=int, default=40)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--steps", type=int, default=36)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summary = run_exp2(
        out_dir=args.out_dir,
        n_tasks=args.n_tasks,
        k=args.k,
        steps=args.steps,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
