"""Experiment 6: Exp 3B Failure Audit, Compute-Matched Prefix-Clamped AR Best-of-N, and PoE Ablations.

Closes two key reviewer questions on Exp 3B (40 Reasoning-Anchored Bridges):
1. Fair AR Comparison & Best-of-N: Audits Exp 3B's unclamped Qwen AR arithmetic failures
   (punctuation/paren insertions before `,`) and evaluates prefix-clamped Qwen2.5-7B + compute-matched
   Best-of-N (N=12 -> top k=4 by Qwen self-NLL).
2. Causal-Frontier & Beta Ablations: Sweeps beta in {0.00, 0.25, 0.50, 0.75} for Frontier PoE and
   compares Frontier PoE (beta=0.50) against naive All-Positions PoE (beta=0.50) using paired
   bootstrap 95% CIs and exact McNemar significance tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stats_utils import mcnemar_test, paired_bootstrap_ci
from tasks import (
    compute_vendi_score,
    generate_reasoning_bridge_benchmark,
    verify_reasoning_bridge,
)


ARMS_EXP6 = [
    "qwen_ar_clamped_t07",
    "qwen_ar_clamped_bon",
    "frontier_poe_b000",
    "frontier_poe_b025",
    "frontier_poe_b050",
    "frontier_poe_b075",
    "all_positions_poe_b050",
]


def audit_exp3_ar_failures(exp3_records_path: str) -> Dict[str, Any]:
    """Audit failure breakdown of unclamped Qwen AR arms in Exp 3B records."""
    if not os.path.exists(exp3_records_path):
        return {"found": False, "path": exp3_records_path}

    tasks = {t["id"]: t for t in generate_reasoning_bridge_benchmark(n=40, seed=42)}
    report: Dict[str, Any] = {"found": True, "path": exp3_records_path, "arms": {}}
    by_arm_fam: Dict[Tuple[str, str], Counter] = {}
    samples: Dict[str, List[Dict[str, Any]]] = {}

    with open(exp3_records_path, "r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            arm = rec.get("arm", "")
            if arm not in ("qwen_ar_t02", "qwen_ar_t07"):
                continue
            task = tasks.get(rec["task_id"])
            if task is None:
                continue
            v = verify_reasoning_bridge(rec.get("sample_text", ""), task)
            key = (arm, rec["family"])
            if key not in by_arm_fam:
                by_arm_fam[key] = Counter()
            sig = f"start={int(v['start_ok'])},end={int(v['end_ok'])},reas={int(v['reasoning_ok'])},len={int(v['len_ok'])}"
            by_arm_fam[key][sig] += 1
            if not v["start_ok"] and len(samples.get(arm, [])) < 3:
                samples.setdefault(arm, []).append({
                    "task_id": rec["task_id"],
                    "start_anchor": task["start_anchor"],
                    "sample_text": rec.get("sample_text", "")[:160],
                })

    for (arm, fam), cnt in sorted(by_arm_fam.items()):
        report["arms"].setdefault(arm, {})[fam] = dict(cnt)
    report["start_mismatch_examples"] = samples
    return report


def _build_qwen_prompt(task: Dict[str, Any]) -> str:
    return (
        f"Write a concise passage of strictly {task['word_min']} to {task['word_max']} words.\n"
        f"- Must START verbatim with: \"{task['start_anchor']}\"\n"
        f"- Must END verbatim with: \"{task['end_anchor']}\"\n"
        f"- In the middle, include the exact answers in order: {task['clue_text']}.\n"
        "Output ONLY the passage."
    )


def _build_dream_instr(task: Dict[str, Any]) -> str:
    return (
        "Complete the concise narrative passage connecting the opening text smoothly into the closing text. "
        f"In the middle, state the exact answers cleanly in order: {task['clue_text']}."
    )


class Exp6Engine:
    """Qwen2.5-7B-Instruct + Dream-7B engine for BoN & PoE frontier/beta ablations."""

    def __init__(self, device: str = "cuda", temperature: float = 0.5):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.temperature = temperature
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
        if self.tok_d.eos_token_id is not None and int(self.tok_d.eos_token_id) not in self.stop_ids:
            self.stop_ids.append(int(self.tok_d.eos_token_id))
        ph_toks = self.tok_q.encode(" ___", add_special_tokens=False) or self.tok_q.encode(" _", add_special_tokens=False) or [0]
        self.q_placeholder_id = int(ph_toks[0])

    def get_text_embedding(self, text: str) -> List[float]:
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode((text or "").strip() or "empty", add_special_tokens=False) or [self.bos_id]
        inp = torch.tensor([ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.qwen(inp, attention_mask=torch.ones_like(inp), output_hidden_states=True)
            emb = F.normalize(out.hidden_states[-1][0].float().mean(dim=0), dim=-1)
        return emb.cpu().tolist()

    def compute_seq_nll(self, full_text: str) -> float:
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode((full_text or "").strip() or "empty", add_special_tokens=False)
        if len(ids) < 2:
            return 10.0
        inp = torch.tensor([[self.bos_id] + ids], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, :-1].float()
            loss = F.cross_entropy(logits, inp[0, 1:])
        return round(float(loss.item()), 4)

    def run_qwen_clamped(self, task: Dict[str, Any], seed: int, temp: float = 0.7) -> Tuple[str, int]:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        hdr = self.tok_q.apply_chat_template(
            [{"role": "user", "content": _build_qwen_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_str = task["start_anchor"].strip() + " "
        lead_ids = torch.tensor([self.tok_q.encode(lead_str, add_special_tokens=False)], dtype=torch.long, device=self.device)
        inp = torch.cat([hdr, lead_ids], dim=1)
        with torch.no_grad():
            out = self.qwen.generate(
                input_ids=inp,
                attention_mask=torch.ones_like(inp),
                max_new_tokens=64,
                do_sample=True,
                temperature=temp,
                top_p=0.92,
                pad_token_id=self.tok_q.eos_token_id,
            )
        gen_toks = int(out.shape[1] - inp.shape[1])
        cont = self.tok_q.decode(out[0, inp.shape[1] :], skip_special_tokens=True).strip()
        full_text = f"{task['start_anchor'].strip()} {cont}".strip()
        return full_text, max(1, gen_toks)

    def _clean_qwen_logp(self, raw_logits_row: Any) -> Any:
        import torch.nn.functional as F

        lp = F.log_softmax(raw_logits_row.float() / max(self.temperature, 1e-4), dim=-1).clone()
        if self.mask_id < lp.shape[-1]:
            lp[self.mask_id] = -1e9
        for sid in self.stop_ids:
            if sid < lp.shape[-1]:
                lp[sid] = -1e9
        return F.log_softmax(lp, dim=-1)

    def run_dream_poe(
        self,
        task: Dict[str, Any],
        beta: float,
        all_positions: bool,
        seed: int,
        steps: int = 32,
        mid_len: int = 24,
    ) -> Tuple[str, int]:
        import torch
        import torch.nn.functional as F

        dream_hdr = self.tok_d.apply_chat_template(
            [{"role": "user", "content": _build_dream_instr(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_ids_d = self.tok_d.encode(task["start_anchor"].strip() + " ", add_special_tokens=False)
        tail_ids_d = self.tok_d.encode(" " + task["end_anchor"].strip(), add_special_tokens=False)
        prefix_d = torch.cat([dream_hdr, torch.tensor([lead_ids_d], dtype=torch.long, device=self.device)], dim=1)
        tail_d = torch.tensor([tail_ids_d], dtype=torch.long, device=self.device)

        q_hdr = self.tok_q.apply_chat_template(
            [{"role": "user", "content": _build_qwen_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_ids_q = self.tok_q.encode(task["start_anchor"].strip() + " ", add_special_tokens=False)
        q_prefix = torch.cat([q_hdr, torch.tensor([lead_ids_q], dtype=torch.long, device=self.device)], dim=1)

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

            full_d = torch.cat([prefix_d, canvas, tail_d], dim=1)
            with torch.no_grad():
                raw_d = self.dream(full_d, attention_mask="full").logits
            nfe += 1
            shifted = torch.cat([raw_d[:, :1], raw_d[:, :-1]], dim=1)
            p_len = prefix_d.shape[1]
            logits_mid = shifted[:, p_len : p_len + mid_len, :].float().clone()
            logits_mid[:, :, self.mask_id] = -1e9
            for sid in self.stop_ids:
                logits_mid[:, :, sid] = -1e9
            logp_diff = F.log_softmax(logits_mid / max(self.temperature, 1e-4), dim=-1)

            if beta > 0.0:
                if not all_positions:
                    f_idx = 0
                    while f_idx < mid_len and int(canvas[0, f_idx].item()) != self.mask_id:
                        f_idx += 1
                    if f_idx < mid_len:
                        f_toks = canvas[0, :f_idx].unsqueeze(0) if f_idx > 0 else torch.empty((1, 0), dtype=torch.long, device=self.device)
                        q_inp = torch.cat([q_prefix, f_toks], dim=1)
                        with torch.no_grad():
                            q_logits = self.qwen(q_inp, attention_mask=torch.ones_like(q_inp)).logits[0, -1]
                        nfe += 1
                        q_clean = self._clean_qwen_logp(q_logits)
                        vmin = min(logp_diff.shape[-1], q_clean.shape[-1])
                        fused = (1.0 - beta) * logp_diff[0, f_idx, :vmin] + beta * q_clean[:vmin]
                        logp_diff[0, f_idx, :vmin] = F.log_softmax(fused, dim=-1)
                else:
                    # Naive All-Positions PoE: run Qwen across entire canvas (masks -> neutral placeholder)
                    q_canvas = canvas.clone()
                    q_canvas[q_canvas.eq(self.mask_id)] = self.q_placeholder_id
                    q_inp = torch.cat([q_prefix, q_canvas], dim=1)
                    with torch.no_grad():
                        q_logits_all = self.qwen(q_inp, attention_mask=torch.ones_like(q_inp)).logits[0]
                    nfe += 1
                    qp_len = q_prefix.shape[1]
                    # Position qp_len + j - 1 predicts canvas position j
                    q_slice = q_logits_all[qp_len - 1 : qp_len - 1 + mid_len].float()
                    q_lp = F.log_softmax(q_slice / max(self.temperature, 1e-4), dim=-1).clone()
                    if self.mask_id < q_lp.shape[-1]:
                        q_lp[:, self.mask_id] = -1e9
                    for sid in self.stop_ids:
                        if sid < q_lp.shape[-1]:
                            q_lp[:, sid] = -1e9
                    q_lp = F.log_softmax(q_lp, dim=-1)
                    vmin = min(logp_diff.shape[-1], q_lp.shape[-1])
                    mask_pos = canvas[0].eq(self.mask_id)
                    fused_all = (1.0 - beta) * logp_diff[0, :, :vmin] + beta * q_lp[:, :vmin]
                    fused_all = F.log_softmax(fused_all, dim=-1)
                    logp_diff[0, mask_pos, :vmin] = fused_all[mask_pos]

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


class MockExp6Engine:
    """Deterministic pure-Python simulator for Exp 6 CPU tests."""

    def __init__(self, seed: int = 909):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def eval_cand(self, arm: str, task: Dict[str, Any], cand_idx: int, n_bon: int) -> Dict[str, Any]:
        r = self._rng("exp6", arm, task["id"], cand_idx)
        prof = {
            "qwen_ar_clamped_t07": (0.72, 0.85, 0.85, 0.55, 2.9, 28.0, 0.7),
            "qwen_ar_clamped_bon": (0.78, 0.88, 0.88, 0.48, 2.5, 28.0 * (n_bon / 4.0), 2.1),
            "frontier_poe_b000": (1.00, 0.45, 1.00, 0.82, 3.8, 32.0, 1.8),
            "frontier_poe_b025": (1.00, 0.62, 1.00, 0.86, 3.4, 62.0, 2.9),
            "frontier_poe_b050": (1.00, 0.72, 1.00, 0.84, 3.2, 62.0, 2.9),
            "frontier_poe_b075": (1.00, 0.65, 1.00, 0.70, 3.0, 62.0, 2.9),
            "all_positions_poe_b050": (1.00, 0.50, 1.00, 0.76, 3.6, 64.0, 3.0),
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


def aggregate_exp6(rows: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    out_arms: Dict[str, Any] = {}
    per_arm_rows: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS_EXP6:
        sub = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["task_id"])
        if not sub:
            continue
        per_arm_rows[arm] = sub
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
                    "len_rate": round(sum(float(r["len_rate"]) for r in fs) / len(fs), 4),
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
    ref_arm = "frontier_poe_b050"
    if ref_arm in per_arm_rows:
        ref_map = {r["task_id"]: r for r in per_arm_rows[ref_arm]}
        for opp in ("qwen_ar_clamped_t07", "qwen_ar_clamped_bon", "frontier_poe_b000", "all_positions_poe_b050"):
            if opp not in per_arm_rows:
                continue
            opp_map = {r["task_id"]: r for r in per_arm_rows[opp]}
            common = sorted(set(ref_map) & set(opp_map))
            if not common:
                continue
            ref_pk = [bool(ref_map[t]["pass_at_k"]) for t in common]
            opp_pk = [bool(opp_map[t]["pass_at_k"]) for t in common]
            ref_p1 = [float(ref_map[t]["pass_at_1"]) for t in common]
            opp_p1 = [float(opp_map[t]["pass_at_1"]) for t in common]
            stats_cmp[f"{ref_arm}_vs_{opp}"] = {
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


def run_exp6(
    out_dir: str,
    exp3_records_path: str = "results_exp3/exp3_tandem_records.jsonl",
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

    audit = audit_exp3_ar_failures(exp3_records_path)
    tasks = generate_reasoning_bridge_benchmark(n=n_tasks, seed=seed)
    jsonl_path = os.path.join(out_dir, "exp6_records.jsonl")
    rows, done = _load_done(jsonl_path)

    engine = None if mock else Exp6Engine()
    mock_eng = MockExp6Engine(seed=seed + 17) if mock else None
    t_wall = time.time()

    for idx, task in enumerate(tasks):
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            for arm in ARMS_EXP6:
                if (task["id"], arm) in done:
                    continue
                cands: List[Dict[str, Any]] = []
                if mock:
                    for c_idx in range(k):
                        cands.append(mock_eng.eval_cand(arm, task, c_idx, n_bon))
                elif arm in ("qwen_ar_clamped_t07", "qwen_ar_clamped_bon"):
                    n_draw = n_bon if arm == "qwen_ar_clamped_bon" else k
                    raw_cands: List[Dict[str, Any]] = []
                    t_arm0 = time.time()
                    for c_idx in range(n_draw):
                        txt, ar_steps = engine.run_qwen_clamped(task, seed=task["seed"] + c_idx * 19, temp=0.7)
                        nll = engine.compute_seq_nll(txt)
                        raw_cands.append({"txt": txt, "nll": nll, "nfe": float(ar_steps)})
                    total_elapsed = time.time() - t_arm0
                    if arm == "qwen_ar_clamped_bon":
                        raw_cands.sort(key=lambda item: item["nll"])
                    chosen = raw_cands[:k]
                    total_nfe_amortized = sum(c["nfe"] for c in raw_cands) / max(1, k)
                    w_per_ret = total_elapsed / max(1, k)
                    for ch in chosen:
                        ver = verify_reasoning_bridge(ch["txt"], task)
                        emb = engine.get_text_embedding(ch["txt"])
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "anchor_ok": bool(ver["anchor_ok"]),
                            "reasoning_ok": bool(ver["reasoning_ok"]),
                            "len_ok": bool(ver["len_ok"]),
                            "seam_nll": ch["nll"],
                            "nfe": total_nfe_amortized,
                            "wall_sec": w_per_ret,
                            "embedding": emb,
                            "sample_text": ch["txt"][:200],
                        })
                else:
                    beta_map = {
                        "frontier_poe_b000": (0.00, False),
                        "frontier_poe_b025": (0.25, False),
                        "frontier_poe_b050": (0.50, False),
                        "frontier_poe_b075": (0.75, False),
                        "all_positions_poe_b050": (0.50, True),
                    }
                    beta_val, is_allpos = beta_map[arm]
                    for c_idx in range(k):
                        t_c0 = time.time()
                        txt, nfe = engine.run_dream_poe(
                            task,
                            beta=beta_val,
                            all_positions=is_allpos,
                            seed=task["seed"] + c_idx * 19,
                            steps=steps,
                            mid_len=mid_len,
                        )
                        w_c = time.time() - t_c0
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
        print(f"[Exp6] Task {idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time() - t_wall:.1f}s")

    agg = aggregate_exp6(rows, seed=seed)
    summary = {
        "num_tasks": len(tasks),
        "k": k,
        "n_bon": n_bon,
        "steps": steps,
        "mid_len": mid_len,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        "exp3_ar_audit": audit,
        **agg,
    }
    with open(os.path.join(out_dir, "exp6_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 6: Exp 3B Audit, Clamped BoN & PoE Ablations")
    parser.add_argument("--out-dir", type=str, default="results_levelup")
    parser.add_argument("--exp3-records", type=str, default="results_exp3/exp3_tandem_records.jsonl")
    parser.add_argument("--n-tasks", type=int, default=40)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-bon", type=int, default=12)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--mid-len", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summ = run_exp6(
        out_dir=args.out_dir,
        exp3_records_path=args.exp3_records,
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
