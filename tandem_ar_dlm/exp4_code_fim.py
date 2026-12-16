"""Experiment 4: External Real-World Benchmark — HumanEval Python Fill-in-the-Middle (FIM).

Evaluates AR vs. DLM vs. Causal-Frontier Tempered PoE (plus compute-matched AR & DLM Best-of-N
and naive All-Positions PoE) on multi-line Python code infilling extracted from
`openai/openai_humaneval`, executing all candidates in a 2.5s-timeout sandboxed subprocess
against the official HumanEval `check(entry_point)` unit tests.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stats_utils import (
    extract_code_middle,
    mcnemar_test,
    paired_bootstrap_ci,
    split_humaneval_fim,
    verify_humaneval_fim,
)
from tasks import compute_vendi_score


ARMS_EXP4 = [
    "qwen_ar_fim",
    "qwen_ar_bon_matched",
    "dream_dlm",
    "dream_bon_matched",
    "tandem_frontier_poe",
    "tandem_allpos_poe",
]


_MOCK_FUNCTIONS: List[Tuple[str, str, str, str, str]] = [
    (
        "Mock/0",
        "sum_even",
        "def sum_even(nums: list) -> int:\n    \"\"\"Return sum of even integers.\"\"\"\n",
        "    total = 0\n    for x in nums:\n        if x % 2 == 0:\n            total += x\n    return total\n",
        "def check(candidate):\n    assert candidate([1, 2, 3, 4]) == 6\n    assert candidate([1, 3]) == 0\n",
    ),
    (
        "Mock/1",
        "count_vowels",
        "def count_vowels(s: str) -> int:\n    \"\"\"Count lowercase vowels.\"\"\"\n",
        "    cnt = 0\n    for ch in s.lower():\n        if ch in 'aeiou':\n            cnt += 1\n    return cnt\n",
        "def check(candidate):\n    assert candidate('hello') == 2\n    assert candidate('xyz') == 0\n",
    ),
    (
        "Mock/2",
        "clamp_list",
        "def clamp_list(vals: list, lo: int, hi: int) -> list:\n    \"\"\"Clamp elements into [lo, hi].\"\"\"\n",
        "    out = []\n    for v in vals:\n        v_c = max(lo, min(hi, v))\n        out.append(v_c)\n    return out\n",
        "def check(candidate):\n    assert candidate([-2, 3, 10], 0, 5) == [0, 3, 5]\n",
    ),
    (
        "Mock/3",
        "prefix_products",
        "def prefix_products(nums: list) -> list:\n    \"\"\"Return running products.\"\"\"\n",
        "    res = []\n    acc = 1\n    for n in nums:\n        acc *= n\n        res.append(acc)\n    return res\n",
        "def check(candidate):\n    assert candidate([2, 3, 4]) == [2, 6, 24]\n",
    ),
]


def load_humaneval_fim_tasks(
    n_tasks: int = 60,
    tok_d: Any = None,
    min_mid_toks: int = 6,
    max_mid_toks: int = 38,
    mock: bool = False,
) -> List[Dict[str, Any]]:
    """Build deterministic FIM tasks from `openai/openai_humaneval` (or synthetic Python tasks in mock)."""
    if mock:
        tasks: List[Dict[str, Any]] = []
        for idx in range(n_tasks):
            tid, ep, pr, sol, tst = _MOCK_FUNCTIONS[idx % len(_MOCK_FUNCTIONS)]
            sp = split_humaneval_fim(pr, sol)
            assert sp is not None
            tasks.append({
                "id": f"humaneval_mock_{idx:03d}",
                "humaneval_id": tid,
                "entry_point": ep,
                "prefix": sp["prefix"],
                "middle_gt": sp["middle_gt"],
                "suffix": sp["suffix"],
                "test": tst,
                "mid_gt_tokens": len(sp["middle_gt"].split()),
                "seed": 11000 + idx,
            })
        return tasks

    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    candidates: List[Dict[str, Any]] = []
    for idx, row in enumerate(ds):
        sp = split_humaneval_fim(row["prompt"], row["canonical_solution"])
        if sp is None:
            continue
        n_tok = len(tok_d.encode(sp["middle_gt"], add_special_tokens=False)) if tok_d is not None else len(sp["middle_gt"]) // 4
        if not (min_mid_toks <= n_tok <= max_mid_toks):
            continue
        candidates.append({
            "id": row["task_id"].replace("/", "_"),
            "humaneval_id": row["task_id"],
            "entry_point": row["entry_point"],
            "prefix": sp["prefix"],
            "middle_gt": sp["middle_gt"],
            "suffix": sp["suffix"],
            "test": row["test"],
            "mid_gt_tokens": int(n_tok),
            "seed": 11000 + idx,
        })
        if len(candidates) >= n_tasks:
            break
    return candidates


def _build_qwen_fim_prompt(task: Dict[str, Any]) -> str:
    return (
        "Complete ONLY the missing middle Python lines connecting PREFIX seamlessly into SUFFIX so the function passes all tests.\n"
        "Preserve exact indentation. Do NOT repeat lines from PREFIX or SUFFIX.\n\n"
        f"PREFIX:\n```python\n{task['prefix']}```\n\n"
        f"SUFFIX:\n```python\n{task['suffix']}```\n\n"
        "Output ONLY the missing middle lines inside ```python ... ```."
    )


def _build_dream_fim_instr(task: Dict[str, Any]) -> str:
    return (
        f"Fill in the missing Python middle lines for `{task['entry_point']}` connecting the prefix code cleanly "
        "into the suffix code with matching indentation and valid logic."
    )


class Exp4CodeFIMEngine:
    """Qwen2.5-7B-Instruct + Dream-7B HumanEval Python FIM engine."""

    def __init__(self, device: str = "cuda", temperature: float = 0.5, beta_poe: float = 0.50):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.temperature = temperature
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
        if self.tok_d.eos_token_id is not None and int(self.tok_d.eos_token_id) not in self.stop_ids:
            self.stop_ids.append(int(self.tok_d.eos_token_id))

        # Suppress markdown backtick tokens inside the fixed DLM canvas so neither model tries to emit ```
        self.backtick_ids: List[int] = []
        for tid in range(min(len(self.tok_d), len(self.tok_q))):
            piece = self.tok_d.decode([tid], skip_special_tokens=False)
            if "`" in piece:
                self.backtick_ids.append(tid)

        ph_toks = self.tok_q.encode(" pass", add_special_tokens=False) or self.tok_q.encode("\n", add_special_tokens=False) or [0]
        self.q_placeholder_id = int(ph_toks[0])

    def get_text_embedding(self, text: str) -> List[float]:
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode((text or "").strip() or "pass", add_special_tokens=False) or [self.bos_id]
        inp = torch.tensor([ids[:512]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.qwen(inp, attention_mask=torch.ones_like(inp), output_hidden_states=True)
            emb = F.normalize(out.hidden_states[-1][0].float().mean(dim=0), dim=-1)
        return emb.cpu().tolist()

    def compute_program_nll(self, task: Dict[str, Any], raw_middle: str) -> float:
        import torch
        import torch.nn.functional as F

        mid_clean = extract_code_middle(raw_middle)
        full_prog = task["prefix"] + (mid_clean if mid_clean else "\n") + task["suffix"]
        ids = self.tok_q.encode(full_prog, add_special_tokens=False)
        if len(ids) < 2:
            return 10.0
        inp = torch.tensor([[self.bos_id] + ids[:1024]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            logits = self.qwen(inp, attention_mask=torch.ones_like(inp)).logits[0, :-1].float()
            loss = F.cross_entropy(logits, inp[0, 1:])
        return round(float(loss.item()), 4)

    def _build_qwen_fim_prefix(self, task: Dict[str, Any]) -> Any:
        import torch

        hdr = self.tok_q.apply_chat_template(
            [{"role": "user", "content": _build_qwen_fim_prompt(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        prefill_ids = self.tok_q.encode("```python\n", add_special_tokens=False)
        return torch.cat([hdr, torch.tensor([prefill_ids], dtype=torch.long, device=self.device)], dim=1)

    def run_qwen_fim(self, task: Dict[str, Any], seed: int, temp: float = 0.6) -> Tuple[str, int]:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        inp = self._build_qwen_fim_prefix(task)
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
        # Never .lstrip()! Preserve leading indentation on first line
        cont = self.tok_q.decode(out[0, inp.shape[1] :], skip_special_tokens=True)
        return extract_code_middle("```python\n" + cont), max(1, gen_toks)

    def run_dream_fim(
        self,
        task: Dict[str, Any],
        mode: str,
        seed: int,
        steps: int = 32,
        mid_len: int = 40,
    ) -> Tuple[str, int]:
        import torch
        import torch.nn.functional as F

        use_frontier = mode == "tandem_frontier_poe"
        use_allpos = mode == "tandem_allpos_poe"
        beta = self.beta_poe if (use_frontier or use_allpos) else 0.0

        dream_hdr = self.tok_d.apply_chat_template(
            [{"role": "user", "content": _build_dream_fim_instr(task)}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        lead_ids_d = self.tok_d.encode(task["prefix"], add_special_tokens=False)
        tail_ids_d = self.tok_d.encode(task["suffix"], add_special_tokens=False)
        prefix_d = torch.cat([dream_hdr, torch.tensor([lead_ids_d], dtype=torch.long, device=self.device)], dim=1)
        tail_d = torch.tensor([tail_ids_d], dtype=torch.long, device=self.device)

        q_prefix = self._build_qwen_fim_prefix(task) if beta > 0.0 else None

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
            if self.backtick_ids:
                logits_mid[:, :, self.backtick_ids] = -1e9
            logp_diff = F.log_softmax(logits_mid / max(self.temperature, 1e-4), dim=-1)

            if beta > 0.0 and q_prefix is not None:
                if use_frontier:
                    f_idx = 0
                    while f_idx < mid_len and int(canvas[0, f_idx].item()) != self.mask_id:
                        f_idx += 1
                    if f_idx < mid_len:
                        f_toks = canvas[0, :f_idx].unsqueeze(0) if f_idx > 0 else torch.empty((1, 0), dtype=torch.long, device=self.device)
                        q_inp = torch.cat([q_prefix, f_toks], dim=1)
                        with torch.no_grad():
                            q_logits = self.qwen(q_inp, attention_mask=torch.ones_like(q_inp)).logits[0, -1].float()
                        nfe += 1
                        q_lp = F.log_softmax(q_logits / max(self.temperature, 1e-4), dim=-1).clone()
                        if self.mask_id < q_lp.shape[-1]:
                            q_lp[self.mask_id] = -1e9
                        for sid in self.stop_ids:
                            if sid < q_lp.shape[-1]:
                                q_lp[sid] = -1e9
                        for btid in self.backtick_ids:
                            if btid < q_lp.shape[-1]:
                                q_lp[btid] = -1e9
                        q_lp = F.log_softmax(q_lp, dim=-1)
                        vmin = min(logp_diff.shape[-1], q_lp.shape[-1])
                        fused = (1.0 - beta) * logp_diff[0, f_idx, :vmin] + beta * q_lp[:vmin]
                        logp_diff[0, f_idx, :vmin] = F.log_softmax(fused, dim=-1)
                else:
                    q_canvas = canvas.clone()
                    q_canvas[q_canvas.eq(self.mask_id)] = self.q_placeholder_id
                    q_inp = torch.cat([q_prefix, q_canvas], dim=1)
                    with torch.no_grad():
                        q_logits_all = self.qwen(q_inp, attention_mask=torch.ones_like(q_inp)).logits[0].float()
                    nfe += 1
                    qp_len = q_prefix.shape[1]
                    q_slice = q_logits_all[qp_len - 1 : qp_len - 1 + mid_len]
                    q_lp = F.log_softmax(q_slice / max(self.temperature, 1e-4), dim=-1).clone()
                    if self.mask_id < q_lp.shape[-1]:
                        q_lp[:, self.mask_id] = -1e9
                    for sid in self.stop_ids:
                        if sid < q_lp.shape[-1]:
                            q_lp[:, sid] = -1e9
                    if self.backtick_ids:
                        valid_bt = [b for b in self.backtick_ids if b < q_lp.shape[-1]]
                        if valid_bt:
                            q_lp[:, valid_bt] = -1e9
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

        mid_raw = self.tok_d.decode(canvas[0], skip_special_tokens=True)
        return extract_code_middle(mid_raw), nfe


class MockExp4Engine:
    """Deterministic simulator for Exp 4 that genuinely executes HumanEval tests via verify_humaneval_fim."""

    def __init__(self, seed: int = 1404):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def eval_cand(self, arm: str, task: Dict[str, Any], cand_idx: int) -> Dict[str, Any]:
        r = self._rng("exp4", arm, task["id"], cand_idx)
        prof = {
            "qwen_ar_fim": (0.42, 0.55, 2.2, 30.0, 0.8),
            "qwen_ar_bon_matched": (0.50, 0.45, 1.8, 90.0, 2.4),
            "dream_dlm": (0.35, 0.80, 2.9, 32.0, 2.0),
            "dream_bon_matched": (0.40, 0.72, 2.5, 48.0, 3.0),
            "tandem_frontier_poe": (0.65, 0.78, 2.1, 62.0, 3.1),
            "tandem_allpos_poe": (0.38, 0.70, 2.7, 64.0, 3.2),
        }[arm]
        p_correct, spread, nll, nfe, wsec = prof
        if r.random() < p_correct:
            # Emit real canonical middle with tiny harmless comment variations so Vendi varies
            mid = f"    # c{cand_idx}\n" + task["middle_gt"]
        else:
            mid = "    pass\n"
        ver = verify_humaneval_fim(task["prefix"], mid, task["suffix"], task["test"], task["entry_point"])
        vec = [r.gauss(0.0, 1.0) for _ in range(8)]
        anc = [1.0 if i == (hash(task["id"]) % 8) else 0.0 for i in range(8)]
        emb = [(1.0 - spread) * anc[i] + spread * vec[i] for i in range(8)]
        norm = math.sqrt(sum(v * v for v in emb)) or 1.0
        return {
            "valid": bool(ver["valid"]),
            "syntax_ok": bool(ver["syntax_ok"]),
            "seam_nll": round(max(0.4, nll + r.uniform(-0.2, 0.2)), 4),
            "nfe": float(nfe),
            "wall_sec": round(wsec, 4),
            "embedding": [round(v / norm, 5) for v in emb],
            "sample_text": mid[:200],
        }


def aggregate_exp4(rows: List[Dict[str, Any]], seed: int = 42) -> Dict[str, Any]:
    out_arms: Dict[str, Any] = {}
    per_arm_rows: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS_EXP4:
        sub = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["task_id"])
        if not sub:
            continue
        per_arm_rows[arm] = sub
        n = len(sub)
        p1_vals = [float(r["pass_at_1"]) for r in sub]
        pk_vals = [1.0 if r["pass_at_k"] else 0.0 for r in sub]
        vv = sum(float(r["vendi_valid"]) for r in sub) / n
        pk = sum(pk_vals) / n
        out_arms[arm] = {
            "num_tasks": n,
            "pass_at_1": round(sum(p1_vals) / n, 4),
            "pass_at_1_ci95": paired_bootstrap_ci(p1_vals, n_boot=2000, seed=seed),
            "pass_at_k": round(pk, 4),
            "pass_at_k_ci95": paired_bootstrap_ci(pk_vals, n_boot=2000, seed=seed + 1),
            "syntax_ok_rate": round(sum(float(r["syntax_ok_rate"]) for r in sub) / n, 4),
            "vendi_valid": round(vv, 4),
            "valid_x_diversity": round(pk * vv, 4),
            "mean_seam_nll": round(sum(float(r["mean_seam_nll"]) for r in sub) / n, 4),
            "mean_nfe": round(sum(float(r["mean_nfe"]) for r in sub) / n, 2),
            "mean_wall_sec": round(sum(float(r["mean_wall_sec"]) for r in sub) / n, 4),
        }

    stats_cmp: Dict[str, Any] = {}
    ref = "tandem_frontier_poe"
    if ref in per_arm_rows:
        ref_map = {r["task_id"]: r for r in per_arm_rows[ref]}
        for opp in ("qwen_ar_fim", "qwen_ar_bon_matched", "dream_dlm", "dream_bon_matched", "tandem_allpos_poe"):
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


def run_exp4(
    out_dir: str,
    n_tasks: int = 60,
    k: int = 4,
    n_bon_ar: int = 12,
    n_bon_dlm: int = 6,
    steps: int = 32,
    mid_len: int = 40,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_tasks = min(n_tasks, 2)
        k = min(k, 2)
        n_bon_ar = min(n_bon_ar, 4)
        n_bon_dlm = min(n_bon_dlm, 3)
        steps = min(steps, 12)

    engine = None if mock else Exp4CodeFIMEngine()
    mock_eng = MockExp4Engine(seed=seed + 29) if mock else None
    tasks = load_humaneval_fim_tasks(
        n_tasks=n_tasks,
        tok_d=None if mock else engine.tok_d,
        min_mid_toks=6,
        max_mid_toks=max(24, mid_len - 2),
        mock=mock,
    )
    with open(os.path.join(out_dir, "exp4_humaneval_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(
            [{"id": t["id"], "humaneval_id": t["humaneval_id"], "mid_gt_tokens": t["mid_gt_tokens"]} for t in tasks],
            fh,
            indent=2,
        )

    jsonl_path = os.path.join(out_dir, "exp4_records.jsonl")
    rows, done = _load_done(jsonl_path)
    t_wall = time.time()

    for idx, task in enumerate(tasks):
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            for arm in ARMS_EXP4:
                if (task["id"], arm) in done:
                    continue
                cands: List[Dict[str, Any]] = []
                if mock:
                    for c_idx in range(k):
                        cands.append(mock_eng.eval_cand(arm, task, c_idx))
                elif arm in ("qwen_ar_fim", "qwen_ar_bon_matched"):
                    n_draw = n_bon_ar if arm == "qwen_ar_bon_matched" else k
                    raw_cands = []
                    t0 = time.time()
                    for c_idx in range(n_draw):
                        mid, ar_steps = engine.run_qwen_fim(
                            task, seed=task["seed"] + c_idx * 19, temp=0.7 if arm == "qwen_ar_bon_matched" else 0.6
                        )
                        nll = engine.compute_program_nll(task, mid)
                        raw_cands.append({"mid": mid, "nll": nll, "nfe": float(ar_steps)})
                    el = time.time() - t0
                    if arm == "qwen_ar_bon_matched":
                        raw_cands.sort(key=lambda x: x["nll"])
                    chosen = raw_cands[:k]
                    amort_nfe = sum(c["nfe"] for c in raw_cands) / max(1, k)
                    w_per = el / max(1, k)
                    for ch in chosen:
                        ver = verify_humaneval_fim(task["prefix"], ch["mid"], task["suffix"], task["test"], task["entry_point"])
                        emb = engine.get_text_embedding(ch["mid"])
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "syntax_ok": bool(ver["syntax_ok"]),
                            "seam_nll": ch["nll"],
                            "nfe": amort_nfe,
                            "wall_sec": w_per,
                            "embedding": emb,
                            "sample_text": ch["mid"][:200],
                        })
                elif arm in ("dream_dlm", "dream_bon_matched"):
                    n_draw = n_bon_dlm if arm == "dream_bon_matched" else k
                    raw_cands = []
                    t0 = time.time()
                    for c_idx in range(n_draw):
                        mid, nfe = engine.run_dream_fim(
                            task, mode="dream_dlm", seed=task["seed"] + c_idx * 19, steps=steps, mid_len=mid_len
                        )
                        nll = engine.compute_program_nll(task, mid) if arm == "dream_bon_matched" else None
                        raw_cands.append({"mid": mid, "nll": nll, "nfe": float(nfe)})
                    el = time.time() - t0
                    if arm == "dream_bon_matched":
                        raw_cands.sort(key=lambda x: x["nll"])
                    chosen = raw_cands[:k]
                    amort_nfe = sum(c["nfe"] for c in raw_cands) / max(1, k)
                    w_per = el / max(1, k)
                    for ch in chosen:
                        ver = verify_humaneval_fim(task["prefix"], ch["mid"], task["suffix"], task["test"], task["entry_point"])
                        nll_val = ch["nll"] if ch["nll"] is not None else engine.compute_program_nll(task, ch["mid"])
                        emb = engine.get_text_embedding(ch["mid"])
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "syntax_ok": bool(ver["syntax_ok"]),
                            "seam_nll": nll_val,
                            "nfe": amort_nfe,
                            "wall_sec": w_per,
                            "embedding": emb,
                            "sample_text": ch["mid"][:200],
                        })
                else:
                    for c_idx in range(k):
                        t0 = time.time()
                        mid, nfe = engine.run_dream_fim(
                            task, mode=arm, seed=task["seed"] + c_idx * 19, steps=steps, mid_len=mid_len
                        )
                        w_c = time.time() - t0
                        ver = verify_humaneval_fim(task["prefix"], mid, task["suffix"], task["test"], task["entry_point"])
                        nll_val = engine.compute_program_nll(task, mid)
                        emb = engine.get_text_embedding(mid)
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "syntax_ok": bool(ver["syntax_ok"]),
                            "seam_nll": nll_val,
                            "nfe": float(nfe),
                            "wall_sec": w_c,
                            "embedding": emb,
                            "sample_text": mid[:200],
                        })

                val_embs = [c["embedding"] for c in cands if c["valid"]]
                rec = {
                    "task_id": task["id"],
                    "humaneval_id": task["humaneval_id"],
                    "arm": arm,
                    "k": k,
                    "pass_at_1": round(sum(1.0 if c["valid"] else 0.0 for c in cands) / max(1, k), 4),
                    "pass_at_k": any(bool(c["valid"]) for c in cands),
                    "syntax_ok_rate": round(sum(1.0 if c["syntax_ok"] else 0.0 for c in cands) / max(1, k), 4),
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
        print(f"[Exp4] Task {idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time() - t_wall:.1f}s")

    agg = aggregate_exp4(rows, seed=seed)
    summary = {
        "num_tasks": len(tasks),
        "k": k,
        "n_bon_ar": n_bon_ar,
        "n_bon_dlm": n_bon_dlm,
        "steps": steps,
        "mid_len": mid_len,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        **agg,
    }
    with open(os.path.join(out_dir, "exp4_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 4: HumanEval Python FIM Benchmark")
    parser.add_argument("--out-dir", type=str, default="results_levelup")
    parser.add_argument("--n-tasks", type=int, default=60)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--n-bon-ar", type=int, default=12)
    parser.add_argument("--n-bon-dlm", type=int, default=6)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--mid-len", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summ = run_exp4(
        out_dir=args.out_dir,
        n_tasks=args.n_tasks,
        k=args.k,
        n_bon_ar=args.n_bon_ar,
        n_bon_dlm=args.n_bon_dlm,
        steps=args.steps,
        mid_len=args.mid_len,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
