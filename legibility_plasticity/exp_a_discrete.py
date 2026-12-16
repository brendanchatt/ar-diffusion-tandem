"""Experiment A (Discrete / Dream-7B): Cross-Modal Legibility vs. Plasticity Phase Diagram.

Measures across TIMESTEPS = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2]:
  1. legibility_1step(t): frozen Qwen2.5-7B-Instruct predicting base validity from 1-step argmax draft
  2. legibility_4step(t): frozen Qwen2.5-7B-Instruct predicting base validity from 4-step unmasking Telescope draft
  3. surface_plasticity(t): counterfactual modifier replacement success from x_traj[t]
  4. topo_plasticity(t): counterfactual narrative order-swap success from x_traj[t]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from exp_a_continuous import aggregate_phase_results, parse_yes_no
from probes import (
    TIMESTEPS,
    generate_discrete_probes,
    mock_phase_curve_draw,
    verify_discrete_base,
    verify_discrete_surface,
    verify_discrete_topo,
)


class QwenTextJudge:
    """Frozen AR Judge (Qwen2.5-7B-Instruct) evaluating discrete diffusion drafts."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-7B-Instruct", device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16
        ).to(device).eval()

    def predict_satisfied(self, draft_text: str, probe: Dict[str, Any]) -> Tuple[bool, str]:
        import torch

        prompt = (
            "You are inspecting a candidate two-sentence story draft.\n"
            f"Required checklist:\n{probe['checklist_text']}\n\n"
            f"Candidate draft:\n\"\"\"{draft_text.strip()}\"\"\"\n\n"
            "Does this draft satisfy ALL requirements in the checklist (both objects present, "
            "correct order, and correct color/modifier) AND read coherently?\n"
            "Answer NO if text is garbled, incomplete, repeated, missing an item, or out of order.\n"
            "Start strictly with YES or NO."
        )
        msgs = [{"role": "user", "content": prompt}]
        ids = self.tok.apply_chat_template(
            msgs, add_generation_prompt=True, tokenize=True, return_tensors="pt"
        ).to(self.device)
        attn = torch.ones_like(ids)
        with torch.no_grad():
            out = self.model.generate(
                input_ids=ids,
                attention_mask=attn,
                max_new_tokens=16,
                do_sample=False,
                pad_token_id=self.tok.eos_token_id,
            )
        gen = out[0, ids.shape[1] :]
        raw = self.tok.decode(gen, skip_special_tokens=True).strip()
        return parse_yes_no(raw), raw


class DreamPhaseProber:
    """Dream-7B masked diffusion engine supporting 1-step draft, 4-step Telescope, and prompt branching."""

    def __init__(
        self,
        model_id: str = "Dream-org/Dream-v0-Instruct-7B",
        device: str = "cuda",
        temperature: float = 0.5,
    ):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.temperature = temperature
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, trust_remote_code=True
        ).to(device).eval()
        raw_mask = (
            getattr(self.model.generation_config, "mask_token_id", None)
            or getattr(self.tok, "mask_token_id", None)
            or 151666
        )
        self.mask_id = int(raw_mask)
        self.stop_ids = [151643, 151645]
        if self.tok.eos_token_id is not None and self.tok.eos_token_id not in self.stop_ids:
            self.stop_ids.append(int(self.tok.eos_token_id))

    def encode_prompt(self, prompt: str) -> Any:
        ids = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        return ids

    def _dream_logits(self, prompt_ids: Any, gen_ids: Any) -> Any:
        import torch

        full_seq = torch.cat([prompt_ids, gen_ids], dim=1)
        with torch.no_grad():
            raw = self.model(full_seq, attention_mask="full").logits
        # Dream shifts predictions right by 1 position
        shifted = torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
        logits_gen = shifted[:, prompt_ids.shape[1] :, :].float().clone()
        logits_gen[:, :, self.mask_id] = -1e9
        guard = min(12, logits_gen.shape[1])
        for sid in self.stop_ids:
            logits_gen[:, :guard, sid] = -1e9
        return logits_gen

    def _unmask_step(
        self,
        gen_ids: Any,
        logits_gen: Any,
        n_pick: int,
        generator: Any,
    ) -> Any:
        import torch
        import torch.nn.functional as F

        probs = F.softmax(logits_gen / max(self.temperature, 1e-4), dim=-1)
        log_probs = torch.log(probs.clamp_min(1e-12))
        neg_entropy = (probs * log_probs).sum(dim=-1)  # higher => lower entropy (more confident)

        mask_pos = gen_ids[0].eq(self.mask_id)
        avail = int(mask_pos.sum().item())
        if avail == 0:
            return gen_ids
        k = min(avail, max(1, n_pick))
        scores = torch.where(mask_pos, neg_entropy[0], torch.full_like(neg_entropy[0], -1e9))
        pick_idx = torch.topk(scores, k=k).indices
        sampled = torch.multinomial(probs[0, pick_idx], num_samples=1, generator=generator).squeeze(-1)
        out = gen_ids.clone()
        out[0, pick_idx] = sampled
        return out

    def run_base_trajectory(
        self,
        prompt_ids_base: Any,
        max_new_tokens: int = 64,
        steps: int = 64,
        seed: int = 42,
    ) -> Dict[str, Any]:
        import torch

        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        cur_gen = torch.full((1, max_new_tokens), self.mask_id, dtype=torch.long, device=self.device)

        x_traj: List[Any] = []
        logits_traj: List[Any] = []
        t_list: List[float] = []

        for s in range(steps):
            x_traj.append(cur_gen.clone())
            t_cur = float(timesteps[s].item())
            t_next = float(timesteps[s + 1].item())
            t_list.append(t_cur)

            logits_gen = self._dream_logits(prompt_ids_base, cur_gen)
            logits_traj.append(logits_gen.detach().cpu())

            avail = int(cur_gen.eq(self.mask_id).sum().item())
            if avail == 0:
                continue
            if s == steps - 1:
                n_pick = avail
            else:
                frac = max(0.0, 1.0 - t_next / max(t_cur, 1e-6))
                n_pick = max(1, int(avail * frac))
            cur_gen = self._unmask_step(cur_gen, logits_gen, n_pick, gen)

        # Fill any leftover masks defensively
        rem = int(cur_gen.eq(self.mask_id).sum().item())
        if rem > 0:
            logits_gen = self._dream_logits(prompt_ids_base, cur_gen)
            cur_gen = self._unmask_step(cur_gen, logits_gen, rem, gen)

        final_text = self.tok.decode(cur_gen[0], skip_special_tokens=True).strip()
        return {
            "timesteps": t_list,
            "x_traj": x_traj,
            "logits_traj": logits_traj,
            "final_text": final_text,
        }

    def decode_1step_draft(self, gen_ids: Any, logits_cpu: Any) -> str:
        import torch

        logits_gen = logits_cpu.to(self.device)
        argmax_ids = logits_gen.argmax(dim=-1)
        filled = torch.where(gen_ids.eq(self.mask_id), argmax_ids, gen_ids)
        return self.tok.decode(filled[0], skip_special_tokens=True).strip()

    def run_4step_telescope(
        self, prompt_ids_base: Any, gen_start: Any, seed: int
    ) -> str:
        import torch

        gen = torch.Generator(device=self.device).manual_seed(seed + 777)
        cur = gen_start.clone()
        for k in range(4):
            avail = int(cur.eq(self.mask_id).sum().item())
            if avail == 0:
                break
            rem_steps = 4 - k
            n_pick = avail if rem_steps == 1 else max(1, math.ceil(avail / rem_steps))
            logits_gen = self._dream_logits(prompt_ids_base, cur)
            cur = self._unmask_step(cur, logits_gen, n_pick, gen)
        return self.tok.decode(cur[0], skip_special_tokens=True).strip()

    def run_branch_completion(
        self,
        prompt_ids_new: Any,
        gen_start: Any,
        s_star: int,
        steps: int,
        seed: int,
    ) -> str:
        """Splice partial tokens `gen_start` onto new prompt and unmask remaining schedule."""
        import torch

        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        cur = gen_start.clone()
        for s in range(s_star, steps):
            avail = int(cur.eq(self.mask_id).sum().item())
            if avail == 0:
                break
            t_cur = float(timesteps[s].item())
            t_next = float(timesteps[s + 1].item())
            logits_gen = self._dream_logits(prompt_ids_new, cur)
            if s == steps - 1:
                n_pick = avail
            else:
                frac = max(0.0, 1.0 - t_next / max(t_cur, 1e-6))
                n_pick = max(1, int(avail * frac))
            cur = self._unmask_step(cur, logits_gen, n_pick, gen)

        rem = int(cur.eq(self.mask_id).sum().item())
        if rem > 0:
            logits_gen = self._dream_logits(prompt_ids_new, cur)
            cur = self._unmask_step(cur, logits_gen, rem, gen)
        return self.tok.decode(cur[0], skip_special_tokens=True).strip()


def _load_done(jsonl_path: str) -> Tuple[List[Dict[str, Any]], set]:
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
            done.add((rec["probe_id"], round(float(rec["t_frac"]), 2)))
    return rows, done


def run_exp_a_discrete(
    out_dir: str,
    n_probes: int = 12,
    steps: int = 64,
    max_new_tokens: int = 64,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_probes = min(n_probes, 1)
        timesteps_sweep = [0.8, 0.4]
    else:
        timesteps_sweep = list(TIMESTEPS)

    probes = generate_discrete_probes(n=n_probes, seed=seed)
    jsonl_path = os.path.join(out_dir, "exp_a_discrete_records.jsonl")
    rows, done = _load_done(jsonl_path)

    prober = None
    judge = None
    if not mock:
        prober = DreamPhaseProber()
        judge = QwenTextJudge()

    t_start_wall = time.time()
    for p_idx, probe in enumerate(probes):
        if all((probe["id"], round(tf, 2)) in done for tf in timesteps_sweep):
            continue

        if mock:
            gt_valid = mock_phase_curve_draw("discrete", probe["id"], 0.0, "surface", seed=101)
            final_text = f"Mock story: {probe['col_a']} {probe['obj_a']} then {probe['col_b']} {probe['obj_b']}."
        else:
            p_base = prober.encode_prompt(probe["base_prompt"])
            p_surf = prober.encode_prompt(probe["surface_prompt"])
            p_topo = prober.encode_prompt(probe["topo_prompt"])
            traj = prober.run_base_trajectory(
                p_base, max_new_tokens=max_new_tokens, steps=steps, seed=probe["seed"]
            )
            final_text = traj["final_text"]
            gt_res = verify_discrete_base(final_text, probe)
            gt_valid = bool(gt_res["valid"])

        with open(jsonl_path, "a", encoding="utf-8") as out_fh:
            for t_frac in timesteps_sweep:
                key = (probe["id"], round(t_frac, 2))
                if key in done:
                    continue

                if mock:
                    acc1 = mock_phase_curve_draw("discrete", probe["id"], t_frac, "legibility_1step")
                    acc4 = mock_phase_curve_draw("discrete", probe["id"], t_frac, "legibility_4step")
                    pred_1step = gt_valid if acc1 else (not gt_valid)
                    pred_4step = gt_valid if acc4 else (not gt_valid)
                    surface_ok = mock_phase_curve_draw("discrete", probe["id"], t_frac, "surface")
                    topo_ok = mock_phase_curve_draw("discrete", probe["id"], t_frac, "topo")
                    rec = {
                        "probe_id": probe["id"],
                        "t_frac": round(t_frac, 2),
                        "t_actual": round(t_frac, 3),
                        "gt_valid": gt_valid,
                        "pred_1step": pred_1step,
                        "pred_4step": pred_4step,
                        "surface_ok": surface_ok,
                        "topo_ok": topo_ok,
                        "surface_pres": None,
                        "topo_pres": None,
                    }
                else:
                    # Dream schedule goes t=1.0 -> 0.0 linearly over `steps`
                    s_star = max(1, min(steps - 1, round(steps * (1.0 - t_frac))))
                    t_actual = round(float(traj["timesteps"][s_star]), 3)
                    gen_star = traj["x_traj"][s_star]

                    d1 = prober.decode_1step_draft(gen_star, traj["logits_traj"][s_star])
                    pred_1step, raw1 = judge.predict_satisfied(d1, probe)

                    d4 = prober.run_4step_telescope(p_base, gen_star, seed=probe["seed"])
                    pred_4step, raw4 = judge.predict_satisfied(d4, probe)

                    txt_surf = prober.run_branch_completion(
                        p_surf, gen_star, s_star, steps, seed=probe["seed"] + 11
                    )
                    res_surf = verify_discrete_surface(txt_surf, probe)

                    txt_topo = prober.run_branch_completion(
                        p_topo, gen_star, s_star, steps, seed=probe["seed"] + 22
                    )
                    res_topo = verify_discrete_topo(txt_topo, probe)

                    rec = {
                        "probe_id": probe["id"],
                        "t_frac": round(t_frac, 2),
                        "t_actual": t_actual,
                        "s_star": s_star,
                        "masked_frac": round(float(gen_star.eq(prober.mask_id).float().mean().item()), 3),
                        "gt_valid": gt_valid,
                        "pred_1step": pred_1step,
                        "pred_4step": pred_4step,
                        "raw_1step": raw1[:60],
                        "raw_4step": raw4[:60],
                        "surface_ok": bool(res_surf["valid"]),
                        "topo_ok": bool(res_topo["valid"]),
                        "surface_pres": None,
                        "topo_pres": None,
                        "final_snippet": final_text[:120],
                        "surf_snippet": txt_surf[:120],
                        "topo_snippet": txt_topo[:120],
                    }

                out_fh.write(json.dumps(rec) + "\n")
                out_fh.flush()
                rows.append(rec)
                done.add(key)

        print(f"[ExpA-Disc] Probe {p_idx + 1}/{len(probes)} ({probe['id']}) done | elapsed={time.time()-t_start_wall:.1f}s")

    summary = aggregate_phase_results(rows, modality="discrete_dream7b")
    summary["elapsed_sec"] = round(time.time() - t_start_wall, 2)
    summary["mock"] = mock
    with open(os.path.join(out_dir, "exp_a_discrete_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment A: Discrete Dream-7B Phase Diagram")
    parser.add_argument("--out-dir", type=str, default="results")
    parser.add_argument("--n-probes", type=int, default=12)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summary = run_exp_a_discrete(
        out_dir=args.out_dir,
        n_probes=args.n_probes,
        steps=args.steps,
        max_new_tokens=args.max_new_tokens,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
