"""Samplers for Pure AR, Pure DLM, TAPS, Static PoE, and Phase-Scheduled AR-Guided DLM.

GPU dependencies (`torch`, `transformers`) are lazy-imported inside model/sampling
functions so this module can be imported and unit-tested on CPU-only machines via
`align_shifted_logits_list` and `MockRunner`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple


@dataclass
class SamplerConfig:
    """Unified hyperparameters for all sampling baselines and guided methods."""

    method: str
    k: int = 8
    max_new_tokens: int = 128
    steps: int = 64
    temperature: float = 0.6
    top_p: float = 0.95
    temp_early: float = 0.9
    temp_late: float = 0.3
    phase_split: float = 0.4
    ar_weight: float = 0.5
    remask_ratio: float = 0.15
    remask_interval: int = 4
    lock_phase1_anchors: bool = True
    final_polish_steps: int = 4
    repair_temp: float = 0.25
    surprisal_threshold: float = 4.0
    alg: str = "entropy"


def align_shifted_logits_list(raw_logits: Sequence[Sequence[float]]) -> List[List[float]]:
    """Pure-Python reference for Dream/Qwen shifted logits alignment.

    Both Dream-v0-Instruct-7B (warm-started from Qwen2.5) and Qwen2.5-7B-Instruct
    emit predictions at position i-1 for token i. Shifting right by 1 ensures
    `aligned[i]` predicts token `x[i]` for all i >= 1.
    """
    if not raw_logits:
        return []
    return [list(raw_logits[0])] + [list(row) for row in raw_logits[:-1]]


def align_shifted_logits(raw_logits: Any) -> Any:
    """Align shifted next-token logits so position i predicts token x[:, i]."""
    import torch

    return torch.cat([raw_logits[:, :1], raw_logits[:, :-1]], dim=1)


def _apply_top_p_to_probs(probs: Any, top_p: float) -> Any:
    """Nucleus (top-p) filtering on a probability distribution [..., V]."""
    import torch

    if top_p >= 1.0 or top_p <= 0.0:
        return probs
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)
    remove_mask = (cum_probs - sorted_probs) > top_p
    sorted_probs = sorted_probs.masked_fill(remove_mask, 0.0)
    denom = sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    sorted_probs = sorted_probs / denom
    out = torch.zeros_like(probs)
    out.scatter_(-1, sorted_idx, sorted_probs)
    return out


def _sample_tokens_and_scores(
    logits: Any, temperature: float, top_p: float = 0.95, alg: str = "entropy"
) -> Tuple[Any, Any]:
    """Sample tokens and compute Dream-compatible unmasking confidence scores.

    Applies temperature scaling and top-p filtering before computing entropy/confidence,
    matching Dream-7B's official `sample_tokens` implementation.
    """
    import torch
    import torch.nn.functional as F

    if temperature <= 1e-5:
        probs = F.softmax(logits.float(), dim=-1)
        tokens = torch.argmax(probs, dim=-1)
    else:
        scaled = logits.float() / float(temperature)
        probs = F.softmax(scaled, dim=-1)
        probs = _apply_top_p_to_probs(probs, top_p)
        b, l, v = probs.shape
        tokens = torch.multinomial(probs.view(b * l, v), num_samples=1).view(b, l)

    if alg == "entropy":
        log_probs = torch.log(probs.clamp(min=1e-12))
        scores = (probs * log_probs).sum(dim=-1)
    else:
        scores = probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1)
    return tokens, scores


def _get_stop_token_ids(tokenizer: Any) -> List[int]:
    stop_ids: List[int] = []
    for attr in ("eos_token_id", "pad_token_id"):
        tid = getattr(tokenizer, attr, None)
        if tid is not None and int(tid) not in stop_ids:
            stop_ids.append(int(tid))
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        unk_id = getattr(tokenizer, "unk_token_id", None)
        for tok in ("<|im_end|>", "<|endoftext|>"):
            tid = tokenizer.convert_tokens_to_ids(tok)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in stop_ids:
                stop_ids.append(tid)
    return stop_ids


def _content_token_mask(gen_seq: Any, tokenizer: Any) -> Any:
    """Return boolean mask [B, L] covering tokens up to (not past) the first stop token."""
    import torch

    stop_ids = _get_stop_token_ids(tokenizer)
    if not stop_ids:
        return torch.ones_like(gen_seq, dtype=torch.bool)
    is_stop = torch.zeros_like(gen_seq, dtype=torch.bool)
    for sid in stop_ids:
        is_stop |= gen_seq == sid
    stop_cum = torch.cumsum(is_stop.long(), dim=-1)
    # Include tokens strictly before first stop token (exclude stop tokens & trailing padding)
    mask = stop_cum == 0
    # Guarantee at least 1 position if sequence starts with stop token
    empty_rows = mask.sum(dim=-1) == 0
    if empty_rows.any():
        mask[empty_rows, 0] = True
    return mask


def _compute_clean_mean_ar_surprisal(
    ar_wrapper: "QwenARWrapper", sequences: Any, prompt_len: int
) -> List[float]:
    import torch

    surprisal, _ = compute_ar_surprisal(ar_wrapper, sequences, prompt_len)
    valid = _content_token_mask(sequences[:, prompt_len:], ar_wrapper.tokenizer)
    denom = valid.sum(dim=-1).clamp(min=1).float()
    return [
        round(float(v), 4)
        for v in ((surprisal * valid.float()).sum(dim=-1) / denom).tolist()
    ]


class _BaseChatWrapper:
    """Shared chat formatting helper for Qwen2.5 and Dream-7B."""

    def __init__(self, model_name: str, device: str = "cuda"):
        self.model_name = model_name
        self.device = device
        self.tokenizer = None
        self.model = None

    def format_chat_prompt(self, prompt: str) -> str:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template"):
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"

    def encode_prompt(self, prompt: str) -> Tuple[Any, Any]:
        formatted = self.format_chat_prompt(prompt)
        enc = self.tokenizer(formatted, return_tensors="pt")
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    def decode_generation(self, token_ids: Any, prompt_len: int) -> List[str]:
        stop_ids = set(_get_stop_token_ids(self.tokenizer))

        texts: List[str] = []
        for row in token_ids:
            gen_ids = row[prompt_len:]
            if stop_ids:
                id_list = gen_ids.tolist() if hasattr(gen_ids, "tolist") else list(gen_ids)
                for idx, tok in enumerate(id_list):
                    if int(tok) in stop_ids:
                        gen_ids = gen_ids[:idx]
                        break
            txt = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            texts.append(txt.strip())
        return texts


class DreamDLMWrapper(_BaseChatWrapper):
    """Wrapper around Dream-org/Dream-v0-Instruct-7B (or compatible masked DLM)."""

    def __init__(
        self,
        model_name: str = "Dream-org/Dream-v0-Instruct-7B",
        device: str = "cuda",
    ):
        super().__init__(model_name=model_name, device=device)
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = (
            AutoModel.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )
        self.mask_token_id = self._resolve_mask_token_id()

    def _resolve_mask_token_id(self) -> int:
        gen_cfg = getattr(self.model, "generation_config", None)
        if gen_cfg is not None and getattr(gen_cfg, "mask_token_id", None) is not None:
            return int(gen_cfg.mask_token_id)
        if getattr(self.tokenizer, "mask_token_id", None) is not None:
            return int(self.tokenizer.mask_token_id)
        return 151666

    def forward_logits(self, x: Any, attention_mask: Optional[Any] = None) -> Any:
        import torch

        with torch.no_grad():
            if attention_mask is None:
                try:
                    outputs = self.model(x, attention_mask="full")
                except (TypeError, AttributeError):
                    outputs = self.model(x, attention_mask=torch.ones_like(x, dtype=torch.long))
            else:
                outputs = self.model(x, attention_mask=attention_mask)
            raw_logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            return align_shifted_logits(raw_logits)


class QwenARWrapper(_BaseChatWrapper):
    """Wrapper around Qwen/Qwen2.5-7B-Instruct (or compatible causal AR LLM)."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "cuda",
    ):
        super().__init__(model_name=model_name, device=device)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            )
            .to(device)
            .eval()
        )

    def forward_logits(self, x: Any, attention_mask: Optional[Any] = None) -> Any:
        import torch

        with torch.no_grad():
            if attention_mask is None:
                attention_mask = torch.ones_like(x, dtype=torch.long)
            outputs = self.model(x, attention_mask=attention_mask)
            raw_logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            return align_shifted_logits(raw_logits)


def compute_ar_surprisal(
    ar_wrapper: QwenARWrapper, x_hat: Any, prompt_len: int
) -> Tuple[Any, Any]:
    """Run one parallel AR pass on clean token draft `x_hat` [B, L].

    Returns:
      surprisal: [B, gen_len] where s_i = -log p_AR(x_hat_i | x_hat_<i)
      ar_logits_gen: [B, gen_len, V] aligned AR logits for generation positions.
    """
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        ar_logits = ar_wrapper.forward_logits(x_hat)
        ar_logits_gen = ar_logits[:, prompt_len:, :]
        targets = x_hat[:, prompt_len:].clamp(max=ar_logits_gen.size(-1) - 1)
        log_probs = F.log_softmax(ar_logits_gen.float(), dim=-1)
        token_log_probs = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        surprisal = -token_log_probs
        return surprisal, ar_logits_gen


def sample_ar(
    ar_wrapper: QwenARWrapper,
    prompt: str,
    k: int = 8,
    max_new_tokens: int = 128,
    temperature: float = 0.6,
    top_p: float = 0.95,
) -> List[Dict[str, Any]]:
    """Batched pure autoregressive baseline."""
    import torch

    input_ids, attention_mask = ar_wrapper.encode_prompt(prompt)
    prompt_len = input_ids.shape[1]
    batch_ids = input_ids.expand(k, -1)
    batch_mask = attention_mask.expand(k, -1)

    do_sample = temperature > 1e-5
    gen_kwargs: Dict[str, Any] = {
        "input_ids": batch_ids,
        "attention_mask": batch_mask,
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": ar_wrapper.tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(temperature)
        gen_kwargs["top_p"] = float(top_p)

    with torch.no_grad():
        sequences = ar_wrapper.model.generate(**gen_kwargs)
        mean_surp = _compute_clean_mean_ar_surprisal(ar_wrapper, sequences, prompt_len)

    texts = ar_wrapper.decode_generation(sequences, prompt_len)
    return [
        {
            "text": texts[i],
            "mean_ar_surprisal": round(float(mean_surp[i]), 4),
            "remask_frac": 0.0,
        }
        for i in range(k)
    ]


def sample_dlm(
    dlm_wrapper: DreamDLMWrapper,
    prompt: str,
    k: int = 8,
    max_new_tokens: int = 128,
    steps: int = 64,
    temp_early: float = 0.8,
    temp_late: Optional[float] = None,
    phase_split: float = 0.4,
    top_p: float = 0.95,
    alg: str = "entropy",
    ar_wrapper: Optional[QwenARWrapper] = None,
) -> List[Dict[str, Any]]:
    """Batched Pure DLM or TAPS (time-annealed temperature) masked diffusion sampler."""
    import torch

    if temp_late is None:
        temp_late = temp_early

    input_ids, _ = dlm_wrapper.encode_prompt(prompt)
    prompt_len = input_ids.shape[1]
    mask_id = dlm_wrapper.mask_token_id

    x = torch.full(
        (k, prompt_len + max_new_tokens),
        mask_id,
        dtype=torch.long,
        device=dlm_wrapper.device,
    )
    x[:, :prompt_len] = input_ids.expand(k, -1)

    timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=dlm_wrapper.device)

    with torch.no_grad():
        for step in range(steps):
            frac = step / max(1, steps)
            temp = temp_early if frac < phase_split else temp_late

            logits = dlm_wrapper.forward_logits(x)
            logits_gen = logits[:, prompt_len:, :].clone()
            if mask_id < logits_gen.size(-1):
                logits_gen[..., mask_id] = float("-inf")
            min_len_guard = min(12, logits_gen.size(1))
            for sid in _get_stop_token_ids(dlm_wrapper.tokenizer):
                if sid < logits_gen.size(-1):
                    logits_gen[:, :min_len_guard, sid] = float("-inf")

            cand_tokens, scores = _sample_tokens_and_scores(
                logits_gen, temperature=temp, top_p=top_p, alg=alg
            )

            x_gen = x[:, prompt_len:]
            masked = x_gen == mask_id
            scores = scores.masked_fill(~masked, float("-inf"))

            t_cur = float(timesteps[step].item())
            t_next = float(timesteps[step + 1].item())
            transfer_frac = 1.0 if step == steps - 1 else (1.0 - t_next / t_cur)

            for b in range(k):
                avail = int(masked[b].sum().item())
                if avail == 0:
                    continue
                n_pick = avail if step == steps - 1 else max(1, int(avail * transfer_frac))
                n_pick = min(n_pick, avail)
                if n_pick > 0:
                    _, top_idx = torch.topk(scores[b], k=n_pick)
                    x_gen[b, top_idx] = cand_tokens[b, top_idx]

        if ar_wrapper is not None:
            mean_surp = _compute_clean_mean_ar_surprisal(ar_wrapper, x, prompt_len)
        else:
            mean_surp = [None] * k

    texts = dlm_wrapper.decode_generation(x, prompt_len)
    return [
        {
            "text": texts[i],
            "mean_ar_surprisal": mean_surp[i],
            "remask_frac": 0.0,
        }
        for i in range(k)
    ]


def sample_ar_guided_dlm(
    dlm_wrapper: DreamDLMWrapper,
    ar_wrapper: QwenARWrapper,
    prompt: str,
    k: int = 8,
    max_new_tokens: int = 144,
    steps: int = 112,
    temp_early: float = 0.95,
    temp_late: float = 0.65,
    phase_split: float = 0.45,
    ar_weight: float = 0.5,
    remask_ratio: float = 0.10,
    remask_interval: int = 4,
    lock_phase1_anchors: bool = True,
    final_polish_steps: int = 4,
    top_p: float = 0.95,
    alg: str = "entropy",
    surprisal_threshold: float = 4.0,
    repair_temp: float = 0.25,
) -> List[Dict[str, Any]]:
    """Phase-scheduled AR-guided DLM (or left-frontier Static PoE when phase_split=0, remask_ratio=0)."""
    import math as _math
    import torch
    import torch.nn.functional as F

    input_ids, _ = dlm_wrapper.encode_prompt(prompt)
    prompt_len = input_ids.shape[1]
    mask_id = dlm_wrapper.mask_token_id

    x = torch.full(
        (k, prompt_len + max_new_tokens),
        mask_id,
        dtype=torch.long,
        device=dlm_wrapper.device,
    )
    x[:, :prompt_len] = input_ids.expand(k, -1)

    split_step = int(round(phase_split * steps))
    phase1_anchors = torch.zeros((k, max_new_tokens), dtype=torch.bool, device=dlm_wrapper.device)
    anchors_captured = False
    remask_counts = [0] * k
    timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=dlm_wrapper.device)
    static_poe_mode = phase_split <= 0.0 and remask_ratio <= 0.0 and ar_weight > 0.0

    with torch.no_grad():
        # Stage 1: Native Dream diffusion draft (or left-frontier Static PoE)
        for step in range(steps):
            in_phase2 = step >= split_step
            if in_phase2 and not anchors_captured:
                if lock_phase1_anchors:
                    phase1_anchors = x[:, prompt_len:] != mask_id
                anchors_captured = True

            temp = temp_late if in_phase2 else temp_early
            dlm_logits = dlm_wrapper.forward_logits(x)
            dlm_logits_gen = dlm_logits[:, prompt_len:, :].clone()
            if mask_id < dlm_logits_gen.size(-1):
                dlm_logits_gen[..., mask_id] = float("-inf")
            min_len_guard = min(12, dlm_logits_gen.size(1))
            for sid in _get_stop_token_ids(dlm_wrapper.tokenizer):
                if sid < dlm_logits_gen.size(-1):
                    dlm_logits_gen[:, :min_len_guard, sid] = float("-inf")

            x_gen = x[:, prompt_len:]
            masked = x_gen == mask_id

            if static_poe_mode:
                # Query AR strictly at the contiguous unmasked left frontier per row
                frontier_idx: List[int] = []
                for b in range(k):
                    mask_pos = torch.nonzero(masked[b], as_tuple=False)
                    p_b = int(mask_pos[0].item()) if mask_pos.numel() > 0 else max_new_tokens
                    frontier_idx.append(p_b)
                max_p = max(frontier_idx)
                ar_in = x[:, : prompt_len + max_p].clone()
                ar_attn = torch.zeros_like(ar_in, dtype=torch.long)
                for b, p_b in enumerate(frontier_idx):
                    ar_attn[b, : prompt_len + p_b] = 1
                ar_out = ar_wrapper.model(ar_in, attention_mask=ar_attn)
                raw_ar_logits = ar_out.logits if hasattr(ar_out, "logits") else ar_out[0]

                guided_logits = dlm_logits_gen.float().clone()
                for b, p_b in enumerate(frontier_idx):
                    if p_b < max_new_tokens:
                        v = min(guided_logits.size(-1), raw_ar_logits.size(-1))
                        dlm_lp = F.log_softmax(guided_logits[b, p_b, :v] / max(temp, 1e-5), dim=-1)
                        ar_lp = F.log_softmax(
                            raw_ar_logits[b, prompt_len + p_b - 1, :v].float() / max(temp, 1e-5),
                            dim=-1,
                        )
                        guided_logits[b, p_b, :v] = (1.0 - ar_weight) * dlm_lp + ar_weight * ar_lp
                        if mask_id < v:
                            guided_logits[b, p_b, mask_id] = float("-inf")
                cand_tokens, scores = _sample_tokens_and_scores(
                    guided_logits, temperature=1.0, top_p=top_p, alg=alg
                )
            else:
                cand_tokens, scores = _sample_tokens_and_scores(
                    dlm_logits_gen, temperature=temp, top_p=top_p, alg=alg
                )

            scores = scores.masked_fill(~masked, float("-inf"))
            t_cur = float(timesteps[step].item())
            t_next = float(timesteps[step + 1].item())
            transfer_frac = 1.0 if step == steps - 1 else (1.0 - t_next / t_cur)

            for b in range(k):
                avail = int(masked[b].sum().item())
                if avail == 0:
                    continue
                n_pick = avail if step == steps - 1 else max(1, int(avail * transfer_frac))
                n_pick = min(n_pick, avail)
                if n_pick > 0:
                    _, top_idx = torch.topk(scores[b], k=n_pick)
                    x_gen[b, top_idx] = cand_tokens[b, top_idx]

        # Stage 2: Phase-scheduled iterative AR-surprisal causal repair on the clean draft
        if remask_ratio > 0.0 and final_polish_steps > 0:
            x_clean = x.clone()
            substeps = 4
            for _ in range(final_polish_steps):
                surprisal, _ = compute_ar_surprisal(ar_wrapper, x_clean, prompt_len)
                x_gen = x[:, prompt_len:]
                content_mask = _content_token_mask(x_gen, dlm_wrapper.tokenizer)
                eligible = (x_gen != mask_id) & content_mask
                if lock_phase1_anchors:
                    eligible = eligible & (~phase1_anchors)

                any_remasked = False
                for b in range(k):
                    elig_b = eligible[b] & (surprisal[b] > surprisal_threshold)
                    n_elig = int(elig_b.sum().item())
                    if n_elig == 0:
                        continue
                    n_base = int(eligible[b].sum().item())
                    n_remask = min(12, max(1, int(round(remask_ratio * n_base))), n_elig)
                    elig_surp = surprisal[b].masked_fill(~elig_b, float("-inf"))
                    _, worst_idx = torch.topk(elig_surp, k=n_remask)
                    x_gen[b, worst_idx] = mask_id
                    remask_counts[b] += n_remask
                    any_remasked = True

                if not any_remasked:
                    break

                # Refill remasked conflict slots gradually in `substeps` AR-guided sub-steps
                for sub in range(substeps):
                    masked = x_gen == mask_id
                    if not masked.any():
                        break
                    dlm_logits = dlm_wrapper.forward_logits(x)
                    dlm_logits_gen = dlm_logits[:, prompt_len:, :].clone()
                    if mask_id < dlm_logits_gen.size(-1):
                        dlm_logits_gen[..., mask_id] = float("-inf")

                    _, ar_logits_gen = compute_ar_surprisal(ar_wrapper, x_clean, prompt_len)
                    v = min(dlm_logits_gen.size(-1), ar_logits_gen.size(-1))
                    dlm_lp = F.log_softmax(
                        dlm_logits_gen[..., :v].float() / max(repair_temp, 1e-5), dim=-1
                    )
                    ar_lp = F.log_softmax(
                        ar_logits_gen[..., :v].float() / max(repair_temp, 1e-5), dim=-1
                    )
                    guided_logits = (1.0 - ar_weight) * dlm_lp + ar_weight * ar_lp
                    if mask_id < v:
                        guided_logits[..., mask_id] = float("-inf")
                    # Never insert premature EOS/pad tokens inside repaired content slots
                    for sid in _get_stop_token_ids(dlm_wrapper.tokenizer):
                        if sid < v:
                            guided_logits[..., sid] = float("-inf")

                    cand_tokens, scores = _sample_tokens_and_scores(
                        guided_logits, temperature=1.0, top_p=top_p, alg=alg
                    )
                    scores = scores.masked_fill(~masked, float("-inf"))
                    rem_steps = substeps - sub
                    for b in range(k):
                        avail = int(masked[b].sum().item())
                        if avail == 0:
                            continue
                        n_pick = avail if rem_steps == 1 else max(1, _math.ceil(avail / rem_steps))
                        n_pick = min(n_pick, avail)
                        _, top_idx = torch.topk(scores[b], k=n_pick)
                        x_gen[b, top_idx] = cand_tokens[b, top_idx]
                        x_clean[b, prompt_len + top_idx] = cand_tokens[b, top_idx]

                x_clean = x.clone()

        mean_surp = _compute_clean_mean_ar_surprisal(ar_wrapper, x, prompt_len)

    texts = dlm_wrapper.decode_generation(x, prompt_len)
    return [
        {
            "text": texts[i],
            "mean_ar_surprisal": mean_surp[i],
            "remask_frac": round(remask_counts[i] / max(1, max_new_tokens), 4),
        }
        for i in range(k)
    ]


# ---------------------------------------------------------------------------
# Pure-Python MockRunner for Local CPU End-to-End Verification
# ---------------------------------------------------------------------------


_MOCK_FLAVORS = [
    "Quiet dusk settled over the scene while careful footsteps measured every turn.",
    "A cool breeze carried salt and iron across the threshold as light shifted.",
    "Shadows lengthened rapidly, forcing a sudden change of plan before midnight.",
    "Sparks drifted upward in thin ribbons while steady hands checked each knot.",
    "Rain tapped an uneven rhythm against glass as distant bells answered softly.",
    "Amber reflections trembled across wet wood while time seemed briefly suspended.",
    "Low clouds parted overhead, revealing a pale streak of silver horizon.",
    "Every detail snapped into sharp focus just as the final moment arrived.",
]


class MockRunner:
    """Deterministic zero-GPU simulator for testing the full falsification pipeline."""

    def __init__(self, seed: int = 123):
        self.seed = seed

    def _rng_for(self, task_name: str, item_id: str, method: str) -> random.Random:
        digest = hashlib.sha256(f"{self.seed}:{task_name}:{item_id}:{method}".encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def generate(
        self, task_name: str, item: Dict[str, Any], cfg: SamplerConfig
    ) -> List[Dict[str, Any]]:
        rng = self._rng_for(task_name, item["id"], cfg.method)
        method = cfg.method
        k = cfg.k

        if task_name == "countdown":
            return self._mock_countdown(item, method, k, rng)
        if task_name == "infill":
            return self._mock_infill(item, method, k, rng)
        raise ValueError(f"Unknown task for MockRunner: {task_name}")

    def _mock_countdown(
        self, item: Dict[str, Any], method: str, k: int, rng: random.Random
    ) -> List[Dict[str, Any]]:
        sols = item.get("sample_solutions", [])
        nums = item["numbers"]
        target = item["target"]

        # Method-dependent validity & mode diversity profile
        if method == "ar_guided_dlm":
            valid_prob, pool_size, surp, remask = 0.85, 6, 0.42, 0.14
        elif method.startswith("ar_t02"):
            valid_prob, pool_size, surp, remask = 0.85, 1, 0.35, 0.0
        elif method.startswith("ar_t06"):
            valid_prob, pool_size, surp, remask = 0.70, 2, 0.55, 0.0
        elif method.startswith("ar_t"):
            valid_prob, pool_size, surp, remask = 0.45, 3, 0.90, 0.0
        elif method.startswith("dlm_t02"):
            valid_prob, pool_size, surp, remask = 0.55, 2, 0.75, 0.0
        elif method.startswith("dlm"):
            valid_prob, pool_size, surp, remask = 0.35, 4, 1.15, 0.0
        elif method == "taps":
            valid_prob, pool_size, surp, remask = 0.50, 5, 0.95, 0.0
        elif method == "poe_static":
            valid_prob, pool_size, surp, remask = 0.75, 2, 0.45, 0.0
        else:
            valid_prob, pool_size, surp, remask = 0.85, 6, 0.42, 0.14

        out: List[Dict[str, Any]] = []
        pool = sols[: max(1, min(pool_size, len(sols)))]
        for i in range(k):
            if sols and rng.random() < valid_prob:
                expr = pool[i % len(pool)] if method == "ar_guided_dlm" else rng.choice(pool)
                text = f"Let's combine the numbers step by step. \\boxed{{{expr}}}"
            else:
                bad = f"{nums[0]} + {nums[1]} + {target + 3}"
                text = f"Trying an approach: Answer: {bad}"
            out.append(
                {
                    "text": text,
                    "mean_ar_surprisal": round(surp + rng.uniform(-0.05, 0.05), 4),
                    "remask_frac": round(remask, 4),
                }
            )
        return out

    def _mock_infill(
        self, item: Dict[str, Any], method: str, k: int, rng: random.Random
    ) -> List[Dict[str, Any]]:
        opening = item["opening"]
        closing = item["closing"]
        kws = item["required_keywords"]

        if method == "ar_guided_dlm":
            pass_prob, n_modes, surp, remask = 0.85, 6, 0.38, 0.15
        elif method.startswith("ar_t02"):
            pass_prob, n_modes, surp, remask = 0.45, 1, 0.30, 0.0
        elif method.startswith("ar_t"):
            pass_prob, n_modes, surp, remask = 0.35, 2, 0.65, 0.0
        elif method.startswith("dlm"):
            pass_prob, n_modes, surp, remask = 0.40, 4, 1.10, 0.0
        elif method == "taps":
            pass_prob, n_modes, surp, remask = 0.55, 5, 0.88, 0.0
        elif method == "poe_static":
            pass_prob, n_modes, surp, remask = 0.60, 2, 0.42, 0.0
        else:
            pass_prob, n_modes, surp, remask = 0.85, 6, 0.38, 0.15

        out: List[Dict[str, Any]] = []
        for i in range(k):
            flavor = _MOCK_FLAVORS[(i % max(1, n_modes)) % len(_MOCK_FLAVORS)]
            ok = rng.random() < pass_prob
            kw_clause = f"Along the path, the {kws[0]}, {kws[1]}, and {kws[2]} shaped every choice."
            if ok:
                body = (
                    f"{flavor} {kw_clause} Moments stretched carefully as events unfolded "
                    f"with quiet precision across the remaining minutes before anything could shift."
                )
                text = f"{opening} {body} {closing}"
            else:
                # Simulate missing closing anchor or missing keyword
                text = f"{opening} {flavor} {kws[0]} and {kws[1]} lingered briefly in the air."
            out.append(
                {
                    "text": text,
                    "mean_ar_surprisal": round(surp + rng.uniform(-0.05, 0.05), 4),
                    "remask_frac": round(remask, 4),
                }
            )
        return out
