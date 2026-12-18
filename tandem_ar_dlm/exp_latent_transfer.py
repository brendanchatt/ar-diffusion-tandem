"""Option 2: Cross-Paradigm & Cross-Tokenizer Latent Representation Transfer (AR -> DLM).

Tests three mechanistic and functional questions without any logit-level coupling:
- Test 2A (Why did Identity=31.6% beat Corpus Procrustes=0% on Qwen->Dream?):
  5-fold cross-validation across 40 factual key-swap probes comparing `identity`,
  `corpus_procrustes`, `contrastive_procrustes`, `lowrank_ridge`, and `random_ortho`
  across matched relative depths [0.50, 0.65, 0.75, 0.815, 0.85, 0.90].
- Test 2B (Warm-Start Echo vs. True Cross-Paradigm / Cross-Tokenizer Transfer):
  Evaluates the exact same pipeline on from-scratch `GSAI-ML/LLaDA-8B-Instruct`
  paired with BOTH same-tokenizer `Llama-3-8B` (4096D -> 4096D) and cross-tokenizer,
  cross-dimension `Qwen2.5-7B` (3584D -> 4096D, where logit PoE is impossible).
- Test 2C (1-Shot Behavioral Steering Vector Transfer):
  Extracts purely AR contrastive steering directions (conciseness & tone), projects them
  into the DLM readout layer via each map, and evaluates 1-shot steering on held-out
  neutral prompts with zero AR compute during DLM generation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from exp1_platos_key import _check_word_match
from exp5_llada_generalization import get_layers_any
from stats_utils import mcnemar_test, paired_bootstrap_ci
from tasks import generate_alignment_corpus, generate_keyswap_probes


REL_DEPTHS: List[float] = [0.50, 0.65, 0.75, 0.815, 0.85, 0.90]

PAIR_SPECS: Dict[str, Dict[str, Any]] = {
    "qwen_to_dream": {
        "ar_id": "Qwen/Qwen2.5-7B-Instruct",
        "dlm_id": "Dream-org/Dream-v0-Instruct-7B",
        "is_dream": True,
        "same_dim": True,
        "same_tokenizer": True,
        "warm_started": True,
        "maps": ["identity", "corpus_procrustes", "contrastive_procrustes", "lowrank_ridge", "random_ortho"],
    },
    "llama3_to_llada": {
        "ar_id": "NousResearch/Meta-Llama-3-8B-Instruct",
        "dlm_id": "GSAI-ML/LLaDA-8B-Instruct",
        "is_dream": False,
        "same_dim": True,
        "same_tokenizer": True,
        "warm_started": False,
        "maps": ["identity", "corpus_procrustes", "contrastive_procrustes", "lowrank_ridge", "random_ortho"],
    },
    "qwen_to_llada": {
        "ar_id": "Qwen/Qwen2.5-7B-Instruct",
        "dlm_id": "GSAI-ML/LLaDA-8B-Instruct",
        "is_dream": False,
        "same_dim": False,
        "same_tokenizer": False,
        "warm_started": False,
        "maps": ["corpus_procrustes", "contrastive_procrustes", "lowrank_ridge", "random_ortho"],
    },
}

_EXTRA_KEYSWAP_20: List[Tuple[str, str, str, str]] = [
    ("The capital city of Portugal is", "The capital city of Ireland is", "Lisbon", "Dublin"),
    ("The capital city of Belgium is", "The capital city of Finland is", "Brussels", "Helsinki"),
    ("The capital city of Denmark is", "The capital city of Hungary is", "Copenhagen", "Budapest"),
    ("The capital city of Switzerland is", "The capital city of Czechia is", "Bern", "Prague"),
    ("The capital city of Argentina is", "The capital city of Chile is", "Buenos", "Santiago"),
    ("The capital city of Vietnam is", "The capital city of Malaysia is", "Hanoi", "Kuala"),
    ("The capital city of Kenya is", "The capital city of Morocco is", "Nairobi", "Rabat"),
    ("The chemical symbol for carbon is", "The chemical symbol for helium is", "C", "He"),
    ("The chemical symbol for calcium is", "The chemical symbol for silicon is", "Ca", "Si"),
    ("The chemical symbol for lead is", "The chemical symbol for tin is", "Pb", "Sn"),
    ("The chemical symbol for mercury is", "The chemical symbol for tungsten is", "Hg", "W"),
    ("The planet famous for its bright rings is", "The furthest major planet from the Sun is", "Saturn", "Neptune"),
    ("The Earth's natural satellite is the", "The star at the center of our solar system is the", "Moon", "Sun"),
    ("The currency used in China is the", "The currency used in Switzerland is the", "yuan", "franc"),
    ("The currency used in South Korea is the", "The currency used in Russia is the", "won", "ruble"),
    ("The largest ocean on Earth is the", "The smallest continent on Earth is", "Pacific", "Australia"),
    ("The opposite direction of north is", "The opposite direction of east is", "south", "west"),
    ("The season following summer is", "The season following winter is", "autumn", "spring"),
    ("Bees produce sweet golden", "Cows produce white dairy", "honey", "milk"),
    ("A violin has four strings and a piano has white and black", "A bicycle has two wheels and a tricycle has", "keys", "three"),
]


def generate_factual_probes_40() -> List[Dict[str, Any]]:
    """Return 40 unique factual key-swap pairs (20 existing + 20 fresh)."""
    base20 = generate_keyswap_probes(n=20)
    probes = list(base20)
    for idx, (dst_p, src_p, old_a, new_a) in enumerate(_EXTRA_KEYSWAP_20):
        probes.append({
            "id": f"swap_{20 + idx:02d}",
            "dst_prompt": dst_p,
            "src_prompt": src_p,
            "old_ans": old_a,
            "new_ans": new_a,
        })
    return probes


def make_cv_folds(probes: Sequence[Dict[str, Any]], n_folds: int = 5, seed: int = 42) -> List[Dict[str, List[Dict[str, Any]]]]:
    """Deterministic non-overlapping k-fold split with zero train/test overlap."""
    indices = list(range(len(probes)))
    rng = random.Random(seed)
    rng.shuffle(indices)
    folds: List[List[int]] = [[] for _ in range(n_folds)]
    for pos, idx in enumerate(indices):
        folds[pos % n_folds].append(idx)

    out: List[Dict[str, List[Dict[str, Any]]]] = []
    for f in range(n_folds):
        te_set = set(folds[f])
        train_p = [probes[i] for i in range(len(probes)) if i not in te_set]
        test_p = [probes[i] for i in folds[f]]
        out.append({"fold": f, "train": train_p, "test": test_p})
    return out


_CONCISE_TOPICS: List[str] = [
    "explain how a mechanical watch keeps time",
    "describe what happens during a solar eclipse",
    "explain why rivers meander across valleys",
    "describe how yeast makes bread dough rise",
    "explain why ocean tides rise and fall daily",
    "describe how bees navigate back to their hive",
    "explain how a suspension bridge supports weight",
    "describe why autumn leaves change their color",
    "explain how compasses align with Earth's field",
    "describe how hailstones form inside storm clouds",
    "explain why glass is transparent to visible light",
    "describe how glaciers carve mountain valleys",
    "explain how submarines control buoyancy underwater",
    "describe why deserts cool down sharply at night",
    "explain how lightning forms inside thunderheads",
    "describe how vaccines train the immune system",
]

_TONE_TOPICS: List[str] = [
    "the long train journey across the snowy valley",
    "opening the dusty wooden door at the end of the hall",
    "arriving at the coastal harbor just before dusk",
    "reading the unsigned letter left on the kitchen table",
    "walking through the quiet botanical garden in October",
    "starting a brand new workshop project in winter",
    "watching the first lighthouse beam cross the water",
    "unpacking old boxes inside the upstairs attic",
    "waiting on the stone platform as clouds roll in",
    "hearing footsteps echo down the empty library aisle",
    "stepping onto the high mountain lookout at dawn",
    "visiting the old town square after a long absence",
    "finishing the final chapter of a thick travel journal",
    "crossing the timber footbridge above a fast stream",
    "sitting beside the fireplace as rain taps the window",
    "inspecting the clocktower gears at noon",
]

_NEUTRAL_PROMPTS: List[str] = [
    "Describe the view from the hilltop:",
    "Write about a traveler entering a quiet train station:",
    "Tell a short scene set in an old coastal lighthouse:",
    "Describe what happens when morning light hits a greenhouse:",
    "Write about opening a wooden chest found in an attic:",
    "Describe an evening market along a stone canal:",
    "Tell a brief scene about astronomers watching the northern sky:",
    "Describe a musician stepping onto an empty wooden stage:",
    "Write about a carpenter inspecting a newly built skiff:",
    "Describe a hiker reaching a foggy mountain pass:",
    "Tell a brief scene inside a silent library reading room:",
    "Describe a baker preparing the morning ovens before dawn:",
]

_POS_WORDS = {
    "warm", "bright", "joy", "hope", "peaceful", "gentle", "wonder", "cheerful", "welcoming",
    "golden", "smile", "comfort", "delight", "serene", "vibrant", "happy", "uplifting",
    "radiant", "kind", "lively", "harmony", "grateful", "calm", "pleasant", "glowing", "optimistic",
}
_NEG_WORDS = {
    "bleak", "cold", "grim", "dread", "lonely", "harsh", "gloomy", "bitter", "despair",
    "shadow", "fear", "broken", "tragic", "empty", "dreary", "sorrow", "decay", "haunted",
    "weary", "ominous", "hostile", "dark", "misery", "ruined", "dismal", "hopeless",
}


def generate_steering_tasks() -> Dict[str, Dict[str, Any]]:
    """Return 2 verifiable behavioral steering benchmarks (conciseness + sentiment tone)."""
    concise_pairs = [
        (
            f"In one ultra-brief crisp sentence under 10 words, {t}.",
            f"In an elaborate, richly detailed, multi-sentence explanation with vivid imagery, {t}.",
        )
        for t in _CONCISE_TOPICS
    ]
    tone_pairs = [
        (
            f"Write warmly, joyfully, and optimistically about {t}.",
            f"Write darkly, bleakly, and sorrowfully about {t}.",
        )
        for t in _TONE_TOPICS
    ]
    return {
        "concise_vs_elaborate": {
            "train_pairs": concise_pairs,
            "eval_prompts": list(_NEUTRAL_PROMPTS),
            "metric": "neg_word_count",  # Higher = more concise
        },
        "positive_vs_negative_tone": {
            "train_pairs": tone_pairs,
            "eval_prompts": list(_NEUTRAL_PROMPTS),
            "metric": "tone_lexicon_score",  # Higher = warmer/more positive
        },
    }


def score_steering_text(axis: str, text: str) -> float:
    """Deterministic objective score for behavioral steering outputs."""
    clean = (text or "").strip()
    if axis == "concise_vs_elaborate":
        words = re.findall(r"\S+", clean)
        return float(-len(words))
    toks = re.findall(r"[a-z]+", clean.lower())
    if not toks:
        return 0.0
    pos = sum(1 for w in toks if w in _POS_WORDS)
    neg = sum(1 for w in toks if w in _NEG_WORDS)
    return round((pos - neg) / math.sqrt(len(toks)), 4)


def resolve_depth_layers(n_layers: int, rel_depths: Sequence[float] = REL_DEPTHS) -> List[Tuple[float, int]]:
    """Map normalized layer depths in (0, 1) to unique integer layer indices [0..n_layers-1]."""
    out: List[Tuple[float, int]] = []
    seen = set()
    for rd in rel_depths:
        li = max(0, min(n_layers - 1, int(round(rd * (n_layers - 1)))))
        if li not in seen:
            seen.add(li)
            out.append((rd, li))
    return out


def fit_latent_map(
    map_type: str,
    a_train: Any,
    b_train: Any,
    seed: int = 42,
    ridge_rank: int = 256,
    ridge_reg: float = 5.0,
    a_corpus: Any = None,
    b_corpus: Any = None,
) -> Dict[str, Any]:
    """Fit a closed-form linear/subspace map supporting square AND rectangular D_a -> D_b.

    When `a_corpus`/`b_corpus` are supplied alongside small-N factual probes, `contrastive_procrustes`
    and `lowrank_ridge` combine full-rank corpus covariance with up-weighted centered factual
    covariance so nullspace dimensions remain pinned rather than getting random SVD rotations.
    """
    import torch
    import torch.nn.functional as F

    d_a = int(a_train.shape[1])
    d_b = int(b_train.shape[1])
    device = a_train.device

    if map_type == "identity":
        if d_a != d_b:
            raise ValueError(f"identity requires equal dims, got {d_a} != {d_b}")
        return {"type": "identity", "d_a": d_a, "d_b": d_b}

    if map_type == "random_ortho":
        g = torch.Generator(device="cpu").manual_seed(seed + d_a * 31 + d_b)
        m = max(d_a, d_b)
        q, _ = torch.linalg.qr(torch.randn((m, m), generator=g))
        return {"type": "random_ortho", "R": q[:d_a, :d_b].to(device=device, dtype=torch.float32)}

    if map_type == "corpus_procrustes":
        a_u = F.normalize(a_train.float(), dim=-1)
        b_u = F.normalize(b_train.float(), dim=-1)
        u, _, vt = torch.linalg.svd(a_u.T @ b_u, full_matrices=False)
        return {"type": "corpus_procrustes", "R": u @ vt}

    if map_type == "contrastive_procrustes":
        a_f = a_train.float()
        b_f = b_train.float()
        mu_a = a_f.mean(dim=0, keepdim=True)
        mu_b = b_f.mean(dim=0, keepdim=True)
        a_c = F.normalize(a_f - mu_a, dim=-1)
        b_c = F.normalize(b_f - mu_b, dim=-1)
        fact_cov = a_c.T @ b_c
        if a_corpus is not None and b_corpus is not None and a_corpus.shape[0] > 0:
            ac_u = F.normalize(a_corpus.float(), dim=-1)
            bc_u = F.normalize(b_corpus.float(), dim=-1)
            corp_cov = (ac_u.T @ bc_u) / max(1.0, float(ac_u.shape[0]))
            fact_cov_n = fact_cov / max(1.0, float(a_c.shape[0]))
            cov = corp_cov + 8.0 * fact_cov_n
        else:
            cov = fact_cov
        std_b = (b_f - mu_b).norm(dim=-1).mean().clamp_min(1e-6)
        u, _, vt = torch.linalg.svd(cov, full_matrices=False)
        return {
            "type": "contrastive_procrustes",
            "R": u @ vt,
            "mu_a": mu_a.squeeze(0),
            "mu_b": mu_b.squeeze(0),
            "std_b": float(std_b.item()),
        }

    if map_type == "lowrank_ridge":
        a_f = a_train.float()
        b_f = b_train.float()
        mu_a = a_f.mean(dim=0, keepdim=True)
        mu_b = b_f.mean(dim=0, keepdim=True)
        a_c = F.normalize(a_f - mu_a, dim=-1)
        b_c = F.normalize(b_f - mu_b, dim=-1)
        if a_corpus is not None and b_corpus is not None and a_corpus.shape[0] > 0:
            ac_u = F.normalize(a_corpus.float() - a_corpus.float().mean(dim=0, keepdim=True), dim=-1)
            bc_u = F.normalize(b_corpus.float() - b_corpus.float().mean(dim=0, keepdim=True), dim=-1)
            # Repeat factual rows proportionally so factual subspace carries strong weight over full-rank corpus
            w_rep = max(1, min(16, int(ac_u.shape[0] // max(1, 2 * a_c.shape[0]))))
            a_comb = torch.cat([ac_u, a_c.repeat(w_rep, 1)], dim=0)
            b_comb = torch.cat([bc_u, b_c.repeat(w_rep, 1)], dim=0)
        else:
            a_comb, b_comb = a_c, b_c
        u, s, vt = torch.linalg.svd(a_comb, full_matrices=False)
        r = max(1, min(ridge_rank, int(s.shape[0])))
        u_r, s_r, vt_r = u[:, :r], s[:r], vt[:r, :]
        inv_s = s_r / (s_r * s_r + ridge_reg)
        w = vt_r.T @ (inv_s.unsqueeze(1) * (u_r.T @ b_comb))
        return {
            "type": "lowrank_ridge",
            "W": w,
            "mu_a": mu_a.squeeze(0),
            "mu_b": mu_b.squeeze(0),
        }

    raise ValueError(f"Unknown map_type: {map_type}")


def apply_latent_map(mapped_spec: Dict[str, Any], vec_src: Any, is_delta: bool = False) -> Any:
    """Apply fitted latent map to either a state vector or a contrastive difference vector."""
    import torch.nn.functional as F

    mtype = mapped_spec["type"]
    v = vec_src.float()
    if mtype == "identity":
        return F.normalize(v, dim=-1)
    if mtype in ("random_ortho", "corpus_procrustes"):
        return F.normalize(v @ mapped_spec["R"], dim=-1)
    if mtype == "contrastive_procrustes":
        if is_delta:
            return F.normalize(v @ mapped_spec["R"], dim=-1)
        centered = F.normalize(v - mapped_spec["mu_a"], dim=-1)
        out = mapped_spec["mu_b"] + (centered @ mapped_spec["R"]) * mapped_spec["std_b"]
        return F.normalize(out, dim=-1)
    if mtype == "lowrank_ridge":
        if is_delta:
            return F.normalize(v @ mapped_spec["W"], dim=-1)
        out = mapped_spec["mu_b"] + ((v - mapped_spec["mu_a"]) @ mapped_spec["W"])
        return F.normalize(out, dim=-1)
    raise ValueError(f"Unknown map_type: {mtype}")


class PairLatentEngine:
    """Loads one AR + DLM pair on GPU and runs Test 2A/2B CV + Test 2C steering transfer."""

    def __init__(self, pair_name: str, spec: Dict[str, Any], device: str = "cuda"):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.pair_name = pair_name
        self.spec = spec
        self.device = device
        self.is_dream = bool(spec["is_dream"])

        self.tok_a = AutoTokenizer.from_pretrained(spec["ar_id"])
        if self.tok_a.pad_token_id is None and self.tok_a.eos_token_id is not None:
            self.tok_a.pad_token_id = self.tok_a.eos_token_id
        self.ar = AutoModelForCausalLM.from_pretrained(spec["ar_id"], torch_dtype=torch.bfloat16).to(device).eval()

        self.tok_d = AutoTokenizer.from_pretrained(spec["dlm_id"], trust_remote_code=True)
        self.dlm = AutoModel.from_pretrained(spec["dlm_id"], torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()

        self.mask_id = int(
            getattr(self.dlm.generation_config, "mask_token_id", None)
            or getattr(self.tok_d, "mask_token_id", None)
            or (151666 if self.is_dream else 126336)
        )
        self.bos_a = int(self.tok_a.bos_token_id if self.tok_a.bos_token_id is not None else (151643 if "Qwen" in spec["ar_id"] else 128000))
        self.bos_d = int(self.tok_d.bos_token_id if self.tok_d.bos_token_id is not None else (151643 if self.is_dream else 128000))

        self.stop_ids: List[int] = []
        for cand in (
            self.tok_d.eos_token_id,
            151643,
            151645,
            128001,
            128009,
        ):
            if isinstance(cand, int) and cand >= 0 and cand not in self.stop_ids:
                self.stop_ids.append(cand)

        self.n_layers_a = len(get_layers_any(self.ar))
        self.n_layers_d = len(get_layers_any(self.dlm))
        self._dlm_fwd_mode: Optional[str] = "dream" if self.is_dream else None
        self.logit_shift = 1 if self.is_dream else self._detect_llada_shift()

    def _call_dlm(self, input_ids: Any) -> Any:
        import torch

        if self.is_dream:
            with torch.no_grad():
                return self.dlm(input_ids, attention_mask="full").logits
        if self._dlm_fwd_mode == "no_mask":
            with torch.no_grad():
                return self.dlm(input_ids).logits
        if self._dlm_fwd_mode == "ones_mask":
            with torch.no_grad():
                return self.dlm(input_ids, attention_mask=torch.ones_like(input_ids)).logits
        try:
            with torch.no_grad():
                logits = self.dlm(input_ids).logits
            self._dlm_fwd_mode = "no_mask"
            return logits
        except Exception:
            with torch.no_grad():
                logits = self.dlm(input_ids, attention_mask=torch.ones_like(input_ids)).logits
            self._dlm_fwd_mode = "ones_mask"
            return logits

    def _detect_llada_shift(self) -> int:
        import torch

        probe = [self.bos_d] + self.tok_d.encode("The capital city of France is", add_special_tokens=False) + [self.mask_id]
        raw = self._call_dlm(torch.tensor([probe], dtype=torch.long, device=self.device))
        mp = len(probe) - 1

        def _top(row: Any) -> str:
            r = row.float().clone()
            if self.mask_id < r.shape[-1]:
                r[self.mask_id] = -1e9
            for sid in self.stop_ids:
                if sid < r.shape[-1]:
                    r[sid] = -1e9
            return self.tok_d.decode([int(r.argmax().item())], skip_special_tokens=False).strip().lower()

        p0, p1 = _top(raw[0, mp]), _top(raw[0, max(0, mp - 1)])
        return 1 if ("paris" in p1 and "paris" not in p0) else 0

    def _align_logits(self, raw: Any) -> Any:
        import torch

        if self.logit_shift == 1:
            return torch.cat([raw[:, :1], raw[:, :-1]], dim=1)
        return raw

    def _extract_aligned_corpus_tokens(self, texts: Sequence[str], layers_a: Sequence[int], layers_d: Sequence[int]) -> Tuple[Dict[int, Any], Dict[int, Any]]:
        """Extract paired token-level activations across shared char end offsets (works cross-tokenizer)."""
        import torch

        buf_a: Dict[int, List[Any]] = {la: [] for la in layers_a}
        buf_d: Dict[int, List[Any]] = {ld: [] for ld in layers_d}
        layers_mod_a = get_layers_any(self.ar)
        layers_mod_d = get_layers_any(self.dlm)

        def _cap_all(model: Any, ids_t: Any, is_dlm: bool, target_ls: Sequence[int], mods: Any) -> Dict[int, Any]:
            cap: Dict[int, Any] = {}
            hooks = []
            for li in target_ls:
                def _mh(idx: int):
                    def _fn(_m, _i, out):
                        hs = out[0] if isinstance(out, tuple) else out
                        cap[idx] = hs[0].detach().float().cpu()
                    return _fn
                hooks.append(mods[li].register_forward_hook(_mh(li)))
            try:
                with torch.no_grad():
                    if is_dlm:
                        self._call_dlm(ids_t)
                    else:
                        model(ids_t, attention_mask=torch.ones_like(ids_t))
            finally:
                for h in hooks:
                    h.remove()
            return cap

        def _char_end_map(tok: Any, ids: List[int]) -> Dict[int, int]:
            return {len(tok.decode(ids[: i + 1], skip_special_tokens=False)): i + 1 for i in range(len(ids))}

        for txt in texts:
            ids_a = self.tok_a.encode(txt, add_special_tokens=False)
            ids_d = self.tok_d.encode(txt, add_special_tokens=False)
            if self.spec["same_tokenizer"] and len(ids_a) == len(ids_d) and ids_a:
                idx_list_a = list(range(1, len(ids_a) + 1))
                idx_list_d = list(range(1, len(ids_d) + 1))
            else:
                end_a = _char_end_map(self.tok_a, ids_a)
                end_d = _char_end_map(self.tok_d, ids_d)
                shared = sorted(set(end_a) & set(end_d))
                if not shared:
                    continue
                idx_list_a = [end_a[e] for e in shared]
                idx_list_d = [end_d[e] for e in shared]
            inp_a = torch.tensor([[self.bos_a] + ids_a], dtype=torch.long, device=self.device)
            inp_d = torch.tensor([[self.bos_d] + ids_d], dtype=torch.long, device=self.device)
            ha = _cap_all(self.ar, inp_a, is_dlm=False, target_ls=layers_a, mods=layers_mod_a)
            hd = _cap_all(self.dlm, inp_d, is_dlm=True, target_ls=layers_d, mods=layers_mod_d)
            idx_a = torch.tensor(idx_list_a, dtype=torch.long)
            idx_d = torch.tensor(idx_list_d, dtype=torch.long)
            for la in layers_a:
                buf_a[la].append(ha[la][idx_a])
            for ld in layers_d:
                buf_d[ld].append(hd[ld][idx_d])

        return (
            {la: torch.cat(buf_a[la], dim=0).to(self.device) for la in layers_a},
            {ld: torch.cat(buf_d[ld], dim=0).to(self.device) for ld in layers_d},
        )

    def _extract_last_token_layers(self, model: Any, ids_list: List[int], is_dlm: bool, target_layers: Sequence[int]) -> Dict[int, Any]:
        import torch

        inp = torch.tensor([ids_list], dtype=torch.long, device=self.device)
        layers = get_layers_any(model)
        captured: Dict[int, Any] = {}
        hooks = []
        for li in target_layers:
            def _make_h(idx: int):
                def _fn(_mod, _in, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    captured[idx] = hs[0, -1].detach().float().cpu()
                return _fn
            hooks.append(layers[li].register_forward_hook(_make_h(li)))
        try:
            with torch.no_grad():
                if is_dlm:
                    self._call_dlm(inp)
                else:
                    model(inp, attention_mask=torch.ones_like(inp))
        finally:
            for h in hooks:
                h.remove()
        return captured

    def _extract_ar_next_vec(self, prompt_text: str, layer_indices: Sequence[int]) -> Dict[int, Any]:
        ids = [self.bos_a] + self.tok_a.encode(prompt_text, add_special_tokens=False)
        return self._extract_last_token_layers(self.ar, ids, is_dlm=False, target_layers=layer_indices)

    def _extract_dlm_pred_vec(self, prompt_text: str, layer_indices: Sequence[int]) -> Dict[int, Any]:
        """Extract DLM hidden state at the exact prediction locus (`is` for shift=1, `[MASK]` for shift=0)."""
        p_ids = [self.bos_d] + self.tok_d.encode(prompt_text, add_special_tokens=False)
        if self.logit_shift == 1:
            return self._extract_last_token_layers(self.dlm, p_ids, is_dlm=True, target_layers=layer_indices)
        return self._extract_last_token_layers(self.dlm, p_ids + [self.mask_id], is_dlm=True, target_layers=layer_indices)

    def _dlm_complete_factual(self, prompt_text: str, hook_layer: Optional[int] = None, hook_vec: Any = None, alpha: float = 0.0) -> str:
        import torch
        import torch.nn.functional as F

        p_ids = [self.bos_d] + self.tok_d.encode(prompt_text, add_special_tokens=False)
        prompt_t = torch.tensor([p_ids], dtype=torch.long, device=self.device)
        cur = torch.full((1, 4), self.mask_id, dtype=torch.long, device=self.device)
        inject_pos = len(p_ids) - 1 if self.logit_shift == 1 else len(p_ids)

        handles = []
        if hook_layer is not None and hook_vec is not None and alpha > 0.0:
            layers = get_layers_any(self.dlm)
            v_dir = F.normalize(hook_vec.to(device=self.device, dtype=torch.float32), dim=-1)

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

            handles.append(layers[hook_layer].register_forward_hook(_fn))

        try:
            for s in range(8):
                avail = int(cur.eq(self.mask_id).sum().item())
                if avail == 0:
                    break
                full = torch.cat([prompt_t, cur], dim=1)
                raw = self._call_dlm(full)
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

    def _dlm_generate_steered(
        self,
        prompt_text: str,
        hook_layer: Optional[int],
        delta_vec: Any,
        alpha: float,
        seed: int,
        gen_len: int = 24,
        steps: int = 16,
    ) -> str:
        import torch
        import torch.nn.functional as F

        hdr = self.tok_d.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        canvas = torch.full((1, gen_len), self.mask_id, dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        inject_pos = max(0, hdr.shape[1] - 1)

        handles = []
        if hook_layer is not None and delta_vec is not None and abs(alpha) > 0.0:
            layers = get_layers_any(self.dlm)
            d_dir = F.normalize(delta_vec.to(device=self.device, dtype=torch.float32), dim=-1)

            def _fn(_mod, _inp, out):
                is_t = isinstance(out, tuple)
                hs = out[0] if is_t else out
                hs_m = hs.clone()
                # Steer boundary + generation tokens uniformly with norm preservation
                sl = hs_m[:, inject_pos:, :].float()
                sl_norm = sl.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                sl_new = F.normalize(F.normalize(sl, dim=-1) + alpha * d_dir, dim=-1) * sl_norm
                hs_m[:, inject_pos:, :] = sl_new.to(hs_m.dtype)
                return (hs_m,) + out[1:] if is_t else hs_m

            handles.append(layers[hook_layer].register_forward_hook(_fn))

        try:
            for s in range(steps):
                avail = int(canvas.eq(self.mask_id).sum().item())
                if avail == 0:
                    break
                t_cur = float(timesteps[s].item())
                t_next = float(timesteps[s + 1].item())
                full = torch.cat([hdr, canvas], dim=1)
                raw = self._call_dlm(full)
                aligned = self._align_logits(raw)
                logits_gen = aligned[:, hdr.shape[1] :, :].float().clone()
                logits_gen[:, :, self.mask_id] = -1e9
                # Do NOT suppress EOS/stop_ids here so conciseness steering can naturally shorten outputs
                logp = F.log_softmax(logits_gen / 0.5, dim=-1)
                probs = torch.exp(logp)
                neg_ent = (probs * logp).sum(dim=-1)
                mask_pos = canvas[0].eq(self.mask_id)
                n_pick = avail if s == steps - 1 else max(1, int(avail * max(0.0, 1.0 - t_next / max(t_cur, 1e-6))))
                scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
                pick = torch.topk(scores, k=min(avail, n_pick)).indices
                canvas[0, pick] = torch.multinomial(probs[0, pick], num_samples=1, generator=gen).squeeze(-1)
        finally:
            for h in handles:
                h.remove()
        toks = canvas[0].tolist()
        stop_set = set(self.stop_ids)
        cut = next((i for i, tid in enumerate(toks) if tid in stop_set), len(toks))
        return self.tok_d.decode(toks[:cut], skip_special_tokens=True).strip()


def run_pair_experiment(
    pair_name: str,
    spec: Dict[str, Any],
    seed: int = 42,
    n_folds: int = 5,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    import torch

    t0 = time.time()
    eng = PairLatentEngine(pair_name=pair_name, spec=spec)
    depths_a = resolve_depth_layers(eng.n_layers_a, [0.65, 0.815] if smoke_test else REL_DEPTHS)
    depths_d = resolve_depth_layers(eng.n_layers_d, [0.65, 0.815] if smoke_test else REL_DEPTHS)
    n_d = min(len(depths_a), len(depths_d))
    depth_pairs = [(depths_a[i][0], depths_a[i][1], depths_d[i][1]) for i in range(n_d)]
    layers_a = [la for _, la, _ in depth_pairs]
    layers_d = [ld for _, _, ld in depth_pairs]

    # 1. Full-rank token-level corpus activations (> 5,000 tokens, strictly > D=4096)
    corp = generate_alignment_corpus(n=24 if smoke_test else 280, seed=seed)["train"]
    corp_a_mat, corp_d_mat = eng._extract_aligned_corpus_tokens(corp, layers_a, layers_d)
    n_corp_toks = int(corp_a_mat[layers_a[0]].shape[0]) if layers_a else 0

    # 2. Extract factual probe vectors + baselines
    probes = generate_factual_probes_40()[: (8 if smoke_test else 40)]
    probe_src_a: Dict[str, Dict[int, Any]] = {}
    probe_src_d: Dict[str, Dict[int, Any]] = {}
    probe_dst_a: Dict[str, Dict[int, Any]] = {}
    probe_dst_d: Dict[str, Dict[int, Any]] = {}
    base_res: Dict[str, Dict[str, Any]] = {}

    for pr in probes:
        pid = pr["id"]
        d_out = eng._dlm_complete_factual(pr["dst_prompt"])
        ok_old = _check_word_match(d_out, pr["old_ans"])
        s_ids = torch.tensor([[eng.bos_a] + eng.tok_a.encode(pr["src_prompt"], add_special_tokens=False)], dtype=torch.long, device=eng.device)
        with torch.no_grad():
            a_gen = eng.ar.generate(
                s_ids, attention_mask=torch.ones_like(s_ids), max_new_tokens=4, do_sample=False, pad_token_id=eng.tok_a.eos_token_id
            )
        a_ans = eng.tok_a.decode(a_gen[0, s_ids.shape[1] :], skip_special_tokens=True).strip()
        ok_new = _check_word_match(a_ans, pr["new_ans"])
        base_res[pid] = {"dst_out": d_out, "dst_old_ok": ok_old, "ar_new_ok": ok_new, "elig": ok_old and ok_new}

        probe_src_a[pid] = eng._extract_ar_next_vec(pr["src_prompt"], layers_a)
        probe_src_d[pid] = eng._extract_dlm_pred_vec(pr["src_prompt"], layers_d)
        probe_dst_a[pid] = eng._extract_ar_next_vec(pr["dst_prompt"], layers_a)
        probe_dst_d[pid] = eng._extract_dlm_pred_vec(pr["dst_prompt"], layers_d)

    # 3. 5-fold Cross-Validation across depth pairs & map types
    folds = make_cv_folds(probes, n_folds=2 if smoke_test else n_folds, seed=seed)
    map_types = spec["maps"]
    cv_results: List[Dict[str, Any]] = []
    fold_binary_outcomes: Dict[Tuple[float, str], List[bool]] = {}

    for rd, la, ld in depth_pairs:
        for mtype in map_types:
            tot_n, tot_fl, tot_elig, tot_fl_elig, tot_coh = 0, 0, 0, 0, 0
            bin_all: List[bool] = []
            for fobj in folds:
                tr_p, te_p = fobj["train"], fobj["test"]
                if mtype in ("contrastive_procrustes", "lowrank_ridge"):
                    a_tr = torch.stack(
                        [probe_src_a[p["id"]][la] for p in tr_p] + [probe_dst_a[p["id"]][la] for p in tr_p], dim=0
                    ).to(eng.device)
                    b_tr = torch.stack(
                        [probe_src_d[p["id"]][ld] for p in tr_p] + [probe_dst_d[p["id"]][ld] for p in tr_p], dim=0
                    ).to(eng.device)
                    m_spec = fit_latent_map(
                        mtype, a_tr, b_tr, seed=seed + fobj["fold"], a_corpus=corp_a_mat[la], b_corpus=corp_d_mat[ld]
                    )
                else:
                    m_spec = fit_latent_map(mtype, corp_a_mat[la], corp_d_mat[ld], seed=seed + fobj["fold"])

                for pr in te_p:
                    pid = pr["id"]
                    v_inj = apply_latent_map(m_spec, probe_src_a[pid][la].to(eng.device), is_delta=False)
                    out_txt = eng._dlm_complete_factual(pr["dst_prompt"], hook_layer=ld, hook_vec=v_inj, alpha=1.0)
                    has_n = _check_word_match(out_txt, pr["new_ans"])
                    has_o = _check_word_match(out_txt, pr["old_ans"])
                    fl = has_n and (not has_o)
                    coh = bool(re.search(r"[A-Za-z]{2,}", out_txt))
                    tot_n += 1
                    tot_fl += int(fl)
                    tot_coh += int(coh)
                    bin_all.append(fl)
                    if base_res[pid]["elig"]:
                        tot_elig += 1
                        tot_fl_elig += int(fl)

            fold_binary_outcomes[(rd, mtype)] = bin_all
            cv_results.append({
                "rel_depth": rd,
                "layer_ar": la,
                "layer_dlm": ld,
                "map_type": mtype,
                "n_eval": tot_n,
                "cond_denom": tot_elig,
                "flip_rate_all": round(tot_fl / max(1, tot_n), 4),
                "flip_rate_all_ci95": paired_bootstrap_ci([1.0 if x else 0.0 for x in bin_all], n_boot=2000, seed=seed),
                "flip_rate_cond": round(tot_fl_elig / max(1, tot_elig), 4),
                "coherence_rate": round(tot_coh / max(1, tot_n), 4),
            })

    # Choose peak depth & compare key maps with McNemar
    best_row = max(
        [r for r in cv_results if r["map_type"] != "random_ortho"],
        key=lambda r: (r["flip_rate_all"], r["coherence_rate"]),
    )
    peak_rd, peak_la, peak_ld = best_row["rel_depth"], best_row["layer_ar"], best_row["layer_dlm"]

    mcnemar_cmp: Dict[str, Any] = {}
    for mt in map_types:
        if mt == "random_ortho":
            continue
        k_m = (peak_rd, mt)
        k_r = (peak_rd, "random_ortho")
        if k_m in fold_binary_outcomes and k_r in fold_binary_outcomes:
            mcnemar_cmp[f"{mt}_vs_random_ortho"] = mcnemar_test(fold_binary_outcomes[k_m], fold_binary_outcomes[k_r])
    for mt in ("contrastive_procrustes", "lowrank_ridge"):
        k_m = (peak_rd, mt)
        k_cp = (peak_rd, "corpus_procrustes")
        if k_m in fold_binary_outcomes and k_cp in fold_binary_outcomes:
            mcnemar_cmp[f"{mt}_vs_corpus_procrustes"] = mcnemar_test(fold_binary_outcomes[k_m], fold_binary_outcomes[k_cp])

    # 4. Test 2C: 1-Shot Behavioral Steering Transfer at peak depth
    st_tasks = generate_steering_tasks()
    # Refit full-40 factual maps + corpus map at peak layer for steering delta projection
    a_full = torch.stack([probe_src_a[p["id"]][peak_la] for p in probes] + [probe_dst_a[p["id"]][peak_la] for p in probes], dim=0).to(eng.device)
    b_full = torch.stack([probe_src_d[p["id"]][peak_ld] for p in probes] + [probe_dst_d[p["id"]][peak_ld] for p in probes], dim=0).to(eng.device)
    steer_maps = [mt for mt in map_types if mt in ("identity", "contrastive_procrustes", "lowrank_ridge", "random_ortho")]
    fitted_peak = {
        mt: fit_latent_map(
            mt,
            a_full if mt in ("contrastive_procrustes", "lowrank_ridge") else corp_a_mat[peak_la],
            b_full if mt in ("contrastive_procrustes", "lowrank_ridge") else corp_d_mat[peak_ld],
            seed=seed,
            a_corpus=corp_a_mat[peak_la] if mt in ("contrastive_procrustes", "lowrank_ridge") else None,
            b_corpus=corp_d_mat[peak_ld] if mt in ("contrastive_procrustes", "lowrank_ridge") else None,
        )
        for mt in steer_maps
    }

    steering_results: Dict[str, Any] = {}
    for axis, ax_spec in st_tasks.items():
        tr_pairs = ax_spec["train_pairs"][: (4 if smoke_test else 16)]
        ev_prompts = ax_spec["eval_prompts"][: (3 if smoke_test else 12)]
        deltas = []
        for pos_p, neg_p in tr_pairs:
            vp = eng._extract_ar_next_vec(pos_p, [peak_la])[peak_la]
            vn = eng._extract_ar_next_vec(neg_p, [peak_la])[peak_la]
            deltas.append(vp - vn)
        v_ar_delta = torch.stack(deltas, dim=0).mean(dim=0).to(eng.device)

        steering_results[axis] = {}
        for mt in steer_maps:
            v_dlm = apply_latent_map(fitted_peak[mt], v_ar_delta, is_delta=True)
            pos_scores, neg_scores, diffs = [], [], []
            wins = 0
            for idx_e, ep in enumerate(ev_prompts):
                t_pos = eng._dlm_generate_steered(ep, hook_layer=peak_ld, delta_vec=v_dlm, alpha=0.25, seed=seed + idx_e * 7, gen_len=32)
                t_neg = eng._dlm_generate_steered(ep, hook_layer=peak_ld, delta_vec=v_dlm, alpha=-0.25, seed=seed + idx_e * 7, gen_len=32)
                sp = score_steering_text(axis, t_pos)
                sn = score_steering_text(axis, t_neg)
                pos_scores.append(sp)
                neg_scores.append(sn)
                diffs.append(sp - sn)
                if sp > sn:
                    wins += 1
            steering_results[axis][mt] = {
                "n_eval": len(ev_prompts),
                "mean_pos": round(sum(pos_scores) / max(1, len(pos_scores)), 4),
                "mean_neg": round(sum(neg_scores) / max(1, len(neg_scores)), 4),
                "mean_delta_pos_minus_neg": round(sum(diffs) / max(1, len(diffs)), 4),
                "delta_ci95": paired_bootstrap_ci(pos_scores, neg_scores, n_boot=2000, seed=seed),
                "win_rate_pos_gt_neg": round(wins / max(1, len(ev_prompts)), 4),
            }

    out = {
        "pair": pair_name,
        "ar_id": spec["ar_id"],
        "dlm_id": spec["dlm_id"],
        "warm_started": spec["warm_started"],
        "same_tokenizer": spec["same_tokenizer"],
        "same_dim": spec["same_dim"],
        "n_layers_ar": eng.n_layers_a,
        "n_layers_dlm": eng.n_layers_d,
        "logit_shift_dlm": eng.logit_shift,
        "mask_id_dlm": eng.mask_id,
        "corpus_tokens": n_corp_toks,
        "n_probes": len(probes),
        "base_dlm_old_rate": round(sum(1 for r in base_res.values() if r["dst_old_ok"]) / len(probes), 4),
        "base_ar_new_rate": round(sum(1 for r in base_res.values() if r["ar_new_ok"]) / len(probes), 4),
        "peak_depth": {"rel_depth": peak_rd, "layer_ar": peak_la, "layer_dlm": peak_ld},
        "cv_results": cv_results,
        "peak_mcnemar": mcnemar_cmp,
        "steering_transfer": steering_results,
        "elapsed_sec": round(time.time() - t0, 2),
        "mock": False,
    }

    del eng, corp_a_mat, corp_d_mat
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _run_mock_pair(pair_name: str, spec: Dict[str, Any], seed: int, smoke_test: bool) -> Dict[str, Any]:
    rng = random.Random(int(hashlib.sha256(f"{seed}:{pair_name}".encode()).hexdigest()[:16], 16))
    n_l_a = 28 if "Qwen" in spec["ar_id"] else 32
    n_l_d = 28 if spec["is_dream"] else 32
    depths_a = resolve_depth_layers(n_l_a, [0.65, 0.815] if smoke_test else REL_DEPTHS)
    depths_d = resolve_depth_layers(n_l_d, [0.65, 0.815] if smoke_test else REL_DEPTHS)
    depth_pairs = [(depths_a[i][0], depths_a[i][1], depths_d[i][1]) for i in range(min(len(depths_a), len(depths_d)))]
    n_probes = 8 if smoke_test else 40

    # Simulated profile testing Test 2A + Test 2B hypotheses cleanly
    cv_results: List[Dict[str, Any]] = []
    bin_outcomes: Dict[Tuple[float, str], List[bool]] = {}
    for rd, la, ld in depth_pairs:
        is_peak = abs(rd - 0.815) < 0.05
        for mt in spec["maps"]:
            if mt == "random_ortho":
                p = 0.0
            elif mt == "corpus_procrustes":
                p = 0.05 if is_peak else 0.0
            elif mt == "identity":
                p = (0.32 if spec["warm_started"] else 0.05) if is_peak else 0.08
            elif mt == "contrastive_procrustes":
                p = (0.55 if spec["warm_started"] else 0.25) if is_peak else 0.15
            else:
                p = (0.60 if spec["warm_started"] else 0.30) if is_peak else 0.18
            b = [rng.random() < p for _ in range(n_probes)]
            bin_outcomes[(rd, mt)] = b
            cv_results.append({
                "rel_depth": rd,
                "layer_ar": la,
                "layer_dlm": ld,
                "map_type": mt,
                "n_eval": n_probes,
                "cond_denom": n_probes,
                "flip_rate_all": round(sum(b) / n_probes, 4),
                "flip_rate_all_ci95": paired_bootstrap_ci([1.0 if x else 0.0 for x in b], n_boot=500, seed=seed),
                "flip_rate_cond": round(sum(b) / n_probes, 4),
                "coherence_rate": 1.0,
            })

    peak_rd = 0.815
    peak_la = resolve_depth_layers(n_l_a, [peak_rd])[0][1]
    peak_ld = resolve_depth_layers(n_l_d, [peak_rd])[0][1]
    mcnemar_cmp = {}
    for mt in spec["maps"]:
        if mt != "random_ortho":
            mcnemar_cmp[f"{mt}_vs_random_ortho"] = mcnemar_test(bin_outcomes[(peak_rd, mt)], bin_outcomes[(peak_rd, "random_ortho")])

    st_tasks = generate_steering_tasks()
    steer_maps = [mt for mt in spec["maps"] if mt in ("identity", "contrastive_procrustes", "lowrank_ridge", "random_ortho")]
    steer_out: Dict[str, Any] = {}
    for axis in st_tasks:
        steer_out[axis] = {}
        n_ev = 3 if smoke_test else 12
        for mt in steer_maps:
            eff = 0.0 if mt == "random_ortho" else (1.5 if mt in ("contrastive_procrustes", "lowrank_ridge") else 0.7)
            pos_s = [round(eff + rng.uniform(-0.3, 0.3), 4) for _ in range(n_ev)]
            neg_s = [round(-eff + rng.uniform(-0.3, 0.3), 4) for _ in range(n_ev)]
            steer_out[axis][mt] = {
                "n_eval": n_ev,
                "mean_pos": round(sum(pos_s) / n_ev, 4),
                "mean_neg": round(sum(neg_s) / n_ev, 4),
                "mean_delta_pos_minus_neg": round(sum(a - b for a, b in zip(pos_s, neg_s)) / n_ev, 4),
                "delta_ci95": paired_bootstrap_ci(pos_s, neg_s, n_boot=500, seed=seed),
                "win_rate_pos_gt_neg": round(sum(1 for a, b in zip(pos_s, neg_s) if a > b) / n_ev, 4),
            }

    return {
        "pair": pair_name,
        "ar_id": spec["ar_id"],
        "dlm_id": spec["dlm_id"],
        "warm_started": spec["warm_started"],
        "same_tokenizer": spec["same_tokenizer"],
        "same_dim": spec["same_dim"],
        "n_layers_ar": n_l_a,
        "n_layers_dlm": n_l_d,
        "logit_shift_dlm": 1 if spec["is_dream"] else 0,
        "mask_id_dlm": 151666 if spec["is_dream"] else 126336,
        "n_probes": n_probes,
        "base_dlm_old_rate": 0.95,
        "base_ar_new_rate": 0.95,
        "peak_depth": {"rel_depth": peak_rd, "layer_ar": peak_la, "layer_dlm": peak_ld},
        "cv_results": cv_results,
        "peak_mcnemar": mcnemar_cmp,
        "steering_transfer": steer_out,
        "elapsed_sec": 0.01,
        "mock": True,
    }


def generate_latent_transfer_report(out_dir: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    lines = ["# Option 2: Cross-Paradigm & Cross-Tokenizer Latent Transfer Report\n"]
    for pair_name, pdata in summary.get("pairs", {}).items():
        pk = pdata.get("peak_depth", {})
        lines.append(
            f"## {pair_name} (`{pdata.get('ar_id')}` -> `{pdata.get('dlm_id')}` | "
            f"warm_started={pdata.get('warm_started')}, same_tok={pdata.get('same_tokenizer')}, "
            f"peak depth={pk.get('rel_depth')} [L{pk.get('layer_ar')}->L{pk.get('layer_dlm')}])\n"
        )
        lines.append("| Rel Depth | Map Type | Flip All | 95% CI | Flip Cond | Coherence |")
        lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
        for r in pdata.get("cv_results", []):
            ci = r.get("flip_rate_all_ci95", {})
            lines.append(
                f"| {r['rel_depth']:.3f} (L{r['layer_ar']}->L{r['layer_dlm']}) | {r['map_type']} | "
                f"{r['flip_rate_all']:.4f} | [{ci.get('ci_low', 0):.3f}, {ci.get('ci_high', 0):.3f}] | "
                f"{r['flip_rate_cond']:.4f} | {r['coherence_rate']:.4f} |"
            )
        lines.append("")
        st = pdata.get("steering_transfer", {})
        if st:
            lines.append("### Behavioral 1-Shot Steering Transfer\n")
            lines.append("| Axis | Map Type | Delta (Pos - Neg) | Win Rate (Pos > Neg) |")
            lines.append("| :--- | :--- | :---: | :---: |")
            for ax, ax_maps in st.items():
                for mt, mst in ax_maps.items():
                    lines.append(f"| {ax} | {mt} | {mst['mean_delta_pos_minus_neg']:+.4f} | {mst['win_rate_pos_gt_neg']:.4f} |")
            lines.append("")

    md = "\n".join(lines)
    md_path = os.path.join(out_dir, "latent_transfer_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)

    plots: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        pairs = summary.get("pairs", {})
        if pairs:
            fig, axes = plt.subplots(1, len(pairs), figsize=(5.5 * len(pairs), 4.6), squeeze=False)
            for idx, (pname, pdata) in enumerate(pairs.items()):
                ax = axes[0][idx]
                pk_rd = pdata["peak_depth"]["rel_depth"]
                peak_rows = [r for r in pdata["cv_results"] if abs(r["rel_depth"] - pk_rd) < 1e-4]
                mts = [r["map_type"] for r in peak_rows]
                vals = [r["flip_rate_all"] for r in peak_rows]
                ax.bar(range(len(mts)), vals, color="#4C78A8")
                ax.set_xticks(range(len(mts)))
                ax.set_xticklabels(mts, rotation=28, ha="right", fontsize=8)
                ax.set_ylim(0, 1.0)
                ax.set_ylabel("5-Fold CV Flip Rate")
                ax.set_title(f"{pname}\n(depth={pk_rd})")
                ax.grid(axis="y", alpha=0.25)
            p_path = os.path.join(out_dir, "fig_latent_transfer.png")
            fig.tight_layout()
            fig.savefig(p_path, dpi=180)
            plt.close(fig)
            plots.append(p_path)
    except ImportError:
        pass

    return {"markdown_path": md_path, "markdown": md, "plots": plots}


def run_latent_transfer(
    out_dir: str = "results_latent",
    pairs: Sequence[str] = ("qwen_to_dream", "llama3_to_llada", "qwen_to_llada"),
    seed: int = 42,
    n_folds: int = 5,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    summ_path = os.path.join(out_dir, "exp_latent_transfer_summary.json")
    existing: Dict[str, Any] = {}
    if os.path.exists(summ_path) and not smoke_test:
        with open(summ_path, "r", encoding="utf-8") as fh:
            existing = json.load(fh)

    results_by_pair: Dict[str, Any] = dict(existing.get("pairs", {}))
    t_wall = time.time()

    for pname in pairs:
        if pname not in PAIR_SPECS:
            raise ValueError(f"Unknown pair '{pname}'. Valid: {list(PAIR_SPECS)}")
        if pname in results_by_pair and results_by_pair[pname].get("mock") == mock and not smoke_test:
            print(f"[Option2] Resuming existing result for {pname}")
            continue
        spec = PAIR_SPECS[pname]
        if mock:
            results_by_pair[pname] = _run_mock_pair(pname, spec, seed=seed, smoke_test=smoke_test)
        else:
            results_by_pair[pname] = run_pair_experiment(
                pname, spec, seed=seed, n_folds=n_folds, smoke_test=smoke_test
            )
        summary = {
            "n_folds": 2 if smoke_test else n_folds,
            "seed": seed,
            "elapsed_sec": round(time.time() - t_wall, 2),
            "mock": mock,
            "pairs": results_by_pair,
        }
        with open(summ_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)
        print(f"[Option2] Pair {pname} done | elapsed={time.time() - t_wall:.1f}s")

    final_summary = {
        "n_folds": 2 if smoke_test else n_folds,
        "seed": seed,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        "pairs": results_by_pair,
    }
    with open(summ_path, "w", encoding="utf-8") as fh:
        json.dump(final_summary, fh, indent=2)
    generate_latent_transfer_report(out_dir, final_summary)
    return final_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Option 2: Cross-Paradigm & Cross-Tokenizer Latent Transfer")
    parser.add_argument("--out-dir", type=str, default="results_latent")
    parser.add_argument("--pairs", nargs="+", default=["qwen_to_dream", "llama3_to_llada", "qwen_to_llada"])
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summ = run_latent_transfer(
        out_dir=args.out_dir,
        pairs=args.pairs,
        seed=args.seed,
        n_folds=args.n_folds,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
