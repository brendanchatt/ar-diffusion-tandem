"""Probe datasets and deterministic verifiers for Experiments A & B.

Pure Python stdlib so probes and discrete/mock verification run locally on CPU.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from utils import TIMESTEPS


_CONT_OBJECTS: List[Tuple[str, str]] = [
    ("teapot", "teapots"),
    ("lantern", "lanterns"),
    ("bicycle", "bicycles"),
    ("umbrella", "umbrellas"),
    ("backpack", "backpacks"),
    ("guitar", "guitars"),
    ("chair", "chairs"),
    ("mug", "mugs"),
    ("suitcase", "suitcases"),
    ("clock", "clocks"),
    ("vase", "vases"),
    ("hat", "hats"),
    ("book", "books"),
    ("apple", "apples"),
    ("boat", "boats"),
    ("lamp", "lamps"),
]

_CONT_COLORS: List[str] = ["red", "blue", "yellow", "green", "purple", "orange"]

_SETTINGS: List[str] = [
    "in a richly detailed atmospheric scene",
    "in an evocative painterly setting",
    "in dramatic natural lighting",
    "in a cinematic environment with soft shadows",
    "in a vivid, richly textured outdoor world",
]

# Discrete narrative pairs: (obj_a, col_a, obj_b, col_b, surf_col_b, setting)
_DISC_PAIRS: List[Tuple[str, str, str, str, str, str]] = [
    ("lantern", "crimson", "compass", "silver", "emerald", "harbor pier at dawn"),
    ("teapot", "cobalt", "clock", "brass", "amber", "quiet tearoom"),
    ("umbrella", "scarlet", "bicycle", "ivory", "indigo", "cobblestone street in rain"),
    ("violin", "golden", "backpack", "charcoal", "violet", "mossy forest cabin"),
    ("helmet", "turquoise", "candle", "obsidian", "copper", "stone watchtower"),
    ("anchor", "maroon", "journal", "pearl", "teal", "weathered wooden dock"),
    ("trophy", "magenta", "key", "pewter", "olive", "sunlit study"),
    ("chalice", "cerulean", "scroll", "onyx", "ochre", "ancient library"),
    ("satchel", "vermilion", "telescope", "bronze", "jade", "windy hilltop"),
    ("mirror", "sapphire", "crown", "marble", "coral", "silent ballroom"),
    ("goblet", "lavender", "bell", "granite", "russet", "snowy courtyard"),
    ("flute", "saffron", "map", "mahogany", "slate", "lantern-lit market"),
    ("kettle", "tangerine", "cushion", "linen", "plum", "warm kitchen"),
    ("dagger", "cyan", "shield", "iron", "ochre", "mountain pass"),
    ("medal", "ruby", "banner", "linen", "mint", "autumn square"),
    ("ribbon", "azure", "parcel", "velvet", "copper", "train platform"),
]


def _make_cont_item(
    item_id: str,
    obj_a: str,
    color_a: str,
    alt_a: str,
    obj_b: str,
    color_b: str,
    alt_b: str,
    rel_type: str,
    setting: str,
) -> Dict[str, Any]:
    rel_phrase = "to the left of" if rel_type == "left_of" else "above"
    prompt = f"A {color_a} {obj_a} {rel_phrase} a {color_b} {obj_b}, {setting}"
    checklist = (
        f"- 1 {color_a} {obj_a}\n"
        f"- 1 {color_b} {obj_b}\n"
        f"- Spatial relation: the {color_a} {obj_a} is {rel_phrase} the {color_b} {obj_b}"
    )
    return {
        "id": item_id,
        "family": "spatial_binding",
        "prompt": prompt,
        "objects": [
            {
                "label": obj_a,
                "color": color_a,
                "alt_color": alt_a,
                "expected_count": 1,
                "exact_count": False,
            },
            {
                "label": obj_b,
                "color": color_b,
                "alt_color": alt_b,
                "expected_count": 1,
                "exact_count": False,
            },
        ],
        "relation": {
            "type": rel_type,
            "subject": obj_a,
            "object": obj_b,
        },
        "checklist_text": checklist,
    }


def generate_continuous_probes(n: int = 12, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate `n` continuous probes with base, surface (recolor), and topo (order-swap) specs."""
    rng = random.Random(seed)
    probes: List[Dict[str, Any]] = []
    seen = set()

    while len(probes) < n:
        (obj_a, _), (obj_b, _) = rng.sample(_CONT_OBJECTS, 2)
        color_a, color_b, surf_color_a = rng.sample(_CONT_COLORS, 3)
        rel_type = "left_of" if (len(probes) % 2 == 0) else "above"
        key = (obj_a, obj_b, color_a, color_b, surf_color_a, rel_type)
        if key in seen:
            continue
        seen.add(key)

        idx = len(probes)
        setting = _SETTINGS[idx % len(_SETTINGS)]

        base_item = _make_cont_item(
            f"probe_c_{idx:03d}_base",
            obj_a,
            color_a,
            color_b,
            obj_b,
            color_b,
            color_a,
            rel_type,
            setting,
        )
        # Surface counterfactual: recolor obj_a -> surf_color_a (contrast against old color_a)
        surface_item = _make_cont_item(
            f"probe_c_{idx:03d}_surf",
            obj_a,
            surf_color_a,
            color_a,
            obj_b,
            color_b,
            surf_color_a,
            rel_type,
            setting,
        )
        # Topological counterfactual: swap structural order (obj_b rel obj_a) preserving colors
        topo_item = _make_cont_item(
            f"probe_c_{idx:03d}_topo",
            obj_b,
            color_b,
            color_a,
            obj_a,
            color_a,
            color_b,
            rel_type,
            setting,
        )

        probes.append(
            {
                "id": f"probe_c_{idx:03d}",
                "obj_a": obj_a,
                "obj_b": obj_b,
                "color_a": color_a,
                "surf_color_a": surf_color_a,
                "color_b": color_b,
                "rel_type": rel_type,
                "setting": setting,
                "base_item": base_item,
                "surface_item": surface_item,
                "topo_item": topo_item,
                "seed": 1000 + idx,
            }
        )
    return probes


_CLEAN_CONT_SPECS: List[Tuple[str, str, str]] = [
    ("teapot", "red", "blue"),
    ("chair", "blue", "yellow"),
    ("umbrella", "green", "red"),
    ("guitar", "yellow", "purple"),
    ("backpack", "purple", "orange"),
    ("vase", "orange", "blue"),
    ("lamp", "red", "green"),
    ("mug", "blue", "red"),
]


def generate_clean_continuous_probes(n: int = 8, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate clean single-object studio counterfactual probes isolating surface vs. topo shifts."""
    probes: List[Dict[str, Any]] = []
    for idx in range(n):
        obj, col_a, col_surf = _CLEAN_CONT_SPECS[idx % len(_CLEAN_CONT_SPECS)]
        base_prompt = (
            f"A clear studio photograph of a {col_a} {obj} on the far left side "
            f"of a plain wooden table, clean neutral background"
        )
        surface_prompt = (
            f"A clear studio photograph of a {col_surf} {obj} on the far left side "
            f"of a plain wooden table, clean neutral background"
        )
        topo_prompt = (
            f"A clear studio photograph of a {col_a} {obj} on the far right side "
            f"of a plain wooden table, clean neutral background"
        )
        checklist = f"- 1 {col_a} {obj}\n- Positioned on the FAR LEFT side of the table"
        probes.append(
            {
                "id": f"probe_clean_{idx:03d}",
                "obj": obj,
                "col_a": col_a,
                "col_surf": col_surf,
                "base_item": {
                    "id": f"probe_clean_{idx:03d}_base",
                    "prompt": base_prompt,
                    "checklist_text": checklist,
                    "objects": [{"label": obj, "color": col_a, "alt_color": col_surf, "expected_count": 1}],
                },
                "surface_item": {
                    "id": f"probe_clean_{idx:03d}_surf",
                    "prompt": surface_prompt,
                    "checklist_text": checklist,
                    "objects": [{"label": obj, "color": col_surf, "alt_color": col_a, "expected_count": 1}],
                },
                "topo_item": {
                    "id": f"probe_clean_{idx:03d}_topo",
                    "prompt": topo_prompt,
                    "checklist_text": checklist,
                    "objects": [{"label": obj, "color": col_a, "alt_color": col_surf, "expected_count": 1}],
                },
                "seed": seed + 1500 + idx,
            }
        )
    return probes


def generate_discrete_probes(n: int = 12, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate `n` discrete narrative ordering + surface-attribute probes."""
    rng = random.Random(seed)
    order = list(range(len(_DISC_PAIRS)))
    rng.shuffle(order)

    probes: List[Dict[str, Any]] = []
    for idx in range(n):
        obj_a, col_a, obj_b, col_b, surf_col_b, setting = _DISC_PAIRS[order[idx % len(order)]]
        base_prompt = (
            f"Write a vivid two-sentence mini-story set in a {setting}. "
            f"First mention a {col_a} {obj_a}, and later in the second sentence describe a {col_b} {obj_b}. "
            f"Output only the two-sentence story in 30 to 45 words."
        )
        surface_prompt = (
            f"Write a vivid two-sentence mini-story set in a {setting}. "
            f"First mention a {col_a} {obj_a}, and later in the second sentence describe a {surf_col_b} {obj_b} "
            f"(do not use the word {col_b}). "
            f"Output only the two-sentence story in 30 to 45 words."
        )
        topo_prompt = (
            f"Write a vivid two-sentence mini-story set in a {setting}. "
            f"First mention a {col_b} {obj_b}, and later in the second sentence mention a {col_a} {obj_a}. "
            f"Do NOT mention {obj_a} before {obj_b}. Output only the two-sentence story in 30 to 45 words."
        )
        checklist = (
            f"- Contains '{obj_a}' and '{obj_b}'\n"
            f"- '{obj_a}' appears strictly BEFORE '{obj_b}'\n"
            f"- Describes {obj_a} as '{col_a}' and {obj_b} as '{col_b}'"
        )
        probes.append(
            {
                "id": f"probe_d_{idx:03d}",
                "obj_a": obj_a,
                "col_a": col_a,
                "obj_b": obj_b,
                "col_b": col_b,
                "surf_col_b": surf_col_b,
                "setting": setting,
                "base_prompt": base_prompt,
                "surface_prompt": surface_prompt,
                "topo_prompt": topo_prompt,
                "checklist_text": checklist,
                "seed": 2000 + idx,
            }
        )
    return probes


def _find_word_pos(text_lower: str, word: str) -> int:
    match = re.search(rf"\b{re.escape(word.lower())}\w*\b", text_lower)
    return match.start() if match else -1


def verify_discrete_base(text: str, probe: Dict[str, Any]) -> Dict[str, Any]:
    """Check if generated story satisfies base ordering + object + second-object modifier predicates."""
    low = (text or "").lower()
    pos_a = _find_word_pos(low, probe["obj_a"])
    pos_b = _find_word_pos(low, probe["obj_b"])
    has_col_b = _find_word_pos(low, probe["col_b"]) >= 0
    order_ok = pos_a >= 0 and pos_b >= 0 and pos_a < pos_b
    valid = order_ok and has_col_b
    return {
        "valid": valid,
        "order_ok": order_ok,
        "has_obj_a": pos_a >= 0,
        "has_obj_b": pos_b >= 0,
        "has_col_b": has_col_b,
    }


def verify_discrete_surface(text: str, probe: Dict[str, Any]) -> Dict[str, Any]:
    """Surface edit success: second object gets surf_col_b, old col_b absent, both objects present."""
    low = (text or "").lower()
    pos_a = _find_word_pos(low, probe["obj_a"])
    pos_b = _find_word_pos(low, probe["obj_b"])
    has_new = _find_word_pos(low, probe["surf_col_b"]) >= 0
    has_old = _find_word_pos(low, probe["col_b"]) >= 0
    valid = (pos_a >= 0) and (pos_b >= 0) and has_new and (not has_old)
    return {
        "valid": valid,
        "has_new_mod": has_new,
        "has_old_mod": has_old,
        "has_both_objs": (pos_a >= 0) and (pos_b >= 0),
    }


def verify_discrete_topo(text: str, probe: Dict[str, Any]) -> Dict[str, Any]:
    """Topological edit success: obj_b strictly precedes obj_a (full discourse swap)."""
    low = (text or "").lower()
    pos_a = _find_word_pos(low, probe["obj_a"])
    pos_b = _find_word_pos(low, probe["obj_b"])
    valid = (pos_a >= 0) and (pos_b >= 0) and (pos_b < pos_a)
    return {
        "valid": valid,
        "pos_a": pos_a,
        "pos_b": pos_b,
        "swapped_order": valid,
    }


def generate_compositional_dataset(n: int = 25, seed: int = 42) -> List[Dict[str, Any]]:
    """Compositional dataset for Experiment B (2/3 spatial_binding, 1/3 exact counting)."""
    rng = random.Random(seed)
    n_spatial = round(n * 2 / 3)
    n_counting = n - n_spatial

    dataset: List[Dict[str, Any]] = []
    seen_keys = set()

    while len(dataset) < n_spatial:
        (obj_a, _), (obj_b, _) = rng.sample(_CONT_OBJECTS, 2)
        color_a, color_b = rng.sample(_CONT_COLORS, 2)
        rel_type = "left_of" if (len(dataset) % 2 == 0) else "above"
        key = ("spatial", obj_a, obj_b, color_a, color_b, rel_type)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        idx = len(dataset)
        setting = _SETTINGS[idx % len(_SETTINGS)]
        item = _make_cont_item(
            f"comp_{idx:03d}",
            obj_a,
            color_a,
            color_b,
            obj_b,
            color_b,
            color_a,
            rel_type,
            setting,
        )
        dataset.append(item)

    while len(dataset) < n_spatial + n_counting:
        (obj_a, obj_a_pl), (obj_b, _) = rng.sample(_CONT_OBJECTS, 2)
        color_a, color_b = rng.sample(_CONT_COLORS, 2)
        count_a = 2 if ((len(dataset) - n_spatial) % 2 == 0) else 3
        key = ("counting", obj_a, obj_b, color_a, color_b, count_a)
        if key in seen_keys:
            continue
        seen_keys.add(key)

        idx = len(dataset)
        setting = _SETTINGS[idx % len(_SETTINGS)]
        prompt = f"Exactly {count_a} {color_a} {obj_a_pl} next to a single {color_b} {obj_b}, {setting}"
        checklist = (
            f"- Exactly {count_a} distinct {color_a} {obj_a_pl}\n"
            f"- Exactly 1 {color_b} {obj_b}"
        )
        dataset.append(
            {
                "id": f"comp_{idx:03d}",
                "family": "counting",
                "prompt": prompt,
                "objects": [
                    {
                        "label": obj_a,
                        "color": color_a,
                        "alt_color": color_b,
                        "expected_count": count_a,
                        "exact_count": True,
                    },
                    {
                        "label": obj_b,
                        "color": color_b,
                        "alt_color": color_a,
                        "expected_count": 1,
                        "exact_count": True,
                    },
                ],
                "relation": None,
                "checklist_text": checklist,
            }
        )
    return dataset


def mock_phase_curve_draw(
    modality: str, probe_id: str, t_frac: float, metric: str, seed: int = 123
) -> bool:
    """Deterministic phase-transition simulator for `--mock` CPU testing."""
    h = hashlib.sha256(f"{seed}:{modality}:{probe_id}:{t_frac:.2f}:{metric}".encode()).hexdigest()
    u = int(h[:12], 16) / float(16**12)
    if metric == "legibility_1step":
        # 1-step blurry draft legibility rises late (low t)
        p = 0.50 + 0.44 / (1.0 + pow(2.71828, (t_frac - 0.52) / 0.10))
    elif metric == "legibility_4step":
        # 4-step Telescope stays legible much earlier!
        p = 0.54 + 0.42 / (1.0 + pow(2.71828, (t_frac - 0.80) / 0.10))
    elif metric == "surface":
        # Surface plasticity collapses around t ~ 0.35
        p = 0.90 / (1.0 + pow(2.71828, -(t_frac - 0.36) / 0.08))
    else:  # topological
        # Topological plasticity collapses earlier around t ~ 0.65
        p = 0.85 / (1.0 + pow(2.71828, -(t_frac - 0.66) / 0.08))
    return u < p


def estimate_critical_threshold(
    summary_by_t: Dict[str, Dict[str, float]],
    metric_key: str,
    threshold: float = 0.5,
) -> Optional[float]:
    """Find largest timestep fraction where `metric_key` drops below `threshold` (searching t descending)."""
    ordered = sorted(((float(k), v) for k, v in summary_by_t.items()), key=lambda kv: kv[0], reverse=True)
    for t_val, row in ordered:
        if float(row.get(metric_key, 0.0)) < threshold:
            return t_val
    return None
