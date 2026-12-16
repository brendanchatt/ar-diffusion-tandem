"""Pure-Python task datasets, deterministic verifiers, Vendi score, and PoE math."""

from __future__ import annotations

import math
import random
import re
from typing import Any, Dict, List, Sequence, Tuple


_SUBJECTS = [
    ("astronomers", "telescopes", "distant galaxies"),
    ("chemists", "catalysts", "crystalline polymers"),
    ("architects", "arches", "sunlit courtyards"),
    ("oceanographers", "sensors", "deep thermal vents"),
    ("botanists", "seedlings", "alpine meadows"),
    ("historians", "manuscripts", "medieval trade routes"),
    ("engineers", "turbines", "coastal wind farms"),
    ("geologists", "cores", "ancient volcanic strata"),
    ("carpenters", "joints", "timber bridges"),
    ("musicians", "resonators", "chamber halls"),
]

_ACTIONS = [
    "carefully measured subtle shifts across",
    "documented unexpected patterns within",
    "redesigned modular instruments for",
    "compared archival records against",
    "discovered hidden symmetries inside",
    "calibrated sensitive arrays around",
    "restored delicate structures across",
    "mapped seasonal currents near",
]

_CLOSINGS = [
    "before publishing a concise empirical summary for future field expeditions.",
    "revealing how small early variations cascade into lasting macro-scale order.",
    "allowing independent teams to verify each measurement under shifting conditions.",
    "while preserving fine textural details that earlier instruments had overlooked.",
]


def generate_alignment_corpus(n: int = 160, seed: int = 42) -> Dict[str, List[str]]:
    """Generate `n` diverse clean paragraphs split into 120 train / 40 test."""
    rng = random.Random(seed)
    texts: List[str] = []
    seen = set()
    while len(texts) < n:
        subj, tool, target = rng.choice(_SUBJECTS)
        act = rng.choice(_ACTIONS)
        close = rng.choice(_CLOSINGS)
        idx = len(texts)
        era = rng.choice(["early autumn", "winter dusk", "high noon", "misty dawn", "clear twilight"])
        place = rng.choice(["northern valley", "coastal ridge", "stone observatory", "quiet harbor", "high plateau"])
        sent = (
            f"During {era} in the {place}, teams of {subj} used precision {tool} "
            f"and {act} {target}, {close} (#{idx})"
        )
        # Strip numeric tag for cleaner natural text while guaranteeing uniqueness via varied combinations
        clean = sent.replace(f" (#{idx})", f" across sector {idx % 17 + 1}.")
        if clean in seen:
            continue
        seen.add(clean)
        texts.append(clean)

    n_train = round(n * 0.75)
    return {"train": texts[:n_train], "test": texts[n_train:]}


_KEYSWAP_RAW: List[Tuple[str, str, str, str]] = [
    ("The capital city of France is", "The capital city of Japan is", "Paris", "Tokyo"),
    ("The capital city of Italy is", "The capital city of Spain is", "Rome", "Madrid"),
    ("The capital city of Germany is", "The capital city of Egypt is", "Berlin", "Cairo"),
    ("The capital city of Greece is", "The capital city of Austria is", "Athens", "Vienna"),
    ("The capital city of Canada is", "The capital city of Norway is", "Ottawa", "Oslo"),
    ("The capital city of Brazil is", "The capital city of Poland is", "Brasilia", "Warsaw"),
    ("The capital city of Thailand is", "The capital city of Sweden is", "Bangkok", "Stockholm"),
    ("The capital city of Turkey is", "The capital city of Peru is", "Ankara", "Lima"),
    ("The chemical symbol for gold is", "The chemical symbol for silver is", "Au", "Ag"),
    ("The chemical symbol for iron is", "The chemical symbol for sodium is", "Fe", "Na"),
    ("The chemical symbol for copper is", "The chemical symbol for potassium is", "Cu", "K"),
    ("The chemical symbol for oxygen is", "The chemical symbol for nitrogen is", "O", "N"),
    ("The closest planet to the Sun is", "The largest planet in the solar system is", "Mercury", "Jupiter"),
    ("The red planet in our solar system is", "The ringed planet in our solar system is", "Mars", "Saturn"),
    ("The currency used in Japan is the", "The currency used in Britain is the", "yen", "pound"),
    ("The currency used in Mexico is the", "The currency used in India is the", "peso", "rupee"),
    ("The author of Hamlet is William", "The author of The Odyssey is", "Shakespeare", "Homer"),
    ("The tallest mountain on Earth is Mount", "The longest river in Egypt is the", "Everest", "Nile"),
    ("Frozen solid water is commonly called", "Water heated into gas is commonly called", "ice", "steam"),
    ("A shape with three straight sides is a", "A shape with four equal sides is a", "triangle", "square"),
]


def generate_keyswap_probes(n: int = 20) -> List[Dict[str, Any]]:
    """Return `n` factual key-swap pairs for causal representation transfer testing."""
    probes: List[Dict[str, Any]] = []
    for idx in range(n):
        dst_p, src_p, old_a, new_a = _KEYSWAP_RAW[idx % len(_KEYSWAP_RAW)]
        probes.append(
            {
                "id": f"swap_{idx:02d}",
                "dst_prompt": dst_p,
                "src_prompt": src_p,
                "old_ans": old_a,
                "new_ans": new_a,
            }
        )
    return probes


_BRIDGE_PAIRS: List[Tuple[str, str, str, str, str]] = [
    (
        "Mira stepped onto the frost-covered pier before sunrise.",
        "By midday, the harbor bells rang across clear open water.",
        "lantern",
        "compass",
        "silver",
    ),
    (
        "The astronomer adjusted the heavy brass mirror inside the dome.",
        "When dawn arrived, every chart on the wooden table was complete.",
        "comet",
        "notebook",
        "amber",
    ),
    (
        "Rain tapped steadily against the slate roof of the workshop.",
        "Outside, pedestrians folded their umbrellas under a bright clearing sky.",
        "clockwork",
        "kettle",
        "copper",
    ),
    (
        "Tomas unpacked a leather satchel beside the mountain trailhead.",
        "At the stone summit, he finally sketched the distant western ridge.",
        "map",
        "cloak",
        "crimson",
    ),
    (
        "The curator unlocked the quiet north wing before any visitors arrived.",
        "Later that evening, guests gathered around the glowing atrium fountain.",
        "scroll",
        "goblet",
        "emerald",
    ),
    (
        "Sparks drifted upward as the blacksmith stoked the corner hearth.",
        "Before sunset, the finished gate stood mounted between both pillars.",
        "anvil",
        "key",
        "iron",
    ),
    (
        "Drifting fog hid the narrow canal behind old stone warehouses.",
        "Soon after noon, sunlight warmed the quiet cobblestone embankment.",
        "barge",
        "envelope",
        "cobalt",
    ),
    (
        "Clara opened the heavy pine trunk in her grandmother's attic.",
        "Downstairs, the grandfather clock struck four in the silent hallway.",
        "violin",
        "ribbon",
        "velvet",
    ),
    (
        "Fresh cedar shavings curled beside the carpenter's workbench.",
        "By nightfall, the sturdy rowing skiff rested ready along the shore.",
        "chisel",
        "anchor",
        "brass",
    ),
    (
        "Frost traced pale patterns across the greenhouse glass panes.",
        "Inside the warm conservatory, orange blossoms filled the air with scent.",
        "shears",
        "pitcher",
        "ceramic",
    ),
]

_DUAL_ANCHORS: List[Tuple[str, str, str, str, str]] = [
    ("Before sunrise,", "the harbor.", "sailor", "beacon", "silent"),
    ("Inside the vault,", "broken seal.", "ledger", "key", "ancient"),
    ("Across the canyon,", "wooden bridge.", "mule", "torch", "narrow"),
    ("Beneath the pines,", "melted snow.", "cabin", "teapot", "warm"),
    ("After the storm,", "wet stone.", "falcon", "mirror", "golden"),
    ("Around the square,", "evening bells.", "baker", "carriage", "crowded"),
    ("Along the ridge,", "western wind.", "herder", "whistle", "steep"),
    ("Beside the fountain,", "quiet gallery.", "sculptor", "notebook", "marble"),
    ("Through the archway,", "sunlit courtyard.", "mason", "sundial", "carved"),
    ("Past the vineyard,", "distant sea.", "cyclist", "basket", "woven"),
]


def generate_tandem_benchmark(n: int = 40, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate `n` balanced bidirectional + dual-anchor benchmark tasks."""
    n_bridge = n // 2
    n_anchor = n - n_bridge
    rng = random.Random(seed)
    tasks: List[Dict[str, Any]] = []

    mods_extra = ["quietly gleaming", "carefully wrapped", "weathered bronze", "bright indigo", "slender crystal", "handcrafted wooden"]

    for i in range(n_bridge):
        pref, suff, ent_a, ent_b, mod_base = _BRIDGE_PAIRS[i % len(_BRIDGE_PAIRS)]
        mod_a = mod_base if i < len(_BRIDGE_PAIRS) else rng.choice(mods_extra).split()[-1]
        if mod_a == ent_a or mod_a == ent_b:
            mod_a = "silver"
        tasks.append(
            {
                "id": f"tandem_b_{i:02d}",
                "family": "bidirectional_bridge",
                "prefix_text": pref,
                "suffix_text": suff,
                "start_anchor": "",
                "end_anchor": "",
                "ent_a": ent_a,
                "ent_b": ent_b,
                "mod_a": mod_a,
                "seed": 5000 + i,
            }
        )

    alt_ents = [("owl", "telescope"), ("courier", "violin"), ("botanist", "flask"), ("watchmaker", "compass")]
    for j in range(n_anchor):
        sa, ea, ea_ent, eb_ent, ma = _DUAL_ANCHORS[j % len(_DUAL_ANCHORS)]
        if j >= len(_DUAL_ANCHORS):
            ea_ent, eb_ent = alt_ents[(j - len(_DUAL_ANCHORS)) % len(alt_ents)]
        tasks.append(
            {
                "id": f"tandem_a_{j:02d}",
                "family": "dual_anchor_synthesis",
                "prefix_text": "",
                "suffix_text": "",
                "start_anchor": sa,
                "end_anchor": ea,
                "ent_a": ea_ent,
                "ent_b": eb_ent,
                "mod_a": ma,
                "seed": 6000 + j,
            }
        )
    return tasks


def _word_pos(text_lower: str, word: str) -> int:
    m = re.search(rf"\b{re.escape(word.lower())}\w*\b", text_lower)
    return m.start() if m else -1


def _has_ngram_copy(text_a: str, text_b: str, k: int = 5) -> bool:
    wa = re.findall(r"[a-z0-9']+", (text_a or "").lower())
    wb = re.findall(r"[a-z0-9']+", (text_b or "").lower())
    if len(wa) < k or len(wb) < k:
        return False
    grams_b = {tuple(wb[i : i + k]) for i in range(len(wb) - k + 1)}
    return any(tuple(wa[i : i + k]) in grams_b for i in range(len(wa) - k + 1))


def verify_tandem_task(middle_text: str, full_text: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """Deterministic verifier for bidirectional bridges and dual-anchor synthesis."""
    mid = (middle_text or "").strip()
    full = (full_text or "").strip()
    mid_low = mid.lower()
    full_low = full.lower()
    words_mid = re.findall(r"\S+", mid)
    words_full = re.findall(r"\S+", full)

    pos_a = _word_pos(mid_low, task["ent_a"])
    pos_b = _word_pos(mid_low, task["ent_b"])
    has_mod = _word_pos(mid_low, task["mod_a"]) >= 0
    order_ok = (pos_a >= 0) and (pos_b >= 0) and (pos_a < pos_b)

    if task["family"] == "bidirectional_bridge":
        len_ok = 14 <= len(words_mid) <= 65
        no_copy = (not _has_ngram_copy(mid, task["prefix_text"], 5)) and (
            not _has_ngram_copy(mid, task["suffix_text"], 5)
        )
        anchor_ok = True
        valid = order_ok and has_mod and len_ok and no_copy
        return {
            "valid": valid,
            "order_ok": order_ok,
            "has_mod": has_mod,
            "len_ok": len_ok,
            "no_copy": no_copy,
            "anchor_ok": anchor_ok,
            "word_count": len(words_mid),
        }

    # dual_anchor_synthesis
    sa_low = task["start_anchor"].strip().lower()
    ea_low = task["end_anchor"].strip().lower()
    clean_full = re.sub(r"\s+", " ", full_low).strip()
    # Accept exact end_anchor match or ignoring trailing whitespace
    start_ok = clean_full.startswith(sa_low)
    end_ok = clean_full.endswith(ea_low) or clean_full.rstrip(".!?").endswith(ea_low.rstrip(".!?"))
    anchor_ok = start_ok and end_ok
    pos_a_full = _word_pos(full_low, task["ent_a"])
    pos_b_full = _word_pos(full_low, task["ent_b"])
    order_full_ok = (pos_a_full >= 0) and (pos_b_full >= 0) and (pos_a_full < pos_b_full)
    has_mod_full = _word_pos(full_low, task["mod_a"]) >= 0
    len_ok = 18 <= len(words_full) <= 65
    valid = anchor_ok and order_full_ok and has_mod_full and len_ok
    return {
        "valid": valid,
        "order_ok": order_full_ok,
        "has_mod": has_mod_full,
        "len_ok": len_ok,
        "no_copy": True,
        "anchor_ok": anchor_ok,
        "word_count": len(words_full),
    }


_ARITH_SCENES: List[Tuple[str, str, str, str]] = [
    ("crates", "jars", "shipped away", "ready for the morning ferry."),
    ("trays", "rolls", "sold early", "left on the bakery rack."),
    ("bundles", "bolts", "used upstairs", "packed inside the workshop crate."),
    ("baskets", "apples", "shared at lunch", "waiting by the orchard gate."),
    ("cartons", "lanterns", "hung along piers", "stored for the winter storm."),
    ("boxes", "tiles", "laid by noon", "stacked near the courtyard wall."),
    ("packs", "candles", "lit at dusk", "kept inside the stone chapel."),
    ("cases", "vials", "sent for testing", "sealed on the laboratory shelf."),
    ("bags", "coins", "paid to sailors", "locked inside the iron chest."),
    ("shelves", "books", "lent to students", "cataloged in the north wing."),
]

_FACTUAL_BRIDGES: List[Tuple[str, str, str, str, str, str]] = [
    ("In the observatory log,", "quiet northern sky.", "the red planet in our solar system", "Mars", "the largest planet in the solar system", "Jupiter"),
    ("Inside the museum wing,", "closed glass case.", "the chemical symbol for gold", "Au", "the chemical symbol for silver", "Ag"),
    ("Along the harbor desk,", "faded ink stamp.", "the capital city of Japan", "Tokyo", "the capital city of France", "Paris"),
    ("Beside the dusty globe,", "sunset over rooftops.", "the capital city of Italy", "Rome", "the capital city of Spain", "Madrid"),
    ("Across the lab bench,", "cool morning air.", "the chemical symbol for iron", "Fe", "the chemical symbol for sodium", "Na"),
    ("Under the reading lamp,", "heavy oak shelf.", "the author of Hamlet (surname)", "Shakespeare", "the author of The Odyssey", "Homer"),
    ("At the mountain pass,", "distant river valley.", "the tallest mountain on Earth", "Everest", "the longest river in Egypt", "Nile"),
    ("On the old currency chart,", "iron harbor vault.", "the currency of Japan", "yen", "the currency of Britain", "pound"),
    ("During the geometry lesson,", "chalk dust settled.", "a three-sided polygon", "triangle", "a four-equal-sided shape", "square"),
    ("Before the autumn voyage,", "calm western sea.", "the closest planet to the Sun", "Mercury", "the ringed planet", "Saturn"),
    ("In the chemistry notes,", "labeled glass flask.", "the chemical symbol for copper", "Cu", "the chemical symbol for potassium", "K"),
    ("Near the embassy map,", "evening train whistle.", "the capital city of Germany", "Berlin", "the capital city of Egypt", "Cairo"),
    ("Across the marble hall,", "midnight bell chime.", "the capital city of Greece", "Athens", "the capital city of Austria", "Vienna"),
    ("Inside the winter ledger,", "warm stone hearth.", "frozen solid water", "ice", "water heated into gas", "steam"),
    ("On the northern express,", "freshly painted station.", "the capital city of Canada", "Ottawa", "the capital city of Norway", "Oslo"),
    ("Behind the archival desk,", "quiet reading room.", "the capital city of Thailand", "Bangkok", "the capital city of Sweden", "Stockholm"),
    ("Below the weather vane,", "bright coastal dawn.", "the chemical symbol for oxygen", "O", "the chemical symbol for nitrogen", "N"),
    ("Past the border gate,", "crowded market square.", "the currency of Mexico", "peso", "the currency of India", "rupee"),
    ("At the diplomatic table,", "clear mountain dusk.", "the capital city of Brazil", "Brasilia", "the capital city of Poland", "Warsaw"),
    ("Beside the brass astrolabe,", "open courtyard arch.", "the capital city of Turkey", "Ankara", "the capital city of Peru", "Lima"),
]


def generate_reasoning_bridge_benchmark(n: int = 40, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate `n` balanced arithmetic + multi-hop factual dual-anchor bridge tasks."""
    rng = random.Random(seed)
    n_arith = n // 2
    n_fact = n - n_arith
    tasks: List[Dict[str, Any]] = []

    used_arith = set()
    while len(tasks) < n_arith:
        a = rng.randint(12, 19)
        b = rng.randint(4, 9)
        prod = a * b
        c = rng.randint(11, min(39, prod - 12))
        ans = prod - c
        if len({a, b, c, prod, ans}) < 5:
            continue
        key = (a, b, c)
        if key in used_arith:
            continue
        used_arith.add(key)

        idx = len(tasks)
        cont, item_w, verb, end_a = _ARITH_SCENES[idx % len(_ARITH_SCENES)]
        start_a = f"Starting with {a} {cont} of {b} {item_w},"
        tasks.append(
            {
                "id": f"exp3_m_{idx:02d}",
                "family": "arithmetic_bridge",
                "start_anchor": start_a,
                "end_anchor": end_a,
                "clue_text": f"multiply {a} by {b} for the initial total, then subtract {c} {verb} to leave the final count",
                "req_step1": str(prod),
                "req_step2": str(ans),
                "word_min": 18,
                "word_max": 36,
                "seed": 7000 + idx,
            }
        )

    for j in range(n_fact):
        sa, ea, clue1, ans1, clue2, ans2 = _FACTUAL_BRIDGES[j % len(_FACTUAL_BRIDGES)]
        tasks.append(
            {
                "id": f"exp3_f_{j:02d}",
                "family": "factual_anchored_bridge",
                "start_anchor": sa,
                "end_anchor": ea,
                "clue_text": f"first answer {clue1}, and strictly later answer {clue2}",
                "req_step1": ans1,
                "req_step2": ans2,
                "word_min": 18,
                "word_max": 36,
                "seed": 8000 + j,
            }
        )
    return tasks


def verify_reasoning_bridge(full_text: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """Strict programmatic verifier checking exact anchors, ordered reasoning, and length."""
    full = re.sub(r"\s+", " ", (full_text or "").strip())
    low = full.lower()
    words = re.findall(r"\S+", full)
    wc = len(words)

    sa_low = task["start_anchor"].strip().lower()
    ea_low = task["end_anchor"].strip().lower()
    start_ok = low.startswith(sa_low)
    end_ok = low.endswith(ea_low) or low.rstrip(".!?").endswith(ea_low.rstrip(".!?"))
    anchor_ok = start_ok and end_ok

    s1 = str(task["req_step1"]).lower()
    s2 = str(task["req_step2"]).lower()
    # Whole-token match so '8' doesn't match '18' or 'O' doesn't match 'on'
    m1 = re.search(rf"(?<![A-Za-z0-9]){re.escape(s1)}(?![A-Za-z0-9])", low)
    m2 = re.search(rf"(?<![A-Za-z0-9]){re.escape(s2)}(?![A-Za-z0-9])", low)
    reasoning_ok = (m1 is not None) and (m2 is not None) and (m1.start() < m2.start())

    len_ok = int(task.get("word_min", 18)) <= wc <= int(task.get("word_max", 36))
    valid = anchor_ok and reasoning_ok and len_ok
    return {
        "valid": valid,
        "start_ok": start_ok,
        "end_ok": end_ok,
        "anchor_ok": anchor_ok,
        "reasoning_ok": reasoning_ok,
        "len_ok": len_ok,
        "word_count": wc,
    }


def tempered_poe_logprobs(
    logp_diff: Sequence[float], logp_ar: Sequence[float], beta: float = 0.40
) -> List[float]:
    """Pure-Python reference Tempered PoE normalization: logp_t = (1-beta)*ld + beta*la - Z."""
    raw = [(1.0 - beta) * float(d) + beta * float(a) for d, a in zip(logp_diff, logp_ar)]
    if not raw:
        return []
    m = max(raw)
    exps = [math.exp(v - m) for v in raw]
    z = m + math.log(sum(exps))
    return [v - z for v in raw]


def _jacobi_eigenvalues(matrix: List[List[float]], max_iters: int = 200) -> List[float]:
    n = len(matrix)
    if n == 0:
        return []
    if n == 1:
        return [matrix[0][0]]
    a = [row[:] for row in matrix]
    for _ in range(max_iters * n * n):
        p, q = 0, 1
        max_val = 0.0
        for i in range(n):
            for j in range(i + 1, n):
                v = abs(a[i][j])
                if v > max_val:
                    max_val = v
                    p, q = i, j
        if max_val < 1e-12:
            break
        app, aqq, apq = a[p][p], a[q][q], a[p][q]
        if apq == 0.0:
            continue
        tau = (aqq - app) / (2.0 * apq)
        t = (1.0 if tau >= 0.0 else -1.0) / (abs(tau) + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c
        a[p][p] = app - t * apq
        a[q][q] = aqq + t * apq
        a[p][q] = 0.0
        a[q][p] = 0.0
        for r in range(n):
            if r == p or r == q:
                continue
            arp, arq = a[r][p], a[r][q]
            a[r][p] = c * arp - s * arq
            a[p][r] = a[r][p]
            a[r][q] = s * arp + c * arq
            a[q][r] = a[r][q]
    return [a[i][i] for i in range(n)]


def compute_vendi_score(embeddings: Sequence[Sequence[float]]) -> float:
    """Compute Vendi Score exp(H(lambda)) from embedding vectors."""
    rows: List[List[float]] = []
    for vec in embeddings:
        row = [float(x) for x in vec]
        norm = math.sqrt(sum(x * x for x in row))
        if norm > 1e-12:
            rows.append([x / norm for x in row])
    n = len(rows)
    if n == 0:
        return 0.0
    if n == 1:
        return 1.0
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i, n):
            dot = sum(a * b for a, b in zip(rows[i], rows[j]))
            sim[i][j] = dot
            sim[j][i] = dot
    eigvals = [max(0.0, ev) for ev in _jacobi_eigenvalues(sim)]
    total = sum(eigvals)
    if total <= 1e-12:
        return 0.0
    entropy = 0.0
    for ev in eigvals:
        p = ev / total
        if p > 1e-12:
            entropy -= p * math.log(p)
    return round(math.exp(entropy), 4)
