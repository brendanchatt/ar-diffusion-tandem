"""Verifiable tasks and dataset generators for Bet 1 falsification experiments.

Pure Python stdlib implementation so datasets and verifiers run locally on CPU
without GPU or third-party dependencies.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, asdict
from fractions import Fraction
import random
import re
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Task 1: Countdown (Multi-Solution Verifiable Arithmetic)
# ---------------------------------------------------------------------------

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div)
_OP_SYMBOL = {
    ast.Add: "+",
    ast.Sub: "-",
    ast.Mult: "*",
    ast.Div: "/",
}


def canonicalize_ast(node: ast.AST) -> str:
    """Return a canonical string for an arithmetic AST node.

    Flattens and sorts children for commutative/associative ops (+, *) so
    algebraically equivalent rearrangements like (2+3)*5 and 5*(3+2) produce
    the exact same canonical representation.
    """
    if isinstance(node, ast.Expression):
        return canonicalize_ast(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return str(node.value)
    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _ALLOWED_BINOPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        sym = _OP_SYMBOL[op_type]
        if op_type in (ast.Add, ast.Mult):
            terms: List[str] = []

            def _collect(sub: ast.AST) -> None:
                if isinstance(sub, ast.BinOp) and isinstance(sub.op, op_type):
                    _collect(sub.left)
                    _collect(sub.right)
                else:
                    terms.append(canonicalize_ast(sub))

            _collect(node)
            terms.sort()
            return f"({sym} {' '.join(terms)})"
        left_s = canonicalize_ast(node.left)
        right_s = canonicalize_ast(node.right)
        return f"({sym} {left_s} {right_s})"
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _eval_ast_fraction(node: ast.AST, used_nums: List[int]) -> Fraction:
    """Safely evaluate a validated arithmetic AST using exact Fractions."""
    if isinstance(node, ast.Expression):
        return _eval_ast_fraction(node.body, used_nums)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError(f"Non-integer constant: {node.value!r}")
        if node.value < 0:
            raise ValueError("Negative constants are not allowed")
        used_nums.append(node.value)
        return Fraction(node.value)
    if isinstance(node, ast.BinOp):
        left_val = _eval_ast_fraction(node.left, used_nums)
        right_val = _eval_ast_fraction(node.right, used_nums)
        if isinstance(node.op, ast.Add):
            return left_val + right_val
        if isinstance(node.op, ast.Sub):
            return left_val - right_val
        if isinstance(node.op, ast.Mult):
            return left_val * right_val
        if isinstance(node.op, ast.Div):
            if right_val == 0:
                raise ZeroDivisionError("Division by zero")
            return left_val / right_val
        raise ValueError(f"Unsupported operator: {type(node.op).__name__}")
    raise ValueError(f"Disallowed AST node: {type(node).__name__}")


def _replace_latex_frac(s: str) -> str:
    """Convert \\frac{a}{b} (with simple braces) into ((a)/(b))."""
    while "\\frac{" in s:
        idx = s.find("\\frac{")
        pos = idx + len("\\frac{")
        depth = 1
        while pos < len(s) and depth > 0:
            if s[pos] == "{":
                depth += 1
            elif s[pos] == "}":
                depth -= 1
            pos += 1
        if depth != 0:
            break
        num = s[idx + len("\\frac{") : pos - 1]
        rest = s[pos:].lstrip()
        if not rest.startswith("{"):
            break
        pos2 = 1
        depth2 = 1
        while pos2 < len(rest) and depth2 > 0:
            if rest[pos2] == "{":
                depth2 += 1
            elif rest[pos2] == "}":
                depth2 -= 1
            pos2 += 1
        if depth2 != 0:
            break
        den = rest[1 : pos2 - 1]
        s = s[:idx] + f"(({num})/({den}))" + rest[pos2:]
    return s


def _clean_expr_candidate(raw: str, target: Optional[int] = None) -> str:
    """Strip formatting noise ($, backticks, = target, trailing punctuation)."""
    s = raw.strip()
    s = s.strip("`$ \t\n\r")
    s = _replace_latex_frac(s)
    s = (
        s.replace("\\times", "*")
        .replace("×", "*")
        .replace("\\cdot", "*")
        .replace("·", "*")
        .replace("\\div", "/")
        .replace("÷", "/")
        .replace("−", "-")
    )
    if "=" in s:
        parts = [p.strip() for p in s.split("=") if p.strip()]
        if len(parts) >= 2:
            if target is not None and parts[-1].rstrip(".").strip() == str(target):
                s = parts[-2]
            else:
                s = parts[0]
    s = s.rstrip(".,;:!? ")
    return s.strip()


def _extract_boxed_contents(text: str) -> List[str]:
    """Extract contents inside \\boxed{...}, handling nested braces."""
    results: List[str] = []
    marker = "\\boxed{"
    idx = 0
    while True:
        start = text.find(marker, idx)
        if start == -1:
            break
        pos = start + len(marker)
        depth = 1
        while pos < len(text) and depth > 0:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            results.append(text[start + len(marker) : pos - 1])
            idx = pos
        else:
            break
    return results


def _extract_countdown_candidates(text: str, target: int) -> List[str]:
    """Return ordered candidate arithmetic expression strings from model output."""
    candidates: List[str] = []

    # 1. \boxed{...} (most recent first)
    for boxed in reversed(_extract_boxed_contents(text)):
        c = _clean_expr_candidate(boxed, target=target)
        if c:
            candidates.append(c)

    # 2. Explicit Answer: / Expression: prefixes
    ans_matches = re.findall(
        r"(?:final\s+answer|answer|expression|solution)\s*[:=]\s*([^\n]+)",
        text,
        flags=re.IGNORECASE,
    )
    for m in reversed(ans_matches):
        c = _clean_expr_candidate(m, target=target)
        if c:
            candidates.append(c)

    # 3. Any equation ending in = <target>
    eq_pattern = re.compile(rf"([0-9\s+\-*/()]+)=\s*{re.escape(str(target))}\b")
    for m in reversed(eq_pattern.findall(text)):
        c = _clean_expr_candidate(m, target=target)
        if c:
            candidates.append(c)

    # 4. Fallback: arithmetic expressions with at least one operator
    expr_pattern = re.compile(r"(?:\(*\s*\d+\s*\)*\s*[+\-*/]\s*)+\(*\s*\d+\s*\)*")
    for m in reversed(expr_pattern.findall(text)):
        c = _clean_expr_candidate(m, target=target)
        if c:
            candidates.append(c)

    # Deduplicate while preserving order
    seen = set()
    unique_candidates: List[str] = []
    for c in candidates:
        if c not in seen:
            seen.add(c)
            unique_candidates.append(c)
    return unique_candidates


def _parse_and_check_expr(
    expr_str: str, numbers: List[int], target: int
) -> Dict[str, Any]:
    """Parse a single expression string and validate against Countdown rules."""
    try:
        tree = ast.parse(expr_str, mode="eval")
    except SyntaxError as exc:
        return {
            "valid": False,
            "canonical_expr": None,
            "extracted_expr": expr_str,
            "reason": f"syntax_error: {exc}",
        }

    used_nums: List[int] = []
    try:
        val = _eval_ast_fraction(tree, used_nums)
    except ZeroDivisionError:
        return {
            "valid": False,
            "canonical_expr": None,
            "extracted_expr": expr_str,
            "reason": "division_by_zero",
        }
    except ValueError as exc:
        return {
            "valid": False,
            "canonical_expr": None,
            "extracted_expr": expr_str,
            "reason": f"invalid_ast: {exc}",
        }

    if len(used_nums) < 2:
        return {
            "valid": False,
            "canonical_expr": None,
            "extracted_expr": expr_str,
            "reason": "fewer_than_2_numbers",
        }

    avail_counts = Counter(numbers)
    used_counts = Counter(used_nums)
    for num, cnt in used_counts.items():
        if cnt > avail_counts[num]:
            return {
                "valid": False,
                "canonical_expr": None,
                "extracted_expr": expr_str,
                "reason": f"invalid_number_usage: {num} used {cnt}x (allowed {avail_counts[num]}x)",
            }

    if val != Fraction(target):
        return {
            "valid": False,
            "canonical_expr": None,
            "extracted_expr": expr_str,
            "reason": f"wrong_value: got {val}, expected {target}",
        }

    canon = canonicalize_ast(tree)
    return {
        "valid": True,
        "canonical_expr": canon,
        "extracted_expr": expr_str,
        "reason": "ok",
    }


def verify_countdown(text: str, numbers: List[int], target: int) -> Dict[str, Any]:
    """Verify a model completion for a Countdown puzzle."""
    candidates = _extract_countdown_candidates(text, target)
    if not candidates:
        return {
            "valid": False,
            "canonical_expr": None,
            "extracted_expr": None,
            "reason": "no_expression_found",
        }

    first_failure: Optional[Dict[str, Any]] = None
    for cand in candidates:
        res = _parse_and_check_expr(cand, numbers, target)
        if res["valid"]:
            return res
        if first_failure is None:
            first_failure = res

    return first_failure or {
        "valid": False,
        "canonical_expr": None,
        "extracted_expr": None,
        "reason": "no_valid_expression",
    }


def find_countdown_solutions(
    numbers: List[int], target: int, min_stop: int = 6
) -> List[str]:
    """Exact Fraction DFS solver returning up to `min_stop` distinct canonical expressions."""
    target_frac = Fraction(target)
    solutions: Dict[str, str] = {}

    def _dfs(items: List[Tuple[Fraction, str, int]]) -> None:
        if len(solutions) >= min_stop:
            return
        n = len(items)
        for val, expr, cnt in items:
            if cnt >= 2 and val == target_frac:
                try:
                    canon = canonicalize_ast(ast.parse(expr, mode="eval"))
                except ValueError:
                    continue
                if canon not in solutions:
                    solutions[canon] = expr
                    if len(solutions) >= min_stop:
                        return
        if n < 2:
            return

        for i in range(n):
            for j in range(i + 1, n):
                v1, e1, c1 = items[i]
                v2, e2, c2 = items[j]
                rest = [items[k] for k in range(n) if k != i and k != j]
                c_sum = c1 + c2

                next_candidates: List[Tuple[Fraction, str, int]] = [
                    (v1 + v2, f"({e1}+{e2})", c_sum),
                    (v1 * v2, f"({e1}*{e2})", c_sum),
                    (v1 - v2, f"({e1}-{e2})", c_sum),
                    (v2 - v1, f"({e2}-{e1})", c_sum),
                ]
                if v2 != 0:
                    next_candidates.append((v1 / v2, f"({e1}/{e2})", c_sum))
                if v1 != 0:
                    next_candidates.append((v2 / v1, f"({e2}/{e1})", c_sum))

                for nv, ne, nc in next_candidates:
                    _dfs(rest + [(nv, ne, nc)])
                    if len(solutions) >= min_stop:
                        return

    init_items = [(Fraction(x), str(x), 1) for x in numbers]
    _dfs(init_items)
    return list(solutions.values())


def format_countdown_prompt(numbers: List[int], target: int) -> str:
    nums_str = ", ".join(str(x) for x in numbers)
    return (
        f"Using a subset of at least two numbers from [{nums_str}] (each number may be "
        f"used at most once) and the operations +, -, *, /, write an arithmetic "
        f"expression that equals {target}. Use parentheses where needed. "
        f"Show brief step-by-step arithmetic to check your work, then put your final expression inside \\boxed{{...}}."
    )


def generate_countdown_dataset(n: int = 50, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically generate `n` Countdown puzzles with >= 6 distinct canonical solutions."""
    rng = random.Random(seed)
    dataset: List[Dict[str, Any]] = []
    seen_puzzles = set()

    attempts = 0
    while len(dataset) < n and attempts < n * 200:
        attempts += 1
        k_nums = 4 if (len(dataset) % 2 == 0) else 5
        numbers = sorted(rng.randint(1, 15) for _ in range(k_nums))
        target = rng.randint(12, 60)
        key = (tuple(numbers), target)
        if key in seen_puzzles:
            continue

        sols = find_countdown_solutions(numbers, target, min_stop=6)
        if len(sols) >= 6:
            seen_puzzles.add(key)
            idx = len(dataset)
            dataset.append(
                {
                    "id": f"countdown_{idx:03d}",
                    "task": "countdown",
                    "numbers": numbers,
                    "target": target,
                    "sample_solutions": sols,
                    "prompt": format_countdown_prompt(numbers, target),
                }
            )

    if len(dataset) < n:
        raise RuntimeError(f"Only generated {len(dataset)}/{n} countdown puzzles")
    return dataset


# ---------------------------------------------------------------------------
# Task 2: Constrained Creative Bridge / Infill (Bidirectional + Causal)
# ---------------------------------------------------------------------------

_INFILL_SCENARIOS: List[Tuple[str, str, List[str]]] = [
    ("The lighthouse keeper checked the barometer one last time before midnight.", "By dawn, the brass compass was the only thing left on the pier.", ["fog", "lantern", "tide"]),
    ("Mara unfolded the faded blueprint across the workshop table.", "When the clock struck six, the gears finally clicked into silence.", ["copper", "sketch", "spring"]),
    ("Snow had already buried the lower steps of the observatory.", "The astronomer closed her notebook and smiled at the empty sky.", ["lens", "frost", "orbit"]),
    ("A single red envelope lay beside the rusted mailbox.", "They walked back up the gravel lane without looking behind them.", ["stamp", "gravel", "secret"]),
    ("The subway car stalled halfway beneath the East River.", "Stepping onto the sunlit platform felt like waking from another century.", ["flicker", "tunnel", "echo"]),
    ("Every clock in the watchmaker's shop ran seven minutes slow.", "At noon, the apprentice finally understood why the chimes never agreed.", ["pendulum", "velvet", "chime"]),
    ("The botanist pressed the strange silver fern between two sheets of linen.", "Years later, the greenhouse still smelled faintly of rain and cedar.", ["petal", "glass", "cedar"]),
    ("Captain Sato marked the reef in charcoal on the soaked chart.", "The harbor bells welcomed the schooner home before the storm broke.", ["anchor", "current", "sail"]),
    ("The antique piano in the attic had three missing ivory keys.", "A single quiet chord lingered long after the lid was lowered.", ["dust", "chord", "attic"]),
    ("No one in the village remembered who had planted the stone orchard.", "Under the harvest moon, the lanterns swayed like distant stars.", ["orchard", "lantern", "harvest"]),
    ("Elena zipped her camera bag as the desert wind began to rise.", "Back in the darkroom, the final print revealed a shadow no one saw.", ["dune", "shutter", "shadow"]),
    ("The old ferry groaned as it pulled away from the timber dock.", "On the far shore, a warm kitchen window glowed through the mist.", ["timber", "mist", "window"]),
    ("Three crates of unlabelled vinyl sat in the basement corner.", "By midnight, the needle had traced a melody nobody could name.", ["vinyl", "needle", "melody"]),
    ("The baker dusted flour over the scarred maple counter.", "Long before sunrise, the warm scent of loaves drifted down the alley.", ["yeast", "oven", "alley"]),
    ("Julian spotted the crack in the cathedral's stained-glass rose.", "As afternoon faded, crimson light pooled quietly across the stone floor.", ["crimson", "scaffold", "stone"]),
    ("The courier's bicycle chain snapped two blocks from the bridge.", "The sealed courier pouch reached the archive with seconds to spare.", ["bridge", "archive", "pedal"]),
    ("Tide pools glittered along the basalt shelf at low water.", "When the waves returned, the carved shell vanished beneath the foam.", ["basalt", "shell", "foam"]),
    ("The librarian unlocked the narrow oak door behind the maps.", "Tucked inside the ledger was a train ticket from 1954.", ["ledger", "ticket", "oak"]),
    ("A stray fox paused at the edge of the frozen pond.", "Only delicate tracks in the powder showed which way it had gone.", ["fox", "powder", "willow"]),
    ("The glassblower lifted the glowing crucible from the furnace.", "Set beside the window, the finished vase caught the morning gold.", ["furnace", "amber", "breath"]),
    ("Rain drummed steadily against the tin roof of the radio shack.", "Through the static, a distant morse signal repeated three coordinates.", ["static", "antenna", "signal"]),
    ("The archaeologist brushed dry silt from the clay amphora.", "Catalogued by dusk, the vessel joined a shelf of forgotten voyages.", ["silt", "clay", "voyage"]),
    ("Two chess pieces were missing from the carved walnut board.", "The final move left the whole café leaning quietly over the table.", ["walnut", "knight", "espresso"]),
    ("The violinist tightened her bow backstage behind the velvet curtain.", "When the applause faded, the hall felt impossibly vast and still.", ["rosin", "curtain", "applause"]),
    ("A sudden power cut plunged the aquarium gallery into blue twilight.", "By the time the lights returned, the crowd had scarcely moved.", ["coral", "gallery", "glow"]),
    ("The mountaineer checked the frayed rope coiled at his waist.", "From the ridge, the valley looked like a patchwork of silver ribbons.", ["ridge", "granite", "ribbon"]),
    ("Leaves swirled across the empty tennis court in late October.", "Walking home, she tucked the stray yellow leaf inside her coat.", ["autumn", "chalk", "pocket"]),
    ("The ceramicist centered a cold lump of stoneware on the spinning wheel.", "Out of the kiln came a bowl speckled like a thrush's egg.", ["kiln", "glaze", "wheel"]),
    ("A narrow footpath wound behind the abandoned quarry.", "At the summit, rusted iron rails pointed straight toward the sea.", ["quarry", "iron", "cliff"]),
    ("The night-shift nurse brewed a fresh pot of peppermint tea.", "Sunlight through the blinds signaled the quiet end of a long watch.", ["hallway", "kettle", "blinds"]),
    ("Water dripped steadily from the mossy stone gargoyle.", "Below the eaves, sparrows darted between puddles in the courtyard.", ["gargoyle", "courtyard", "sparrow"]),
    ("The bookbinder smoothed fresh linen across the cracked spine.", "Placed back on the shelf, the volume looked ready for another century.", ["thread", "spine", "glue"]),
    ("Smoke curled lazily from the stone chimney above the pine ridge.", "Inside, embers crackled while snow tapped gently on the pane.", ["ember", "pine", "pane"]),
    ("The diver adjusted her mask before rolling backward off the zodiac.", "Surfacing twenty minutes later, she held up a brass ship's bell.", ["kelp", "bubble", "bell"]),
    ("A freight train rumbled past the crossing at the edge of town.", "After the red taillights vanished, crickets reclaimed the summer night.", ["crossing", "cricket", "rail"]),
    ("The apothecary weighed dried lavender on a small brass balance.", "Each labeled vial caught a pale reflection of the streetlamp outside.", ["lavender", "vial", "balance"]),
    ("Frost etched silver ferns across the inside of the greenhouse.", "By noon, warmth from the pipes woke the dormant citrus blossoms.", ["citrus", "pipe", "frost"]),
    ("The cartographer unrolled vellum over a freshly inked coastline.", "Satisfied with the contours, he capped his pen and blew out the candle.", ["vellum", "ink", "compass"]),
    ("A paper kite snagged high in the branches of the sycamore.", "With a final tug on the string, it fluttered down into the grass.", ["sycamore", "string", "breeze"]),
    ("The tugboat nudged the barge slowly toward the foggy lock.", "Once the gates closed, calm water mirrored the yellow harbor cranes.", ["barge", "lock", "crane"]),
    ("Dust motes danced inside the projector beam of the old theater.", "As the credits rolled, nobody reached for their coat right away.", ["projector", "velvet", "credits"]),
    ("The beekeeper lifted a wooden frame humming with summer nectar.", "By September, jars of wildflower honey lined the cellar shelves.", ["hive", "nectar", "cellar"]),
    ("A bronze sundial stood crooked in the overgrown herb garden.", "At dusk, thyme and rosemary scented the cooling air around the bench.", ["sundial", "thyme", "shadow"]),
    ("The locksmith tested a ring of tarnished skeleton keys.", "With one gentle click, the cedar chest finally swung open.", ["keyhole", "cedar", "latch"]),
    ("Sea mist clung to the cobblestones outside the fish market.", "By midmorning, gulls wheeled loudly over empty wooden crates.", ["cobblestone", "gull", "crate"]),
    ("The calligrapher ground black pine soot on a wet slate stone.", "One confident brushstroke completed the character on rice paper.", ["slate", "brush", "ink"]),
    ("An old windmill creaked above the dry wheat field.", "Toward evening, thunderclouds gathered purple on the western horizon.", ["wheat", "horizon", "breeze"]),
    ("The luthier tapped the spruce soundboard with his knuckles.", "Strung for the first time, the cello answered with a deep resonant hum.", ["spruce", "cello", "varnish"]),
    ("Lanterns floated down the dark canal during the autumn festival.", "Far downstream, reflections dissolved into ripples beneath the stone arch.", ["canal", "ripple", "arch"]),
    ("The meteorologist tapped the glass face of the wall barometer.", "Before dinner, the first fat raindrops dimpled the dusty porch.", ["barometer", "porch", "raindrop"]),
]


def _normalize_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def format_infill_prompt(
    opening: str,
    closing: str,
    required_keywords: List[str],
    min_words: int,
    max_words: int,
) -> str:
    kw_str = ", ".join(required_keywords)
    return (
        f"Write a single vivid, logically coherent paragraph of {min_words} to {max_words} words.\n"
        f"Constraints:\n"
        f"1. Start with the exact opening sentence: \"{opening}\"\n"
        f"2. End with the exact closing sentence: \"{closing}\"\n"
        f"3. Naturally include all three keywords: {kw_str}\n"
        f"Output only the paragraph itself."
    )


def generate_infill_dataset(n: int = 50, seed: int = 42) -> List[Dict[str, Any]]:
    """Deterministically generate `n` bidirectional constrained-infill prompts."""
    rng = random.Random(seed)
    indices = list(range(len(_INFILL_SCENARIOS)))
    rng.shuffle(indices)

    dataset: List[Dict[str, Any]] = []
    for idx in range(n):
        sc_idx = indices[idx % len(indices)]
        opening, closing, keywords = _INFILL_SCENARIOS[sc_idx]
        min_words = 30
        max_words = 110
        dataset.append(
            {
                "id": f"infill_{idx:03d}",
                "task": "infill",
                "opening": opening,
                "closing": closing,
                "required_keywords": list(keywords),
                "min_words": min_words,
                "max_words": max_words,
                "prompt": format_infill_prompt(
                    opening, closing, list(keywords), min_words, max_words
                ),
            }
        )
    return dataset


def verify_infill(text: str, item: Dict[str, Any]) -> Dict[str, Any]:
    """Verify opening/closing anchors, keywords, word budget, and non-repetition."""
    cleaned = text.strip()
    norm = _normalize_text(cleaned)
    norm_open = _normalize_text(item["opening"])
    norm_close = _normalize_text(item["closing"])

    words = re.findall(r"\b[\w']+\b", cleaned)
    word_count = len(words)

    # 1. Opening anchor: prefix or inside first 25% of characters (allow trailing punctuation change like '.' -> ',')
    norm_open_core = norm_open.rstrip(".!? ")
    head_cutoff = max(len(norm_open_core) + 20, int(len(norm) * 0.25) + len(norm_open_core))
    has_opening = norm.startswith(norm_open_core) or (norm_open_core in norm[:head_cutoff])

    # 2. Closing anchor: suffix or inside last 25% of characters
    tail_start = max(0, len(norm) - max(len(norm_close) + 20, int(len(norm) * 0.25) + len(norm_close)))
    has_closing = norm.endswith(norm_close) or (norm_close in norm[tail_start:])

    # 3. Required keywords (allow optional simple plural 's')
    kw_hits: Dict[str, bool] = {}
    for kw in item["required_keywords"]:
        pat = re.compile(rf"\b{re.escape(kw.lower())}s?\b", flags=re.IGNORECASE)
        kw_hits[kw] = bool(pat.search(cleaned))
    all_keywords = all(kw_hits.values())

    # 4. Word count budget
    min_w = int(item.get("min_words", 35))
    max_w = int(item.get("max_words", 110))
    in_word_budget = min_w <= word_count <= max_w

    # 5. Degenerate repetition check (unique 4-gram ratio >= 0.75 when >= 8 words)
    lower_words = [w.lower() for w in words]
    if len(lower_words) >= 8:
        ngrams = [tuple(lower_words[i : i + 4]) for i in range(len(lower_words) - 3)]
        unique_ratio = len(set(ngrams)) / max(1, len(ngrams))
        no_repetition = unique_ratio >= 0.75
    else:
        unique_ratio = 1.0 if lower_words else 0.0
        no_repetition = bool(lower_words)

    checks = [
        has_opening,
        has_closing,
        *kw_hits.values(),
        in_word_budget,
        no_repetition,
    ]
    constraint_score = sum(1 for c in checks if c) / len(checks)
    valid = all(checks)

    return {
        "valid": valid,
        "constraint_score": constraint_score,
        "details": {
            "has_opening": has_opening,
            "has_closing": has_closing,
            "keywords": kw_hits,
            "all_keywords": all_keywords,
            "word_count": word_count,
            "in_word_budget": in_word_budget,
            "unique_4gram_ratio": round(unique_ratio, 4),
            "no_repetition": no_repetition,
        },
    }


def load_task_dataset(task_name: str, n: int = 50, seed: int = 42) -> List[Dict[str, Any]]:
    if task_name == "countdown":
        return generate_countdown_dataset(n=n, seed=seed)
    if task_name == "infill":
        return generate_infill_dataset(n=n, seed=seed)
    raise ValueError(f"Unknown task: {task_name}")


def verify_task_output(task_name: str, text: str, item: Dict[str, Any]) -> Dict[str, Any]:
    if task_name == "countdown":
        res = verify_countdown(text, item["numbers"], item["target"])
        res["constraint_score"] = 1.0 if res["valid"] else 0.0
        return res
    if task_name == "infill":
        return verify_infill(text, item)
    raise ValueError(f"Unknown task: {task_name}")
