"""Experiment 7: Parameter-Matched Frontier Stress Test (7B+7B Tandem vs. 14B AR + CoT + BoN).

Directly tests whether AR + Diffusion coupling beats a parameter-matched 14B autoregressive
flagship (`Qwen2.5-14B-Instruct` with Chain-of-Thought and Best-of-N=16) on two regimes
where pure left-to-right decoding faces genuine structural bottlenecks:
- Family A (`global_constraint_schedule`, n=20): 7-slot scheduling puzzles with fixed endpoints
  S1/S7 and 4-5 coupled global constraints, brute-force calibrated to 2..8 valid solutions.
- Family B (`constrained_algo_diversity`, n=20): Python algorithmic problems verified by sandboxed
  unit tests PLUS strict AST constraints banning naive built-ins, measuring both Pass@1/2/4/8
  and structural `Unique Valid Strategies @ 8` via normalized AST fingerprinting.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import itertools
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from stats_utils import extract_code_middle, mcnemar_test, paired_bootstrap_ci
from tasks import compute_vendi_score


ARMS_EXP7 = [
    "qwen14b_ar_cot",
    "qwen14b_ar_cot_bon",
    "qwen7b_ar_cot",
    "dream7b_dlm",
    "tandem_frontier_poe_global",
    "tandem_diff_explore_ar_exec",
]

_SLOT_ITEMS = ["A", "B", "C", "D", "E", "F", "G"]


def unbiased_pass_at_m(n: int, c: int, m: int) -> float:
    """Chen et al. (2021) unbiased Pass@m estimator from c passing out of n samples."""
    if n <= 0 or m <= 0:
        return 0.0
    m_eff = min(n, m)
    if n - c < m_eff:
        return 1.0
    return 1.0 - (math.comb(n - c, m_eff) / math.comb(n, m_eff))


def _eval_constraint(pos: Dict[str, int], con: Tuple[Any, ...]) -> bool:
    kind = con[0]
    if kind == "before":
        return pos[con[1]] < pos[con[2]]
    if kind == "not_adjacent":
        return abs(pos[con[1]] - pos[con[2]]) > 1
    if kind == "exact_gap":
        return abs(pos[con[1]] - pos[con[2]]) == int(con[3])
    if kind == "forbid_slot":
        return pos[con[1]] != int(con[2])
    raise ValueError(f"Unknown constraint kind: {kind}")


def _format_constraint(con: Tuple[Any, ...]) -> str:
    kind = con[0]
    if kind == "before":
        return f"{con[1]} must be scheduled strictly before {con[2]}"
    if kind == "not_adjacent":
        return f"{con[1]} and {con[2]} cannot be in adjacent slots"
    if kind == "exact_gap":
        return f"|slot({con[1]}) - slot({con[2]})| must equal {con[3]}"
    if kind == "forbid_slot":
        return f"{con[1]} cannot be in slot S{con[2]}"
    raise ValueError(f"Unknown constraint kind: {kind}")


def _count_valid_schedule_perms(
    start_item: str, end_item: str, mid_items: Sequence[str], cons: Sequence[Tuple[Any, ...]]
) -> List[Tuple[str, ...]]:
    valid_perms: List[Tuple[str, ...]] = []
    for perm in itertools.permutations(mid_items):
        seq = (start_item,) + perm + (end_item,)
        pos = {item: idx + 1 for idx, item in enumerate(seq)}
        if all(_eval_constraint(pos, c) for c in cons):
            valid_perms.append(seq)
    return valid_perms


def generate_schedule_tasks(n: int = 20, seed: int = 42) -> List[Dict[str, Any]]:
    """Generate `n` 7-slot coupled scheduling puzzles verified to have 2 <= n_valid <= 8."""
    rng = random.Random(seed)
    tasks: List[Dict[str, Any]] = []
    seen_sigs = set()
    attempts = 0
    while len(tasks) < n and attempts < 8000:
        attempts += 1
        items = list(_SLOT_ITEMS)
        rng.shuffle(items)
        start_item, end_item = items[0], items[-1]
        mid = items[1:-1]

        pool: List[Tuple[Any, ...]] = []
        for i in range(len(mid)):
            for j in range(i + 1, len(mid)):
                pool.append(("before", mid[i], mid[j]))
                pool.append(("before", mid[j], mid[i]))
                pool.append(("not_adjacent", mid[i], mid[j]))
                pool.append(("exact_gap", mid[i], mid[j], rng.choice([2, 3])))
        for m in mid:
            pool.append(("forbid_slot", m, rng.randint(2, 6)))
        rng.shuffle(pool)

        chosen: List[Tuple[Any, ...]] = []
        cur_valid = _count_valid_schedule_perms(start_item, end_item, mid, chosen)
        for cand in pool:
            # Avoid symmetric duplicate pair constraints on same pair of items
            cand_items = tuple(sorted([x for x in cand[1:] if isinstance(x, str)]))
            if cand[0] in ("before", "not_adjacent", "exact_gap") and any(
                c[0] in ("before", "not_adjacent", "exact_gap") and tuple(sorted([x for x in c[1:] if isinstance(x, str)])) == cand_items
                for c in chosen
            ):
                continue
            nxt = chosen + [cand]
            nv = _count_valid_schedule_perms(start_item, end_item, mid, nxt)
            if len(nv) >= 2:
                chosen = nxt
                cur_valid = nv
            if 2 <= len(cur_valid) <= 7 and len(chosen) >= 4:
                break

        if not (2 <= len(cur_valid) <= 8) or len(chosen) < 4:
            continue
        sig = (start_item, end_item, tuple(chosen))
        if sig in seen_sigs:
            continue
        seen_sigs.add(sig)

        idx = len(tasks)
        tasks.append({
            "id": f"exp7_sched_{idx:02d}",
            "family": "global_constraint_schedule",
            "start_item": start_item,
            "end_item": end_item,
            "mid_items": sorted(mid),
            "constraints": [list(c) for c in chosen],
            "constraints_text": "; ".join(_format_constraint(c) for c in chosen),
            "n_valid_solutions": len(cur_valid),
            "example_valid": ",".join(f"S{i+1}={v}" for i, v in enumerate(cur_valid[0])),
            "seed": 21000 + idx,
        })
    return tasks


def verify_schedule_solution(raw_text: str, task: Dict[str, Any]) -> Dict[str, Any]:
    """Parse final S1=..S7 assignment from text and verify permutation + all global constraints."""
    txt = (raw_text or "").upper()
    matches = re.findall(r"S([1-7])\s*[:=]\s*([A-G])\b", txt)
    if not matches:
        return {"valid": False, "format_ok": False, "perm_ok": False, "constraints_ok": False, "canonical_key": ""}

    # Take last contiguous complete assignment or last value per slot
    slot_vals: Dict[int, str] = {}
    for s_num, val in matches:
        slot_vals[int(s_num)] = val
    if len(slot_vals) < 7:
        return {"valid": False, "format_ok": False, "perm_ok": False, "constraints_ok": False, "canonical_key": ""}

    seq = [slot_vals[i] for i in range(1, 8)]
    format_ok = True
    perm_ok = (set(seq) == set(_SLOT_ITEMS)) and (seq[0] == task["start_item"]) and (seq[-1] == task["end_item"])
    if not perm_ok:
        return {"valid": False, "format_ok": format_ok, "perm_ok": False, "constraints_ok": False, "canonical_key": ""}

    pos = {item: idx + 1 for idx, item in enumerate(seq)}
    cons_ok = all(_eval_constraint(pos, tuple(c)) for c in task["constraints"])
    return {
        "valid": bool(cons_ok),
        "format_ok": True,
        "perm_ok": True,
        "constraints_ok": bool(cons_ok),
        "canonical_key": "-".join(seq) if cons_ok else "",
    }


_ALGO_PROBLEMS_RAW: List[Dict[str, Any]] = [
    {
        "id": "algo_00",
        "entry_point": "manual_sort",
        "prompt": "def manual_sort(nums: list) -> list:\n    \"\"\"Return a new list sorted ascending WITHOUT calling sorted(), .sort(), min(), or max().\"\"\"\n",
        "forbidden_calls": ["sorted", "sort", "min", "max"],
        "forbidden_ops": [],
        "ref_sol": "    arr = list(nums)\n    for i in range(len(arr)):\n        for j in range(i + 1, len(arr)):\n            if arr[j] < arr[i]:\n                arr[i], arr[j] = arr[j], arr[i]\n    return arr\n",
        "test": "def check(candidate):\n    assert candidate([3, 1, 4, 1, 5]) == [1, 1, 3, 4, 5]\n    assert candidate([]) == []\n    assert candidate([-2, 0, -5]) == [-5, -2, 0]\n",
    },
    {
        "id": "algo_01",
        "entry_point": "dedup_preserve",
        "prompt": "def dedup_preserve(items: list) -> list:\n    \"\"\"Remove duplicates keeping first occurrence WITHOUT using set(), dict(), or {} literals.\"\"\"\n",
        "forbidden_calls": ["set", "dict"],
        "forbidden_ops": ["Set", "Dict", "SetComp", "DictComp"],
        "ref_sol": "    out = []\n    for x in items:\n        if x not in out:\n            out.append(x)\n    return out\n",
        "test": "def check(candidate):\n    assert candidate([1, 2, 1, 3, 2, 4]) == [1, 2, 3, 4]\n    assert candidate([]) == []\n",
    },
    {
        "id": "algo_02",
        "entry_point": "reverse_list_pure",
        "prompt": "def reverse_list_pure(xs: list) -> list:\n    \"\"\"Return reversed list WITHOUT using reversed() or .reverse().\"\"\"\n",
        "forbidden_calls": ["reversed", "reverse"],
        "forbidden_ops": [],
        "ref_sol": "    out = []\n    idx = len(xs) - 1\n    while idx >= 0:\n        out.append(xs[idx])\n        idx -= 1\n    return out\n",
        "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == [3, 2, 1]\n    assert candidate([]) == []\n",
    },
    {
        "id": "algo_03",
        "entry_point": "int_power_add",
        "prompt": "def int_power_add(base: int, exp: int) -> int:\n    \"\"\"Compute base**exp for exp >= 0 using repeated addition ONLY (forbid *, **, pow).\"\"\"\n",
        "forbidden_calls": ["pow"],
        "forbidden_ops": ["Mult", "Pow"],
        "ref_sol": "    def mul(a, b):\n        s = 0\n        for _ in range(b):\n            s += a\n        return s\n    res = 1\n    for _ in range(exp):\n        res = mul(res, base)\n    return res\n",
        "test": "def check(candidate):\n    assert candidate(2, 5) == 32\n    assert candidate(3, 0) == 1\n    assert candidate(5, 3) == 125\n",
    },
    {
        "id": "algo_04",
        "entry_point": "second_largest",
        "prompt": "def second_largest(nums: list) -> int:\n    \"\"\"Return second largest distinct value WITHOUT sorted(), .sort(), max(), or set().\"\"\"\n",
        "forbidden_calls": ["sorted", "sort", "max", "set"],
        "forbidden_ops": ["Set"],
        "ref_sol": "    first = None\n    second = None\n    for x in nums:\n        if first is None or x > first:\n            if first is not None and x != first:\n                second = first\n            first = x\n        elif x != first and (second is None or x > second):\n            second = x\n    return second\n",
        "test": "def check(candidate):\n    assert candidate([10, 20, 4, 20]) == 10\n    assert candidate([-5, -2, -9]) == -5\n",
    },
    {
        "id": "algo_05",
        "entry_point": "is_anagram_no_sort",
        "prompt": "def is_anagram_no_sort(a: str, b: str) -> bool:\n    \"\"\"Return True if lowercase strings a and b are anagrams WITHOUT sorted() or Counter().\"\"\"\n",
        "forbidden_calls": ["sorted", "sort", "Counter"],
        "forbidden_ops": [],
        "ref_sol": "    if len(a) != len(b):\n        return False\n    counts = [0] * 256\n    for ch in a:\n        counts[ord(ch)] += 1\n    for ch in b:\n        counts[ord(ch)] -= 1\n        if counts[ord(ch)] < 0:\n            return False\n    return True\n",
        "test": "def check(candidate):\n    assert candidate('listen', 'silent') is True\n    assert candidate('aab', 'abb') is False\n",
    },
    {
        "id": "algo_06",
        "entry_point": "binary_search_left",
        "prompt": "def binary_search_left(arr: list, target: int) -> int:\n    \"\"\"Return first index of target in sorted arr or -1 WITHOUT .index() or bisect.\"\"\"\n",
        "forbidden_calls": ["index", "bisect_left", "bisect"],
        "forbidden_ops": [],
        "ref_sol": "    lo, hi, ans = 0, len(arr) - 1, -1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            ans = mid\n            hi = mid - 1\n        elif arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return ans\n",
        "test": "def check(candidate):\n    assert candidate([1, 2, 2, 2, 5], 2) == 1\n    assert candidate([1, 3, 5], 4) == -1\n",
    },
    {
        "id": "algo_07",
        "entry_point": "merge_two_sorted",
        "prompt": "def merge_two_sorted(a: list, b: list) -> list:\n    \"\"\"Merge two sorted lists ascending WITHOUT sorted() or .sort().\"\"\"\n",
        "forbidden_calls": ["sorted", "sort"],
        "forbidden_ops": [],
        "ref_sol": "    i, j, res = 0, 0, []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            res.append(a[i])\n            i += 1\n        else:\n            res.append(b[j])\n            j += 1\n    while i < len(a):\n        res.append(a[i])\n        i += 1\n    while j < len(b):\n        res.append(b[j])\n        j += 1\n    return res\n",
        "test": "def check(candidate):\n    assert candidate([1, 4, 6], [2, 3, 6]) == [1, 2, 3, 4, 6, 6]\n    assert candidate([], [1, 2]) == [1, 2]\n",
    },
    {
        "id": "algo_08",
        "entry_point": "count_islands_1d",
        "prompt": "def count_islands_1d(bits: list) -> int:\n    \"\"\"Count contiguous runs of 1s in bits WITHOUT sum() or join().\"\"\"\n",
        "forbidden_calls": ["sum", "join"],
        "forbidden_ops": [],
        "ref_sol": "    cnt = 0\n    in_run = False\n    for b in bits:\n        if b == 1 and not in_run:\n            cnt += 1\n            in_run = True\n        elif b == 0:\n            in_run = False\n    return cnt\n",
        "test": "def check(candidate):\n    assert candidate([1, 1, 0, 1, 0, 1, 1]) == 3\n    assert candidate([0, 0, 0]) == 0\n",
    },
    {
        "id": "algo_09",
        "entry_point": "min_diff_pair",
        "prompt": "def min_diff_pair(nums: list) -> int:\n    \"\"\"Return minimum absolute difference between any two elements WITHOUT sorted(), .sort(), or min().\"\"\"\n",
        "forbidden_calls": ["sorted", "sort", "min"],
        "forbidden_ops": [],
        "ref_sol": "    best = abs(nums[1] - nums[0])\n    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            d = abs(nums[i] - nums[j])\n            if d < best:\n                best = d\n    return best\n",
        "test": "def check(candidate):\n    assert candidate([9, 1, 5, 6]) == 1\n    assert candidate([10, 20, 35]) == 10\n",
    },
    {
        "id": "algo_10",
        "entry_point": "rotate_right",
        "prompt": "def rotate_right(xs: list, k: int) -> list:\n    \"\"\"Rotate list right by k positions using index math WITHOUT deque or pop().\"\"\"\n",
        "forbidden_calls": ["deque", "pop"],
        "forbidden_ops": [],
        "ref_sol": "    n = len(xs)\n    if n == 0:\n        return []\n    out = [None] * n\n    for i in range(n):\n        out[(i + k) % n] = xs[i]\n    return out\n",
        "test": "def check(candidate):\n    assert candidate([1, 2, 3, 4], 1) == [4, 1, 2, 3]\n    assert candidate([10, 20], 5) == [20, 10]\n",
    },
    {
        "id": "algo_11",
        "entry_point": "two_sum_indices",
        "prompt": "def two_sum_indices(nums: list, target: int) -> list:\n    \"\"\"Return [i, j] with i < j where nums[i]+nums[j]==target WITHOUT dict() or {} literals.\"\"\"\n",
        "forbidden_calls": ["dict"],
        "forbidden_ops": ["Dict", "DictComp"],
        "ref_sol": "    for i in range(len(nums)):\n        for j in range(i + 1, len(nums)):\n            if nums[i] + nums[j] == target:\n                return [i, j]\n    return []\n",
        "test": "def check(candidate):\n    assert candidate([2, 7, 11, 15], 9) == [0, 1]\n    assert candidate([3, 2, 4], 6) == [1, 2]\n",
    },
    {
        "id": "algo_12",
        "entry_point": "kth_smallest_unique",
        "prompt": "def kth_smallest_unique(nums: list, k: int) -> int:\n    \"\"\"Return k-th (1-indexed) smallest element WITHOUT sorted(), .sort(), or heapq.\"\"\"\n",
        "forbidden_calls": ["sorted", "sort", "nsmallest", "heapify"],
        "forbidden_ops": [],
        "ref_sol": "    arr = list(nums)\n    for i in range(k):\n        best_j = i\n        for j in range(i + 1, len(arr)):\n            if arr[j] < arr[best_j]:\n                best_j = j\n        arr[i], arr[best_j] = arr[best_j], arr[i]\n    return arr[k - 1]\n",
        "test": "def check(candidate):\n    assert candidate([7, 10, 4, 3, 20, 15], 3) == 7\n    assert candidate([5, 1, 9], 1) == 1\n",
    },
    {
        "id": "algo_13",
        "entry_point": "balanced_parens",
        "prompt": "def balanced_parens(s: str) -> bool:\n    \"\"\"Check balanced (), [], {} WITHOUT calling replace().\"\"\"\n",
        "forbidden_calls": ["replace"],
        "forbidden_ops": [],
        "ref_sol": "    st = []\n    pairs = {')': '(', ']': '[', '}': '{'}\n    for ch in s:\n        if ch in '([{':\n            st.append(ch)\n        elif ch in pairs:\n            if not st or st[-1] != pairs[ch]:\n                return False\n            st.pop()\n    return len(st) == 0\n",
        "test": "def check(candidate):\n    assert candidate('([{}])') is True\n    assert candidate('([)]') is False\n    assert candidate('(((') is False\n",
    },
    {
        "id": "algo_14",
        "entry_point": "majority_element",
        "prompt": "def majority_element(nums: list) -> int:\n    \"\"\"Find element occurring > n//2 times WITHOUT Counter(), dict(), or {} literals.\"\"\"\n",
        "forbidden_calls": ["Counter", "dict"],
        "forbidden_ops": ["Dict", "DictComp"],
        "ref_sol": "    cand, cnt = None, 0\n    for x in nums:\n        if cnt == 0:\n            cand = x\n        cnt += 1 if x == cand else -1\n    return cand\n",
        "test": "def check(candidate):\n    assert candidate([3, 2, 3]) == 3\n    assert candidate([2, 2, 1, 1, 1, 2, 2]) == 2\n",
    },
    {
        "id": "algo_15",
        "entry_point": "longest_common_prefix",
        "prompt": "def longest_common_prefix(strs: list) -> str:\n    \"\"\"Return longest common prefix string WITHOUT min(), max(), or zip().\"\"\"\n",
        "forbidden_calls": ["min", "max", "zip"],
        "forbidden_ops": [],
        "ref_sol": "    if not strs:\n        return ''\n    pref = strs[0]\n    for s in strs[1:]:\n        i = 0\n        while i < len(pref) and i < len(s) and pref[i] == s[i]:\n            i += 1\n        pref = pref[:i]\n    return pref\n",
        "test": "def check(candidate):\n    assert candidate(['flower', 'flow', 'flight']) == 'fl'\n    assert candidate(['dog', 'racecar']) == ''\n",
    },
    {
        "id": "algo_16",
        "entry_point": "matrix_transpose",
        "prompt": "def matrix_transpose(mat: list) -> list:\n    \"\"\"Transpose 2D list mat WITHOUT using zip() or list comprehensions.\"\"\"\n",
        "forbidden_calls": ["zip"],
        "forbidden_ops": ["ListComp"],
        "ref_sol": "    if not mat:\n        return []\n    rows, cols = len(mat), len(mat[0])\n    out = []\n    for c in range(cols):\n        col = []\n        for r in range(rows):\n            col.append(mat[r][c])\n        out.append(col)\n    return out\n",
        "test": "def check(candidate):\n    assert candidate([[1, 2, 3], [4, 5, 6]]) == [[1, 4], [2, 5], [3, 6]]\n    assert candidate([]) == []\n",
    },
    {
        "id": "algo_17",
        "entry_point": "run_length_encode",
        "prompt": "def run_length_encode(s: str) -> str:\n    \"\"\"Run-length encode string e.g. 'aaab'->'a3b1' WITHOUT groupby().\"\"\"\n",
        "forbidden_calls": ["groupby"],
        "forbidden_ops": [],
        "ref_sol": "    if not s:\n        return ''\n    out = []\n    cur = s[0]\n    cnt = 1\n    for ch in s[1:]:\n        if ch == cur:\n            cnt += 1\n        else:\n            out.append(cur + str(cnt))\n            cur = ch\n            cnt = 1\n    out.append(cur + str(cnt))\n    return ''.join(out)\n",
        "test": "def check(candidate):\n    assert candidate('aaabbc') == 'a3b2c1'\n    assert candidate('') == ''\n",
    },
    {
        "id": "algo_18",
        "entry_point": "gcd_euclid",
        "prompt": "def gcd_euclid(a: int, b: int) -> int:\n    \"\"\"Compute gcd(a, b) for positive ints WITHOUT importing math or calling gcd().\"\"\"\n",
        "forbidden_calls": ["gcd"],
        "forbidden_ops": ["Import", "ImportFrom"],
        "ref_sol": "    while b != 0:\n        a, b = b, a % b\n    return abs(a)\n",
        "test": "def check(candidate):\n    assert candidate(48, 18) == 6\n    assert candidate(17, 5) == 1\n",
    },
    {
        "id": "algo_19",
        "entry_point": "flatten_once",
        "prompt": "def flatten_once(nested: list) -> list:\n    \"\"\"Flatten a list of lists by one level WITHOUT sum() or chain().\"\"\"\n",
        "forbidden_calls": ["sum", "chain", "from_iterable"],
        "forbidden_ops": [],
        "ref_sol": "    res = []\n    for sub in nested:\n        for x in sub:\n            res.append(x)\n    return res\n",
        "test": "def check(candidate):\n    assert candidate([[1, 2], [], [3, 4]]) == [1, 2, 3, 4]\n    assert candidate([]) == []\n",
    },
]


def generate_algo_diversity_tasks(n: int = 20) -> List[Dict[str, Any]]:
    """Return `n` constrained Python algorithm design tasks."""
    out: List[Dict[str, Any]] = []
    for idx in range(min(n, len(_ALGO_PROBLEMS_RAW))):
        item = dict(_ALGO_PROBLEMS_RAW[idx])
        item["family"] = "constrained_algo_diversity"
        item["seed"] = 22000 + idx
        out.append(item)
    return out


class _CanonicalAlphaRenamer(ast.NodeTransformer):
    """Canonicalize local variable names so structural duplicates collapse to the same AST hash."""

    def __init__(self, keep_names: Sequence[str]):
        self.keep = set(keep_names)
        self.mapping: Dict[str, str] = {}

    def _alias(self, name: str) -> str:
        if name in self.keep:
            return name
        if name not in self.mapping:
            self.mapping[name] = f"v_{len(self.mapping)}"
        return self.mapping[name]

    def visit_FunctionDef(self, node: ast.FunctionDef) -> Any:
        # Strip leading docstring expression if present
        if (
            node.body
            and isinstance(node.body[0], ast.Expr)
            and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)
        ):
            node.body = node.body[1:]
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> Any:
        node.arg = self._alias(node.arg)
        node.annotation = None
        return node

    def visit_Name(self, node: ast.Name) -> Any:
        if isinstance(node.ctx, (ast.Store, ast.Del)) or node.id in self.mapping:
            node.id = self._alias(node.id)
        return node


def ast_constraint_and_fingerprint(
    full_code: str,
    forbidden_calls: Sequence[str],
    forbidden_ops: Sequence[str],
    entry_point: str,
) -> Dict[str, Any]:
    """Check Python AST syntax, banned calls/operations, and structural AST hash."""
    try:
        tree = ast.parse(full_code)
    except SyntaxError as exc:
        return {"syntax_ok": False, "constraint_ok": False, "ast_fingerprint": "", "error": f"SyntaxError: {exc.msg}"}

    ban_calls = set(forbidden_calls)
    ban_ops = set(forbidden_ops)
    for node in ast.walk(tree):
        if type(node).__name__ in ban_ops:
            return {"syntax_ok": True, "constraint_ok": False, "ast_fingerprint": "", "error": f"BannedOp: {type(node).__name__}"}
        if isinstance(node, ast.Call):
            fn = node.func
            cname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
            if cname in ban_calls:
                return {"syntax_ok": True, "constraint_ok": False, "ast_fingerprint": "", "error": f"BannedCall: {cname}"}

    renamer = _CanonicalAlphaRenamer(keep_names=[entry_point, "len", "range", "abs", "ord", "str", "list", "int", "bool", "append", "pop"])
    canon = renamer.visit(tree)
    fp = hashlib.sha256(ast.dump(canon, include_attributes=False).encode("utf-8")).hexdigest()[:16]
    return {"syntax_ok": True, "constraint_ok": True, "ast_fingerprint": fp, "error": ""}


def verify_algo_task(raw_body_or_full: str, task: Dict[str, Any], timeout_sec: float = 2.5) -> Dict[str, Any]:
    """Verify syntax, AST algorithmic constraints, and sandboxed unit tests."""
    mid = extract_code_middle(raw_body_or_full)
    if not mid.strip():
        return {"valid": False, "syntax_ok": False, "constraint_ok": False, "ast_fingerprint": "", "error": "empty"}

    if f"def {task['entry_point']}" in mid:
        full_code = mid
    else:
        full_code = task["prompt"] + mid

    ast_res = ast_constraint_and_fingerprint(
        full_code, task["forbidden_calls"], task["forbidden_ops"], task["entry_point"]
    )
    if not ast_res["syntax_ok"] or not ast_res["constraint_ok"]:
        return {
            "valid": False,
            "syntax_ok": ast_res["syntax_ok"],
            "constraint_ok": ast_res["constraint_ok"],
            "ast_fingerprint": "",
            "error": ast_res["error"],
        }

    harness = f"{full_code}\n\n{task['test']}\n\ncheck({task['entry_point']})\n"
    try:
        with tempfile.TemporaryDirectory() as tmp_cwd:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", harness],
                cwd=tmp_cwd,
                timeout=timeout_sec,
                capture_output=True,
                text=True,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PYTHONNOUSERSITE": "1"},
            )
    except subprocess.TimeoutExpired:
        return {"valid": False, "syntax_ok": True, "constraint_ok": True, "ast_fingerprint": "", "error": "TimeoutExpired"}

    if proc.returncode == 0:
        return {
            "valid": True,
            "syntax_ok": True,
            "constraint_ok": True,
            "ast_fingerprint": ast_res["ast_fingerprint"],
            "error": "",
        }
    return {
        "valid": False,
        "syntax_ok": True,
        "constraint_ok": True,
        "ast_fingerprint": "",
        "error": (proc.stderr or "").strip()[-160:] or f"Exit({proc.returncode})",
    }


def _build_schedule_prompt(task: Dict[str, Any]) -> str:
    return (
        f"Assign the 7 tasks {', '.join(_SLOT_ITEMS)} to slots S1 through S7 (each used exactly once).\n"
        f"- Fixed endpoints: S1={task['start_item']} and S7={task['end_item']}.\n"
        f"- Global constraints: {task['constraints_text']}.\n"
        "Keep your reasoning brief (under 150 words) and ALWAYS end with a single final line formatted exactly as:\n"
        f"Answer: S1={task['start_item']}, S2=?, S3=?, S4=?, S5=?, S6=?, S7={task['end_item']}"
    )


def _build_algo_prompt(task: Dict[str, Any]) -> str:
    return (
        "Complete the following Python function strictly respecting EVERY constraint in its docstring.\n"
        "Think briefly about the algorithm, then output the complete function inside ```python ... ```.\n\n"
        f"```python\n{task['prompt']}```"
    )


def _build_algo_poe_prompt(task: Dict[str, Any]) -> str:
    return (
        "Complete ONLY the Python function body obeying EVERY constraint in its docstring. "
        "Output raw indented Python lines with NO markdown fences or commentary.\n\n"
        f"```python\n{task['prompt']}```"
    )


def _decode_batched_generations(tok: Any, out_ids: Any, prompt_len: int) -> List[Tuple[str, int]]:
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    res: List[Tuple[str, int]] = []
    for row in out_ids:
        gen_sl = row[prompt_len:]
        n_toks = int((gen_sl != pad_id).sum().item()) if pad_id is not None else int(gen_sl.shape[0])
        txt = tok.decode(gen_sl, skip_special_tokens=True)
        res.append((txt, max(1, n_toks)))
    return res


class Phase1Qwen14BEngine:
    """Runs Qwen2.5-14B-Instruct CoT and Best-of-16 arms cleanly before unloading VRAM."""

    def __init__(self, device: str = "cuda"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device = device
        mid = "Qwen/Qwen2.5-14B-Instruct"
        self.tok = AutoTokenizer.from_pretrained(mid)
        if self.tok.pad_token_id is None and self.tok.eos_token_id is not None:
            self.tok.pad_token_id = self.tok.eos_token_id
        self.model = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.bfloat16).to(device).eval()
        self.bos_id = 151643

    def compute_nll_and_emb(self, text: str) -> Tuple[float, List[float]]:
        import torch
        import torch.nn.functional as F

        ids = self.tok.encode((text or "").strip() or "empty", add_special_tokens=False) or [self.bos_id]
        inp = torch.tensor([[self.bos_id] + ids[:768]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(inp, attention_mask=torch.ones_like(inp), output_hidden_states=True)
            logits = out.logits[0, :-1].float()
            loss = F.cross_entropy(logits, inp[0, 1:]) if inp.shape[1] > 1 else torch.tensor(10.0)
            emb = F.normalize(out.hidden_states[-1][0].float().mean(dim=0), dim=-1)
        return round(float(loss.item()), 4), emb.cpu().tolist()

    def generate_cot_batch(
        self,
        prompt_text: str,
        n_samples: int,
        seed: int,
        temp: float = 0.7,
        max_new_tokens: int = 256,
        batch_size: int = 4,
    ) -> List[Tuple[str, int]]:
        import torch

        inp = self.tok.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        results: List[Tuple[str, int]] = []
        done_n = 0
        while done_n < n_samples:
            cur_bs = min(batch_size, n_samples - done_n)
            torch.manual_seed(seed + done_n * 17)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + done_n * 17)
            with torch.no_grad():
                out = self.model.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    num_return_sequences=cur_bs,
                    pad_token_id=self.tok.pad_token_id,
                )
            results.extend(_decode_batched_generations(self.tok, out, int(inp.shape[1])))
            done_n += cur_bs
        return results


class Phase2Tandem7BEngine:
    """Runs Qwen2.5-7B-Instruct + Dream-7B (14B total) arms."""

    def __init__(self, device: str = "cuda", beta_poe: float = 0.50):
        import torch
        from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

        self.device = device
        self.beta_poe = beta_poe
        q_id = "Qwen/Qwen2.5-7B-Instruct"
        d_id = "Dream-org/Dream-v0-Instruct-7B"
        self.tok_q = AutoTokenizer.from_pretrained(q_id)
        if self.tok_q.pad_token_id is None and self.tok_q.eos_token_id is not None:
            self.tok_q.pad_token_id = self.tok_q.eos_token_id
        self.qwen = AutoModelForCausalLM.from_pretrained(q_id, torch_dtype=torch.bfloat16).to(device).eval()
        self.tok_d = AutoTokenizer.from_pretrained(d_id, trust_remote_code=True)
        self.dream = AutoModel.from_pretrained(d_id, torch_dtype=torch.bfloat16, trust_remote_code=True).to(device).eval()
        self.mask_id = int(getattr(self.dream.generation_config, "mask_token_id", None) or getattr(self.tok_d, "mask_token_id", None) or 151666)
        self.bos_id = 151643
        self.stop_ids = [151643, 151645]
        if self.tok_d.eos_token_id is not None and int(self.tok_d.eos_token_id) not in self.stop_ids:
            self.stop_ids.append(int(self.tok_d.eos_token_id))

    def compute_nll_and_emb(self, text: str) -> Tuple[float, List[float]]:
        import torch
        import torch.nn.functional as F

        ids = self.tok_q.encode((text or "").strip() or "empty", add_special_tokens=False) or [self.bos_id]
        inp = torch.tensor([[self.bos_id] + ids[:768]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.qwen(inp, attention_mask=torch.ones_like(inp), output_hidden_states=True)
            logits = out.logits[0, :-1].float()
            loss = F.cross_entropy(logits, inp[0, 1:]) if inp.shape[1] > 1 else torch.tensor(10.0)
            emb = F.normalize(out.hidden_states[-1][0].float().mean(dim=0), dim=-1)
        return round(float(loss.item()), 4), emb.cpu().tolist()

    def generate_cot_batch(
        self,
        prompt_text: str,
        n_samples: int,
        seed: int,
        temp: float = 0.7,
        max_new_tokens: int = 256,
        batch_size: int = 4,
    ) -> List[Tuple[str, int]]:
        import torch

        inp = self.tok_q.apply_chat_template(
            [{"role": "user", "content": prompt_text}],
            add_generation_prompt=True,
            tokenize=True,
            return_tensors="pt",
        ).to(self.device)
        results: List[Tuple[str, int]] = []
        done_n = 0
        while done_n < n_samples:
            cur_bs = min(batch_size, n_samples - done_n)
            torch.manual_seed(seed + done_n * 17)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed + done_n * 17)
            with torch.no_grad():
                out = self.qwen.generate(
                    input_ids=inp,
                    attention_mask=torch.ones_like(inp),
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_p=0.92,
                    num_return_sequences=cur_bs,
                    pad_token_id=self.tok_q.pad_token_id,
                )
            results.extend(_decode_batched_generations(self.tok_q, out, int(inp.shape[1])))
            done_n += cur_bs
        return results

    def generate_prompts_batch(
        self,
        prompts: Sequence[str],
        seed: int,
        temp: float = 0.5,
        max_new_tokens: int = 256,
        batch_size: int = 4,
    ) -> List[Tuple[str, int]]:
        import torch

        old_side = self.tok_q.padding_side
        self.tok_q.padding_side = "left"
        results: List[Tuple[str, int]] = []
        try:
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                texts = [
                    self.tok_q.apply_chat_template([{"role": "user", "content": p}], add_generation_prompt=True, tokenize=False)
                    for p in chunk
                ]
                enc = self.tok_q(texts, padding=True, return_tensors="pt").to(self.device)
                torch.manual_seed(seed + start * 17)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + start * 17)
                with torch.no_grad():
                    out = self.qwen.generate(
                        input_ids=enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=max_new_tokens,
                        do_sample=True,
                        temperature=temp,
                        top_p=0.92,
                        pad_token_id=self.tok_q.pad_token_id,
                    )
                results.extend(_decode_batched_generations(self.tok_q, out, int(enc["input_ids"].shape[1])))
        finally:
            self.tok_q.padding_side = old_side
        return results

    def _dream_infill(
        self,
        instr_d: str,
        lead_str: str,
        tail_str: str,
        q_prompt: Optional[str],
        use_poe: bool,
        seed: int,
        steps: int = 32,
        mid_len: int = 24,
        temp: float = 0.65,
    ) -> Tuple[str, int]:
        import torch
        import torch.nn.functional as F

        d_hdr = self.tok_d.apply_chat_template([{"role": "user", "content": instr_d}], add_generation_prompt=True, tokenize=True, return_tensors="pt").to(self.device)
        prefix_d = torch.cat([d_hdr, torch.tensor([self.tok_d.encode(lead_str, add_special_tokens=False)], dtype=torch.long, device=self.device)], dim=1)
        tail_ids_d = self.tok_d.encode(tail_str, add_special_tokens=False)
        tail_d = torch.tensor([tail_ids_d], dtype=torch.long, device=self.device) if tail_ids_d else torch.empty((1, 0), dtype=torch.long, device=self.device)

        q_prefix = None
        if use_poe and q_prompt:
            q_hdr = self.tok_q.apply_chat_template([{"role": "user", "content": q_prompt}], add_generation_prompt=True, tokenize=True, return_tensors="pt").to(self.device)
            prefill_lead = f"```python\n{lead_str}" if lead_str.lstrip().startswith("def ") else lead_str
            q_lead = self.tok_q.encode(prefill_lead, add_special_tokens=False)
            q_prefix = torch.cat([q_hdr, torch.tensor([q_lead], dtype=torch.long, device=self.device)], dim=1) if q_lead else q_hdr

        canvas = torch.full((1, mid_len), self.mask_id, dtype=torch.long, device=self.device)
        gen = torch.Generator(device=self.device).manual_seed(seed)
        timesteps = torch.linspace(1.0, 1e-3, steps + 1, device=self.device)
        nfe = 0

        for s in range(steps):
            avail = int(canvas.eq(self.mask_id).sum().item())
            if avail == 0:
                break
            t_cur, t_next = float(timesteps[s].item()), float(timesteps[s + 1].item())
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
            logp_diff = F.log_softmax(logits_mid / max(temp, 1e-4), dim=-1)

            if use_poe and q_prefix is not None:
                f_idx = 0
                while f_idx < mid_len and int(canvas[0, f_idx].item()) != self.mask_id:
                    f_idx += 1
                if f_idx < mid_len:
                    f_toks = canvas[0, :f_idx].unsqueeze(0) if f_idx > 0 else torch.empty((1, 0), dtype=torch.long, device=self.device)
                    q_inp = torch.cat([q_prefix, f_toks], dim=1)
                    with torch.no_grad():
                        q_logits = self.qwen(q_inp, attention_mask=torch.ones_like(q_inp)).logits[0, -1].float()
                    nfe += 1
                    q_lp = F.log_softmax(q_logits / max(temp, 1e-4), dim=-1).clone()
                    if self.mask_id < q_lp.shape[-1]:
                        q_lp[self.mask_id] = -1e9
                    for sid in self.stop_ids:
                        if sid < q_lp.shape[-1]:
                            q_lp[sid] = -1e9
                    q_lp = F.log_softmax(q_lp, dim=-1)
                    vmin = min(logp_diff.shape[-1], q_lp.shape[-1])
                    fused = (1.0 - self.beta_poe) * logp_diff[0, f_idx, :vmin] + self.beta_poe * q_lp[:vmin]
                    logp_diff[0, f_idx, :vmin] = F.log_softmax(fused, dim=-1)

            probs_mid = torch.exp(logp_diff)
            neg_ent = (probs_mid * logp_diff).sum(dim=-1)
            mask_pos = canvas[0].eq(self.mask_id)
            n_pick = avail if s == steps - 1 else max(1, int(avail * max(0.0, 1.0 - t_next / max(t_cur, 1e-6))))
            scores = torch.where(mask_pos, neg_ent[0], torch.full_like(neg_ent[0], -1e9))
            pick = torch.topk(scores, k=min(avail, n_pick)).indices
            canvas[0, pick] = torch.multinomial(probs_mid[0, pick], num_samples=1, generator=gen).squeeze(-1)

        mid_txt = self.tok_d.decode(canvas[0], skip_special_tokens=True)
        return f"{lead_str}{mid_txt}{tail_str}", nfe

    def run_arm_batch(self, task: Dict[str, Any], arm: str, k: int, base_seed: int, steps: int = 32, batch_size: int = 4) -> Tuple[List[Tuple[str, int]], float]:
        t0 = time.time()
        if arm == "qwen7b_ar_cot":
            pr = _build_schedule_prompt(task) if task["family"] == "global_constraint_schedule" else _build_algo_prompt(task)
            res = self.generate_cot_batch(
                pr,
                n_samples=k,
                seed=base_seed,
                temp=0.7,
                max_new_tokens=480 if task["family"] == "global_constraint_schedule" else 256,
                batch_size=batch_size,
            )
            return res, time.time() - t0

        if task["family"] == "global_constraint_schedule":
            lead = f"S1={task['start_item']}, "
            tail = f", S7={task['end_item']}"
            instr = (
                f"Fill S2, S3, S4, S5, S6 using exactly {', '.join(task['mid_items'])} once each "
                f"satisfying: {task['constraints_text']}. Format strictly like S2=B, S3=C, S4=D, S5=E, S6=F."
            )
            if arm in ("dream7b_dlm", "tandem_frontier_poe_global"):
                res = [
                    self._dream_infill(
                        instr, lead, tail, _build_schedule_prompt(task),
                        use_poe=(arm == "tandem_frontier_poe_global"), seed=base_seed + ci * 17, steps=steps, mid_len=18, temp=0.65,
                    )
                    for ci in range(k)
                ]
                return res, time.time() - t0

            drafts = [
                self._dream_infill(instr, lead, tail, None, use_poe=False, seed=base_seed + ci * 17, steps=max(8, steps // 2), mid_len=18, temp=0.85)
                for ci in range(k)
            ]
            repair_prompts = [
                f"{_build_schedule_prompt(task)}\n\nExplore and repair this candidate global assignment into a 100% valid schedule if needed:\nCandidate: {dr}"
                for dr, _ in drafts
            ]
            exec_res = self.generate_prompts_batch(repair_prompts, seed=base_seed + 101, temp=0.5, max_new_tokens=384, batch_size=batch_size)
            return [(ft, n1 + n2) for (_, n1), (ft, n2) in zip(drafts, exec_res)], time.time() - t0

        # Family B: constrained_algo_diversity
        if arm in ("dream7b_dlm", "tandem_frontier_poe_global"):
            instr = f"Write ONLY the valid indented Python body for `{task['entry_point']}` obeying all docstring constraints."
            res = [
                self._dream_infill(
                    instr, task["prompt"], "", _build_algo_poe_prompt(task),
                    use_poe=(arm == "tandem_frontier_poe_global"), seed=base_seed + ci * 17, steps=steps, mid_len=48, temp=0.65,
                )
                for ci in range(k)
            ]
            return res, time.time() - t0

        skel_instr = (
            f"Propose a distinct concrete algorithm design (data structure + step-by-step strategy) for `{task['entry_point']}` "
            f"obeying: {task['prompt']}"
        )
        sketches = [
            self._dream_infill(skel_instr, "Strategy: ", "", None, use_poe=False, seed=base_seed + ci * 17, steps=max(8, steps // 2), mid_len=24, temp=0.85)
            for ci in range(k)
        ]
        exec_prompts = [
            f"{_build_algo_prompt(task)}\n\nImplement the function cleanly following this specific strategy direction:\n{sk}"
            for sk, _ in sketches
        ]
        exec_res = self.generate_prompts_batch(exec_prompts, seed=base_seed + 101, temp=0.5, max_new_tokens=256, batch_size=batch_size)
        return [(fc, n1 + n2) for (_, n1), (fc, n2) in zip(sketches, exec_res)], time.time() - t0


class MockExp7Engine:
    """Deterministic pure-Python simulator exercising real schedule & AST+subprocess verifiers."""

    def __init__(self, seed: int = 1707):
        self.seed = seed

    def _rng(self, *parts: Any) -> random.Random:
        digest = hashlib.sha256(":".join(str(p) for p in (self.seed, *parts)).encode()).hexdigest()
        return random.Random(int(digest[:16], 16))

    def eval_cand(self, arm: str, task: Dict[str, Any], cand_idx: int) -> Dict[str, Any]:
        r = self._rng("exp7", arm, task["id"], cand_idx)
        fam = task["family"]
        if fam == "global_constraint_schedule":
            prof = {
                "qwen14b_ar_cot": (0.48, 0.45, 2.2, 220.0, 1.8),
                "qwen14b_ar_cot_bon": (0.58, 0.35, 1.9, 440.0, 3.6),
                "qwen7b_ar_cot": (0.35, 0.45, 2.3, 210.0, 1.1),
                "dream7b_dlm": (0.30, 0.85, 3.1, 32.0, 1.6),
                "tandem_frontier_poe_global": (0.66, 0.82, 2.4, 62.0, 2.5),
                "tandem_diff_explore_ar_exec": (0.72, 0.86, 2.0, 180.0, 2.4),
            }[arm]
            p_ok, spread, nll, nfe, wsec = prof
            if r.random() < p_ok:
                # Sample one of valid perms via brute force for authentic diversity simulation
                v_perms = _count_valid_schedule_perms(
                    task["start_item"], task["end_item"], task["mid_items"], [tuple(c) for c in task["constraints"]]
                )
                # Mode-collapsed AR favors slot 0, diffusion explores all valid solutions
                pick_idx = 0 if (arm.startswith("qwen") and r.random() < 0.75) else r.randrange(len(v_perms))
                txt = ",".join(f"S{i+1}={v}" for i, v in enumerate(v_perms[pick_idx]))
            else:
                txt = "S1=A, S2=B, S3=C, S4=D, S5=E, S6=F, S7=G"
            ver = verify_schedule_solution(txt, task)
            uniq_key = ver["canonical_key"]
        else:
            prof = {
                "qwen14b_ar_cot": (0.55, 0.40, 1.9, 240.0, 2.0),
                "qwen14b_ar_cot_bon": (0.64, 0.32, 1.7, 480.0, 4.0),
                "qwen7b_ar_cot": (0.42, 0.45, 2.1, 220.0, 1.2),
                "dream7b_dlm": (0.28, 0.82, 3.0, 32.0, 1.8),
                "tandem_frontier_poe_global": (0.60, 0.76, 2.2, 64.0, 2.6),
                "tandem_diff_explore_ar_exec": (0.74, 0.85, 1.85, 190.0, 2.5),
            }[arm]
            p_ok, spread, nll, nfe, wsec = prof
            if r.random() < p_ok:
                # Insert structurally distinct harmless branch vs standard ref_sol to test AST fingerprinting
                if not arm.startswith("qwen") and r.random() < 0.5:
                    body = f"    _flag_mode = {cand_idx}\n" + task["ref_sol"]
                else:
                    body = task["ref_sol"]
            else:
                body = "    return None\n"
            ver = verify_algo_task(body, task)
            uniq_key = ver["ast_fingerprint"]
            txt = body

        vec = [r.gauss(0.0, 1.0) for _ in range(8)]
        anc = [1.0 if i == (hash(task["id"]) % 8) else 0.0 for i in range(8)]
        emb = [(1.0 - spread) * anc[i] + spread * vec[i] for i in range(8)]
        norm = math.sqrt(sum(v * v for v in emb)) or 1.0
        return {
            "valid": bool(ver["valid"]),
            "unique_key": uniq_key,
            "seam_nll": round(max(0.4, nll + r.uniform(-0.2, 0.2)), 4),
            "nfe": float(nfe),
            "wall_sec": round(wsec, 4),
            "embedding": [round(v / norm, 5) for v in emb],
            "sample_text": txt[:200],
        }


def aggregate_exp7(rows: List[Dict[str, Any]], k: int = 8, seed: int = 42) -> Dict[str, Any]:
    out_arms: Dict[str, Any] = {}
    per_arm: Dict[str, List[Dict[str, Any]]] = {}
    for arm in ARMS_EXP7:
        sub = sorted([r for r in rows if r["arm"] == arm], key=lambda x: x["task_id"])
        if not sub:
            continue
        per_arm[arm] = sub
        n = len(sub)
        p1 = [float(r["pass_at_1"]) for r in sub]
        p2 = [float(r["pass_at_2"]) for r in sub]
        p4 = [float(r["pass_at_4"]) for r in sub]
        pk = [float(r["pass_at_k"]) for r in sub]
        uniq = [float(r["unique_valid_at_k"]) for r in sub]
        vv = sum(float(r["vendi_valid"]) for r in sub) / n
        pk_mean = sum(pk) / n

        fam: Dict[str, Any] = {}
        for fm in ("global_constraint_schedule", "constrained_algo_diversity"):
            fs = [r for r in sub if r["family"] == fm]
            if fs:
                fam[fm] = {
                    "n": len(fs),
                    "pass_at_1": round(sum(float(r["pass_at_1"]) for r in fs) / len(fs), 4),
                    "pass_at_4": round(sum(float(r["pass_at_4"]) for r in fs) / len(fs), 4),
                    "pass_at_k": round(sum(float(r["pass_at_k"]) for r in fs) / len(fs), 4),
                    "unique_valid_at_k": round(sum(float(r["unique_valid_at_k"]) for r in fs) / len(fs), 4),
                    "vendi_valid": round(sum(float(r["vendi_valid"]) for r in fs) / len(fs), 4),
                }

        out_arms[arm] = {
            "num_tasks": n,
            "pass_at_1": round(sum(p1) / n, 4),
            "pass_at_1_ci95": paired_bootstrap_ci(p1, n_boot=2000, seed=seed),
            "pass_at_2": round(sum(p2) / n, 4),
            "pass_at_4": round(sum(p4) / n, 4),
            "pass_at_k": round(pk_mean, 4),
            "pass_at_k_ci95": paired_bootstrap_ci(pk, n_boot=2000, seed=seed + 1),
            "unique_valid_at_k": round(sum(uniq) / n, 4),
            "vendi_valid": round(vv, 4),
            "valid_x_diversity": round(pk_mean * vv, 4),
            "mean_seam_nll": round(sum(float(r["mean_seam_nll"]) for r in sub) / n, 4),
            "mean_nfe": round(sum(float(r["mean_nfe"]) for r in sub) / n, 2),
            "mean_wall_sec": round(sum(float(r["mean_wall_sec"]) for r in sub) / n, 4),
            "by_family": fam,
        }

    stats_cmp: Dict[str, Any] = {}
    for tandem_arm in ("tandem_frontier_poe_global", "tandem_diff_explore_ar_exec"):
        if tandem_arm not in per_arm:
            continue
        t_map = {r["task_id"]: r for r in per_arm[tandem_arm]}
        for opp in ("qwen14b_ar_cot", "qwen14b_ar_cot_bon", "qwen7b_ar_cot", "dream7b_dlm"):
            if opp not in per_arm:
                continue
            o_map = {r["task_id"]: r for r in per_arm[opp]}
            common = sorted(set(t_map) & set(o_map))
            if not common:
                continue
            t_pk_bin = [bool(t_map[t]["pass_at_k"] >= 0.999) for t in common]
            o_pk_bin = [bool(o_map[t]["pass_at_k"] >= 0.999) for t in common]
            t_u = [float(t_map[t]["unique_valid_at_k"]) for t in common]
            o_u = [float(o_map[t]["unique_valid_at_k"]) for t in common]
            stats_cmp[f"{tandem_arm}_vs_{opp}"] = {
                "n_paired": len(common),
                "pass_at_k_mcnemar": mcnemar_test(t_pk_bin, o_pk_bin),
                "pass_at_k_diff_boot": paired_bootstrap_ci([1.0 if x else 0.0 for x in t_pk_bin], [1.0 if x else 0.0 for x in o_pk_bin], n_boot=2000, seed=seed),
                "unique_valid_diff_boot": paired_bootstrap_ci(t_u, o_u, n_boot=2000, seed=seed + 3),
            }
    return {"arms": out_arms, "paired_comparisons": stats_cmp}


def generate_exp7_report(out_dir: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    lines = ["# Experiment 7: Parameter-Matched 7B+7B Tandem vs. 14B AR Flagship\n"]
    lines.append("| Arm | Pass@1 | Pass@2 | Pass@4 | Pass@k | Unique Valid@k | Vendi(Valid) | Valid x Div | Mean NFE | Wall (s) |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for arm, st in summary.get("arms", {}).items():
        lines.append(
            f"| `{arm}` | {st['pass_at_1']:.4f} | {st['pass_at_2']:.4f} | {st['pass_at_4']:.4f} | {st['pass_at_k']:.4f} | "
            f"{st['unique_valid_at_k']:.4f} | {st['vendi_valid']:.4f} | {st['valid_x_diversity']:.4f} | "
            f"{st['mean_nfe']:.1f} | {st['mean_wall_sec']:.3f} |"
        )
    lines.append("")
    for cname, cst in summary.get("paired_comparisons", {}).items():
        mc = cst["pass_at_k_mcnemar"]
        ub = cst["unique_valid_diff_boot"]
        lines.append(
            f"- `{cname}`: Pass@k McNemar p={mc['p_exact']:.4f} (n10={mc['n10']}, n01={mc['n01']}), "
            f"Unique Valid diff={ub['diff_mean']:+.3f} [{ub['ci_low']:+.3f}, {ub['ci_high']:+.3f}]"
        )
    md = "\n".join(lines) + "\n"
    md_path = os.path.join(out_dir, "exp7_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)

    plots: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        arms = list(summary.get("arms", {}).keys())
        if arms:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
            ms = [1, 2, 4, int(summary.get("k", 8))]
            for arm in arms:
                st = summary["arms"][arm]
                ys = [st["pass_at_1"], st["pass_at_2"], st["pass_at_4"], st["pass_at_k"]]
                ax1.plot(ms, ys, "-o", lw=2.0, label=arm)
            ax1.set_xticks(ms)
            ax1.set_xlabel("Sample Budget m (Pass@m)")
            ax1.set_ylabel("Solve Rate")
            ax1.set_ylim(0, 1.05)
            ax1.set_title("Exp 7: Pass@m Scaling (7B+7B Tandem vs. 14B AR)")
            ax1.legend(fontsize=8)
            ax1.grid(alpha=0.25)

            xs = list(range(len(arms)))
            vals = [summary["arms"][a]["unique_valid_at_k"] for a in arms]
            ax2.bar(xs, vals, color="#4C78A8")
            ax2.set_xticks(xs)
            ax2.set_xticklabels(arms, rotation=24, ha="right", fontsize=8)
            ax2.set_ylabel("Mean Unique Valid Solutions / Strategies @ k")
            ax2.set_title("Anti-Mode-Collapse Exploration Diversity")
            ax2.grid(axis="y", alpha=0.25)
            p_path = os.path.join(out_dir, "fig_exp7_param_matched.png")
            fig.tight_layout()
            fig.savefig(p_path, dpi=180)
            plt.close(fig)
            plots.append(p_path)
    except ImportError:
        pass
    return {"markdown_path": md_path, "markdown": md, "plots": plots}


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


def run_exp7(
    out_dir: str = "results_exp7",
    n_per_family: int = 20,
    k: int = 8,
    n_bon: int = 16,
    steps: int = 32,
    batch_size: int = 4,
    seed: int = 42,
    mock: bool = False,
    smoke_test: bool = False,
) -> Dict[str, Any]:
    os.makedirs(out_dir, exist_ok=True)
    if smoke_test:
        n_per_family = min(n_per_family, 1)
        k = min(k, 2)
        n_bon = min(n_bon, 4)
        steps = min(steps, 12)

    tasks = generate_schedule_tasks(n=n_per_family, seed=seed) + generate_algo_diversity_tasks(n=n_per_family)
    jsonl_path = os.path.join(out_dir, "exp7_records.jsonl")
    rows, done = _load_done(jsonl_path)
    t_wall = time.time()

    def _record_task_arm(task: Dict[str, Any], arm: str, cands: List[Dict[str, Any]]) -> None:
        c_valid = sum(1 for c in cands if c["valid"])
        n_c = len(cands)
        val_embs = [c["embedding"] for c in cands if c["valid"]]
        uniq_keys = {c["unique_key"] for c in cands if c["valid"] and c["unique_key"]}
        rec = {
            "task_id": task["id"],
            "family": task["family"],
            "arm": arm,
            "k": n_c,
            "pass_at_1": round(unbiased_pass_at_m(n_c, c_valid, 1), 4),
            "pass_at_2": round(unbiased_pass_at_m(n_c, c_valid, 2), 4),
            "pass_at_4": round(unbiased_pass_at_m(n_c, c_valid, 4), 4),
            "pass_at_k": round(unbiased_pass_at_m(n_c, c_valid, n_c), 4),
            "unique_valid_at_k": len(uniq_keys),
            "vendi_valid": compute_vendi_score(val_embs) if len(val_embs) >= 2 else (1.0 if len(val_embs) == 1 else 0.0),
            "mean_seam_nll": round(sum(float(c["seam_nll"]) for c in cands) / max(1, n_c), 4),
            "mean_nfe": round(sum(float(c["nfe"]) for c in cands) / max(1, n_c), 2),
            "mean_wall_sec": round(sum(float(c["wall_sec"]) for c in cands) / max(1, n_c), 4),
            "sample_text": cands[0]["sample_text"] if cands else "",
        }
        with open(jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        rows.append(rec)
        done.add((task["id"], arm))

    if mock:
        mock_eng = MockExp7Engine(seed=seed + 71)
        for task in tasks:
            for arm in ARMS_EXP7:
                if (task["id"], arm) in done:
                    continue
                _record_task_arm(task, arm, [mock_eng.eval_cand(arm, task, ci) for ci in range(k)])
    else:
        import torch

        # Phase 1: Qwen2.5-14B-Instruct CoT & BoN-16 (batched)
        p1_needed = any((t["id"], a) not in done for t in tasks for a in ("qwen14b_ar_cot", "qwen14b_ar_cot_bon"))
        if p1_needed:
            eng14 = Phase1Qwen14BEngine()
            for t_idx, task in enumerate(tasks):
                pr = _build_schedule_prompt(task) if task["family"] == "global_constraint_schedule" else _build_algo_prompt(task)
                for arm in ("qwen14b_ar_cot", "qwen14b_ar_cot_bon"):
                    if (task["id"], arm) in done:
                        continue
                    n_draw = n_bon if arm == "qwen14b_ar_cot_bon" else k
                    t0 = time.time()
                    sched_max_toks = 480 if task["family"] == "global_constraint_schedule" else 256
                    batched = eng14.generate_cot_batch(
                        pr,
                        n_samples=n_draw,
                        seed=task["seed"],
                        temp=0.8 if arm == "qwen14b_ar_cot_bon" else 0.7,
                        max_new_tokens=sched_max_toks,
                        batch_size=batch_size,
                    )
                    raw_c = []
                    for txt, nfe_i in batched:
                        nll_i, emb_i = eng14.compute_nll_and_emb(txt)
                        raw_c.append({"txt": txt, "nll": nll_i, "emb": emb_i, "nfe": float(nfe_i)})
                    el = time.time() - t0
                    if arm == "qwen14b_ar_cot_bon":
                        raw_c.sort(key=lambda x: x["nll"])
                    chosen = raw_c[:k]
                    amort_nfe = sum(c["nfe"] for c in raw_c) / max(1, k)
                    w_per = el / max(1, k)
                    cands = []
                    for ch in chosen:
                        ver = verify_schedule_solution(ch["txt"], task) if task["family"] == "global_constraint_schedule" else verify_algo_task(ch["txt"], task)
                        ukey = ver.get("canonical_key", "") or ver.get("ast_fingerprint", "")
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "unique_key": ukey,
                            "seam_nll": ch["nll"],
                            "nfe": amort_nfe,
                            "wall_sec": w_per,
                            "embedding": ch["emb"],
                            "sample_text": ch["txt"][:200],
                        })
                    _record_task_arm(task, arm, cands)
                print(f"[Exp7-P1] Task {t_idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time() - t_wall:.1f}s")
            del eng14
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        # Phase 2: 7B+7B Tandem arms (batched AR calls)
        p2_arms = ("qwen7b_ar_cot", "dream7b_dlm", "tandem_frontier_poe_global", "tandem_diff_explore_ar_exec")
        p2_needed = any((t["id"], a) not in done for t in tasks for a in p2_arms)
        if p2_needed:
            eng7 = Phase2Tandem7BEngine()
            for t_idx, task in enumerate(tasks):
                for arm in p2_arms:
                    if (task["id"], arm) in done:
                        continue
                    arm_outs, el = eng7.run_arm_batch(
                        task, arm=arm, k=k, base_seed=task["seed"], steps=steps, batch_size=batch_size
                    )
                    w_per = el / max(1, len(arm_outs))
                    cands = []
                    for txt, nfe_i in arm_outs:
                        ver = verify_schedule_solution(txt, task) if task["family"] == "global_constraint_schedule" else verify_algo_task(txt, task)
                        nll_i, emb_i = eng7.compute_nll_and_emb(txt)
                        ukey = ver.get("canonical_key", "") or ver.get("ast_fingerprint", "")
                        cands.append({
                            "valid": bool(ver["valid"]),
                            "unique_key": ukey,
                            "seam_nll": nll_i,
                            "nfe": float(nfe_i),
                            "wall_sec": w_per,
                            "embedding": emb_i,
                            "sample_text": txt[:200],
                        })
                    _record_task_arm(task, arm, cands)
                print(f"[Exp7-P2] Task {t_idx + 1}/{len(tasks)} ({task['id']}) done | elapsed={time.time() - t_wall:.1f}s")
            del eng7
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    agg = aggregate_exp7(rows, k=k, seed=seed)
    summary = {
        "num_tasks": len(tasks),
        "k": k,
        "n_bon": n_bon,
        "steps": steps,
        "elapsed_sec": round(time.time() - t_wall, 2),
        "mock": mock,
        **agg,
    }
    with open(os.path.join(out_dir, "exp7_summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    generate_exp7_report(out_dir, summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 7: Parameter-Matched 7B+7B Tandem vs 14B AR")
    parser.add_argument("--out-dir", type=str, default="results_exp7")
    parser.add_argument("--n-per-family", type=int, default=20)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--n-bon", type=int, default=16)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    summ = run_exp7(
        out_dir=args.out_dir,
        n_per_family=args.n_per_family,
        k=args.k,
        n_bon=args.n_bon,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        mock=args.mock,
        smoke_test=args.smoke_test,
    )
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
