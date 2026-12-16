"""Pure-Python statistical tests and sandboxed HumanEval FIM helpers."""

from __future__ import annotations

import ast
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from typing import Any, Dict, List, Optional, Sequence


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Optional[Sequence[float]] = None,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> Dict[str, float]:
    """Compute bootstrap CI for a mean (vals_b=None) or paired mean difference (vals_a - vals_b)."""
    n = len(vals_a)
    if n == 0:
        if vals_b is None:
            return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
        return {"diff_mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_boot_two_sided": 1.0}

    rng = random.Random(seed)
    if vals_b is None:
        a = [float(x) for x in vals_a]
        obs = sum(a) / n
        boots: List[float] = []
        for _ in range(n_boot):
            tot = 0.0
            for _j in range(n):
                tot += a[rng.randrange(n)]
            boots.append(tot / n)
        boots.sort()
        lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
        hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
        return {
            "mean": round(obs, 4),
            "ci_low": round(boots[lo_idx], 4),
            "ci_high": round(boots[hi_idx], 4),
        }

    if len(vals_b) != n:
        raise ValueError(f"Paired bootstrap requires equal lengths, got {n} vs {len(vals_b)}")
    diffs = [float(x) - float(y) for x, y in zip(vals_a, vals_b)]
    obs_diff = sum(diffs) / n
    boots = []
    ge_zero = 0
    le_zero = 0
    for _ in range(n_boot):
        tot = 0.0
        for _j in range(n):
            tot += diffs[rng.randrange(n)]
        m = tot / n
        boots.append(m)
        if m >= 0.0:
            ge_zero += 1
        if m <= 0.0:
            le_zero += 1
    boots.sort()
    lo_idx = max(0, min(n_boot - 1, int(math.floor((alpha / 2.0) * n_boot))))
    hi_idx = max(0, min(n_boot - 1, int(math.ceil((1.0 - alpha / 2.0) * n_boot)) - 1))
    p_two = min(1.0, 2.0 * min(ge_zero / n_boot, le_zero / n_boot))
    return {
        "diff_mean": round(obs_diff, 4),
        "ci_low": round(boots[lo_idx], 4),
        "ci_high": round(boots[hi_idx], 4),
        "p_boot_two_sided": round(p_two, 4),
    }


def mcnemar_test(pass_a: Sequence[bool], pass_b: Sequence[bool]) -> Dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes."""
    if len(pass_a) != len(pass_b):
        raise ValueError(f"McNemar requires equal lengths, got {len(pass_a)} vs {len(pass_b)}")
    n10 = sum(1 for a, b in zip(pass_a, pass_b) if bool(a) and not bool(b))
    n01 = sum(1 for a, b in zip(pass_a, pass_b) if (not bool(a)) and bool(b))
    total = n10 + n01
    if total == 0:
        return {"n10": 0, "n01": 0, "chi2_cc": 0.0, "p_exact": 1.0, "significant_05": False}

    k_min = min(n10, n01)
    chi2_cc = ((abs(n10 - n01) - 1.0) ** 2) / total if abs(n10 - n01) >= 1 else 0.0
    if total <= 1000:
        two_pow = 0.5 ** total
        tail = sum(math.comb(total, i) * two_pow for i in range(k_min + 1))
        p_exact = min(1.0, 2.0 * tail)
    else:
        # Normal approximation with continuity correction for large discordant counts
        z = (abs(n10 - n01) - 1.0) / math.sqrt(total)
        p_exact = math.erfc(max(0.0, z) / math.sqrt(2.0))
    return {
        "n10": n10,
        "n01": n01,
        "chi2_cc": round(chi2_cc, 4),
        "p_exact": round(p_exact, 6),
        "significant_05": bool(p_exact < 0.05),
    }


def split_humaneval_fim(prompt: str, canonical_solution: str) -> Optional[Dict[str, Any]]:
    """Split a HumanEval solution into prefix, middle_gt, suffix along non-trivial line boundaries."""
    sol_lines = canonical_solution.splitlines(keepends=True)
    # Trim trailing purely empty lines while preserving structure
    while sol_lines and not sol_lines[-1].strip():
        sol_lines.pop()

    non_empty_indices = [i for i, ln in enumerate(sol_lines) if ln.strip()]
    if len(non_empty_indices) < 4:
        return None

    n_lines = len(sol_lines)
    # Target ~30% prefix lines (>=1), ~35-40% middle lines (>=2), ~30% suffix lines (>=1)
    p_cut = max(1, int(round(0.30 * n_lines)))
    s_cut = max(p_cut + 2, int(round(0.68 * n_lines)))
    if s_cut >= n_lines:
        s_cut = n_lines - 1
    if s_cut - p_cut < 2:
        p_cut = max(1, s_cut - 2)
    if p_cut < 1 or s_cut >= n_lines or (s_cut - p_cut) < 2:
        return None

    pref_lines = sol_lines[:p_cut]
    mid_lines = sol_lines[p_cut:s_cut]
    suff_lines = sol_lines[s_cut:]

    if not any(ln.strip() for ln in pref_lines):
        return None
    if sum(1 for ln in mid_lines if ln.strip()) < 1:
        return None
    if not any(ln.strip() for ln in suff_lines):
        return None

    prefix = prompt + "".join(pref_lines)
    middle_gt = "".join(mid_lines)
    suffix = "".join(suff_lines)
    if not suffix.endswith("\n"):
        suffix += "\n"

    return {
        "prefix": prefix,
        "middle_gt": middle_gt,
        "suffix": suffix,
        "n_sol_lines": n_lines,
        "p_cut": p_cut,
        "s_cut": s_cut,
    }


def extract_code_middle(raw_text: str) -> str:
    """Clean FIM generation while preserving leading Python indentation on the first code line."""
    txt = raw_text or ""
    fence_m = re.search(r"```(?:python)?[ \t]*\n(.*?)(?:```|$)", txt, flags=re.DOTALL)
    if fence_m:
        txt = fence_m.group(1)
    else:
        txt = re.sub(r"```(?:python)?", "", txt)
        txt = txt.replace("```", "")

    lines = txt.splitlines(keepends=True)
    # Strip completely empty leading/trailing lines ONLY (keep indentation on code lines!)
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    cleaned = "".join(lines)
    if cleaned and not cleaned.endswith("\n"):
        cleaned += "\n"
    return cleaned


def _norm_seam_join(prefix: str, middle: str, suffix: str) -> str:
    """Assemble full Python program ensuring clean line boundaries at prefix|middle|suffix."""
    pref = prefix
    if pref and not pref.endswith("\n") and middle and not middle.startswith("\n"):
        pref = pref + "\n"
    mid = middle
    if mid and not mid.endswith("\n") and suffix and not suffix.startswith("\n"):
        mid = mid + "\n"
    return pref + mid + suffix


def verify_humaneval_fim(
    prefix: str,
    middle: str,
    suffix: str,
    test_code: str,
    entry_point: str,
    timeout_sec: float = 2.5,
) -> Dict[str, Any]:
    """Check Python AST syntax and execute HumanEval `check(entry_point)` in a sandboxed subprocess."""
    mid_clean = extract_code_middle(middle)
    if not mid_clean.strip():
        return {"valid": False, "syntax_ok": False, "error": "empty_middle", "cleaned_middle": mid_clean}

    full_code = _norm_seam_join(prefix, mid_clean, suffix)
    try:
        ast.parse(full_code)
    except SyntaxError as exc:
        return {
            "valid": False,
            "syntax_ok": False,
            "error": f"SyntaxError: {exc.msg} (line {exc.lineno})",
            "cleaned_middle": mid_clean,
        }

    harness = f"{full_code}\n\n{test_code}\n\ncheck({entry_point})\n"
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
        return {
            "valid": False,
            "syntax_ok": True,
            "error": "TimeoutExpired",
            "cleaned_middle": mid_clean,
        }

    if proc.returncode == 0:
        return {"valid": True, "syntax_ok": True, "error": "", "cleaned_middle": mid_clean}

    err_lines = [ln.strip() for ln in (proc.stderr or "").splitlines() if ln.strip()]
    err_msg = err_lines[-1][:200] if err_lines else f"ExitCode({proc.returncode})"
    return {"valid": False, "syntax_ok": True, "error": err_msg, "cleaned_middle": mid_clean}
