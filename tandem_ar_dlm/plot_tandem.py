"""Publication-quality figures and summary tables for tandem_ar_dlm."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, Optional


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def plot_exp1(exp1: Optional[Dict[str, Any]], out_path: str) -> Optional[str]:
    if not exp1:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    rows = exp1.get("layer_alignment", [])
    if rows:
        ls = [r["layer"] for r in rows]
        ax1.plot(ls, [r["raw_cos_t0"] for r in rows], "--o", color="#9E9E9E", lw=1.6, markersize=3.0, label="Raw Cosine (t=0.0)")
        ax1.plot(ls, [r["procrustes_cos_t0"] for r in rows], "-s", color="#1F4E79", lw=2.3, markersize=4.0, label="Unit-Sphere Procrustes Cos (t=0.0)")
        ax1.plot(ls, [r["procrustes_cos_t4"] for r in rows], "-^", color="#F58518", lw=2.0, markersize=4.0, label="Unit-Sphere Procrustes Cos (t=0.4 masked)")
        ax1.plot(ls, [r.get("raw_cka_t0", 0.0) for r in rows], ":x", color="#E45756", lw=1.7, markersize=4.0, label="Raw Linear CKA (t=0.0)")
        ax1.plot(ls, [r.get("unit_cka_t0", r.get("cka_t0", 0.0)) for r in rows], "-D", color="#54A24B", lw=2.1, markersize=3.5, label="Unit-Sphere CKA (t=0.0)")
        ax1.set_title("28-Layer Alignment: Qwen2.5-7B (AR) -> Dream-7B (DLM)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Transformer Layer Index", fontsize=10)
        ax1.set_ylabel("Similarity / CKA", fontsize=10)
        ax1.set_ylim(0.0, 1.05)
        ax1.grid(True, linestyle="--", alpha=0.35)
        ax1.legend(loc="lower left", fontsize=7.8)

    sweep = exp1.get("keyswap_sweep", [])
    if sweep:
        specs = []
        for r in sweep:
            sp = str(r.get("layer_spec", r.get("layer", "")))
            if sp not in specs:
                specs.append(sp)
        xs = list(range(len(specs)))
        w = 0.25
        for idx, (mtype, color, lbl) in enumerate(
            [
                ("procrustes", "#2CA02C", "Unit Procrustes (best alpha)"),
                ("identity", "#4C78A8", "Identity (R=I)"),
                ("random_ortho", "#E45756", "Random Orthogonal Control"),
            ]
        ):
            vals = []
            for sp in specs:
                sub = [r["flip_rate_all"] for r in sweep if str(r.get("layer_spec", r.get("layer", ""))) == sp and r["map_type"] == mtype]
                vals.append(max(sub) if sub else 0.0)
            ax2.bar([x + (idx - 1) * w for x in xs], vals, width=w, color=color, label=lbl)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([f"L{sp}" for sp in specs])
        ax2.set_ylim(0.0, 1.05)
        ax2.set_title("Causal Key-Swap: Does AR Vector Flip Dream Output?", fontsize=11, fontweight="bold")
        ax2.set_ylabel("Exact Target Answer Flip Rate", fontsize=10)
        ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle("Part 1: Cross-Paradigm Plato's Key Diagnostic (Qwen2.5-7B -> Dream-7B)", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_exp2(exp2: Optional[Dict[str, Any]], out_path: str) -> Optional[str]:
    if not exp2 or not exp2.get("arms"):
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    arms = exp2["arms"]
    order = [
        ("qwen_ar_t07", "Qwen AR (T=0.7)", "#7F7F7F"),
        ("qwen_ar_t10", "Qwen AR (T=1.0)", "#BCBD22"),
        ("dream_dlm", "Dream DLM", "#E45756"),
        ("opt1_residual_bridge", "Opt1: Residual Bridge", "#4C78A8"),
        ("opt2_frontier_poe", "Opt2: Frontier PoE", "#F58518"),
        ("hybrid_1_plus_2", "Hybrid (Opt1 + Opt2)", "#2CA02C"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.4))

    for key, label, col in order:
        if key not in arms:
            continue
        x = arms[key]["vendi_valid"]
        y = arms[key]["pass_at_k"]
        ax1.scatter(x, y, s=160, color=col, label=label, zorder=4)
        ax1.annotate(f"{label.split(':')[0]} ({y:.2f})", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0)
    ax1.set_title("Constraint Validity (Pass@k) vs. Valid Diversity (Vendi)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean Vendi Score on Valid Completions (higher = more diverse)", fontsize=9.5)
    ax1.set_ylabel("Pass@k (Programmatic Verifier)", fontsize=10)
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.0)

    present = [(k, lbl, col) for k, lbl, col in order if k in arms]
    xs = list(range(len(present)))
    w = 0.25
    ax2.bar([x - w for x in xs], [arms[k]["pass_at_1"] for k, _, _ in present], width=w, color="#4C78A8", label="Pass@1")
    ax2.bar(xs, [arms[k]["pass_at_k"] for k, _, _ in present], width=w, color="#2CA02C", label="Pass@k")
    ax2.bar([x + w for x in xs], [arms[k]["valid_x_diversity"] / 4.0 for k, _, _ in present], width=w, color="#9467BD", label="(Pass@k * Vendi) / k")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl.replace(" ", "\n", 1) for _, lbl, _ in present], fontsize=8.0)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Pass@1, Pass@k, and Normalized Valid*Diversity", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(f"Part 2: AR + Diffusion Tandem Benchmark (n={exp2.get('num_tasks')}, k={exp2.get('k')})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_exp3(
    exp3_swap: Optional[Dict[str, Any]],
    exp3_bench: Optional[Dict[str, Any]],
    out_swap_path: str,
    out_bench_path: str,
) -> Tuple[Optional[str], Optional[str]]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None, None

    p_swap = None
    if exp3_swap and exp3_swap.get("keyswap_sweep"):
        fig, ax = plt.subplots(1, 1, figsize=(9.5, 4.8))
        rows = exp3_swap["keyswap_sweep"]
        specs: list = []
        for r in rows:
            sp = str(r["layer_spec"])
            if sp not in specs:
                specs.append(sp)
        xs = list(range(len(specs)))
        id_vals = [max((r["flip_rate_cond"] for r in rows if r["layer_spec"] == sp and r["map_type"] == "identity"), default=0.0) for sp in specs]
        rd_vals = [max((r["flip_rate_cond"] for r in rows if r["layer_spec"] == sp and r["map_type"] == "random_ortho"), default=0.0) for sp in specs]
        coh_vals = [max((r["coherence_rate"] for r in rows if r["layer_spec"] == sp and r["map_type"] == "identity"), default=0.0) for sp in specs]

        w = 0.34
        ax.bar([x - w / 2 for x in xs], id_vals, width=w, color="#1F4E79", label="Identity Transfer (R=I, Conditional Flip)")
        ax.bar([x + w / 2 for x in xs], rd_vals, width=w, color="#E45756", label="Random Orthogonal Control")
        ax.plot(xs, coh_vals, "--o", color="#2CA02C", lw=1.8, label="Output Coherence (Identity)")
        ax.set_xticks(xs)
        ax.set_xticklabels([f"L{sp}" for sp in specs])
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Conditional Flip / Coherence Rate", fontsize=10)
        ax.set_title(f"Exp 3A: Deep-Layer Causal Key-Swap Sweep (Peak = L{exp3_swap.get('peak_spec')})", fontsize=11.5, fontweight="bold")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="best", fontsize=8.5)
        fig.tight_layout()
        fig.savefig(out_swap_path, dpi=180)
        plt.close(fig)
        p_swap = out_swap_path

    p_bench = None
    if exp3_bench and exp3_bench.get("arms"):
        arms = exp3_bench["arms"]
        order = [
            ("qwen_ar_t02", "Qwen AR\n(T=0.2)", "#7F7F7F"),
            ("qwen_ar_t07", "Qwen AR\n(T=0.7)", "#BCBD22"),
            ("dream_dlm", "Dream\nDLM", "#E45756"),
            ("tandem_lpeak_identity", f"Identity\n(L{exp3_bench.get('peak_spec', '22')})", "#4C78A8"),
            ("tandem_frontier_poe", "Frontier\nPoE", "#F58518"),
            ("tandem_lpeak_hybrid", "Deep\nHybrid", "#2CA02C"),
        ]
        present = [(k, lbl, col) for k, lbl, col in order if k in arms]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4))

        xs = list(range(len(present)))
        w = 0.20
        ax1.bar([x - 1.5 * w for x in xs], [arms[k]["anchor_rate"] for k, _, _ in present], width=w, color="#72B7B2", label="Anchor Rate")
        ax1.bar([x - 0.5 * w for x in xs], [arms[k]["reasoning_rate"] for k, _, _ in present], width=w, color="#F58518", label="Reasoning Rate")
        ax1.bar([x + 0.5 * w for x in xs], [arms[k]["len_rate"] for k, _, _ in present], width=w, color="#B279A2", label="Length [18..36]")
        ax1.bar([x + 1.5 * w for x in xs], [arms[k]["pass_at_1"] for k, _, _ in present], width=w, color="#1F4E79", label="Overall Pass@1")
        ax1.set_xticks(xs)
        ax1.set_xticklabels([lbl for _, lbl, _ in present], fontsize=8.3)
        ax1.set_ylim(0.0, 1.08)
        ax1.set_ylabel("Pass Rate", fontsize=10)
        ax1.set_title("Failure-Mode Decomposition: AR Anchors vs. DLM Reasoning", fontsize=11, fontweight="bold")
        ax1.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8.2)

        for k, lbl, col in present:
            x = arms[k]["vendi_valid"]
            y = arms[k]["pass_at_k"]
            ax2.scatter(x, y, s=160, color=col, label=lbl.replace("\n", " "), zorder=4)
            ax2.annotate(f"{lbl.splitlines()[0]} ({y:.2f})", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.0)
        ax2.set_title("Exp 3B: Reasoning Validity (Pass@k) vs. Valid Diversity", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Vendi Score on Valid Completions", fontsize=10)
        ax2.set_ylabel("Pass@k (Strict Programmatic Verifier)", fontsize=10)
        ax2.set_ylim(0.0, 1.08)
        ax2.grid(True, linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", fontsize=8.0)

        fig.suptitle(f"Exp 3: Deep-Layer Identity & Reasoning-Anchored Bridges (n={exp3_bench.get('num_tasks')}, k={exp3_bench.get('k')})", fontsize=12.5, fontweight="bold")
        fig.tight_layout()
        fig.savefig(out_bench_path, dpi=180)
        plt.close(fig)
        p_bench = out_bench_path

    return p_swap, p_bench


def format_markdown(
    exp1: Optional[Dict[str, Any]],
    exp2: Optional[Dict[str, Any]],
    exp3_swap: Optional[Dict[str, Any]] = None,
    exp3_bench: Optional[Dict[str, Any]] = None,
) -> str:
    lines = ["# Tandem AR + Discrete Diffusion Results\n"]
    if exp1:
        lines.append(
            f"## Part 1: Plato's Key (best_mid_layer={exp1.get('best_mid_layer')}, "
            f"Dream_old={exp1.get('base_dream_old_rate')}, Qwen_new={exp1.get('base_qwen_new_rate')})"
        )
        lines.append("| Layer | Alpha | Map Type | Flip Rate (All) | Flip Rate (Cond) | Retain Old | Coherence |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for r in exp1.get("keyswap_sweep", []):
            sp = r.get("layer_spec", r.get("layer", ""))
            lines.append(
                f"| {sp} | {r['alpha']:.1f} | {r['map_type']} | {r['flip_rate_all']:.4f} | "
                f"{r['flip_rate_cond']:.4f} | {r['retain_old_rate']:.4f} | {r['coherence_rate']:.4f} |"
            )
        lines.append("")

    if exp2 and exp2.get("arms"):
        lines.append(f"## Part 2: Tandem Benchmark (n={exp2.get('num_tasks')}, k={exp2.get('k')}, layer={exp2.get('best_layer')})")
        lines.append("| Arm | Pass@1 | Pass@k | Vendi(Valid) | Valid x Div | Seam NLL |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for arm in ("qwen_ar_t07", "qwen_ar_t10", "dream_dlm", "opt1_residual_bridge", "opt2_frontier_poe", "hybrid_1_plus_2"):
            if arm not in exp2["arms"]:
                continue
            r = exp2["arms"][arm]
            lines.append(
                f"| {arm} | {r['pass_at_1']:.4f} | {r['pass_at_k']:.4f} | {r['vendi_valid']:.4f} | "
                f"{r['valid_x_diversity']:.4f} | {r['mean_seam_nll']:.4f} |"
            )
        lines.append("")

    if exp3_swap and exp3_swap.get("keyswap_sweep"):
        lines.append(f"## Exp 3A: Deep Key-Swap Sweep (peak=L{exp3_swap.get('peak_spec')}, Dream_old={exp3_swap.get('base_dream_old_rate')}, Qwen_new={exp3_swap.get('base_qwen_new_rate')})")
        lines.append("| Layer | Alpha | Map | Flip (All) | Flip (Cond) | Retain Old | Coherence |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for r in exp3_swap["keyswap_sweep"]:
            lines.append(
                f"| {r['layer_spec']} | {r['alpha']:.1f} | {r['map_type']} | {r['flip_rate_all']:.4f} | "
                f"{r['flip_rate_cond']:.4f} | {r['retain_old_rate']:.4f} | {r['coherence_rate']:.4f} |"
            )
        lines.append("")

    if exp3_bench and exp3_bench.get("arms"):
        lines.append(f"## Exp 3B: Reasoning-Anchored Bridges (n={exp3_bench.get('num_tasks')}, k={exp3_bench.get('k')}, peak=L{exp3_bench.get('peak_spec')})")
        lines.append("| Arm | Anchor | Reasoning | Length | Pass@1 | Pass@k | Vendi(Valid) | Valid x Div | NLL |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ("qwen_ar_t02", "qwen_ar_t07", "dream_dlm", "tandem_lpeak_identity", "tandem_frontier_poe", "tandem_lpeak_hybrid"):
            if arm not in exp3_bench["arms"]:
                continue
            r = exp3_bench["arms"][arm]
            lines.append(
                f"| {arm} | {r['anchor_rate']:.4f} | {r['reasoning_rate']:.4f} | {r['len_rate']:.4f} | "
                f"{r['pass_at_1']:.4f} | {r['pass_at_k']:.4f} | {r['vendi_valid']:.4f} | "
                f"{r['valid_x_diversity']:.4f} | {r['mean_seam_nll']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def generate_all(results_dir: str) -> Dict[str, Any]:
    exp1 = _load_json(os.path.join(results_dir, "exp1_platos_key_summary.json"))
    exp2 = _load_json(os.path.join(results_dir, "exp2_tandem_summary.json"))
    exp3_swap = _load_json(os.path.join(results_dir, "exp3_deep_keyswap_summary.json"))
    exp3_bench = _load_json(os.path.join(results_dir, "exp3_tandem_summary.json"))
    p1 = plot_exp1(exp1, os.path.join(results_dir, "platos_key_alignment_and_flip.png"))
    p2 = plot_exp2(exp2, os.path.join(results_dir, "tandem_pareto_validity_diversity.png"))
    p3s, p3b = plot_exp3(
        exp3_swap,
        exp3_bench,
        os.path.join(results_dir, "exp3_deep_keyswap_curve.png"),
        os.path.join(results_dir, "exp3_reasoning_tandem.png"),
    )
    md = format_markdown(exp1, exp2, exp3_swap, exp3_bench)
    md_path = os.path.join(results_dir, "summary_tables.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    return {"exp1_plot": p1, "exp2_plot": p2, "exp3_swap_plot": p3s, "exp3_bench_plot": p3b, "markdown_path": md_path, "markdown": md}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Tandem AR-DLM results")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()
    out = generate_all(args.results_dir)
    print(out["markdown"])


if __name__ == "__main__":
    main()
