"""Pareto frontier visualization and Markdown reporting for Bet 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def format_markdown_table(method_metrics: Dict[str, Dict[str, Any]]) -> str:
    """Format a task's method metrics dict into a clean Markdown comparison table."""
    headers = [
        "Method",
        "Pass@1",
        "Pass@k",
        "UniqueValid@k",
        "Constraint",
        "Vendi(Valid)",
        "Vendi(All)",
        "Distinct-2",
        "AR Surp",
        "Remask",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for method, m in method_metrics.items():
        row = [
            method,
            f"{m.get('pass_at_1', 0.0):.3f}",
            f"{m.get('pass_at_k', 0.0):.3f}",
            f"{m.get('unique_valid_at_k', 0.0):.2f}",
            f"{m.get('mean_constraint_score', 0.0):.3f}",
            f"{m.get('vendi_valid', 0.0):.2f}",
            f"{m.get('vendi_all', 0.0):.2f}",
            f"{m.get('distinct_2', 0.0):.3f}",
            f"{m.get('mean_ar_surprisal', 0.0):.2f}",
            f"{m.get('mean_remask_frac', 0.0):.2f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _method_style(method: str) -> Dict[str, Any]:
    if method.startswith("ar_t"):
        return {"color": "#1f77b4", "marker": "o", "group": "Pure AR"}
    if method.startswith("dlm_"):
        return {"color": "#ff7f0e", "marker": "s", "group": "Pure DLM"}
    if method == "taps":
        return {"color": "#2ca02c", "marker": "^", "group": "TAPS"}
    if method == "poe_static":
        return {"color": "#9467bd", "marker": "D", "group": "Static PoE"}
    return {"color": "#d62728", "marker": "*", "group": "AR-Guided DLM (Ours)"}


def plot_task_pareto(
    task_name: str,
    method_metrics: Dict[str, Dict[str, Any]],
    out_path: Path,
    x_key: str,
    x_label: str,
) -> None:
    import matplotlib.pyplot as plt  # type: ignore

    fig, ax = plt.subplots(figsize=(7.5, 5.2))

    # Connect Pure AR and Pure DLM sweeps to visualize baseline Pareto curves
    ar_pts = [
        (m[x_key], m["pass_at_1"], name)
        for name, m in method_metrics.items()
        if name.startswith("ar_t")
    ]
    dlm_pts = [
        (m[x_key], m["pass_at_1"], name)
        for name, m in method_metrics.items()
        if name.startswith("dlm_")
    ]

    if len(ar_pts) >= 2:
        ar_pts.sort(key=lambda t: t[0])
        ax.plot([p[0] for p in ar_pts], [p[1] for p in ar_pts], "--", color="#1f77b4", alpha=0.6, label="Pure AR curve")
    if len(dlm_pts) >= 2:
        dlm_pts.sort(key=lambda t: t[0])
        ax.plot([p[0] for p in dlm_pts], [p[1] for p in dlm_pts], "--", color="#ff7f0e", alpha=0.6, label="Pure DLM curve")

    seen_groups = set()
    for method, m in method_metrics.items():
        st = _method_style(method)
        x_val = m.get(x_key, 0.0)
        y_val = m.get("pass_at_1", 0.0)
        size = 240 if method == "ar_guided_dlm" else 100
        label = st["group"] if st["group"] not in seen_groups else None
        seen_groups.add(st["group"])
        ax.scatter(
            x_val,
            y_val,
            c=st["color"],
            marker=st["marker"],
            s=size,
            edgecolors="black",
            linewidths=0.8,
            zorder=5 if method == "ar_guided_dlm" else 3,
            label=label,
        )
        ax.annotate(
            method,
            (x_val, y_val),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8.5,
        )

    ax.set_xlabel(x_label, fontsize=11)
    ax.set_ylabel("Validity (Pass@1)", fontsize=11)
    ax.set_title(f"Bet 1 Pareto Frontier — {task_name.title()}", fontsize=12.5)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Format tables and plot Pareto frontiers from summary.json.")
    parser.add_argument("--output-dir", default="results/falsification")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> List[Path]:
    args = parse_args(argv)
    out_dir = Path(args.output_dir)
    summary_path = out_dir / "summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")

    with summary_path.open("r", encoding="utf-8") as fh:
        summary = json.load(fh)

    results = summary.get("results", {})
    for task_name, method_metrics in results.items():
        print(f"\n### {task_name.upper()} Pareto Summary")
        print(format_markdown_table(method_metrics))

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("\n[info] matplotlib is not installed; skipping PNG plot generation.")
        return []

    saved_plots: List[Path] = []
    if "countdown" in results:
        p = out_dir / "pareto_countdown.png"
        plot_task_pareto(
            "countdown",
            results["countdown"],
            p,
            x_key="unique_valid_at_k",
            x_label="Abundance (Unique Valid Solutions@k)",
        )
        saved_plots.append(p)
        print(f"Saved plot: {p}")

    if "infill" in results:
        p = out_dir / "pareto_infill.png"
        plot_task_pareto(
            "infill",
            results["infill"],
            p,
            x_key="vendi_valid",
            x_label="Abundance (Vendi Score over Valid Outputs)",
        )
        saved_plots.append(p)
        print(f"Saved plot: {p}")

    return saved_plots


if __name__ == "__main__":
    main()
