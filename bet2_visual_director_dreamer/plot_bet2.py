"""Pareto frontier visualization and Markdown table formatter for Bet 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


def format_markdown_table(method_metrics: Dict[str, Dict[str, Any]]) -> str:
    """Format Bet 2 method metrics into a clean Markdown table."""
    headers = [
        "Method",
        "Pass@1",
        "Pass@k",
        "PredScore",
        "Vendi(Valid)",
        "Vendi(All)",
        "Preservation",
        "IntervRate",
        "BoxArea",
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
            f"{m.get('mean_predicate_score', 0.0):.3f}",
            f"{m.get('vendi_valid', 0.0):.2f}",
            f"{m.get('vendi_all', 0.0):.2f}",
            f"{m.get('mean_preservation', 0.0):.3f}",
            f"{m.get('intervention_rate', 0.0):.2f}",
            f"{m.get('mean_box_area', 0.0):.2f}",
        ]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _method_style(method: str) -> Dict[str, Any]:
    if method.startswith("sdxl"):
        return {"color": "#1f77b4", "marker": "o"}
    if method == "best_of_n":
        return {"color": "#2ca02c", "marker": "^"}
    if method == "ppad_global":
        return {"color": "#9467bd", "marker": "D"}
    return {"color": "#d62728", "marker": "*"}


def plot_bet2_pareto(method_metrics: Dict[str, Dict[str, Any]], out_path: Path) -> None:
    import matplotlib.pyplot as plt  # type: ignore

    fig, ax = plt.subplots(figsize=(7.6, 5.2))

    sdxl_pts = [
        (m.get("vendi_valid", 0.0), m.get("pass_at_1", 0.0))
        for name, m in method_metrics.items()
        if name.startswith("sdxl")
    ]
    if len(sdxl_pts) >= 2:
        sdxl_pts.sort(key=lambda t: t[0])
        ax.plot([p[0] for p in sdxl_pts], [p[1] for p in sdxl_pts], "--", color="#1f77b4", alpha=0.55)

    for method, m in method_metrics.items():
        st = _method_style(method)
        x_val = m.get("vendi_valid", 0.0)
        y_val = m.get("pass_at_1", 0.0)
        pres = m.get("mean_preservation", 0.0)
        size = max(90.0, 260.0 * max(0.3, pres))
        if method == "localized_director":
            size = max(size, 260.0)

        ax.scatter(
            x_val,
            y_val,
            c=st["color"],
            marker=st["marker"],
            s=size,
            edgecolors="black",
            linewidths=0.9,
            zorder=5 if method == "localized_director" else 3,
            label=f"{method} (Pres={pres:.2f})",
        )
        ax.annotate(
            f"{method}\n(Pres={pres:.2f})",
            (x_val, y_val),
            textcoords="offset points",
            xytext=(7, 4),
            fontsize=8.5,
        )

    ax.set_xlabel("Imaginative Abundance (Vendi Score over Valid Images)", fontsize=11)
    ax.set_ylabel("Compositional Validity (Pass@1)", fontsize=11)
    ax.set_title("Bet 2 Pareto Frontier: Localized Director vs. Global / CFG Baselines", fontsize=12)
    ax.set_ylim(-0.05, 1.08)
    ax.grid(True, linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Format Bet 2 summary table and Pareto plot.")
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
    print("\n### BET 2 Pareto Summary")
    print(format_markdown_table(results))

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("\n[info] matplotlib is not installed; skipping PNG plot generation.")
        return []

    out_path = out_dir / "pareto_bet2.png"
    plot_bet2_pareto(results, out_path)
    print(f"Saved plot: {out_path}")
    return [out_path]


if __name__ == "__main__":
    main()
