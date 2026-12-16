"""Publication-quality plotting and summary tables for Experiments A & B."""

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


def plot_phase_diagrams(
    cont_summary: Optional[Dict[str, Any]],
    disc_summary: Optional[Dict[str, Any]],
    out_path: str,
) -> Optional[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    panels = [
        ("Continuous Diffusion (SDXL + Qwen2.5-VL)", cont_summary),
        ("Discrete Diffusion (Dream-7B + Qwen2.5-7B)", disc_summary),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)
    for ax, (title, summ) in zip(axes, panels):
        ax.set_title(title, fontsize=11.5, fontweight="bold", pad=10)
        ax.set_xlabel("Remaining Noise Fraction  t  (1.0 = Noise/Mask  ->  0.0 = Clean)", fontsize=10)
        ax.set_xlim(0.98, 0.15)  # reverse axis: denoising proceeds left -> right
        ax.set_ylim(-0.04, 1.06)
        ax.grid(True, linestyle="--", alpha=0.35)

        if summ is None or not summ.get("by_timestep"):
            ax.text(0.55, 0.5, "No data", ha="center", va="center", color="gray")
            continue

        by_t = summ["by_timestep"]
        ts = sorted((float(k) for k in by_t.keys()), reverse=True)
        leg1 = [by_t[f"{t:.2f}"]["legibility_1step"] for t in ts]
        leg4 = [by_t[f"{t:.2f}"]["legibility_4step"] for t in ts]
        surf = [by_t[f"{t:.2f}"]["surface_plasticity"] for t in ts]
        topo = [by_t[f"{t:.2f}"]["topo_plasticity"] for t in ts]

        ax.plot(ts, leg1, "o--", color="#4C78A8", lw=2.0, label="1-Step AR Legibility(t)")
        ax.plot(ts, leg4, "s-", color="#1F4E79", lw=2.5, label="4-Step Telescope Legibility(t)")
        ax.plot(ts, surf, "^-", color="#F58518", lw=2.2, label="Surface Plasticity(t)")
        ax.plot(ts, topo, "D-", color="#E45756", lw=2.5, label="Topological Plasticity(t)")
        ax.axhline(0.5, color="gray", linestyle=":", lw=1.0, alpha=0.7)

        t_topo = summ.get("t_topo")
        if t_topo is not None:
            ax.axvline(float(t_topo), color="#E45756", linestyle=":", lw=1.6, alpha=0.8)
            ax.text(float(t_topo) - 0.015, 0.06, f"t_topo={t_topo:.2f}", color="#E45756", fontsize=8.5)

        # Shade intervention window where topo >= 0.5 & legibility_4step >= 0.65
        win_ts = [t for t, tp, l4 in zip(ts, topo, leg4) if tp >= 0.5 and l4 >= 0.65]
        if len(win_ts) >= 2:
            ax.axvspan(max(win_ts), min(win_ts), color="#54A24B", alpha=0.12, label="Telescoped Pre-Bifurcation Window")

        ax.legend(loc="lower left", fontsize=8.2, frameon=True)

    axes[0].set_ylabel("Accuracy / Counterfactual Edit Success Rate", fontsize=10.5)
    fig.suptitle("The Cross-Modal Legibility-Plasticity Paradox (Before & After 4-Step Telescoping)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_exp_b_pareto(exp_b_summary: Optional[Dict[str, Any]], out_path: str) -> Optional[str]:
    if exp_b_summary is None or not exp_b_summary.get("arms"):
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None

    arms = exp_b_summary["arms"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

    # Panel 1: Pass@k vs Mean NFE per prompt
    colors = {
        "sdxl_base": "#7F7F7F",
        "post_bifurcation_patch": "#E45756",
        "best_of_n_matched": "#F58518",
        "telescoped_routed_director": "#2CA02C",
    }
    labels = {
        "sdxl_base": "SDXL Base (CFG 5.5)",
        "post_bifurcation_patch": "Post-Bifurcation Patch (t=0.60)",
        "best_of_n_matched": f"Best-of-{exp_b_summary.get('bon_n', 6)} VLM",
        "telescoped_routed_director": f"Telescoped Routed (t={exp_b_summary.get('t_int', 0.8):.2f})",
    }
    for arm, st in arms.items():
        x = st["mean_nfe_per_prompt"]
        y = st["pass_at_k"]
        ax1.scatter(x, y, s=160, color=colors.get(arm, "black"), label=labels.get(arm, arm), zorder=4)
        ax1.annotate(f"{y:.3f}", (x, y), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=9)
    ax1.set_title("Compositional Pass@k vs. Inference Compute (NFE)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Mean UNet NFE per Prompt", fontsize=10)
    ax1.set_ylabel("Pass@k (OWLv2 + CLIP Oracle)", fontsize=10)
    ax1.set_ylim(0.0, 1.05)
    ax1.grid(True, linestyle="--", alpha=0.35)
    ax1.legend(loc="best", fontsize=8.5)

    # Panel 2: Pass@1, Pass@k, Vendi(Valid) grouped bar chart
    arm_order = [a for a in ("sdxl_base", "post_bifurcation_patch", "best_of_n_matched", "telescoped_routed_director") if a in arms]
    xs = list(range(len(arm_order)))
    w = 0.25
    p1_vals = [arms[a]["pass_at_1_mean"] for a in arm_order]
    pk_vals = [arms[a]["pass_at_k"] for a in arm_order]
    vv_vals = [arms[a]["vendi_valid"] / 4.0 for a in arm_order]  # normalized /k for visual scale

    ax2.bar([x - w for x in xs], p1_vals, width=w, color="#4C78A8", label="Pass@1 (Mean)")
    ax2.bar(xs, pk_vals, width=w, color="#2CA02C", label="Pass@k")
    ax2.bar([x + w for x in xs], vv_vals, width=w, color="#9467BD", label="Vendi(Valid) / k")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([labels[a].replace(" ", "\n", 1) for a in arm_order], fontsize=8.5)
    ax2.set_ylim(0.0, 1.05)
    ax2.set_title("Validity vs. Normalized Creative Abundance", fontsize=11, fontweight="bold")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.5)

    fig.suptitle(f"Experiment B: Pre-Bifurcation Telescoped Steering (n={exp_b_summary.get('num_prompts')}, k={exp_b_summary.get('k')})", fontsize=12.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def format_markdown_report(
    cont: Optional[Dict[str, Any]],
    disc: Optional[Dict[str, Any]],
    exp_b: Optional[Dict[str, Any]],
) -> str:
    lines = ["# Legibility-Plasticity Results Summary\n"]
    for title, summ in (("Exp A Continuous (SDXL)", cont), ("Exp A Discrete (Dream-7B)", disc)):
        if not summ:
            continue
        lines.append(f"## {title} (n={summ.get('num_probes')}, t_topo={summ.get('t_topo')}, t_surf={summ.get('t_surf')}, rec_t_int={summ.get('recommended_t_int')})")
        lines.append("| t | GT Valid | 1-Step Legibility | 4-Step Telescope | Surface Plasticity | Topo Plasticity |")
        lines.append("|---:|---:|---:|---:|---:|---:|")
        for k in sorted(summ.get("by_timestep", {}).keys(), key=float, reverse=True):
            r = summ["by_timestep"][k]
            lines.append(
                f"| {k} | {r['gt_valid_rate']:.3f} | {r['legibility_1step']:.3f} | {r['legibility_4step']:.3f} | {r['surface_plasticity']:.3f} | {r['topo_plasticity']:.3f} |"
            )
        lines.append("")

    if exp_b and exp_b.get("arms"):
        lines.append(f"## Exp B: Telescoped Routed Director @ t_int={exp_b.get('t_int')}")
        lines.append("| Arm | Mean NFE | Pass@1 (Mean) | Pass@1 (Top) | Pass@k | PredScore | Vendi(Valid) | Pres |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for arm in ("sdxl_base", "post_bifurcation_patch", "best_of_n_matched", "telescoped_routed_director"):
            if arm not in exp_b["arms"]:
                continue
            r = exp_b["arms"][arm]
            lines.append(
                f"| {arm} | {r['mean_nfe_per_prompt']:.1f} | {r['pass_at_1_mean']:.4f} | {r['pass_at_1_top']:.4f} | {r['pass_at_k']:.4f} | {r['mean_pred_score']:.4f} | {r['vendi_valid']:.4f} | {r['mean_pres']:.4f} |"
            )
        lines.append("")
    return "\n".join(lines)


def generate_all_outputs(results_dir: str) -> Dict[str, Any]:
    cont = _load_json(os.path.join(results_dir, "exp_a_continuous_summary.json"))
    disc = _load_json(os.path.join(results_dir, "exp_a_discrete_summary.json"))
    exp_b = _load_json(os.path.join(results_dir, "exp_b_summary.json"))

    p1 = plot_phase_diagrams(cont, disc, os.path.join(results_dir, "phase_diagram_cross_modal.png"))
    p2 = plot_exp_b_pareto(exp_b, os.path.join(results_dir, "exp_b_pareto.png"))
    md = format_markdown_report(cont, disc, exp_b)
    md_path = os.path.join(results_dir, "summary_tables.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)
    return {"phase_plot": p1, "pareto_plot": p2, "markdown_path": md_path, "markdown": md}


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Legibility-Plasticity results")
    parser.add_argument("--results-dir", type=str, default="results")
    args = parser.parse_args()
    out = generate_all_outputs(args.results_dir)
    print(out["markdown"])


if __name__ == "__main__":
    main()
