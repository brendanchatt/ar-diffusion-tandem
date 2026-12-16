"""Plot & summarize Conference Level-Up results (Experiments 4, 5, and 6)."""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional


_LABELS = {
    "qwen_ar_fim": "Qwen AR FIM",
    "qwen_ar_bon_matched": "Qwen AR BoN-12",
    "dream_dlm": "Dream DLM",
    "dream_bon_matched": "Dream BoN-6",
    "tandem_frontier_poe": "Tandem Frontier PoE",
    "tandem_allpos_poe": "Tandem All-Pos PoE",
    "qwen_ar_clamped_t07": "Qwen Clamped t=0.7",
    "qwen_ar_clamped_bon": "Qwen Clamped BoN-12",
    "frontier_poe_b000": "Frontier PoE b=0.00",
    "frontier_poe_b025": "Frontier PoE b=0.25",
    "frontier_poe_b050": "Frontier PoE b=0.50",
    "frontier_poe_b075": "Frontier PoE b=0.75",
    "all_positions_poe_b050": "All-Pos PoE b=0.50",
    "llama3_ar_clamped_t07": "Llama-3 Clamped t=0.7",
    "llama3_ar_clamped_bon": "Llama-3 Clamped BoN-12",
    "llada_dlm": "LLaDA-8B DLM",
    "llada_frontier_poe": "LLaDA + Llama-3 PoE",
}


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _format_ci(ci: Optional[Dict[str, Any]]) -> str:
    if not ci:
        return "-"
    return f"[{ci['ci_low']:.3f}, {ci['ci_high']:.3f}]"


def _build_markdown_report(
    exp4: Optional[Dict[str, Any]],
    exp5: Optional[Dict[str, Any]],
    exp6: Optional[Dict[str, Any]],
) -> str:
    lines: List[str] = ["# Level-Up Suite Summary Report\n"]

    if exp6:
        lines.append("## Experiment 6: Exp 3B Failure Audit, Clamped BoN-12 & PoE Ablations\n")
        audit = exp6.get("exp3_ar_audit", {})
        if audit.get("found"):
            lines.append(f"- Exp 3B Unclamped AR Audit (`{audit.get('path')}`): `{json.dumps(audit.get('arms', {}))}`\n")
        lines.append("| Arm | Pass@1 | 95% CI | Pass@k | 95% CI | Anchor | Reas | Len | Vendi | Valid x Div | Seam NLL | Mean NFE | Wall (s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm, st in exp6.get("arms", {}).items():
            lines.append(
                f"| {_LABELS.get(arm, arm)} | {st['pass_at_1']:.4f} | {_format_ci(st.get('pass_at_1_ci95'))} | "
                f"{st['pass_at_k']:.4f} | {_format_ci(st.get('pass_at_k_ci95'))} | {st['anchor_rate']:.4f} | "
                f"{st['reasoning_rate']:.4f} | {st['len_rate']:.4f} | {st['vendi_valid']:.4f} | "
                f"{st['valid_x_diversity']:.4f} | {st['mean_seam_nll']:.4f} | {st['mean_nfe']:.1f} | {st['mean_wall_sec']:.3f} |"
            )
        lines.append("")
        for cmp_name, cmp_st in exp6.get("paired_comparisons", {}).items():
            mc = cmp_st.get("pass_at_k_mcnemar", {})
            db = cmp_st.get("pass_at_k_diff_boot", {})
            lines.append(
                f"- `{cmp_name}`: Pass@k diff = {db.get('diff_mean', 0):+.4f} "
                f"[{db.get('ci_low', 0):+.3f}, {db.get('ci_high', 0):+.3f}], "
                f"McNemar (n10={mc.get('n10', 0)}, n01={mc.get('n01', 0)}, p={mc.get('p_exact', 1):.4f})"
            )
        lines.append("")

    if exp4:
        lines.append("## Experiment 4: HumanEval Python Fill-in-the-Middle\n")
        lines.append("| Arm | Pass@1 | 95% CI | Pass@k | 95% CI | Syntax OK | Vendi | Valid x Div | Prog NLL | Mean NFE | Wall (s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm, st in exp4.get("arms", {}).items():
            lines.append(
                f"| {_LABELS.get(arm, arm)} | {st['pass_at_1']:.4f} | {_format_ci(st.get('pass_at_1_ci95'))} | "
                f"{st['pass_at_k']:.4f} | {_format_ci(st.get('pass_at_k_ci95'))} | {st['syntax_ok_rate']:.4f} | "
                f"{st['vendi_valid']:.4f} | {st['valid_x_diversity']:.4f} | {st['mean_seam_nll']:.4f} | "
                f"{st['mean_nfe']:.1f} | {st['mean_wall_sec']:.3f} |"
            )
        lines.append("")
        for cmp_name, cmp_st in exp4.get("paired_comparisons", {}).items():
            mc = cmp_st.get("pass_at_k_mcnemar", {})
            db = cmp_st.get("pass_at_k_diff_boot", {})
            lines.append(
                f"- `{cmp_name}`: Pass@k diff = {db.get('diff_mean', 0):+.4f} "
                f"[{db.get('ci_low', 0):+.3f}, {db.get('ci_high', 0):+.3f}], "
                f"McNemar (n10={mc.get('n10', 0)}, n01={mc.get('n01', 0)}, p={mc.get('p_exact', 1):.4f})"
            )
        lines.append("")

    if exp5:
        lines.append("## Experiment 5: LLaDA-8B + Llama-3-8B Cross-Family Generalization\n")
        pf = exp5.get("preflight", {})
        if pf:
            lines.append(
                f"- Preflight: shift=`{pf.get('llada_logit_shift')}`, mask_id=`{pf.get('mask_id')}`, "
                f"shared_vocab_id_ratio=`{pf.get('vocab_identical_id_ratio')}`, pred_shift0=`{pf.get('probe_pred_shift0')}`"
            )
        p5a = exp5.get("part5a", {})
        if p5a.get("keyswap_sweep"):
            lines.append("\n### Part 5A Causal Key-Swap (Llama-3-8B -> LLaDA-8B)\n")
            lines.append("| Layer | Map Type | Flip (Cond) | Flip (All) | Retain Old | Coherence |")
            lines.append("| :---: | :--- | :---: | :---: | :---: | :---: |")
            for row in p5a["keyswap_sweep"]:
                lines.append(
                    f"| L{row['layer']} | {row['map_type']} | {row['flip_rate_cond']:.4f} | "
                    f"{row['flip_rate_all']:.4f} | {row['retain_old_rate']:.4f} | {row['coherence_rate']:.4f} |"
                )
        lines.append("\n### Part 5B Reasoning-Anchored Bridges (Llama-3-8B + LLaDA-8B)\n")
        lines.append("| Arm | Pass@1 | 95% CI | Pass@k | 95% CI | Anchor | Reas | Vendi | Valid x Div | Mean NFE | Wall (s) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for arm, st in exp5.get("arms", {}).items():
            lines.append(
                f"| {_LABELS.get(arm, arm)} | {st['pass_at_1']:.4f} | {_format_ci(st.get('pass_at_1_ci95'))} | "
                f"{st['pass_at_k']:.4f} | {_format_ci(st.get('pass_at_k_ci95'))} | {st['anchor_rate']:.4f} | "
                f"{st['reasoning_rate']:.4f} | {st['vendi_valid']:.4f} | {st['valid_x_diversity']:.4f} | "
                f"{st['mean_nfe']:.1f} | {st['mean_wall_sec']:.3f} |"
            )
        lines.append("")
        for cmp_name, cmp_st in exp5.get("paired_comparisons", {}).items():
            mc = cmp_st.get("pass_at_k_mcnemar", {})
            db = cmp_st.get("pass_at_k_diff_boot", {})
            lines.append(
                f"- `{cmp_name}`: Pass@k diff = {db.get('diff_mean', 0):+.4f} "
                f"[{db.get('ci_low', 0):+.3f}, {db.get('ci_high', 0):+.3f}], "
                f"McNemar (n10={mc.get('n10', 0)}, n01={mc.get('n01', 0)}, p={mc.get('p_exact', 1):.4f})"
            )
        lines.append("")

    return "\n".join(lines)


def generate_levelup_outputs(results_dir: str, exp1_dir: Optional[str] = None) -> Dict[str, Any]:
    exp4 = _load_json(os.path.join(results_dir, "exp4_summary.json"))
    exp5 = _load_json(os.path.join(results_dir, "exp5_summary.json"))
    exp6 = _load_json(os.path.join(results_dir, "exp6_summary.json"))
    exp1 = _load_json(os.path.join(exp1_dir, "exp1_summary.json")) if exp1_dir else None

    md = _build_markdown_report(exp4, exp5, exp6)
    md_path = os.path.join(results_dir, "levelup_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)

    plots: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        has_mpl = True
    except ImportError:
        has_mpl = False

    if has_mpl and exp6 and exp6.get("arms"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
        arms = list(exp6["arms"].keys())
        x = list(range(len(arms)))
        p1 = [exp6["arms"][a]["pass_at_1"] for a in arms]
        pk = [exp6["arms"][a]["pass_at_k"] for a in arms]
        p1_err = [
            [max(0.0, exp6["arms"][a]["pass_at_1"] - exp6["arms"][a]["pass_at_1_ci95"]["ci_low"]) for a in arms],
            [max(0.0, exp6["arms"][a]["pass_at_1_ci95"]["ci_high"] - exp6["arms"][a]["pass_at_1"]) for a in arms],
        ]
        pk_err = [
            [max(0.0, exp6["arms"][a]["pass_at_k"] - exp6["arms"][a]["pass_at_k_ci95"]["ci_low"]) for a in arms],
            [max(0.0, exp6["arms"][a]["pass_at_k_ci95"]["ci_high"] - exp6["arms"][a]["pass_at_k"]) for a in arms],
        ]
        w = 0.36
        ax1.bar([i - w / 2 for i in x], p1, w, yerr=p1_err, capsize=3, label="Pass@1", color="#4C78A8")
        ax1.bar([i + w / 2 for i in x], pk, w, yerr=pk_err, capsize=3, label="Pass@k (k=4)", color="#F58518")
        ax1.set_xticks(x)
        ax1.set_xticklabels([_LABELS.get(a, a) for a in arms], rotation=25, ha="right", fontsize=8.5)
        ax1.set_ylim(0, 1.05)
        ax1.set_ylabel("Pass Rate")
        ax1.set_title("Exp 6: Fair Clamped AR BoN vs. PoE Ablations")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.25)

        beta_arms = ["frontier_poe_b000", "frontier_poe_b025", "frontier_poe_b050", "frontier_poe_b075"]
        betas = [0.00, 0.25, 0.50, 0.75]
        if all(b in exp6["arms"] for b in beta_arms):
            ax2.plot(betas, [exp6["arms"][b]["pass_at_k"] for b in beta_arms], "-o", lw=2.2, label="Frontier PoE Pass@k", color="#E45756")
            ax2.plot(betas, [exp6["arms"][b]["pass_at_1"] for b in beta_arms], "-s", lw=2.0, label="Frontier PoE Pass@1", color="#4C78A8")
            ax2.plot(betas, [exp6["arms"][b]["valid_x_diversity"] for b in beta_arms], "-^", lw=2.0, label="Valid x Vendi", color="#54A24B")
        if "all_positions_poe_b050" in exp6["arms"]:
            ap = exp6["arms"]["all_positions_poe_b050"]
            ax2.scatter([0.50], [ap["pass_at_k"]], s=110, marker="X", color="#111111", zorder=5, label=f"All-Pos PoE Pass@k ({ap['pass_at_k']:.2f})")
        if "qwen_ar_clamped_bon" in exp6["arms"]:
            bn = exp6["arms"]["qwen_ar_clamped_bon"]
            ax2.axhline(bn["pass_at_k"], ls="--", lw=1.5, color="#888888", label=f"Clamped AR BoN-12 Pass@k ({bn['pass_at_k']:.2f})")
        ax2.set_xlabel("AR Tempering Weight beta")
        ax2.set_ylabel("Score")
        ax2.set_ylim(0, 1.15)
        ax2.set_title("PoE Beta Sweep & Causal-Frontier vs. All-Pos")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)

        p6_path = os.path.join(results_dir, "fig_exp6_ablation_bon.png")
        fig.tight_layout()
        fig.savefig(p6_path, dpi=180)
        plt.close(fig)
        plots.append(p6_path)

    if has_mpl and exp4 and exp4.get("arms"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
        arms = list(exp4["arms"].keys())
        x = list(range(len(arms)))
        p1 = [exp4["arms"][a]["pass_at_1"] for a in arms]
        pk = [exp4["arms"][a]["pass_at_k"] for a in arms]
        p1_err = [
            [max(0.0, exp4["arms"][a]["pass_at_1"] - exp4["arms"][a]["pass_at_1_ci95"]["ci_low"]) for a in arms],
            [max(0.0, exp4["arms"][a]["pass_at_1_ci95"]["ci_high"] - exp4["arms"][a]["pass_at_1"]) for a in arms],
        ]
        pk_err = [
            [max(0.0, exp4["arms"][a]["pass_at_k"] - exp4["arms"][a]["pass_at_k_ci95"]["ci_low"]) for a in arms],
            [max(0.0, exp4["arms"][a]["pass_at_k_ci95"]["ci_high"] - exp4["arms"][a]["pass_at_k"]) for a in arms],
        ]
        w = 0.36
        ax1.bar([i - w / 2 for i in x], p1, w, yerr=p1_err, capsize=3, label="Pass@1", color="#4C78A8")
        ax1.bar([i + w / 2 for i in x], pk, w, yerr=pk_err, capsize=3, label="Pass@k (k=4)", color="#E45756")
        ax1.set_xticks(x)
        ax1.set_xticklabels([_LABELS.get(a, a) for a in arms], rotation=24, ha="right", fontsize=8.5)
        ax1.set_ylim(0, 1.05)
        ax1.set_ylabel("HumanEval Test Pass Rate")
        ax1.set_title("Exp 4: HumanEval Python Fill-in-the-Middle")
        ax1.legend()
        ax1.grid(axis="y", alpha=0.25)

        for a in arms:
            st = exp4["arms"][a]
            ax2.scatter(st["mean_nfe"], st["valid_x_diversity"], s=110, label=f"{_LABELS.get(a, a)} ({st['mean_wall_sec']:.2f}s)")
            ax2.annotate(_LABELS.get(a, a), (st["mean_nfe"], st["valid_x_diversity"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        ax2.set_xlabel("Amortized Model Forward Evaluations (NFE / candidate)")
        ax2.set_ylabel("Valid x Diversity (Pass@k * Vendi)")
        ax2.set_title("Quality-Diversity vs. Compute Cost")
        ax2.grid(alpha=0.25)

        p4_path = os.path.join(results_dir, "fig_exp4_humaneval_fim.png")
        fig.tight_layout()
        fig.savefig(p4_path, dpi=180)
        plt.close(fig)
        plots.append(p4_path)

    if has_mpl and exp5 and exp5.get("arms"):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
        la5 = exp5.get("part5a", {}).get("layer_alignment", [])
        if la5:
            ls5 = [r["layer"] for r in la5]
            ax1.plot(ls5, [r["raw_cka_t0"] for r in la5], "--", lw=1.8, color="#888888", label="LLaDA<->Llama3 Raw CKA")
            ax1.plot(ls5, [r["unit_cka_t0"] for r in la5], "-o", markersize=3, lw=2.0, color="#4C78A8", label="LLaDA<->Llama3 Unit-Sphere CKA")
            ax1.plot(ls5, [r["procrustes_cos_t0"] for r in la5], "-s", markersize=3, lw=2.0, color="#54A24B", label="LLaDA<->Llama3 Procrustes Cos")
        if exp1 and exp1.get("layer_alignment"):
            la1 = exp1["layer_alignment"]
            ls1 = [r["layer"] for r in la1]
            ax1.plot(ls1, [r["unit_cka_t0"] for r in la1], ":", lw=1.8, color="#E45756", label="Dream<->Qwen Unit-Sphere CKA")
        ax1.set_xlabel("Transformer Layer Index")
        ax1.set_ylabel("Similarity / Cosine")
        ax1.set_ylim(0, 1.05)
        ax1.set_title("Part 5A: From-Scratch LLaDA vs. Warm-Started Dream Geometry")
        ax1.legend(fontsize=8)
        ax1.grid(alpha=0.25)

        arms = list(exp5["arms"].keys())
        x = list(range(len(arms)))
        p1 = [exp5["arms"][a]["pass_at_1"] for a in arms]
        pk = [exp5["arms"][a]["pass_at_k"] for a in arms]
        w = 0.36
        ax2.bar([i - w / 2 for i in x], p1, w, label="Pass@1", color="#4C78A8")
        ax2.bar([i + w / 2 for i in x], pk, w, label="Pass@k (k=4)", color="#E45756")
        ax2.set_xticks(x)
        ax2.set_xticklabels([_LABELS.get(a, a) for a in arms], rotation=20, ha="right", fontsize=8.5)
        ax2.set_ylim(0, 1.05)
        ax2.set_ylabel("Pass Rate")
        ax2.set_title("Part 5B: LLaDA-8B + Llama-3-8B Reasoning Bridges")
        ax2.legend()
        ax2.grid(axis="y", alpha=0.25)

        p5_path = os.path.join(results_dir, "fig_exp5_llada_generalization.png")
        fig.tight_layout()
        fig.savefig(p5_path, dpi=180)
        plt.close(fig)
        plots.append(p5_path)

    return {"markdown_path": md_path, "markdown": md, "plots": plots}


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate plots and report for Level-Up Experiments 4-6")
    parser.add_argument("--results-dir", type=str, default="results_levelup")
    parser.add_argument("--exp1-dir", type=str, default="results")
    args = parser.parse_args()
    out = generate_levelup_outputs(args.results_dir, exp1_dir=args.exp1_dir)
    print(f"Wrote {out['markdown_path']} and {len(out['plots'])} plot(s): {out['plots']}")


if __name__ == "__main__":
    main()
