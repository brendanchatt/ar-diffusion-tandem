"""CLI runner for the Bet 1 (AR-Guided DLM) 1-day falsification sweep."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from metrics import SentenceEmbedder, compute_tfidf_embeddings, summarize_method_results
from plot_pareto import format_markdown_table
from samplers import (
    DreamDLMWrapper,
    MockRunner,
    QwenARWrapper,
    SamplerConfig,
    sample_ar,
    sample_ar_guided_dlm,
    sample_dlm,
)
from tasks import load_task_dataset, verify_task_output


ALL_METHODS = [
    "ar_t02",
    "ar_t06",
    "ar_t10",
    "dlm_t02",
    "dlm_t08",
    "taps",
    "poe_static",
    "ar_guided_dlm",
]

SMOKE_METHODS = [
    "ar_t06",
    "dlm_t08",
    "taps",
    "poe_static",
    "ar_guided_dlm",
]


def build_sampler_config(
    method: str, k: int, max_new_tokens: int, steps: int
) -> SamplerConfig:
    if method == "ar_t02":
        return SamplerConfig(method=method, k=k, max_new_tokens=max_new_tokens, steps=steps, temperature=0.2)
    if method == "ar_t06":
        return SamplerConfig(method=method, k=k, max_new_tokens=max_new_tokens, steps=steps, temperature=0.6)
    if method == "ar_t10":
        return SamplerConfig(method=method, k=k, max_new_tokens=max_new_tokens, steps=steps, temperature=1.0)
    if method == "dlm_t02":
        return SamplerConfig(method=method, k=k, max_new_tokens=max_new_tokens, steps=steps, temp_early=0.2, temp_late=0.2)
    if method == "dlm_t08":
        return SamplerConfig(method=method, k=k, max_new_tokens=max_new_tokens, steps=steps, temp_early=0.8, temp_late=0.8)
    if method == "taps":
        return SamplerConfig(method=method, k=k, max_new_tokens=max_new_tokens, steps=steps, temp_early=1.0, temp_late=0.2, phase_split=0.4)
    if method == "poe_static":
        return SamplerConfig(
            method=method,
            k=k,
            max_new_tokens=max_new_tokens,
            steps=steps,
            temp_early=0.6,
            temp_late=0.6,
            phase_split=0.0,
            ar_weight=0.5,
            remask_ratio=0.0,
            remask_interval=0,
            lock_phase1_anchors=False,
            final_polish_steps=0,
        )
    if method == "ar_guided_dlm":
        return SamplerConfig(
            method=method,
            k=k,
            max_new_tokens=max_new_tokens,
            steps=steps,
            temp_early=0.95,
            temp_late=0.65,
            phase_split=0.45,
            ar_weight=0.5,
            remask_ratio=0.10,
            remask_interval=4,
            lock_phase1_anchors=True,
            final_polish_steps=4,
            repair_temp=0.25,
            surprisal_threshold=4.0,
        )
    raise ValueError(f"Unknown method: {method!r}. Valid options: {ALL_METHODS}")


def _load_existing_jsonl(path: Path) -> Dict[str, Dict[str, Any]]:
    records: Dict[str, Dict[str, Any]] = {}
    if not path.exists():
        return records
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            records[rec["id"]] = rec
    return records


def _needs_ar_model(methods: Sequence[str]) -> bool:
    return any(
        m.startswith("ar") or m in ("poe_static", "ar_guided_dlm")
        for m in methods
    )


def _needs_dlm_model(methods: Sequence[str]) -> bool:
    return any(
        m.startswith("dlm") or m in ("taps", "poe_static", "ar_guided_dlm")
        for m in methods
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Bet 1 falsification sweep across AR, DLM, TAPS, Static PoE, and AR-Guided DLM."
    )
    parser.add_argument("--task", choices=["countdown", "infill", "all"], default="all")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=144)
    parser.add_argument("--steps", type=int, default=112)
    parser.add_argument("--smoke-test", action="store_true", help="Run 3-prompt, k=4, 112-step sanity check.")
    parser.add_argument("--mock", action="store_true", help="Use CPU MockRunner instead of loading GPU models.")
    parser.add_argument("--dlm-model", default="Dream-org/Dream-v0-Instruct-7B")
    parser.add_argument("--ar-model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="results/falsification")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-embedder", action="store_true", help="Use pure-Python TF-IDF instead of SentenceTransformer.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)

    if args.smoke_test:
        args.num_prompts = 3
        args.k = 4
        args.steps = 112
        args.max_new_tokens = 144
        if args.methods is None:
            methods = list(SMOKE_METHODS)
        else:
            methods = list(args.methods)
    else:
        methods = list(args.methods) if args.methods is not None else list(ALL_METHODS)

    # Support comma-separated method lists too
    expanded_methods: List[str] = []
    for m in methods:
        expanded_methods.extend(part.strip() for part in m.split(",") if part.strip())
    methods = expanded_methods

    tasks_to_run = ["countdown", "infill"] if args.task == "all" else [args.task]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = {
        t: load_task_dataset(t, n=args.num_prompts, seed=args.seed)
        for t in tasks_to_run
    }

    # Check if any prompt still needs generation before loading heavy models
    pending_methods: List[str] = []
    for t in tasks_to_run:
        for m in methods:
            jsonl_path = out_dir / f"{t}_{m}.jsonl"
            existing = {} if args.no_resume else _load_existing_jsonl(jsonl_path)
            if len(existing) < len(datasets[t]):
                pending_methods.append(m)

    mock_runner = MockRunner(seed=args.seed) if args.mock else None
    ar_wrapper: Optional[QwenARWrapper] = None
    dlm_wrapper: Optional[DreamDLMWrapper] = None

    if not args.mock and pending_methods:
        if _needs_ar_model(pending_methods):
            print(f"[load] Loading AR model: {args.ar_model} on {args.device}")
            ar_wrapper = QwenARWrapper(model_name=args.ar_model, device=args.device)
        if _needs_dlm_model(pending_methods):
            print(f"[load] Loading DLM model: {args.dlm_model} on {args.device}")
            dlm_wrapper = DreamDLMWrapper(model_name=args.dlm_model, device=args.device)

    embed_fn = compute_tfidf_embeddings
    if not args.mock and not args.no_embedder:
        embedder = SentenceEmbedder(device="cpu")
        embed_fn = embedder.encode

    summary: Dict[str, Any] = {
        "config": {
            "tasks": tasks_to_run,
            "methods": methods,
            "num_prompts": args.num_prompts,
            "k": args.k,
            "max_new_tokens": args.max_new_tokens,
            "steps": args.steps,
            "mock": args.mock,
            "dlm_model": args.dlm_model,
            "ar_model": args.ar_model,
            "seed": args.seed,
        },
        "results": {},
    }

    for task_name in tasks_to_run:
        dataset = datasets[task_name]
        summary["results"][task_name] = {}

        for method in methods:
            cfg = build_sampler_config(
                method=method,
                k=args.k,
                max_new_tokens=args.max_new_tokens,
                steps=args.steps,
            )
            jsonl_path = out_dir / f"{task_name}_{method}.jsonl"
            if args.no_resume and jsonl_path.exists():
                jsonl_path.unlink()

            existing = _load_existing_jsonl(jsonl_path)
            records_ordered: List[Dict[str, Any]] = []

            mode = "a" if existing else "w"
            t0 = time.time()
            with jsonl_path.open(mode, encoding="utf-8") as fh:
                for item in dataset:
                    item_id = item["id"]
                    if item_id in existing:
                        records_ordered.append(existing[item_id])
                        continue

                    if args.mock:
                        assert mock_runner is not None
                        raw_samples = mock_runner.generate(task_name, item, cfg)
                    elif method.startswith("ar_t"):
                        assert ar_wrapper is not None
                        ar_tokens = max(cfg.max_new_tokens, 256) if task_name == "countdown" else cfg.max_new_tokens
                        raw_samples = sample_ar(
                            ar_wrapper=ar_wrapper,
                            prompt=item["prompt"],
                            k=cfg.k,
                            max_new_tokens=ar_tokens,
                            temperature=cfg.temperature,
                            top_p=cfg.top_p,
                        )
                    elif method.startswith("dlm_") or method == "taps":
                        assert dlm_wrapper is not None
                        raw_samples = sample_dlm(
                            dlm_wrapper=dlm_wrapper,
                            prompt=item["prompt"],
                            k=cfg.k,
                            max_new_tokens=cfg.max_new_tokens,
                            steps=cfg.steps,
                            temp_early=cfg.temp_early,
                            temp_late=cfg.temp_late,
                            phase_split=cfg.phase_split,
                            top_p=cfg.top_p,
                            alg=cfg.alg,
                            ar_wrapper=ar_wrapper,
                        )
                    elif method in ("poe_static", "ar_guided_dlm"):
                        assert dlm_wrapper is not None and ar_wrapper is not None
                        raw_samples = sample_ar_guided_dlm(
                            dlm_wrapper=dlm_wrapper,
                            ar_wrapper=ar_wrapper,
                            prompt=item["prompt"],
                            k=cfg.k,
                            max_new_tokens=cfg.max_new_tokens,
                            steps=cfg.steps,
                            temp_early=cfg.temp_early,
                            temp_late=cfg.temp_late,
                            phase_split=cfg.phase_split,
                            ar_weight=cfg.ar_weight,
                            remask_ratio=cfg.remask_ratio,
                            remask_interval=cfg.remask_interval,
                            lock_phase1_anchors=cfg.lock_phase1_anchors,
                            final_polish_steps=cfg.final_polish_steps,
                            top_p=cfg.top_p,
                            alg=cfg.alg,
                            surprisal_threshold=cfg.surprisal_threshold,
                            repair_temp=cfg.repair_temp,
                        )
                    else:
                        raise ValueError(f"Unhandled method: {method}")

                    completions: List[Dict[str, Any]] = []
                    for sample in raw_samples:
                        ver = verify_task_output(task_name, sample["text"], item)
                        completions.append({**sample, **ver})

                    rec = {
                        "id": item_id,
                        "task": task_name,
                        "method": method,
                        "sampler_config": asdict(cfg),
                        "completions": completions,
                    }
                    fh.write(json.dumps(rec) + "\n")
                    fh.flush()
                    records_ordered.append(rec)

            elapsed = time.time() - t0
            metrics = summarize_method_results(
                records_ordered, task_name=task_name, embed_fn=embed_fn
            )
            metrics["elapsed_sec"] = round(elapsed, 2)
            summary["results"][task_name][method] = metrics
            print(
                f"[{task_name}] {method:<14} | Pass@1={metrics['pass_at_1']:.3f} "
                f"| Pass@k={metrics['pass_at_k']:.3f} "
                f"| UniqValid@k={metrics['unique_valid_at_k']:.2f} "
                f"| VendiValid={metrics['vendi_valid']:.2f} "
                f"| ({elapsed:.1f}s)"
            )

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nSaved summary to {summary_path}")
    for task_name in tasks_to_run:
        print(f"\n### {task_name.upper()} Results")
        print(format_markdown_table(summary["results"][task_name]))

    return summary


if __name__ == "__main__":
    main()
