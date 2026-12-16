"""CLI runner for Bet 2 (Minimal-Intervention Localized Director) falsification sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence

from diffusion_runner import MockDreamer, SDXLDreamer
from director import MockDirector, QwenVLDirector
from metrics import summarize_bet2_results
from plot_bet2 import format_markdown_table
from tasks import generate_compositional_dataset
from verifier import MockVerifier, OWLv2CLIPVerifier


ALL_METHODS = [
    "sdxl_cfg5",
    "sdxl_cfg9",
    "best_of_n",
    "ppad_global",
    "localized_director",
]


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


def _save_comparison_grids(
    out_dir: Path,
    dataset: Sequence[Dict[str, Any]],
    methods: Sequence[str],
    max_prompts: int = 5,
) -> List[Path]:
    """Save side-by-side comparison grids for the first `max_prompts` prompts when PIL is present."""
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except ImportError:
        return []

    grids_dir = out_dir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    thumb = 384

    for item in dataset[:max_prompts]:
        item_id = item["id"]
        cols = []
        for m in methods:
            img_dir = out_dir / "images" / m
            matches = sorted(img_dir.glob(f"{item_id}_s*.png"))
            if not matches:
                continue
            im = Image.open(matches[0]).convert("RGB").resize((thumb, thumb))
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, thumb, 22], fill=(0, 0, 0))
            draw.text((6, 4), m, fill=(255, 255, 255))
            cols.append(im)
        if len(cols) < 2:
            continue
        canvas = Image.new("RGB", (thumb * len(cols), thumb), (24, 24, 24))
        for idx, col in enumerate(cols):
            canvas.paste(col, (idx * thumb, 0))
        grid_path = grids_dir / f"{item_id}_grid.png"
        canvas.save(grid_path)
        saved.append(grid_path)
    return saved


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Bet 2 falsification sweep (Localized VLM Director vs SDXL / Best-of-N / Global PPAD)."
    )
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--num-prompts", type=int, default=30)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--smoke-test", action="store_true", help="Run tiny 3-prompt, k=2, 20-step sanity check.")
    parser.add_argument("--mock", action="store_true", help="Use CPU MockDreamer/MockDirector/MockVerifier.")
    parser.add_argument("--sdxl-model", default="stabilityai/stable-diffusion-xl-base-1.0")
    parser.add_argument("--director-model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", default="results/falsification")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-save-grids", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    args = parse_args(argv)

    if args.smoke_test:
        args.num_prompts = 3
        args.k = 2
        args.steps = 20

    raw_methods = list(args.methods) if args.methods is not None else list(ALL_METHODS)
    methods: List[str] = []
    for m in raw_methods:
        methods.extend(part.strip() for part in m.split(",") if part.strip())

    # Ensure sdxl_cfg5 runs first if requested, so base images exist for preservation scoring
    if "sdxl_cfg5" in methods and methods[0] != "sdxl_cfg5":
        methods = ["sdxl_cfg5"] + [m for m in methods if m != "sdxl_cfg5"]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset = generate_compositional_dataset(n=args.num_prompts, seed=args.seed)

    # Check whether any work remains before loading GPU models
    need_gpu = False
    for m in methods:
        existing = {} if args.no_resume else _load_existing_jsonl(out_dir / f"{m}.jsonl")
        if len(existing) < len(dataset):
            need_gpu = True
            break

    if args.mock:
        dreamer: Any = MockDreamer()
        director: Any = MockDirector(seed=args.seed)
        verifier: Any = MockVerifier(seed=args.seed)
    elif need_gpu:
        print(f"[load] Loading SDXL ({args.sdxl_model}), Qwen2.5-VL ({args.director_model}), OWLv2+CLIP on {args.device}")
        dreamer = SDXLDreamer(model_name=args.sdxl_model, device=args.device, resolution=args.resolution)
        director = QwenVLDirector(model_name=args.director_model, device=args.device)
        verifier = OWLv2CLIPVerifier(device=args.device)
    else:
        dreamer = director = verifier = None

    # Cache base sdxl_cfg5 images per (item_id, seed) for out-of-box preservation measurement
    base_images: Dict[str, Dict[int, Any]] = {}
    if not args.mock:
        try:
            from PIL import Image  # type: ignore

            cfg5_dir = out_dir / "images" / "sdxl_cfg5"
            if cfg5_dir.exists():
                for item in dataset:
                    iid = item["id"]
                    base_images[iid] = {}
                    for p in sorted(cfg5_dir.glob(f"{iid}_s*.png")):
                        seed_str = p.stem.split("_s")[-1]
                        if seed_str.isdigit():
                            base_images[iid][int(seed_str)] = Image.open(p).convert("RGB")
        except ImportError:
            pass

    summary: Dict[str, Any] = {
        "config": {
            "methods": methods,
            "num_prompts": args.num_prompts,
            "k": args.k,
            "steps": args.steps,
            "resolution": args.resolution,
            "mock": args.mock,
            "sdxl_model": args.sdxl_model,
            "director_model": args.director_model,
            "seed": args.seed,
        },
        "results": {},
    }

    for method in methods:
        jsonl_path = out_dir / f"{method}.jsonl"
        if args.no_resume and jsonl_path.exists():
            jsonl_path.unlink()

        img_dir = out_dir / "images" / method
        if not args.mock:
            img_dir.mkdir(parents=True, exist_ok=True)

        existing = _load_existing_jsonl(jsonl_path)
        records_ordered: List[Dict[str, Any]] = []
        mode = "a" if existing else "w"
        t0 = time.time()

        with jsonl_path.open(mode, encoding="utf-8") as fh:
            for item_idx, item in enumerate(dataset):
                item_id = item["id"]
                if item_id in existing:
                    records_ordered.append(existing[item_id])
                    continue

                base_seed = args.seed * 1000 + item_idx * 100
                seeds = [base_seed + j for j in range(args.k)]

                if method == "sdxl_cfg5":
                    raw_outs = [
                        dreamer.run_sdxl(item["prompt"], seed=s, guidance_scale=5.0, steps=args.steps)
                        for s in seeds
                    ]
                elif method == "sdxl_cfg9":
                    raw_outs = [
                        dreamer.run_sdxl(item["prompt"], seed=s, guidance_scale=9.0, steps=args.steps)
                        for s in seeds
                    ]
                elif method == "best_of_n":
                    seeds_2k = [base_seed + j for j in range(2 * args.k)]
                    raw_outs = dreamer.run_best_of_n(
                        item["prompt"],
                        item=item,
                        seeds_2k=seeds_2k,
                        director=director,
                        k=args.k,
                        guidance_scale=5.0,
                        steps=args.steps,
                    )
                elif method == "ppad_global":
                    raw_outs = [
                        dreamer.run_ppad_global(
                            item["prompt"],
                            item=item,
                            seed=s,
                            director=director,
                            guidance_scale=5.0,
                            steps=args.steps,
                        )
                        for s in seeds
                    ]
                elif method == "localized_director":
                    raw_outs = [
                        dreamer.run_localized_director(
                            item["prompt"],
                            item=item,
                            seed=s,
                            director=director,
                            guidance_scale=5.0,
                            steps=args.steps,
                        )
                        for s in seeds
                    ]
                else:
                    raise ValueError(f"Unknown method: {method!r}. Expected one of {ALL_METHODS}")

                samples_out: List[Dict[str, Any]] = []
                for out in raw_outs:
                    s_val = int(out["seed"])
                    img = out["image"]
                    if not args.mock:
                        img.save(img_dir / f"{item_id}_s{s_val}.png")
                    if method == "sdxl_cfg5":
                        base_images.setdefault(item_id, {})[s_val] = img

                    ver = verifier.verify_image(img, item)
                    base_ref = base_images.get(item_id, {}).get(s_val)
                    if method == "sdxl_cfg5":
                        preservation = 1.0
                    elif base_ref is not None:
                        pres_box = None if method == "ppad_global" else out.get("bbox")
                        preservation = verifier.compute_out_of_box_preservation(
                            base_ref, img, pres_box
                        )
                    else:
                        preservation = None

                    samples_out.append(
                        {
                            "seed": s_val,
                            "intervened": bool(out.get("intervened", False)),
                            "violation": out.get("violation", ""),
                            "fix_prompt": out.get("fix_prompt", ""),
                            "bbox": out.get("bbox"),
                            "valid": bool(ver["valid"]),
                            "predicate_score": ver["predicate_score"],
                            "checks": ver.get("checks", {}),
                            "preservation": preservation,
                            "embedding": ver["embedding"],
                        }
                    )

                rec = {
                    "id": item_id,
                    "family": item["family"],
                    "method": method,
                    "samples": samples_out,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                records_ordered.append(rec)

        elapsed = time.time() - t0
        metrics = summarize_bet2_results(records_ordered)
        metrics["elapsed_sec"] = round(elapsed, 2)
        summary["results"][method] = metrics
        print(
            f"[bet2] {method:<18} | Pass@1={metrics['pass_at_1']:.3f} "
            f"| Pass@k={metrics['pass_at_k']:.3f} "
            f"| VendiValid={metrics['vendi_valid']:.2f} "
            f"| Pres={metrics['mean_preservation']:.3f} "
            f"| Interv={metrics['intervention_rate']:.2f} ({elapsed:.1f}s)"
        )

    if not args.mock and not args.no_save_grids:
        grids = _save_comparison_grids(out_dir, dataset, methods, max_prompts=5)
        if grids:
            print(f"Saved {len(grids)} comparison grids to {out_dir / 'grids'}")

    summary_path = out_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"\nSaved summary to {summary_path}")
    print("\n### BET 2 Results")
    print(format_markdown_table(summary["results"]))
    return summary


if __name__ == "__main__":
    main()
