# Bet 1: AR-Guided Diffusion Language Models — 1-Day Falsification Suite

This directory implements the Go/No-Go falsification experiment for **Bet 1** (see [PLAN.md](PLAN.md)): testing whether **phase-scheduled autoregressive (AR) causal guidance + surprisal remasking** over a **Diffusion Language Model (DLM)** strictly pushes out the **Validity × Abundance Pareto frontier** compared to Pure AR, Pure DLM, TAPS, and Static PoE.

## Models Used (Zero-Friction Shared Tokenizer)
- **DLM (`Dream-org/Dream-v0-Instruct-7B`):** Warm-started from Qwen2.5, shares the Qwen2.5 tokenizer, and uses Dream's shifted-logit prediction convention (`logits[:, i]` predicts token `i` after shifting `raw_logits` right by 1).
- **AR (`Qwen/Qwen2.5-7B-Instruct`):** Frozen causal critic & logit stabilizer (~15 GB bf16 each, ~30 GB combined VRAM).

## Cloud GPU Recommendation & Cost Estimate (Out of ~$200 Budget)

| Cloud GPU Option | VRAM | Typical Hourly Rate | Est. Full Sweep Cost (50 prompts × 2 tasks × 8 methods, k=8) |
| :--- | :--- | :--- | :--- |
| **1× L40S** *(Best value)* | 48 GB | ~$0.75–$1.00 / hr | **~$3–$5** |
| **1× A100** | 80 GB | ~$1.30–$1.90 / hr | **~$4–$6** |
| **1× H100 PCIe/SXM** | 80 GB | ~$2.00–$3.00 / hr | **~$4–$6** |

> **Tip:** Both models fit comfortably together in bf16 on a single **48 GB L40S** or **80 GB A100/H100**. Results are flushed per prompt to `<output_dir>/<task>_<method>.jsonl` with automatic resume, so spot/preemptible GPUs work safely.

---

## Step-by-Step Commands

### 1. Local CPU Verification (No GPU / No `torch` Required)
```bash
python3 -m unittest discover -s tests -v
python3 run_falsification.py --mock --smoke-test --output-dir /tmp/bet1_mock_smoke
python3 plot_pareto.py --output-dir /tmp/bet1_mock_smoke
```

### 2. Cloud GPU Setup
```bash
pip install -r requirements.txt
```

### 3. Tiny Cloud Smoke Test (~2–3 mins, ~$0.15)
Verify model downloads, Dream logit-shift alignment, and end-to-end GPU execution on 3 prompts × `k=2` × `16` steps before running the full sweep:
```bash
python3 run_falsification.py --smoke-test --output-dir results/smoke
```

### 4. Full Falsification Sweep (~$3–$6)
Runs all 8 methods (`ar_t02`, `ar_t06`, `ar_t10`, `dlm_t02`, `dlm_t08`, `taps`, `poe_static`, `ar_guided_dlm`) across 50 `countdown` and 50 `infill` prompts (`k=8`, `64` diffusion steps):
```bash
python3 run_falsification.py --num-prompts 50 --k 8 --steps 64 --output-dir results/falsification
```

### 5. Print Tables & Plot Pareto Frontiers
```bash
python3 plot_pareto.py --output-dir results/falsification
```
Outputs `pareto_countdown.png` (`Pass@1` vs `Unique-Valid@k`) and `pareto_infill.png` (`Pass@1` vs `Vendi-Valid`).

---

## Go / No-Go Decision Rule
- **Pass (Proceed to full paper + LLaDA-8B / Llama-3.1-8B cross-tokenizer extension):** `ar_guided_dlm` sits strictly above/right of both Pure AR and Pure DLM Pareto curves (and beats `taps` and `poe_static`) on `Pass@1 × UniqueValid@k` or `Pass@1 × Vendi(Valid)`.
- **Kill / Pivot:** If `ar_guided_dlm` simply slides along Pure AR's temperature curve, inspect `mean_ar_surprisal` and `mean_remask_frac` in `summary.json`, tune `phase_split` / `lock_phase1_anchors`, or pivot to Mechanism B (Procrustes latent bridge).
