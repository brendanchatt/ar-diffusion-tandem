# Bet 2: Minimal-Intervention Localized Director for Visual Diffusion

This directory implements the 1-day falsification suite for **Bet 2** (see [FUTURE_PLAN.md](FUTURE_PLAN.md)): testing whether a frozen AR VLM Director (**`Qwen/Qwen2.5-VL-7B-Instruct`**) inspecting mid-trajectory Tweedie previews of **`SDXL`** (`stabilityai/stable-diffusion-xl-base-1.0`, DDIM) can rescue compositional errors **locally inside a feathered Gaussian latent mask**—pushing out the **Compositional Validity × Imaginative Abundance (Vendi)** frontier while preserving the unguided seed's surrounding visual world.

## Why This Avoids Bet 1's Failure Mode
- **Genuine capability asymmetry:** `SDXL` has rich continuous visual abundance but fails on multi-object spatial binding and exact counts; `Qwen2.5-VL-7B` has strong logical/spatial grounding.
- **Zero-circularity evaluation:** Evaluated by an **independent detector (`google/owlv2-base-patch16-ensemble`) + `CLIP` (`openai/clip-vit-base-patch32`)** rather than letting the Director judge itself.
- **Seed-world preservation metric:** Out-of-box `CLIP` similarity vs. the unguided `sdxl_cfg5` seed directly distinguishes localized minimal edits from global prompt rewriting (`ppad_global`) or high `CFG`.

## Models & Cloud GPU Requirements
- **Combined VRAM:** ~25 GB (`SDXL` fp16/fp32-VAE + `Qwen2.5-VL-7B` bf16 + `OWLv2` + `CLIP`; all ungated).
- **Recommended GPU:** **1× L40S (48 GB)**, **1× RTX A6000 (48 GB)**, or **1× A100 (80 GB)**.
- **Estimated cost for full falsification sweep** (30 prompts × `k=4` × 5 methods ≈ 600 images at `1024×1024`, `30` DDIM steps): **~25–35 minutes (~$1–$2)**.

---

## Step-by-Step Commands

### 1. Local CPU Verification (No GPU Required)
```bash
python3 -m unittest discover -s tests -v
python3 run_bet2.py --mock --smoke-test --output-dir /tmp/bet2_mock_smoke
python3 plot_bet2.py --output-dir /tmp/bet2_mock_smoke
```

### 2. Cloud GPU Setup
```bash
pip install -r requirements.txt
```

### 3. Tiny Cloud Smoke Test (~2–3 mins)
Verify model downloads, fp32-VAE decoding (no black NaN images), Tweedie previews, and OWLv2+CLIP evaluation on 3 prompts × `k=2` × `20` steps:
```bash
python3 run_bet2.py --smoke-test --output-dir results/smoke
```

### 4. Full Falsification Sweep (~$1–$2) & Plot
Runs all 5 methods (`sdxl_cfg5`, `sdxl_cfg9`, `best_of_n`, `ppad_global`, `localized_director`) on 30 compositional prompts (`k=4`, `30` steps) and saves side-by-side comparison grids + `pareto_bet2.png`:
```bash
python3 run_bet2.py --num-prompts 30 --k 4 --steps 30 --output-dir results/falsification
python3 plot_bet2.py --output-dir results/falsification
```
