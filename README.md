# Cross-Paradigm Autoregressive + Diffusion Coupling Research Archive

Empirical investigation of how and when a linear, results-focused autoregressive (AR) model can guide an exploratory diffusion model—spanning discrete masked diffusion (`Dream-7B` + `Qwen2.5-7B`) and continuous latent diffusion (`SDXL` + `Qwen2.5-VL-7B`).

See **[ARTICLE.md](ARTICLE.md)** for a candid narrative overview and research direction, **[PAPER_DRAFT.md](PAPER_DRAFT.md)** for the full technical write-up, tables, figures, and quantitative results, or **[EXPLAINER.md](EXPLAINER.md)** for a companion overview tailored to technical non-ML readers.

## Repository Structure

- [`bet1_ar_guided_dlm/`](bet1_ar_guided_dlm/) — Early negative result: AR-surprisal token remasking on `Dream-7B` (`countdown` and `infill`).
- [`bet2_visual_director_dreamer/`](bet2_visual_director_dreamer/) — Early negative result: late-trajectory localized rewinding on `SDXL` driven by `Qwen2.5-VL-7B`.
- [`legibility_plasticity/`](legibility_plasticity/) — **Experiment A & B:** Cross-modal Legibility–Plasticity phase diagrams (`SDXL` vs. `Dream-7B`), 4-step Telescoping recovery, and pre-bifurcation routed steering (`t_int = 0.85`).
- [`tandem_ar_dlm/`](tandem_ar_dlm/) — **Experiments 1–3, 7, 8 & Option 2 (completed):** Layerwise alignment (`raw_cka` norm-spike masking vs. `unit_cka`), deep zero-rotation causal key-swap (`L22` peak = `31.58%`), causal-frontier Product-of-Experts (`tandem_frontier_poe`: `0.6875 Pass@1`, `0.8000 Pass@k`, `2.16×` valid diversity over best standalone baseline), **Option 2** cross-family/cross-tokenizer latent transfer (`exp_latent_transfer.py`: confirming `25.0%` `L23` flips + `+9.0`-word steering on warm-started `Dream-7B` vs. `0.0–2.5%` on from-scratch `LLaDA-8B`), **Experiment 7** parameter-matched `7B+7B` vs. `14B AR + CoT + BoN-16` (`exp7_param_matched_frontier.py`), and **Experiment 8** 45-task unmemorizable 3-suite evaluation & 8-arm brainstormer showdown harness (`exp8_tasks.py`, `exp8_brainstormer_showdown.py`). Archived `exp4`/`exp5`/`exp6` scripts are also locally tested with `--mock`.

## Headline Results

- **Cross-Modal Phase Paradox:** `SDXL` locks global spatial structure by `t ≈ 0.90` (`0.9965` CLIP similarity) and surface attributes by `t ≈ 0.80`, whereas `Dream-7B` stays topologically plastic down to `t_topo = 0.40` while 1-step drafts remain `0.000` legible everywhere.
- **Deep Coordinate Basis Survival:** At Layer 22, zero-rotation (`identity`) vector injection from `Qwen2.5-7B` into `Dream-7B` flips `31.58%` of factual answers with `100%` coherence (`0.0%` random orthogonal control).
- **Tandem Beats Both Standalone Models (Exp 3B, `n=40, k=4`):**
  - `qwen_ar_t02`: `0.4313` `Pass@1`, `0.4750` `Pass@k` (drops backward anchors)
  - `dream_dlm`: `0.5000` `Pass@1`, `0.5250` `Pass@k` (fails multi-hop factual retrieval)
  - `tandem_lpeak_identity` (`L22`): `0.5375` `Pass@1`, `0.5750` `Pass@k`
  - `tandem_frontier_poe`: **`0.6875` `Pass@1`, `0.8000` `Pass@k`, `0.8960` `Vendi(Valid)`**

- **Warm-Start Boundary on Latent Transfer (Option 2, `n=40`, 5-fold CV):** Zero-rotation `identity` at `L23` reaches `25.0%` factual flips (`p=0.002`) and `+9.0`-word 1-shot conciseness steering (`p=0.000`) on `Qwen → Dream`, while all fitted rotations/ridges fail (`0–5%`) and from-scratch `LLaDA-8B` stays at `0.0%` (`Llama-3 → LLaDA`) and `2.5%` (`Qwen → LLaDA`).
- **Parameter-Matched `7B+7B` vs. `14B` AR Flagship (Exp 7, `n=40, k=8`):**
  - Overall `Pass@8`: `qwen7b_ar_cot` (`0.9000`) and `qwen14b_ar_cot` (`0.8500`) beat `tandem_diff_explore_ar_exec` (`0.7250`; `p=0.302`) and dominate on 7-slot scheduling (`0.90` vs. `0.50`, `p=0.021`).
  - On constrained Python algorithms (`n=20`), `tandem_diff_explore_ar_exec` matches top `Pass@8` (`0.95` vs. `0.80` `14B CoT`, `0.70` `14B BoN-16`) while lifting **`Unique Valid Strategies @ 8` to `4.80`** (`p=0.000` vs. `14B CoT` `2.30`, `p=0.001` vs. `7B CoT` `2.90`).
  - *Post-hoc audit & Exp 8 unmemorizable GPU pilot:* Auditing raw Exp 7 records showed `14B CoT` hit near the `256`-token cap on `11/20` coding tasks (`mean_nfe = 240.5` vs. `176.5` for `7B CoT`). On the 45-task unmemorizable Suite A/B/C benchmark (`exp8_tasks.py`), a 6-task (`192`-sample) live GPU pilot confirmed anti-memorization proxy-vs-true separation (`4/4` public vs. `0/4` hidden on custom config parsing) and showed that current open 7B–8B text DLMs (`Dream-7B`, `LLaDA-8B`) generate choppier strategy sketches than AR peers, anchoring `Qwen-7B` downward (`1/4` vs. `4/4` standalone `Qwen-7B` on bin packing).

## Final Verdict

1. **Mechanistic transfer boundary:** Closed-form linear activation transfer (`L22–L23` identity injection) is strictly a warm-start basis-survival phenomenon (`Dream-7B ← Qwen2.5-7B`) and does not generalize across independently trained models (`LLaDA-8B`).
2. **Practical capability boundary:** Training-free coupling of current open 7B–8B text diffusion models with stronger AR models works on bidirectional infilling and increases AST diversity on short constrained exercises, but **does not beat parameter-matched AR overall** because the weaker reasoning prior of current open text DLMs anchors the AR executor downward on harder logic and unmemorizable synthesis tasks.

## Running Local CPU Unit Tests

All experiment suites run deterministically on CPU with `--mock` simulation and zero external GPU dependencies:

```bash
python3 -m unittest discover -s legibility_plasticity/tests -v
python3 -m unittest discover -s tandem_ar_dlm/tests -v
```
