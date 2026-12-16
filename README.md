# Cross-Paradigm Autoregressive + Diffusion Coupling Research Archive

Empirical investigation of how and when a linear, results-focused autoregressive (AR) model can guide an exploratory diffusion model—spanning discrete masked diffusion (`Dream-7B` + `Qwen2.5-7B`) and continuous latent diffusion (`SDXL` + `Qwen2.5-VL-7B`).

See **[ARTICLE.md](ARTICLE.md)** for a candid narrative overview and research direction, **[PAPER_DRAFT.md](PAPER_DRAFT.md)** for the full technical write-up, tables, figures, and quantitative results, or **[EXPLAINER.md](EXPLAINER.md)** for a companion overview tailored to technical non-ML readers.

## Repository Structure

- [`bet1_ar_guided_dlm/`](bet1_ar_guided_dlm/) — Early negative result: AR-surprisal token remasking on `Dream-7B` (`countdown` and `infill`).
- [`bet2_visual_director_dreamer/`](bet2_visual_director_dreamer/) — Early negative result: late-trajectory localized rewinding on `SDXL` driven by `Qwen2.5-VL-7B`.
- [`legibility_plasticity/`](legibility_plasticity/) — **Experiment A & B:** Cross-modal Legibility–Plasticity phase diagrams (`SDXL` vs. `Dream-7B`), 4-step Telescoping recovery, and pre-bifurcation routed steering (`t_int = 0.85`).
- [`tandem_ar_dlm/`](tandem_ar_dlm/) — **Experiments 1–3 (completed):** Layerwise alignment (`raw_cka` norm-spike masking vs. `unit_cka`), deep zero-rotation causal key-swap (`L22` peak = `31.58%`), and causal-frontier Product-of-Experts (`tandem_frontier_poe`: `0.6875 Pass@1`, `0.8000 Pass@k`, `2.16×` valid diversity over best standalone baseline). Next-phase scripts (`exp_latent_transfer.py` for cross-paradigm / cross-tokenizer contrastive & steering transfer, plus `stats_utils.py`, `exp4_code_fim.py`, `exp5_llada_generalization.py`, `exp6_ablations_and_bon.py`, `plot_levelup.py`) are scaffolded and unit-tested locally with `--mock` (pending GPU runs).

## Headline Results

- **Cross-Modal Phase Paradox:** `SDXL` locks global spatial structure by `t ≈ 0.90` (`0.9965` CLIP similarity) and surface attributes by `t ≈ 0.80`, whereas `Dream-7B` stays topologically plastic down to `t_topo = 0.40` while 1-step drafts remain `0.000` legible everywhere.
- **Deep Coordinate Basis Survival:** At Layer 22, zero-rotation (`identity`) vector injection from `Qwen2.5-7B` into `Dream-7B` flips `31.58%` of factual answers with `100%` coherence (`0.0%` random orthogonal control).
- **Tandem Beats Both Standalone Models (Exp 3B, `n=40, k=4`):**
  - `qwen_ar_t02`: `0.4313` `Pass@1`, `0.4750` `Pass@k` (drops backward anchors)
  - `dream_dlm`: `0.5000` `Pass@1`, `0.5250` `Pass@k` (fails multi-hop factual retrieval)
  - `tandem_lpeak_identity` (`L22`): `0.5375` `Pass@1`, `0.5750` `Pass@k`
  - `tandem_frontier_poe`: **`0.6875` `Pass@1`, `0.8000` `Pass@k`, `0.8960` `Vendi(Valid)`**

## Running Local CPU Unit Tests

All experiment suites run deterministically on CPU with `--mock` simulation and zero external GPU dependencies:

```bash
python3 -m unittest discover -s legibility_plasticity/tests -v
python3 -m unittest discover -s tandem_ar_dlm/tests -v
```
