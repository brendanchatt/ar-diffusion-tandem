# When Can an Autoregressive Model Steer a Diffusion Model? Legibility–Plasticity Phase Transitions, Cross-Paradigm Basis Survival, and Causal-Frontier Coupling

## Abstract

Pairing an autoregressive (AR) language model's linear, constraint-focused computation with a diffusion model's exploratory diversity is an appealing inference-time design, yet naive mid-trajectory interventions routinely fail. Across a progressive series of empirical falsifications and controlled mechanistic experiments spanning discrete text diffusion (`Dream-7B` + `Qwen2.5-7B-Instruct`) and continuous image diffusion (`SDXL` + `Qwen2.5-VL-7B-Instruct`), we isolate *why* naive coupling breaks down and demonstrate a training-free mechanism that beats both standalone models.

1. **The Cross-Modal Legibility–Plasticity Paradox (`legibility_plasticity/`):** Measuring AR draft legibility alongside counterfactual plasticity across noise fractions `t ∈ [0.95, 0.20]` reveals opposite bottlenecks across modalities. In continuous `SDXL`, global layout locks almost immediately (topological CLIP cosine similarity reaches `0.9965` already at `t = 0.90`, and studio color-swap plasticity drops `1.000 → 0.500 → 0.125` across `t = 0.95 → 0.90 → 0.80`), while 1-step Tweedie legibility has `kappa = 0.000` until `t <= 0.30`; a 4-step DDIM Telescope restores compositional legibility to `1.000` (`kappa = 1.000`) at `t >= 0.80`, yet VLM-guided rewinding still hits SDXL's counting ceiling (`0/8`) and judge noise (`Best-of-6` `Pass@k = 0.4400` vs. `SDXL Base` `0.4800`). In discrete `Dream-7B`, by contrast, parallel 1-step argmax legibility remains `0.000` at *every* noise level `t ∈ [0.95, 0.20]`, while topological narrative plasticity stays high through `t = 0.60` (`0.750`) before collapsing at `t_topo = 0.40` (`0.417 → 0.000`) and surface plasticity holds until `t_surf = 0.20` (`0.667 → 0.167`).
2. **Norm-Spike Masking & Zero-Rotation Basis Survival (`tandem_ar_dlm/` Exp 1 & 3A):** `Dream-7B` develops residual-stream magnitude spikes up to `3,600` (vs. `56.5–141.0` in `Qwen2.5-7B`), driving raw centered linear CKA down to `0.050–0.096` from Layer 4 onward even though unit-sphere CKA remains `0.79–0.97` (`Unit-Sphere Procrustes cos = 0.92–0.98` clean, `0.76–0.92` under 40% masking). On causal factual key-swap probes (`n = 20`), deep zero-rotation (`identity`, `R = I`) norm-preserving residual injection peaks sharply at **Layer 22 (`31.58%` conditional flip rate, 6/19 pairs, `100%` coherence)** and Layer 23 (`26.32%`), whereas both `random_ortho` controls and generic corpus-fitted Procrustes rotations score `0.0%` flips—showing `Dream-7B` preserves `Qwen2.5-7B`'s native factual coordinate axes at its readout circuit.
3. **Causal-Frontier Tandem Synergy (`tandem_ar_dlm/` Exp 3B):** Guided directly by these two findings, coupling `Qwen2.5-7B` and `Dream-7B` strictly at the contiguous unmasked **causal frontier** on reasoning-anchored bridges (`n = 40`, `k = 4`) breaks the tradeoff. Standalone `Qwen2.5-7B` achieves strong reasoning (`0.8313–0.8375`) but drops verbatim backward anchors (`0.5938–0.6562`), yielding `Pass@1 = 0.4000–0.4313` (`Pass@k = 0.4750–0.5500`). Standalone `Dream-7B` holds anchors (`1.0000`) and length (`1.0000`) but fails multi-hop factual reasoning (`0.0500` factual `Pass@1`, `0.5000` overall `Pass@1`). Both true tandem mechanisms beat *every* standalone baseline: `L22` zero-rotation residual injection (`tandem_lpeak_identity`) lifts overall performance to `0.5375 Pass@1 / 0.5750 Pass@k`, and **`tandem_frontier_poe` achieves `0.6875 Pass@1`, `0.8000 Pass@k`, `0.8960 Vendi(Valid)`, and `0.7168 Valid × Diversity`** (`+18.8` pts `Pass@1`, `+25.0` pts `Pass@k`, and `2.16×` higher valid diversity over the strongest standalone baseline).

---

## 1. Motivation & Early Falsifications

A recurring intuition for hybrid decoding is to let an exploratory diffusion model propose diverse candidate trajectories while an autoregressive (AR) model enforces linear correctness mid-stream. We first stress-tested naive versions of this loop across text and vision (`n = 30` prompts per study, zero circularity in evaluators).

### 1.1 Bet 1: Token-Level AR-Surprisal Remasking in Discrete Diffusion
Directory: [`bet1_ar_guided_dlm/`](bet1_ar_guided_dlm/) | Summary: [`bet1_ar_guided_dlm/results/falsification/summary.json`](bet1_ar_guided_dlm/results/falsification/summary.json)

On `Dream-v0-Instruct-7B` (`steps = 112`, `k = 8`) paired with `Qwen2.5-7B-Instruct` on `countdown` (exact arithmetic expression search) and `infill` (constrained text infilling):

| Method | Countdown `Pass@1` | Countdown `Pass@k` | Countdown `Vendi(Valid)` | Infill `Pass@1` | Infill `Pass@k` | Infill `Vendi(Valid)` |
|---|---:|---:|---:|---:|---:|---:|
| `ar_t02` (`Qwen` AR, `T=0.2`) | **0.2000** | **0.5667** | **0.6960** | **0.8000** | 0.9333 | 1.1431 |
| `ar_t10` (`Qwen` AR, `T=1.0`) | 0.1333 | 0.5000 | 0.6265 | **0.8000** | **1.0000** | 1.4187 |
| `dlm_t08` (`Dream`, `T=0.8`) | 0.0000 | 0.1667 | 0.1667 | 0.5333 | 0.9000 | 1.1826 |
| `poe_static` | 0.0333 | 0.3000 | 0.3324 | 0.7000 | **1.0000** | **1.5607** |
| `ar_guided_dlm` (surprisal remask) | 0.0000 | 0.1333 | 0.1602 | 0.3667 | 0.7333 | 0.8835 |

Token-level AR-surprisal remasking (`mean_remask_frac = 0.1529` on countdown, `0.0906` on infill) actively *degraded* `Dream-7B` on both benchmarks: querying a left-to-right causal AR judge across partially masked spans produced spurious high-surprisal flags on valid math and punctuation, forcing destructive remasking loops. Notably, `poe_static` on `infill` hinted at `Vendi(Valid) = 1.5607`, motivating a closer look at *where* AR distributions are actually meaningful.

### 1.2 Bet 2: Post-Bifurcation Visual Rewinding on SDXL
Directory: [`bet2_visual_director_dreamer/`](bet2_visual_director_dreamer/) | Summary: [`bet2_visual_director_dreamer/results/falsification/summary.json`](bet2_visual_director_dreamer/results/falsification/summary.json)

On `SDXL Base` (`steps = 30`, `1024×1024`, `k = 4`) steered mid-trajectory by `Qwen2.5-VL-7B-Instruct` and judged independently by `OWLv2 + CLIP` (`n = 30` spatial-binding and counting prompts):

| Method | `Pass@1` | `Pass@k` | PredScore | `Vendi(Valid)` | Preservation | Intervention Rate |
|---|---:|---:|---:|---:|---:|---:|
| `sdxl_cfg5` | 0.1333 | 0.2333 | 0.5533 | 0.2621 | 1.0000 | 0.0000 |
| `sdxl_cfg9` | 0.1000 | 0.3000 | 0.5637 | 0.3300 | 0.9347 | 0.0000 |
| `best_of_n` (VLM-ranked) | **0.2333** | **0.3667** | **0.6225** | **0.4163** | 1.0000 | 0.0000 |
| `ppad_global` | 0.1333 | 0.2333 | 0.5467 | 0.2550 | 0.9619 | 0.6667 |
| `localized_director` | 0.1667 | 0.2333 | 0.5571 | 0.2561 | **0.9770** | 0.6667 |

Localized latent rewinding cleanly edited surface colors (`Pres = 0.9770`), yet failed to fix missing objects or spatial relations (`Pass@k = 0.2333`, tied with unsteered `sdxl_cfg5` and well behind `best_of_n` `0.3667`).

---

## 2. The Cross-Modal Legibility–Plasticity Paradox (`legibility_plasticity/`)

To diagnose both failures symmetrically, **Experiment A** sweeps remaining noise fraction `t ∈ {0.95, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20}` on both modalities, measuring:
- **AR Legibility(`t`)**: Accuracy (and Cohen's $\kappa$) of a frozen AR/VLM judge predicting final constraint satisfaction from either a **1-step draft** (Tweedie $\hat{x}_0$ in SDXL; parallel argmax in Dream-7B) or a **4-step Telescope** coarse rollout.
- **Surface vs. Topological Plasticity(`t`)**: Counterfactual branch success rate when switching from the base prompt at `z(t)` / `x(t)` to a surface-attribute edit (color/modifier swap) vs. a topological edit (object/entity order swap).

![Cross-Modal Legibility-Plasticity Phase Diagrams](legibility_plasticity/results/phase_diagram_cross_modal.png)

### 2.1 Discrete (`Dream-7B` + `Qwen2.5-7B-Instruct`, `n = 12`, `steps = 64`)
Source: [`legibility_plasticity/results/exp_a_discrete_summary.json`](legibility_plasticity/results/exp_a_discrete_summary.json)

| `t` | GT Valid | `1-Step` Legibility | `4-Step Telescope` | Surface Plasticity | Topo Plasticity |
|---:|---:|---:|---:|---:|---:|
| 0.95 | 1.000 | 0.000 | 0.000 | 1.000 | 0.833 |
| 0.90 | 1.000 | 0.000 | 0.000 | 1.000 | 0.833 |
| 0.80 | 1.000 | 0.000 | 0.000 | 1.000 | 0.833 |
| 0.70 | 1.000 | 0.000 | 0.000 | 1.000 | 0.833 |
| 0.60 | 1.000 | 0.000 | 0.000 | 1.000 | 0.750 |
| 0.50 | 1.000 | 0.000 | 0.083 | 0.917 | 0.500 |
| 0.40 | 1.000 | 0.000 | 0.083 | 0.917 | **0.417 (`t_topo`)** |
| 0.30 | 1.000 | 0.000 | **0.583** | 0.667 | 0.000 |
| 0.20 | 1.000 | 0.000 | **0.750** | **0.167 (`t_surf`)** | 0.000 |

### 2.2 Continuous (`SDXL` + `Qwen2.5-VL-7B`, Compositional `n = 12` & Clean Studio `n = 8`)
Sources: [`legibility_plasticity/results/exp_a_continuous_comp_summary.json`](legibility_plasticity/results/exp_a_continuous_comp_summary.json), [`legibility_plasticity/results/exp_a_continuous_summary.json`](legibility_plasticity/results/exp_a_continuous_summary.json)

| `t` | Comp `1-Step` (`kappa`) | Comp `4-Step Tele` (`kappa`) | Clean Surface Plast. | Clean Topo Plast. (`Base` = `0.125`) | Clean CLIP Pres (Surf / Topo) |
|---:|---:|---:|---:|---:|---:|
| 0.95 | 0.917 (`0.000`) | **1.000 (`1.000`)** | **1.000** | 0.750 | 0.9170 / 0.9752 |
| 0.90 | 0.917 (`0.000`) | **1.000 (`1.000`)** | **0.500** | 0.625 | 0.9580 / 0.9965 |
| 0.80 | 0.917 (`0.000`) | **1.000 (`1.000`)** | **0.125 (`t_surf`)** | 0.625 | 0.9853 / 0.9988 |
| 0.70 | 0.917 (`0.000`) | 0.833 (`0.429`) | 0.125 | 0.625 | 0.9933 / 0.9992 |
| 0.60 | 0.917 (`0.000`) | 0.917 (`0.625`) | 0.125 | 0.625 | 0.9943 / 0.9997 |
| 0.50 | 0.917 (`0.000`) | 0.917 (`0.625`) | 0.125 | 0.625 | 0.9980 / 0.9998 |
| 0.30 | 0.917 (`0.625`) | 0.833 (`-0.091`) | 0.125 | 0.625 | 0.9991 / 0.9999 |

Continuous diffusion locks global topology within the first ~3 DDIM steps (`0.9965` CLIP preservation by `t = 0.90`, `t_surf = 0.80`), while 4-step telescoping restores visual legibility as early as `t = 0.95`.

### 2.3 Experiment B: Pre-Bifurcation Telescoped Steering on SDXL (`n = 25`, `k = 4`, `t_int = 0.85`)
Source: [`legibility_plasticity/results/exp_b_summary.json`](legibility_plasticity/results/exp_b_summary.json)

![Experiment B Pareto Frontier](legibility_plasticity/results/exp_b_pareto.png)

| Arm | Mean NFE / Prompt | `Pass@1` (Mean) | `Pass@1` (VLM Top) | `Pass@k` | `Vendi(Valid)` | Spatial `Pass@k` (`n=17`) | Counting `Pass@k` (`n=8`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `sdxl_base` | 120.0 | **0.1700** | **0.3600** | **0.4800** | **0.5322** | **0.7059** | 0.0000 |
| `post_bifurcation_patch` (`t=0.60`) | 135.64 | 0.1600 | **0.3600** | 0.4400 | 0.4928 | 0.6471 | 0.0000 |
| `best_of_n_matched` (`N=6`) | 180.00 | **0.1700** | **0.3600** | 0.4400 | 0.4985 | 0.6471 | 0.0000 |
| `telescoped_routed_director` (`t=0.85`) | 177.92 | 0.1600 | 0.2800 | **0.4800** | 0.5159 | **0.7059** | 0.0000 |

Moving intervention pre-bifurcation (`t_int = 0.85`, with early basin rejection) beat both `post_bifurcation_patch` and compute-matched `best_of_n_matched` (`0.4800` vs. `0.4400` `Pass@k`), yet only tied `sdxl_base` (`0.4800` at `120.0` NFE): `Qwen2.5-VL-7B` spatial ranking noise dragged `best_of_n_matched` below unranked `sdxl_base`, and `SDXL` had `0/8` base support on exact counting.

---

## 3. Cross-Paradigm Representation Geometry & Deep Basis Survival (`tandem_ar_dlm/`)

Given `Dream-7B`'s warm-start lineage from `Qwen2.5-7B` and its wide `t >= 0.40` topological plasticity window, we tested direct latent-space and logit-space AR → DLM coupling without prompt passing.

### 3.1 Layerwise Alignment & Residual Norm Spikes (`n = 200` sequences)
Source: [`tandem_ar_dlm/results/exp1_platos_key_summary.json`](tandem_ar_dlm/results/exp1_platos_key_summary.json)

![28-Layer Alignment and Causal Key-Swap](tandem_ar_dlm/results/platos_key_alignment_and_flip.png)

| Layer | `raw_cos` (`t=0`) | Unit Procrustes Cos (`t=0`) | Unit Procrustes Cos (`t=0.4`) | `raw_cka` (`t=0`) | `unit_cka` (`t=0`) | Max Abs (`Qwen` / `Dream`) |
|---:|---:|---:|---:|---:|---:|---:|
| L00 | 0.8303 | 0.9832 | 0.9244 | 0.9270 | 0.9746 | 6.75 / 2.88 |
| L04 | 0.7604 | 0.9705 | 0.8582 | **0.0502** | **0.9463** | 10.94 / 2352.0 |
| L10 | 0.7155 | 0.9252 | 0.7973 | 0.0766 | 0.8086 | 33.0 / 3184.0 |
| L18 | 0.7116 | 0.9275 | 0.7755 | 0.0820 | 0.8138 | 56.5 / 3600.0 |
| L22 | 0.7048 | 0.9288 | 0.7968 | 0.0961 | 0.8120 | 141.0 / 3584.0 |
| L27 | 0.1359 | 0.8424 | 0.6572 | 0.0820 | 0.6579 | 896.0 / 2176.0 |

### 3.2 Causal Factual Key-Swap (`n = 20` probes, Exp 1 & Exp 3A)
Sources: [`tandem_ar_dlm/results_exp3/exp3_deep_keyswap_summary.json`](tandem_ar_dlm/results_exp3/exp3_deep_keyswap_summary.json), [`tandem_ar_dlm/results/exp1_keyswap_records.jsonl`](tandem_ar_dlm/results/exp1_keyswap_records.jsonl)

![Exp 3A Deep Key-Swap Sweep L20-L26](tandem_ar_dlm/results_exp3/exp3_deep_keyswap_curve.png)

Baseline accuracy on the 20 factual probes was `Dream-7B = 20/20 (1.00)` and `Qwen2.5-7B = 19/20 (0.95)`. Injecting `Qwen`'s source-prompt vector at the last prompt token position before `[MASK]` via norm-preserving directional blending yielded:

| Layer / Band | Best `Identity` Cond Flip (`alpha`) | `Identity` Coherence | `Random Ortho` Cond Flip | Corpus `Procrustes` (Exp 1) |
|---|---:|---:|---:|---:|
| `L10 / L14 / L18` | 0.0000 | 1.0000 | 0.0000 | 0.0000 |
| `L20` | 0.0000 | 1.0000 | 0.0000 | — |
| `L21` | 0.1053 (`0.8 / 1.0`) | 1.0000 | 0.0000 | — |
| **`L22` (Peak)** | **0.3158** (`1.0`) | **1.0000** | 0.0000 | 0.0000 |
| `L23` | **0.2632** (`0.8 / 1.0`) | 1.0000 | 0.0000 | — |
| `L24` | 0.1579 (`0.8`) | 1.0000 | 0.0000 | — |
| `L25 / L26` | 0.0526 (`1.0`) | 1.0000 | 0.0000 | — |
| `L21-24` | 0.2105 (`0.8`) | 1.0000 | 0.0000 | — |

Verified `L22 identity` (`alpha = 1.0`) causal flips (`6/19`): `France → Japan` (`'Paris. It is'` → `'Tokyo. 1'`), `Japanese currency → British` (`'Japanese Yen.'` → `'pound. The pound'`), `Mexican currency → Indian` (`'Mexican Peso.'` → `'Indian rupee.'`), `tallest mountain → longest Egyptian river` (`'Everest, which is'` → `'Nile, which is'`), `frozen water → gas` (`'ice. It is'` → `'steam. Steam is'`), and `3 sides → 4 equal sides` (`'triangle. A triangle'` → `'square. A square'`).

---

## 4. Tandem Decoding via Causal-Frontier Coupling (`tandem_ar_dlm/`)

### 4.1 Experiment 2: Creative Bidirectional & Dual-Anchor Bridges (`n = 40`, `k = 4`, `steps = 36`)
Source: [`tandem_ar_dlm/results/exp2_tandem_summary.json`](tandem_ar_dlm/results/exp2_tandem_summary.json)

![Experiment 2 Pareto Validity vs Diversity](tandem_ar_dlm/results/tandem_pareto_validity_diversity.png)

| Arm | `Pass@1` | `Pass@k` | `Vendi(Valid)` | `Valid × Div` | Seam NLL |
|---|---:|---:|---:|---:|---:|
| `qwen_ar_t07` | 0.4938 | 0.8000 | 0.9159 | 0.7327 | **2.9227** |
| `qwen_ar_t10` | 0.5750 | 0.9250 | 1.0824 | 1.0012 | 3.0459 |
| `dream_dlm` | **0.7500** | 0.9750 | **1.2811** | 1.2491 | 3.5814 |
| `opt1_residual_bridge` (`L10` Procrustes) | 0.6813 | **1.0000** | 1.2690 | **1.2690** | 3.5592 |
| `opt2_frontier_poe` (`beta=0.40`) | 0.6250 | 0.9250 | 1.1314 | 1.0466 | 3.2856 |
| `hybrid_1_plus_2` | 0.6312 | 0.9500 | 1.1480 | 1.0906 | 3.3064 |

On creative writing alone, `Dream-7B` already outperformed `Qwen2.5-7B`; `opt1_residual_bridge` (running at `L10` Procrustes) edged `dream_dlm` on `Pass@k` (`1.0000` vs. `0.9750`) and `Valid × Div` (`1.2690` vs. `1.2491`) while trailing on `Pass@1`.

### 4.2 Experiment 3B: Reasoning-Anchored Bridges (`n = 40`, `k = 4`, `steps = 32`, `peak = L22`)
Source: [`tandem_ar_dlm/results_exp3/exp3_tandem_summary.json`](tandem_ar_dlm/results_exp3/exp3_tandem_summary.json)

To test genuine mutual necessity, Experiment 3 evaluates 20 two-step arithmetic bridges and 20 two-hop factual bridges under strict verbatim opening/closing anchors and tight word limits (`[18, 36]` words), while upgrading Option 1 to zero-rotation `L22` residual injection.

![Experiment 3 Reasoning-Anchored Bridges](tandem_ar_dlm/results_exp3/exp3_reasoning_tandem.png)

| Arm | Anchor Rate | Reasoning Rate | Length `[18..36]` | `Pass@1` | `Pass@k` | `Vendi(Valid)` | **`Valid × Div`** | Arith `P@1 / P@k` | Factual `P@1 / P@k` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen_ar_t02` | 0.6562 | **0.8375** | 0.8438 | 0.4313 | 0.4750 | 0.4950 | 0.2351 | 0.3125 / 0.35 | **0.5500** / 0.60 |
| `qwen_ar_t07` | 0.5938 | **0.8313** | 0.8875 | 0.4000 | 0.5500 | 0.6022 | 0.3312 | 0.2875 / 0.35 | 0.5125 / **0.75** |
| `dream_dlm` | **1.0000** | 0.5000 | **1.0000** | 0.5000 | 0.5250 | 0.5693 | 0.2989 | 0.9500 / 0.95 | 0.0500 / 0.10 |
| `tandem_lpeak_identity` (`L22`) | **1.0000** | 0.5375 | **1.0000** | 0.5375 | 0.5750 | 0.6158 | 0.3541 | **1.0000 / 1.00** | 0.0750 / 0.15 |
| **`tandem_frontier_poe`** | **1.0000** | **0.6875** | **1.0000** | **0.6875** | **0.8000** | **0.8960** | **0.7168** | 0.8750 / 0.90 | **0.5000 / 0.70** |
| `tandem_lpeak_hybrid` | **1.0000** | 0.6500 | **1.0000** | 0.6500 | 0.7250 | 0.7980 | 0.5786 | 0.8875 / 0.90 | 0.4125 / 0.55 |

Representative factual bridge (`exp3_f_02`, anchors *"Along the harbor desk,"* … *"faded ink stamp."*, requiring *Tokyo* before *Paris*):
- `dream_dlm`: *"Along the harbor desk, 120 years ago, a piece of paper was left on a wooden desk, the date of arrival adorned with a faded ink stamp."* (`anchor=1.0, reasoning=0.0`)
- `tandem_frontier_poe`: *"Along the harbor desk, Tokyo, the capital city of Japan, stands out a bit more, and the capital city of France, Paris, a faded ink stamp."* (`anchor=1.0, reasoning=1.0, len=1.0`)

---

## 5. Parameter-Matched Frontier Stress Test & Cross-Family Generalization

To test whether the findings above survive (a) non-warm-started diffusion architectures and cross-tokenizer spaces, and (b) head-to-head competition against a parameter-matched 14B AR flagship with Chain-of-Thought and Best-of-N, we ran two follow-up GPU studies (`exp_latent_transfer.py` and `exp7_param_matched_frontier.py`).

### 5.1 Option 2: Cross-Paradigm & Cross-Tokenizer Latent Transfer (`n = 40` probes, 5-fold CV)
Sources: [`tandem_ar_dlm/results_latent/exp_latent_transfer_summary.json`](tandem_ar_dlm/results_latent/exp_latent_transfer_summary.json), [`tandem_ar_dlm/results_latent/latent_transfer_report.md`](tandem_ar_dlm/results_latent/latent_transfer_report.md)

![Option 2 Cross-Paradigm and Cross-Tokenizer Latent Transfer](tandem_ar_dlm/results_latent/fig_latent_transfer.png)

| Pair (`Warm-Started` / `Same-Tok`) | Corpus Tokens | Peak Depth (`L_ar → L_dlm`) | `Identity` | `Corpus Proc.` | `Contrastive Proc.` | `Low-Rank Ridge` | `Random Ortho` | `concise_vs_elaborate` Steering Best Δ (`p`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `qwen_to_dream` (`True` / `True`) | 8,898 | `0.85` (`L23→L23`) | **0.2500** (`p=0.002`) | 0.0000 | 0.0500 | 0.0250 | 0.0000 | **`+9.00` words (`p=0.000`, `identity`)** |
| `llama3_to_llada` (`False` / `True`) | 8,553 | `0.75` (`L23→L23`) | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0250 | `+1.75` words (`p=0.008`, `contr_proc`) |
| `qwen_to_llada` (`False` / `False`) | 8,622 | `0.90` (`L24→L28`) | — | 0.0000 | 0.0250 | 0.0000 | 0.0000 | `-0.08` words (`p=0.910`, null) |

Even with `8,553–8,898` full-rank character-aligned corpus tokens plus centered factual covariances, closed-form orthogonal and ridge maps failed to generalize factual key-swapping to from-scratch `LLaDA-8B` (`0.0%` / `2.5%`) and failed to match zero-rotation `identity` on `Qwen → Dream` (`25.0%` at `L23`, `20.0%` at `L22`). Layer 22–23 causal transfer is thus strictly a warm-start basis-survival effect rather than a model-agnostic linear bridge.

### 5.2 Experiment 7: Parameter-Matched `7B+7B` Tandem vs. `Qwen2.5-14B-Instruct` (`n = 40`, `k = 8`)
Sources: [`tandem_ar_dlm/results_exp7/exp7_summary.json`](tandem_ar_dlm/results_exp7/exp7_summary.json), [`tandem_ar_dlm/results_exp7/exp7_report.md`](tandem_ar_dlm/results_exp7/exp7_report.md)

![Experiment 7 Parameter-Matched Scaling and Diversity](tandem_ar_dlm/results_exp7/fig_exp7_param_matched.png)

| Arm | `Pass@1` | `Pass@4` | `Pass@8` | `Unique Valid @ 8` | `Vendi(Valid)` | Sched `P@1 / P@8 / Uniq` | Algo `P@1 / P@8 / Uniq` | Wall (s/cand) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen14b_ar_cot` | 0.5156 | 0.7796 | 0.8500 | 2.0000 | 0.9107 | 0.4813 / **0.90** / 1.70 | 0.5500 / 0.80 / 2.30 | 5.081 |
| `qwen14b_ar_cot_bon` (`N=16`) | 0.5156 | 0.7464 | 0.7750 | 2.0000 | 0.8332 | **0.5125** / 0.85 / **1.90** | 0.5188 / 0.70 / 2.10 | 10.057 |
| `qwen7b_ar_cot` | **0.5531** | **0.7879** | **0.9000** | 2.1000 | **0.9795** | 0.2625 / 0.85 / 1.30 | **0.8438** / **0.95** / 2.90 | 2.141 |
| `dream7b_dlm` | 0.0906 | 0.1686 | 0.2000 | 0.4250 | 0.2082 | 0.0000 / 0.00 / 0.00 | 0.1812 / 0.40 / 0.85 | 0.998 |
| `tandem_frontier_poe_global` | 0.0844 | 0.1318 | 0.1500 | 0.2500 | 0.1535 | 0.0000 / 0.00 / 0.00 | 0.1688 / 0.30 / 0.50 | 2.030 |
| `tandem_diff_explore_ar_exec` | 0.4219 | 0.6314 | 0.7250 | **2.7250** | 0.8317 | 0.1125 / 0.50 / 0.65 | 0.7312 / **0.95** / **4.80** | 2.963 |

- **Negative Overall Result on Schedules:** Pure AR with CoT (`qwen14b_ar_cot = 0.90`, `qwen7b_ar_cot = 0.85`) decisively outperformed `tandem_diff_explore_ar_exec` (`0.50`, McNemar `p = 0.0215` vs. `14B CoT`, `p = 0.0391` vs. `14B BoN-16`), and non-CoT diffusion scored `0.00`. On overall 40-task `Pass@8`, `tandem_diff_explore_ar_exec` (`0.7250`) trailed both `14B CoT` (`0.8500`, `p = 0.3018`) and `7B CoT` (`0.9000`).
- **Significant Anti-Mode-Collapse Exploration on Code (`constrained_algo_diversity`, `n = 20`):** Seeding `Qwen-7B` with `Dream-7B` strategy sketches matched the top `0.95 Pass@8` (`+15` pts above `14B CoT` `0.80`; `+25` pts above `14B BoN-16` `0.70`, `p = 0.0625`) while lifting normalized AST **`Unique Valid Strategies @ 8` to `4.80`** (`p = 0.000` vs. `14B CoT` `2.30`, `p = 0.000` vs. `14B BoN-16` `2.10`, `p = 0.001` vs. `7B CoT` `2.90`).
- **Post-Hoc Audit & Unmemorizable 8-Arm Pilot (`exp8_tasks.py`, `exp8_brainstormer_showdown.py`):** Auditing `exp7_records.jsonl` showed `qwen14b_ar_cot` hit near the `256`-token cap on `11/20` constrained coding tasks (`mean_nfe = 240.5` vs. `176.5` for `qwen7b_ar_cot` and `197.6` for `tandem_diff_explore_ar_exec`), partially accounting for `14B`'s lower coding `Pass@8` (`0.80` vs. `0.95`), while Exp 7 also lacked a 2-stage high-temperature AR brainstormer control. We therefore constructed a calibrated 45-task unmemorizable benchmark ([`tandem_ar_dlm/exp8_tasks.py`](tandem_ar_dlm/exp8_tasks.py)) spanning twisted algorithmic traps (`twist_00`..`twist_14`), constructive NP-hard optimization with shifted hidden instances (`opt_00`..`opt_14`), and custom-rule specification-gaming tasks (`spec_00`..`spec_14`), paired with an 8-arm runner ([`tandem_ar_dlm/exp8_brainstormer_showdown.py`](tandem_ar_dlm/exp8_brainstormer_showdown.py)). A 6-task (`192`-sample) live GPU calibration pilot verified that the custom specifications resist memorization (`qwen7b_direct_t07` passed `4/4` public tests and `0/4` hidden tests on `spec_01`), and showed that current open 7B–8B text DLMs (`Dream-7B`, `LLaDA-8B`) emit choppier strategy sketches than AR peers—anchoring `Qwen-7B` downward (`1/4` valid solves on `opt_00` bin packing vs. `4/4` for standalone `qwen7b_direct_t07` and `qwen14b_direct_t07`).

---

## 6. Related Work Positioning & Conclusions

- **Differentiation:** Unlike *Planned Diffusion* (Israel et al., 2025), *Block Diffusion*, *DiffuSpec*, *FlashDLM*, and *PoE-Bridge*—which primarily target faster parallel drafting toward AR quality—we test when coupled AR + diffusion architectures beat parameter-matched AR baselines and isolate mechanistic limits.
- **Conclusions & Final Verdict:**
  1. Closed-form linear latent transfer (`Identity` at `L22–L23`) depends on warm-start basis survival and does not transfer factual keys to independently trained `LLaDA-8B`.
  2. When sequential CoT reasoning dominates (`S1..S7` scheduling), single AR models clearly outperform `7B+7B` diffusion hybrids (`0.90` vs. `0.50`).
  3. While external strategy sketches double AST diversity (`4.80` vs. `2.10–2.30`) on short constrained coding exercises, training-free bolting of current open 7B–8B text diffusion models (`Dream-7B`, `LLaDA-8B`) onto sharper AR models does not outperform parameter-matched AR overall on unmemorizable synthesis because the DLM's weaker reasoning prior and noisy sketches anchor the AR executor downward. Outperforming strong AR baselines requires either modalities with frontier-grade diffusion priors or learned cross-paradigm planners/adapters.
