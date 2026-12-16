# Two Ways AI Thinks — And How Getting Them to Work Together Actually Works

*A technical, non-ML companion guide to [PAPER_DRAFT.md](PAPER_DRAFT.md).*

---

## The Core Idea: A Linear Planner Meets a Whole-Canvas Sculptor

Modern AI systems mostly generate outputs in one of two opposite ways:

1. **Autoregressive (AR) models** (like `Qwen2.5-7B`): write strictly **left-to-right, one word/token at a time**. Think of a fast typist who never backspaces and never sees the end of the page before reaching it.
   - **Strength:** Great at step-by-step logic, arithmetic, and recalling exact facts.
   - **Weakness:** Bad at planning backward from a required ending or fitting cleanly inside tight structural borders, and prone to repeating the same safe phrasing.
2. **Diffusion models** (like `SDXL` for images, and `Dream-7B` for text): start with a **full blank canvas** (pure pixel noise for images, or `[MASK]` blanks for text) and refine the whole thing simultaneously over dozens of passes, like a sculptor blocking out an entire statue before carving the details.
   - **Strength:** Naturally handles two-sided constraints (a fixed beginning *and* a fixed ending) and explores a much wider variety of valid solutions.
   - **Weakness:** In text, sculpting everywhere at once makes multi-step factual accuracy unreliable; in images, early spatial layout choices harden almost immediately.

**The research question:** Can we couple an AR model and a Diffusion model **live inside their internal math** (shared numbers/probabilities—not by making them pass English chat prompts back and forth) so we get **AR's factual rigor + Diffusion's global planning and diversity**?

---

## Part 1: Why Naive Teamwork Fails — The "Wet Concrete" Problem

Our first two tests (`bet1_ar_guided_dlm/` and `bet2_visual_director_dreamer/`) tried the simplest intuition: let the diffusion model draft a partial output, pause mid-way, and let the AR model critique or erase bad parts. **Both failed:**
- In text (`bet1`), pausing `Dream-7B` mid-way to let `Qwen2.5-7B` flag "surprising" tokens dropped `infill` accuracy from `0.5333`–`0.7000` down to `0.3667` (`0.0000` `Pass@1` on `countdown`), because a left-to-right reader gets confused whenever surrounding blanks haven't been filled yet.
- In images (`bet2`), pausing `SDXL` mid-way for `Qwen2.5-VL-7B` to patch mistakes kept background preservation high (`0.9770`) and could recolor objects, yet couldn't move misplaced objects (`Pass@k = 0.2333`, behind `Best-of-N = 0.3667`).

To find out *why*, we built **Experiment A** (`legibility_plasticity/`), sweeping across every stage of denoising from `t = 0.95` (95% noise/blanks) down to `t = 0.20` (nearly finished):
- **Legibility:** Can an external AR judge even tell what the finished output will look like?
- **Surface Plasticity:** Can we still change a surface attribute (e.g., an object's color or an adjective)?
- **Topological Plasticity:** Can we still rearrange *structure* (e.g., move an object left-to-right or swap the order of two entities)?

![Cross-Modal Legibility-Plasticity Phase Diagrams](legibility_plasticity/results/phase_diagram_cross_modal.png)

The two sides behave almost like mirror opposites:

1. **Images (`SDXL`) are ultra-fast-setting concrete:**
   - By `t = 0.90` (just ~3 steps out of 30), the coarse spatial geometry is essentially frozen (`0.9965` visual similarity to the unmodified final image), and global color swaps already collapse from `1.000` (`t = 0.95`) → `0.500` (`t = 0.90`) → `0.125` (`t = 0.80`).
   - Normally a 1-step snapshot is too blurry for a judge (`kappa = 0.000` until `t <= 0.30`). Taking a **4-step "Telescope" fast-forward preview** solves the visibility problem at `t = 0.95` (`1.000` accuracy, `kappa = 1.000`), yet in **Experiment B** (`t_int = 0.85`), pre-bifurcation steering (`177.9 NFE`, `Pass@k = 0.4800`) only tied plain `SDXL Base` (`120.0 NFE`, `0.4800`)—showing two remaining walls: `SDXL` itself scored `0/8` on exact counting across every arm, and the frozen 7B VLM judge added ranking noise (`Best-of-6 = 0.4400`).
2. **Text diffusion (`Dream-7B`) stays malleable much longer—but is blind in 1-step snapshots:**
   - A 1-step guess over all remaining `[MASK]` blanks produced **`0.000` legibility at every single stage** (`t = 0.95` through `t = 0.20`).
   - Meanwhile, structural narrative order remained editable down to **`t_topo = 0.40`** (`0.750` at `t = 0.60`, `0.417` at `t = 0.40`, `0.000` at `t = 0.30`), and word-level modifiers stayed editable until **`t_surf = 0.20`**.

**Takeaway:** Discrete text diffusion actually *has* a long malleable window where topology can still change—as long as the AR partner never tries to read through unmasked `[MASK]` holes.

---

## Part 2: Peeking Inside Both Brains (`tandem_ar_dlm/` Exp 1 & 3A)

Because `Dream-7B` was originally initialized from `Qwen2.5-7B`'s weights before diffusion training, both share the exact same 28 transformer layers and 3,584-dimensional internal workspace (the **residual stream**). In **Experiments 1 & 3A**, we tested whether internal thoughts can be transplanted directly from `Qwen2.5-7B` into `Dream-7B`.

![28-Layer Alignment and Causal Key-Swap](tandem_ar_dlm/results/platos_key_alignment_and_flip.png)

1. **The Scale Illusion:** Under a standard similarity metric (`raw CKA`), the two models appeared to diverge completely after Layer 4 (`0.9177` at L02 → `0.0502` at L04). Inspecting the numbers revealed why: `Dream-7B` develops isolated numeric spikes up to **`3,600`** in magnitude (vs. `56.5` in `Qwen2.5-7B`). Once vectors are normalized to unit length (comparing pure *direction*), directional alignment (`unit_cka`) stays **`0.79–0.97`** across middle layers (`Unit-Sphere Procrustes cos = 0.92–0.98` clean, `0.76–0.92` even with 40% of tokens masked).
2. **Live Vector Surgery (Causal Key-Swap):** Give `Dream-7B` *"The capital city of France is `[MASK]`"* (normal answer: *Paris*). While it thinks, overwrite its internal state at one layer with `Qwen2.5-7B`'s internal state from *"The capital city of Japan is"* (answer: *Tokyo*).

![Exp 3A Deep Key-Swap Sweep L20-L26](tandem_ar_dlm/results_exp3/exp3_deep_keyswap_curve.png)

- At **Layer 22**, transplanting `Qwen`'s vector with **zero rotation (`Identity`, `R = I`)** cleanly flipped **`31.58%` (6/19 pairs)** of `Dream`'s factual answers (*Paris → Tokyo*, *Japanese Yen → pound*, *Mexican Peso → Indian rupee*, *Everest → Nile*, *ice → steam*, *triangle → square*) at **`100%` grammatical coherence**.
- **Random orthogonal rotations** got **`0.0%`** flips—and surprisingly, a **learned Procrustes rotation** fit on generic paragraphs *also* got **`0.0%`** flips. `Dream-7B`'s deep factual circuits still sit on `Qwen2.5-7B`'s original coordinate axes; rotating across generic sentences steers slightly off the factual readout axis.

---

## Part 3: The Tandem That Beat Both Models (`tandem_ar_dlm/` Exp 3B)

On pure creative writing (**Exp 2**, `n = 40`), standalone `Dream-7B` already outperformed `Qwen2.5-7B` (`0.7500` vs. `0.4938` `Pass@1`), so coupling only nudged `Pass@k` to `1.0000` (`Valid × Div = 1.2690`). To give both models a real test requiring **both** skills at once, **Experiment 3B** (`n = 40`, `k = 4`) tested **Reasoning-Anchored Bridges**: every passage had to:
1. Start *verbatim* with a fixed opening (anchor 1),
2. End *verbatim* with a fixed closing (anchor 2),
3. Solve a two-step arithmetic calculation (`20` tasks) or answer two factual clues in order (`20` tasks), and
4. Stay strictly between **18 and 36 words**.

### How "Causal-Frontier Coupling" Works (Crossword Analogy)
Imagine filling in a fixed-length crossword row whose beginning and ending clues are already inked in:
- **Diffusion (`Dream-7B`)** holds the whole row in view, making sure the ending anchor and length fit naturally (`100%` compliance).
- Instead of asking the **AR model (`Qwen2.5-7B`)** to judge blanks mid-row (where it fails), we only ask `Qwen` for its next-word probabilities **right at the leading edge of already-completed words** (the *causal frontier*—where everything to the left is solid, readable text!).
- At that single frontier token, both models' log-probabilities are blended via **Tempered Product-of-Experts (`tandem_frontier_poe`)**, acting like two specialists vetoing each other's weak guesses in real time.

![Experiment 3 Reasoning-Anchored Bridges](tandem_ar_dlm/results_exp3/exp3_reasoning_tandem.png)

| System | Anchors Correct | Reasoning Correct | Length `[18..36]` | `Pass@1` (Single Try) | `Pass@k` (4 Tries) | Diversity (`Vendi`) | `Valid × Diversity` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `qwen_ar_t02` (AR only, low temp) | 0.6562 | **0.8375** | 0.8438 | 0.4313 | 0.4750 | 0.4950 | 0.2351 |
| `qwen_ar_t07` (AR only, higher temp) | 0.5938 | **0.8313** | 0.8875 | 0.4000 | 0.5500 | 0.6022 | 0.3312 |
| `dream_dlm` (Diffusion only) | **1.0000** | 0.5000 | **1.0000** | 0.5000 | 0.5250 | 0.5693 | 0.2989 |
| `tandem_lpeak_identity` (`L22` vector graft) | **1.0000** | 0.5375 | **1.0000** | 0.5375 | 0.5750 | 0.6158 | 0.3541 |
| **`tandem_frontier_poe` (Frontier fusion)** | **1.0000** | **0.6875** | **1.0000** | **0.6875** | **0.8000** | **0.8960** | **0.7168** |
| `tandem_lpeak_hybrid` (Both combined) | **1.0000** | 0.6500 | **1.0000** | 0.6500 | 0.7250 | 0.7980 | 0.5786 |

**Why the gap is so clean:**
- **`Qwen` alone** got reasoning right `83–84%` of the time, but kept missing the closing anchor/length budget (`anchor_rate = 0.59–0.66`).
- **`Dream` alone** never missed an anchor (`1.0000`), yet got only **`0.0500` `Pass@1` (`1/20` tasks!)** on factual bridges—confidently hallucinating fluent filler instead of the facts:
  > *"Along the harbor desk, 120 years ago, a piece of paper was left on a wooden desk, the date of arrival adorned with a faded ink stamp."* (missed both **Tokyo** and **Paris**)
- **`tandem_frontier_poe`** kept **`100%`** anchor and length fidelity while jumping `Dream`'s factual `Pass@1` **10× (`0.0500 → 0.5000`, `Pass@k = 0.7000`)**:
  > *"Along the harbor desk, Tokyo, the capital city of Japan, stands out a bit more, and the capital city of France, Paris, a faded ink stamp."*

Overall, `tandem_frontier_poe` beat **both** standalone models by **`+18.8` percentage points on `Pass@1`**, **`+25.0` points on `Pass@k`**, and **`2.16×` on `Valid × Diversity`**.

---

## Part 4: What This Doesn't Prove Yet (Honest Caveats)

- **Benchmark scope:** `Exp 3B` used a 40-task diagnostic suite built specifically to expose AR anchor errors vs. DLM reasoning errors; standard benchmarks like **Fill-in-the-Middle code infilling (`HumanEval-Infill`)** are needed next so no critic can suspect benchmark tailoring.
- **Compute matching:** Running `Dream-7B` and `Qwen2.5-7B` together per step uses more raw FLOPs than one `Qwen` pass, so the next test should compare against **compute-matched Best-of-N** `Qwen` and `Dream` runs.
- **Model lineage:** `Dream-7B` was warm-started from `Qwen2.5-7B`. Repeating Part 2 & 3 on an independently trained diffusion model (`LLaDA-8B` + `Llama-3-8B`) will test whether `Procrustes` alignment becomes essential when weights aren't shared.

---

## Part 5: Concepts to Look Up (Further Reading)

If you want to dig deeper into any mechanism mentioned above without getting bogged down in derivations:

- **Autoregressive Decoding & Logits:** Look up *"next-token prediction logits and temperature / top-p sampling"* — logits are the raw pre-softmax scores a model assigns to every token in its vocabulary at each step.
- **Denoising Diffusion & DDIM:** Look up *"DDPM / DDIM denoising schedule"* and *"Tweedie's formula in diffusion"* — explains how continuous image diffusion turns Gaussian noise into an image and why a 1-step estimate (`pred_x0`) looks blurry early on.
- **Masked Discrete Diffusion (`Dream-7B`, `LLaDA`):** Look up *"Masked Diffusion Language Models (MDLM / LLaDA / Dream)"* — instead of adding Gaussian noise to pixels, discrete text diffusion replaces tokens with `[MASK]` and iteratively unmasks the highest-confidence positions in parallel.
- **Transformer Residual Stream:** Look up *"Transformer Circuits / Residual Stream"* (Anthropic's *Mathematical Framework for Transformer Circuits*) — views each transformer layer as reading from and writing vectors back into a shared communication highway across layers.
- **Centered Kernel Alignment (CKA):** Look up *"CKA representation similarity (Kornblith et al., 2019)"* — a standard way to compare geometry between two neural networks, and why extreme norm outliers (`3,600`) skew unnormalized dot-product kernels.
- **Orthogonal Procrustes & the Platonic Representation Hypothesis:** Look up *"Orthogonal Procrustes problem"* (closed-form SVD rotation aligning two point clouds) and *"Platonic Representation Hypothesis (Huh et al., 2024)"* — the conjecture that independently trained models converge toward rotated versions of similar internal feature spaces.
- **Product of Experts (PoE):** Look up *"Product of Experts (Hinton, 2002)"* — multiplying two probability distributions (adding weighted log-probabilities) so a candidate must satisfy *both* models rather than just one.
- **Vendi Score & `Pass@k`:** Look up *"Vendi Score (Friedman & Dieng, 2022)"* — an entropy-based effective number of distinct modes across valid outputs (`1.0` = all identical; higher = more genuinely distinct solutions), paired with `Pass@k` (probability at least 1 of `k` tries succeeds).
