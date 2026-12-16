# Can Two Different AI Minds Finish a Thought Together?

*An honest progress report on pairing a linear language model with a diffusion model — what broke, what actually worked, why the win is still narrow, and the make-or-break tests coming next.*

---

Modern AI generators come in two very different flavors.

**Autoregressive (AR) models** — the family behind GPT, Claude, Qwen, and Llama — write strictly from left to right, one token at a time. They are great at logic, syntax, and multi-hop facts, but they are tunnel-visioned: once they start a sentence, they cannot easily plan around a fixed ending or keep multiple drafts alive inside a tight length budget.

**Diffusion models** — both continuous image generators like SDXL and discrete text diffusion models like Dream-7B — sculpt an entire canvas at once out of noise. They excel at global structure, hard start-and-end boundaries, and diverse exploration. Left alone, though, they often fumble multi-step reasoning or exact factual details.

The motivating hunch behind this project was simple: **can you run both models in tandem mid-thought?** Let the linear, goal-focused AR model steer the exploratory diffusion model *while* the draft is still taking shape — without retraining either model, and without passing whole finished drafts back and forth like text prompts.

When we tested that intuition across open-weight models (`Qwen2.5-7B`, `Dream-7B`, `Qwen2.5-VL-7B`, and `SDXL`), our first attempts crashed. Measuring *why* they crashed gave us three clear takeaways — along with a very honest view of what we still haven't proven yet.

---

## 1. Why the Obvious Way Fails (in Opposite Ways)

If you want an AR model to steer a diffusion model mid-stream, the obvious engineering idea is: pause halfway through, have the AR critic look at the rough draft, and fix whatever looks wrong.

When we ran that test (`bet1` for text, `bet2` for images), it failed in completely opposite ways across the two modalities:

- **In discrete text (`Dream-7B`):** Asking `Qwen2.5-7B` to flag surprising words in a half-masked diffusion draft actively cut `Dream-7B`'s accuracy nearly in half (`0.3667` vs. `0.8000` on `infill`, and `0.0000` vs. `0.2000` on `countdown`). A left-to-right AI panics whenever there are blank `[MASK]` gaps earlier in the sentence, misreads valid numbers and punctuation as errors, and traps the diffusion model in useless rewrite loops.
- **In continuous images (`SDXL`):** Checking intermediate image drafts with `Qwen2.5-VL-7B` and rewinding/re-patching bad regions kept backgrounds crisp (`0.9770` preservation) and swapped colors cleanly — **but couldn't fix missing objects or spatial layout** (`0.2333 Pass@k`, losing to plain `best_of_n` at `0.3667`).

To figure out why, we measured two clocks across the entire denoising timeline (`t = 0.95` down to `0.20`): **Legibility** (can a frozen critic tell from a draft whether the constraints will pass?) and **Plasticity** (if we change instructions mid-flight, can the draft still bend?).

![Cross-Modal Legibility-Plasticity Phase Diagrams](legibility_plasticity/results/phase_diagram_cross_modal.png)

That curve exposed a **Cross-Modal Phase Paradox**:

- **Images lock almost immediately, before 1-step drafts are readable.** In `SDXL`, global layout freezes within roughly the first 3 steps (`0.9965` CLIP preservation by `t = 0.90`, color plasticity gone by `t = 0.80`), while blurry 1-step drafts stay unreadable (`kappa = 0.000`) until `t <= 0.30`. Running a fast 4-step "Telescope" lookahead restored early legibility (`kappa = 1.000` at `t >= 0.80`), yet moving intervention pre-bifurcation (`t = 0.85`, Experiment B) still only *tied* plain `SDXL Base` (`0.4800 Pass@k`) because SDXL scored `0/8` on counting and VLM judge noise dragged reranking down.
- **Text stays changeable late, even though 1-step drafts look like gibberish.** In `Dream-7B`, parallel 1-step drafts scored `0.000` legibility at every single noise level, yet narrative topology stayed plastic down to `t = 0.40` and surface words until `t = 0.20`.

In short: continuous images were already hardened before a critic could react cheaply, whereas text diffusion stayed open long enough for genuine mid-stream cooperation — **as long as the AR model never had to look across blank gaps to its left.**

---

## 2. The Simple Rule That Actually Works

That diagnosis pointed straight to a cleaner rule: **Causal-Frontier Coupling** (`tandem_frontier_poe`).

At each denoising step in `Dream-7B`, we find the **causal frontier** — the *first* remaining `[MASK]` token where every single word to its left is already finished and readable. We query `Qwen2.5-7B` *only* on that clean left prefix, and blend Qwen's next-word probabilities with Dream's probabilities at that exact boundary slot, while Dream keeps sculpting the remaining future slots toward the fixed ending.

![Experiment 3 Reasoning-Anchored Bridges](tandem_ar_dlm/results_exp3/exp3_reasoning_tandem.png)

We tested this on 40 "reasoning-anchored bridge" puzzles (`n = 40, k = 4`) where every passage had to obey a strict `[18, 36]`-word box, open and close with verbatim anchor phrases, and solve either a two-step arithmetic problem or a two-hop factual lookup in exact order:

- **Standalone `Dream-7B`** hit `100%` of the anchors and word limits, **but collapsed to `5% Pass@1` (`10% Pass@k`) on factual bridges**, inventing smooth prose with zero facts.
- **Standalone `Qwen2.5-7B`** got the reasoning mostly right (`~83%`), **but missed ending anchors and word limits**, finishing at `0.4000–0.4313 Pass@1` (`0.4750–0.5500 Pass@k`).
- **Causal-Frontier PoE** combined both strengths: it **10×'d `Dream-7B`'s factual accuracy (`5% → 50% Pass@1`, `10% → 70% Pass@k`)**, kept **`100%` anchor and length compliance**, reached **`0.6875 Pass@1` (`0.8000 Pass@k`)**, and more than doubled quality-weighted output diversity (`2.16×` over the best standalone baseline).

One concrete example (`exp3_f_02`, opening with *"Along the harbor desk,"*, closing with *"faded ink stamp."*, and needing *Tokyo* before *Paris*) shows the difference in one glance:

- **Dream-7B alone:** *"Along the harbor desk, 120 years ago, a piece of paper was left on a wooden desk, the date of arrival adorned with a faded ink stamp."*
- **Causal-Frontier Tandem:** *"Along the harbor desk, Tokyo, the capital city of Japan, stands out a bit more, and the capital city of France, Paris, a faded ink stamp."*

---

## 3. A Surprising Quirk Inside the Models' "Brains"

Along the way, we also checked whether `Qwen2.5-7B` and `Dream-7B` (which was warm-started from Qwen weights) could talk directly through their hidden states instead of output probabilities.

Standard representation metrics made them look almost unrelated from Layer 4 onward (`~5%` raw linear CKA). Digging into the numbers uncovered why: `Dream-7B` grows massive numerical magnitude spikes in a few residual channels — up to **`3,600`**, compared to **`56.5–141.0`** in `Qwen2.5-7B` — which completely drown out covariance-based metrics.

![28-Layer Alignment and Causal Key-Swap](tandem_ar_dlm/results/platos_key_alignment_and_flip.png)

Once we ignored magnitude and compared only *direction* on the unit sphere, **`80–97%` of the geometric alignment snapped back into view**. Even better, pasting a single Layer 22 thought vector directly from Qwen into Dream with **zero translation matrix (`R = I`, norm-preserving)** swapped Dream's factual answers **31.6% of the time** (`6/19` eligible probes: `Paris → Tokyo`, `Everest → Nile`, `ice → steam`, `triangle → square`) with **`100%` grammatical English** — while random rotations and even generic corpus-fitted Procrustes maps scored `0.0%`. When we plugged that same Layer 22 zero-rotation steering into our benchmark (`tandem_lpeak_identity`), it pushed Dream's arithmetic bridges from `95%` to **`100%` (`20/20` across all 4 samples)**.

---

## 4. Where This Actually Sits (Literature & Honest Scope)

Looking closely at that headline win, two context points keep the conclusions grounded.

First, **neither training-free AR + diffusion pairing nor using diffusion to add capabilities an AR model lacks is invented from scratch here.** Recent inference-time AR+diffusion methods such as **DiffuSpec** (`arXiv:2510.02358`), **SpecDiff / SpecDiff-2** (`arXiv:2408.05636` / `arXiv:2511.00606`), **FlashDLM**, and Stanford's **PoE-Bridge** (`arXiv:2606.08048`) already coordinate frozen diffusion language models with frozen AR models (most often using diffusion for faster parallel drafting up toward AR quality). On the capability side, other works use diffusion models to steer or stabilize AR outputs (such as *Diffusion Guided Language Modeling* and *Thermalizer*) or compose discrete diffusion with Product-of-Experts and constraint verifiers. This project is best read as a hands-on empirical deep-dive inside that active space — specifically testing **causal-frontier PoE** for bidirectional, future-constrained text and code infilling, alongside two concrete mechanistic findings (the cross-modal Legibility–Plasticity phase curves and Layer 22 zero-rotation basis transfer).

Second, **the capability win is still narrow — a wind-tunnel result, not a finished product win.** Nobody ships an app whose job is generating 25-word sentences anchored at both ends (and our own audit caught a prefix-clamping asymmetry on the arithmetic subset).

Put plainly: we have documented **where naive hybrids break, a weird Layer 22 internal compatibility, and a clean causal-boundary cooperation rule** on a controlled benchmark. What remains unproven is whether that rule actually beats a strong, compute-matched AR baseline on real tasks people care about — like filling in missing middle blocks of real code.

---

## 5. Next Steps: Pushing Deeper Into Cross-Paradigm Latent Transfer

Stepping back with the full literature in view, the highest-ceiling direction here isn't another token-logit mixing heuristic on single-hole infilling (where AR models with FIM/CoT are already strong and PoE-Bridge/FlashDLM are crowded). It is following the **Layer 22 discovery** where logit coupling cannot even go — across **non-warm-started models and mismatched tokenizers**.

We have built and locally unit-tested ([`exp_latent_transfer.py`](tandem_ar_dlm/exp_latent_transfer.py), alongside archived code-infilling and BoN scripts in [`tandem_ar_dlm/`](tandem_ar_dlm/)) a three-part follow-up suite ready to run next:

1. **Solve the `31.6%` vs. `0%` Procrustes Puzzle (Test 2A, `Qwen2.5-7B → Dream-7B`, 5-fold CV on 40 probes):** Test whether fitting **contrastive Procrustes** or **low-rank ridge** maps on centered factual difference vectors (stripping out generic prose syntax variance) unlocks far higher causal transfer than both `corpus_procrustes` (`0%`) and `identity` (`31.6%`).
2. **Test Non-Warm-Started & Cross-Tokenizer Generalization (Test 2B, `→ LLaDA-8B-Instruct`):** Run the exact same suite on from-scratch `LLaDA-8B` paired with both same-tokenizer **`Llama-3-8B`** and cross-tokenizer, cross-dimension **`Qwen2.5-7B`** (`3584D → 4096D`, where logit PoE is mathematically impossible). This tells us decisively whether functional linear transfer survives across independent weights and vocabularies or is strictly a warm-start echo.
3. **Move Beyond Trivia to 1-Shot Behavioral Steering Transfer (Test 2C):** Extract standard contrastive steering vectors purely inside the AR model (conciseness and sentiment tone), project them through the map into the diffusion model's readout depth, and measure zero-AR-overhead steering on held-out prompts.

Whether those runs unlock cross-tokenizer behavioral transfer or sharply delineate the boundary of warm-start weight sharing, they test the real underlying hypothesis cleanly without chasing narrow decoding tweaks.

---

### Explore the Code & Full Technical Notes
- **Repository:** [github.com/brendanchatt/ar-diffusion-tandem](https://github.com/brendanchatt/ar-diffusion-tandem)
- **Full Technical Paper Draft (all tables & raw stats):** [`PAPER_DRAFT.md`](PAPER_DRAFT.md)
- **Non-ML Technical Companion Explainer:** [`EXPLAINER.md`](EXPLAINER.md)
