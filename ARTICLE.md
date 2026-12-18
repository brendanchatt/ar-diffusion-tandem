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

## 5. What Happened When We Ran the Make-or-Break Tests

We ran both follow-up experiments directly on a 46 GB A40 GPU (`~$2.21` total compute): **Experiment 7** ([`exp7_param_matched_frontier.py`](tandem_ar_dlm/exp7_param_matched_frontier.py)), pitting `7B Diffusion + 7B AR` (`14B` total) head-to-head against a **parameter-matched `14B` AR flagship (`Qwen2.5-14B-Instruct` with Chain-of-Thought and Best-of-16)**, and **Option 2** ([`exp_latent_transfer.py`](tandem_ar_dlm/exp_latent_transfer.py)), testing whether Layer 22 brain-to-brain transfer survives outside warm-started clones onto from-scratch **`LLaDA-8B-Instruct`**.

The results drew a sharp, honest boundary around where this actually helps and where it doesn't:

### Result A: Overall `7B+7B` Still Trails `14B` AR — *Except* on Structural Code Diversity
![Experiment 7 Parameter-Matched 7B+7B vs 14B AR](tandem_ar_dlm/results_exp7/fig_exp7_param_matched.png)

Across all `n = 40` hard tasks (`k = 8` draws each):
- **Overall solve rate (`Pass@8`):** `Qwen2.5-7B CoT` (`0.9000`) and `Qwen2.5-14B CoT` (`0.8500`, `BoN-16` `0.7750`) beat our best tandem (`tandem_diff_explore_ar_exec`: `0.7250 Pass@8`, `0.4219 Pass@1`; `p = 0.302` vs. `14B CoT`). Direct non-CoT diffusion (`dream7b_dlm = 0.2000`, `tandem_frontier_poe_global = 0.1500`) collapsed.
- **On 7-slot constraint schedules (`n = 20`), AR CoT won cleanly:** `14B CoT` hit `0.90` `Pass@8` (`0.4813 Pass@1`) and `7B CoT` hit `0.85`, while `tandem_diff_explore_ar_exec` dropped to `0.50` (`p = 0.021`). Seeding `Qwen-7B` with a noisy `Dream` slot draft anchored the AR executor onto bad partial assignments rather than letting CoT search cleanly from scratch.
- **On constrained Python algorithms (`n = 20`, AST-verified bans on shortcuts like `sorted()`, `set()`, or `*`), Diffusion Exploration + AR Execution broke AR mode collapse:** `tandem_diff_explore_ar_exec` matched the top `0.95` `Pass@8` (`+15` pts above `14B CoT` `0.80` and `+25` pts above `14B BoN-16` `0.70`, `p = 0.0625`), while lifting **`Unique Valid Strategies @ 8` to `4.80`** — **more than double `14B CoT` (`2.30`, `p = 0.000`) and `14B BoN-16` (`2.10`, `p = 0.000`)** (`7B CoT = 2.90`, `p = 0.001`). Using `Dream-7B` strictly to generate diverse strategy sketches and letting `Qwen-7B` write the actual code more than doubled structural exploration without hurting `Pass@8`.
- **Post-Hoc Audit & Unmemorizable Pilot Caveat:** Auditing raw Exp 7 records revealed two important caveats behind that coding diversity win: (1) `Qwen-14B CoT` wrote longer Chain-of-Thought preambles and hit near the `256`-token cap on `11/20` coding tasks (`mean_nfe = 240.5` vs. `176.5` for `Qwen-7B CoT`), partially explaining why `14B` (`0.80`) trailed `7B` (`0.95`) on `Pass@8`, and (2) Exp 7 lacked a 2-stage high-temperature AR brainstormer control. To stress-test whether diffusion brainstorming still helps once memorization and cap artifacts are removed, we built a 45-task unmemorizable 8-arm benchmark ([`exp8_tasks.py`](tandem_ar_dlm/exp8_tasks.py), [`exp8_brainstormer_showdown.py`](tandem_ar_dlm/exp8_brainstormer_showdown.py)) across twisted algorithms, distribution-shifted NP-hard optimization, and custom-rule domain specs, and ran a 6-task (`192`-sample) live GPU calibration pilot (`Qwen-14B`, `Qwen-7B`, `Llama-3-8B`, `Dream-7B`, `LLaDA-8B`). The custom specs cleanly defeated LeetCode memorization (`Qwen-7B` passed `4/4` visible public tests and `0/4` hidden edge-case tests on `parse_kv_config`), while exposing the bottleneck of current open 7B–8B text diffusion models: both `Dream-7B` and `LLaDA-8B` generated noticeably choppier, noisier algorithmic sketches than AR peers, anchoring `Qwen-7B` downward (`1/4` valid solves on constructive bin packing vs. `4/4` for standalone `Qwen-7B` and `Qwen-14B`).

### Result B: Layer 22 Transfer Is Strictly a Warm-Start Phenomenon
![Cross-Paradigm and Cross-Tokenizer Latent Transfer](tandem_ar_dlm/results_latent/fig_latent_transfer.png)

Testing `n = 40` factual probes (5-fold CV, `~8,600–8,900` full-rank aligned corpus tokens) plus 1-shot behavioral steering across three pairs settled the mechanistic question cleanly:
- **Warm-started (`Qwen → Dream`):** Zero-rotation `identity` peaked at **Layer 23 (`25.0%` factual flips, `95% CI [12.5%, 37.5%]`, `p = 0.002` vs. random orthogonal)** and shifted 1-shot conciseness steering by **`+9.0` words (`10.25` vs. `19.25` words, `p = 0.000`)** — yet every learned rotation or ridge map (`corpus_procrustes 0.0%`, `contrastive_procrustes 5.0%`, `lowrank_ridge 2.5%`) failed.
- **From-scratch (`Llama-3 → LLaDA` and cross-tokenizer `Qwen → LLaDA`):** Factual transfer collapsed to **`0.0%` (`Llama-3 → LLaDA`)** and **`2.5%` (`Qwen → LLaDA`)**, with weak or null steering (`+1.75` words `p = 0.008` on `Llama-3 → LLaDA`, null on `Qwen → LLaDA`).

---

## 6. Bottom Line & Final Verdict

Three clear, durable conclusions close out this experimental archive:
1. **Closed-form linear activation bridges do not cross independent training runs.** Layer 22–23 causal transfer is real inside warm-started weights (`Dream-7B ← Qwen2.5-7B`, `25.0%` flips at `L23`) and collapses on independently trained `LLaDA-8B` (`0.0–2.5%`); cross-paradigm latent bridges require learned nonlinear adapters rather than closed-form matrix rotations.
2. **Causal-boundary coupling works cleanly on bidirectional infill, and external strategy sketches break AR mode collapse on short constrained code — but bolting current open 7B–8B text diffusion models onto stronger AR models without training does not beat parameter-matched AR overall.** On multi-step logic (`S1..S7` schedules) and unmemorizable constructive synthesis, the weaker reasoning prior and choppier prose of current open text DLMs (`Dream-7B`, `LLaDA-8B`) outweigh their non-autoregressive exploration, anchoring the AR executor downward compared to solving directly with `Qwen-7B` or `Qwen-14B`.
3. **Where cross-paradigm coupling would actually clear the bar:** Beating strong parameter-matched AR baselines requires either pairing AR models with diffusion priors in modalities where diffusion is already frontier-class, or training lightweight cross-paradigm planners/adapters end-to-end rather than coupling frozen open text DLMs zero-shot.

---

### Explore the Code & Full Technical Notes
- **Repository:** [github.com/brendanchatt/ar-diffusion-tandem](https://github.com/brendanchatt/ar-diffusion-tandem)
- **Full Technical Paper Draft (all tables & raw stats):** [`PAPER_DRAFT.md`](PAPER_DRAFT.md)
- **Non-ML Technical Companion Explainer:** [`EXPLAINER.md`](EXPLAINER.md)
