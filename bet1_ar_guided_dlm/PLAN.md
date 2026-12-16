# Bet 1: AR-Guided Diffusion Language Models

## 1. Core Research Thesis
Use the **linearity** of frozen autoregressive (AR) LLMs—both **sequential causal coherence** and **linear latent geometry**—to guide the **imaginative abundance** (parallel, bidirectional, high-entropy exploration) of Diffusion Language Models (DLMs). The goal is a hybrid inference/steering method that **strictly pushes out the Coherence × Diversity ("Validity × Abundance") Pareto frontier** beyond both pure AR models (which suffer from left-to-right myopia and mode collapse) and pure DLMs (which struggle with strict multi-step causal dependencies).

---

## 2. Literature Positioning (Late 2026) — Why This Is Not Incremental
- **vs. PoE-Bridge (2026):** PoE-Bridge uses a DLM merely as a fast parallel drafter to approximate a target AR model's distribution (~95% of AR), inheriting AR mode collapse and left-to-right myopia. **We invert the hierarchy:** the DLM owns early global and structural exploration, while the AR model acts as a phase-scheduled causal stabilizer.
- **vs. TAPS (2026) & ReMDM:** TAPS injects blind early perturbations for diversity without a causal verifier; ReMDM remasks based on the DLM's *own* token confidence, which frequently misses left-to-right logical contradictions. **We use AR causal surprisal/consistency** to determine *where* and *when* remasking or steering occurs.
- **vs. STAR-LDM (`arXiv:2602.20528`):** STAR-LDM runs in the reverse direction (latent diffusion planning for an AR decoder) and requires architectural coupling/training. Our approach keeps frozen off-the-shelf models.
- **vs. Plato's Key (Nov 2026) & DLM Activation Steering (Petruzzi et al. Dec 2026; Zhou et al. May 2026):** Stage 2 bridges cross-paradigm linear representation geometry (AR → DLM latent transfer) with functional, phase-scheduled denoising guidance.

---

## 3. Two Complementary Mechanisms

### Mechanism A: Sequential Linearity — Phase-Scheduled AR-Surprisal Remasking & Causal Anchoring
Exploit the temporal division of labor in masked/discrete diffusion (`t` from 1 → 0):
- **Phase 1 (Early `t`, High Abundance):** Let the DLM unmask freely (optionally with early branching) to establish diverse global skeletons and satisfy bidirectional/future constraints. Keep AR guidance weight $\lambda(t) \approx 0$ early on to prevent premature AR mode collapse.
- **Phase 2 (Mid-to-Late `t`, Linear Causal Stabilization):** Score partially unmasked or drafted spans with a frozen AR LLM using per-token causal surprisal:
  $$s_i = -\log p_{\text{AR}}(x_i \mid x_{<i})$$
  (or causal contradiction relative to DLM confidence). Selectively **remask high-conflict tokens**—or apply KL-bounded AR logit guidance strictly at causal break points—while keeping global creative/structural anchors locked.

### Mechanism B: Geometric Linearity — Cross-Paradigm Latent Procrustes Bridge
- Compute a closed-form **Orthogonal Procrustes rotation + global scale** mapping AR hidden states or linear steering directions directly into DLM denoising trajectories across `(layer, t)`.
- **Natural lineage ablation:**
  - *Shared lineage:* **Dream-7B ↔ Qwen2.5-7B** (shared initialization & tokenizer)
  - *Independent training:* **LLaDA-8B ↔ Llama-3.1-8B / Qwen2.5-7B** (trained from scratch with distinct architectures/tokenizers)

---

## 4. Zero-Noise Evaluation Suite (Pareto Frontier Metrics)
Avoid vague aesthetic-only metrics; benchmark directly on **Validity × Abundance**:
1. **Reasoning × Solution Diversity:** `Pass@k` and `Unique-Valid-Solutions@k` (distinct valid trajectories clustered by semantic/structural diversity or Vendi Score) on verifiable reasoning, planning, and coding tasks (e.g., Countdown, GSM8K/MATH, LiveCodeBench, multi-step planning).
2. **Bidirectional Global Constraints + Causal Coherence:** Constrained infilling, fixed-ending/midpoint narrative or code generation, and reversal/constraint-satisfaction puzzles where pure AR fails future constraints and pure DLM drifts causally.
3. **Controlled Creative Abundance:** Constraint Satisfaction × Semantic Diversity (`Vendi Score` / `Distinct-n`) compared directly against:
   - Pure AR (temperature / top-p sweep)
   - Pure DLM (temperature / remasking sweep)
   - TAPS
   - PoE-Bridge

---

## 5. 1-Day Falsification Experiment (Go/No-Go Gate)
- **Models:** Start with `Dream-7B-Instruct` + `Qwen2.5-7B-Instruct` (shared tokenizer for zero-friction Phase 1 prototyping), plus `LLaDA-8B-Instruct` as an independently trained DLM check.
- **Benchmark slice:** 50–100 prompts across one verifiable bidirectional-constraint task and one diverse-reasoning task (e.g., Countdown or multi-constraint planning).
- **Pass Criterion:** Phase-scheduled AR-guided remasking **strictly dominates** both Pure AR and Pure DLM Pareto curves (higher Validity at equal Diversity, or higher `Unique-Valid-Solutions@k` at equal compute).
- **Kill / Pivot Criterion:** If AR guidance merely slides along Pure AR's existing temperature curve (trading diversity for validity at the exact same rate), diagnose the bottleneck before scaling up—either refine the phase-separation schedule $\lambda(t)$ and anchor-locking logic, or pivot directly to Mechanism B.
