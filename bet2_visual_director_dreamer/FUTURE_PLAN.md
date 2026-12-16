# Bet 2 (Parked): Closed-Loop "Director + Dreamer" Over Visual/Video Diffusion

## 1. Core Thesis
Put a frozen autoregressive LLM/VLM (**Director**) in a **closed loop** with a visual or video diffusion model (**Dreamer**) at mid-trajectory semantic bifurcation points. Instead of locking every detail into a static prompt at $t=1$, the diffusion model explores rich, high-entropy stochastic visual proposals, and the AR model inspects emerging intermediate structure to linearly steer causal, physical, and compositional invariants without collapsing visual abundance.

---

## 2. Differentiation vs. 2025–2026 Literature
- **vs. Static Up-Front Prompting:** Current pipelines write a prompt before denoising starts and cannot adapt to or build upon unexpected visual structure invented mid-trajectory.
- **vs. Static Scalar Reward Steering (Feynman-Kac Steering, StitchVM):** Scalar reward models score/resample trajectories against a fixed objective; they cannot *read* emergent scene composition and perform structured causal reasoning or adaptive planning.
- **vs. Geometric CFG Tweaks (TCFG, DOG, CFG-OEC):** Purely local score/orthogonal adjustments improve sample fidelity/diversity statically, without introducing closed-loop semantic or temporal causal control.

---

## 3. Transferable Insights Expected from Bet 1
Bet 1 serves as the clean, fast, low-compute testbed for the theoretical core before paying pixel/video GPU costs:
1. **Phase-Separation Principle:** Free early global exploration at high noise (`t` large / early unmasking) followed by targeted linear causal anchoring at mid-to-late `t` (without crushing global diversity).
2. **Pareto Evaluation Methodology:** Benchmarking **Causal/Constraint Validity × Abundance (Vendi Score / Unique Valid Solutions)** rather than trading one blindly for the other or relying on noisy human preference alone.

---

## 4. Candidate Mechanisms & Non-Vibes Benchmarks
- **Bifurcation-Point Tweedie Previews:** At high-to-mid noise steps, branch trajectories briefly; use the AR VLM/LLM to read emerging objects/layouts from clean estimates and inject targeted compositional/causal constraints for the remaining steps (leaving unconstrained visual details free).
- **Chunk-Boundary Video/World-Model Planning:** At chunk boundaries in autoregressive/streaming video diffusion, let the diffusion backbone generate rich environmental surprises and have the AR Director enforce long-horizon object permanence, narrative causality, and physics.
- **Non-Vibes Evaluation:** Measure **Causal/Physical Consistency × Visual Diversity** (`Vendi` / `DreamSim` diversity across valid generations) on multi-scene visual storytelling, complex spatial constraint satisfaction, and long-horizon video continuity.

---

## 5. Trigger to Resume
Revisit this track once:
1. Bet 1's phase-scheduled guidance theory is validated (or cleanly refined) in text DLMs, **or**
2. Sufficient multi-GPU compute is allocated to run multi-branch image/video diffusion sweeps cleanly.
