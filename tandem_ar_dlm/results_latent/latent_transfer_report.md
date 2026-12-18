# Option 2: Cross-Paradigm & Cross-Tokenizer Latent Transfer Report

## qwen_to_dream (`Qwen/Qwen2.5-7B-Instruct` -> `Dream-org/Dream-v0-Instruct-7B` | warm_started=True, same_tok=True, peak depth=0.85 [L23->L23])

| Rel Depth | Map Type | Flip All | 95% CI | Flip Cond | Coherence |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0.500 (L14->L14) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.500 (L14->L14) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.500 (L14->L14) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.500 (L14->L14) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.500 (L14->L14) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.650 (L18->L18) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.650 (L18->L18) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.650 (L18->L18) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.650 (L18->L18) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.650 (L18->L18) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.750 (L20->L20) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.750 (L20->L20) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.750 (L20->L20) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.750 (L20->L20) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.750 (L20->L20) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.815 (L22->L22) | identity | 0.2000 | [0.075, 0.325] | 0.2059 | 1.0000 |
| 0.815 (L22->L22) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.815 (L22->L22) | contrastive_procrustes | 0.0250 | [0.000, 0.075] | 0.0294 | 1.0000 |
| 0.815 (L22->L22) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 1.0000 |
| 0.815 (L22->L22) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.850 (L23->L23) | identity | 0.2500 | [0.125, 0.375] | 0.2353 | 1.0000 |
| 0.850 (L23->L23) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.850 (L23->L23) | contrastive_procrustes | 0.0500 | [0.000, 0.125] | 0.0588 | 1.0000 |
| 0.850 (L23->L23) | lowrank_ridge | 0.0250 | [0.000, 0.075] | 0.0294 | 1.0000 |
| 0.850 (L23->L23) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.900 (L24->L24) | identity | 0.1250 | [0.025, 0.225] | 0.1176 | 0.9750 |
| 0.900 (L24->L24) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.900 (L24->L24) | contrastive_procrustes | 0.0250 | [0.000, 0.075] | 0.0294 | 1.0000 |
| 0.900 (L24->L24) | lowrank_ridge | 0.0250 | [0.000, 0.075] | 0.0294 | 0.9750 |
| 0.900 (L24->L24) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |

### Behavioral 1-Shot Steering Transfer

| Axis | Map Type | Delta (Pos - Neg) | Win Rate (Pos > Neg) |
| :--- | :--- | :---: | :---: |
| concise_vs_elaborate | identity | +9.0000 | 0.6667 |
| concise_vs_elaborate | contrastive_procrustes | +1.6667 | 0.4167 |
| concise_vs_elaborate | lowrank_ridge | +2.0000 | 0.4167 |
| concise_vs_elaborate | random_ortho | +2.8333 | 0.5833 |
| positive_vs_negative_tone | identity | +0.0327 | 0.0833 |
| positive_vs_negative_tone | contrastive_procrustes | -0.0164 | 0.0833 |
| positive_vs_negative_tone | lowrank_ridge | +0.0013 | 0.1667 |
| positive_vs_negative_tone | random_ortho | -0.0340 | 0.0833 |

## llama3_to_llada (`NousResearch/Meta-Llama-3-8B-Instruct` -> `GSAI-ML/LLaDA-8B-Instruct` | warm_started=False, same_tok=True, peak depth=0.75 [L23->L23])

| Rel Depth | Map Type | Flip All | 95% CI | Flip Cond | Coherence |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0.500 (L16->L16) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8250 |
| 0.500 (L16->L16) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8500 |
| 0.500 (L16->L16) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.500 (L16->L16) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.500 (L16->L16) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8750 |
| 0.650 (L20->L20) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8500 |
| 0.650 (L20->L20) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8500 |
| 0.650 (L20->L20) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.650 (L20->L20) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.650 (L20->L20) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.750 (L23->L23) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.750 (L23->L23) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8750 |
| 0.750 (L23->L23) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.750 (L23->L23) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.750 (L23->L23) | random_ortho | 0.0250 | [0.000, 0.075] | 0.0000 | 0.8500 |
| 0.815 (L25->L25) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8000 |
| 0.815 (L25->L25) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8000 |
| 0.815 (L25->L25) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9000 |
| 0.815 (L25->L25) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.815 (L25->L25) | random_ortho | 0.0250 | [0.000, 0.075] | 0.0000 | 0.8500 |
| 0.850 (L26->L26) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7250 |
| 0.850 (L26->L26) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7500 |
| 0.850 (L26->L26) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8750 |
| 0.850 (L26->L26) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.850 (L26->L26) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7000 |
| 0.900 (L28->L28) | identity | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7250 |
| 0.900 (L28->L28) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.6250 |
| 0.900 (L28->L28) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.6500 |
| 0.900 (L28->L28) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.3750 |
| 0.900 (L28->L28) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.6750 |

### Behavioral 1-Shot Steering Transfer

| Axis | Map Type | Delta (Pos - Neg) | Win Rate (Pos > Neg) |
| :--- | :--- | :---: | :---: |
| concise_vs_elaborate | identity | +2.8333 | 0.4167 |
| concise_vs_elaborate | contrastive_procrustes | +1.7500 | 0.6667 |
| concise_vs_elaborate | lowrank_ridge | -2.0833 | 0.2500 |
| concise_vs_elaborate | random_ortho | +0.1667 | 0.3333 |
| positive_vs_negative_tone | identity | -0.0805 | 0.0000 |
| positive_vs_negative_tone | contrastive_procrustes | +0.0161 | 0.2500 |
| positive_vs_negative_tone | lowrank_ridge | -0.0231 | 0.0833 |
| positive_vs_negative_tone | random_ortho | -0.0151 | 0.1667 |

## qwen_to_llada (`Qwen/Qwen2.5-7B-Instruct` -> `GSAI-ML/LLaDA-8B-Instruct` | warm_started=False, same_tok=False, peak depth=0.9 [L24->L28])

| Rel Depth | Map Type | Flip All | 95% CI | Flip Cond | Coherence |
| :---: | :--- | :---: | :---: | :---: | :---: |
| 0.500 (L14->L16) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.500 (L14->L16) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.500 (L14->L16) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.500 (L14->L16) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9250 |
| 0.650 (L18->L20) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8500 |
| 0.650 (L18->L20) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9000 |
| 0.650 (L18->L20) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.650 (L18->L20) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.750 (L20->L23) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7750 |
| 0.750 (L20->L23) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9500 |
| 0.750 (L20->L23) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.9750 |
| 0.750 (L20->L23) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8250 |
| 0.815 (L22->L25) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7000 |
| 0.815 (L22->L25) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8750 |
| 0.815 (L22->L25) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8750 |
| 0.815 (L22->L25) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.6750 |
| 0.850 (L23->L26) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7250 |
| 0.850 (L23->L26) | contrastive_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8250 |
| 0.850 (L23->L26) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.8250 |
| 0.850 (L23->L26) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7750 |
| 0.900 (L24->L28) | corpus_procrustes | 0.0000 | [0.000, 0.000] | 0.0000 | 0.5750 |
| 0.900 (L24->L28) | contrastive_procrustes | 0.0250 | [0.000, 0.075] | 0.0303 | 0.5750 |
| 0.900 (L24->L28) | lowrank_ridge | 0.0000 | [0.000, 0.000] | 0.0000 | 0.6000 |
| 0.900 (L24->L28) | random_ortho | 0.0000 | [0.000, 0.000] | 0.0000 | 0.7000 |

### Behavioral 1-Shot Steering Transfer

| Axis | Map Type | Delta (Pos - Neg) | Win Rate (Pos > Neg) |
| :--- | :--- | :---: | :---: |
| concise_vs_elaborate | contrastive_procrustes | -0.0833 | 0.4167 |
| concise_vs_elaborate | lowrank_ridge | -0.9167 | 0.2500 |
| concise_vs_elaborate | random_ortho | -2.0000 | 0.4167 |
| positive_vs_negative_tone | contrastive_procrustes | +0.0161 | 0.1667 |
| positive_vs_negative_tone | lowrank_ridge | +0.0010 | 0.1667 |
| positive_vs_negative_tone | random_ortho | -0.0475 | 0.0833 |
