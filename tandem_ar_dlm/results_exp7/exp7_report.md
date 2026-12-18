# Experiment 7: Parameter-Matched 7B+7B Tandem vs. 14B AR Flagship

| Arm | Pass@1 | Pass@2 | Pass@4 | Pass@k | Unique Valid@k | Vendi(Valid) | Valid x Div | Mean NFE | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen14b_ar_cot` | 0.5156 | 0.6679 | 0.7796 | 0.8500 | 2.0000 | 0.9107 | 0.7741 | 264.6 | 5.081 |
| `qwen14b_ar_cot_bon` | 0.5156 | 0.6580 | 0.7464 | 0.7750 | 2.0000 | 0.8332 | 0.6457 | 529.6 | 10.057 |
| `qwen7b_ar_cot` | 0.5531 | 0.6688 | 0.7879 | 0.9000 | 2.1000 | 0.9795 | 0.8815 | 203.5 | 2.141 |
| `dream7b_dlm` | 0.0906 | 0.1321 | 0.1686 | 0.2000 | 0.4250 | 0.2082 | 0.0416 | 25.0 | 0.998 |
| `tandem_frontier_poe_global` | 0.0844 | 0.1098 | 0.1318 | 0.1500 | 0.2500 | 0.1535 | 0.0230 | 50.0 | 2.030 |
| `tandem_diff_explore_ar_exec` | 0.4219 | 0.5295 | 0.6314 | 0.7250 | 2.7250 | 0.8317 | 0.6030 | 229.2 | 2.963 |

- `tandem_frontier_poe_global_vs_qwen14b_ar_cot`: Pass@k McNemar p=0.0000 (n10=0, n01=28), Unique Valid diff=-1.750 [-2.150, -1.350]
- `tandem_frontier_poe_global_vs_qwen14b_ar_cot_bon`: Pass@k McNemar p=0.0000 (n10=0, n01=25), Unique Valid diff=-1.750 [-2.225, -1.275]
- `tandem_frontier_poe_global_vs_qwen7b_ar_cot`: Pass@k McNemar p=0.0000 (n10=0, n01=30), Unique Valid diff=-1.850 [-2.350, -1.375]
- `tandem_frontier_poe_global_vs_dream7b_dlm`: Pass@k McNemar p=0.6875 (n10=2, n01=4), Unique Valid diff=-0.175 [-0.450, +0.050]
- `tandem_diff_explore_ar_exec_vs_qwen14b_ar_cot`: Pass@k McNemar p=0.3018 (n10=5, n01=10), Unique Valid diff=+0.725 [+0.025, +1.500]
- `tandem_diff_explore_ar_exec_vs_qwen14b_ar_cot_bon`: Pass@k McNemar p=0.7905 (n10=6, n01=8), Unique Valid diff=+0.725 [-0.050, +1.525]
- `tandem_diff_explore_ar_exec_vs_qwen7b_ar_cot`: Pass@k McNemar p=0.0654 (n10=2, n01=9), Unique Valid diff=+0.625 [-0.025, +1.325]
- `tandem_diff_explore_ar_exec_vs_dream7b_dlm`: Pass@k McNemar p=0.0000 (n10=21, n01=0), Unique Valid diff=+2.300 [+1.625, +3.000]
