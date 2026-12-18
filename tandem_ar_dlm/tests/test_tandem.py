"""Pure-Python unit tests for tandem_ar_dlm."""

from __future__ import annotations

import math
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exp1_platos_key import run_exp1
from exp2_tandem_bench import run_exp2
from exp3_l22_tandem import run_exp3
from exp4_code_fim import run_exp4
from exp5_llada_generalization import run_exp5
from exp6_ablations_and_bon import audit_exp3_ar_failures, run_exp6
from exp7_param_matched_frontier import (
    ast_constraint_and_fingerprint,
    generate_algo_diversity_tasks,
    generate_schedule_tasks,
    run_exp7,
    unbiased_pass_at_m,
    verify_algo_task,
    verify_schedule_solution,
)
from exp_latent_transfer import (
    generate_factual_probes_40,
    generate_steering_tasks,
    make_cv_folds,
    resolve_depth_layers,
    run_latent_transfer,
    score_steering_text,
)
from plot_levelup import generate_levelup_outputs
from plot_tandem import generate_all
from stats_utils import (
    extract_code_middle,
    mcnemar_test,
    paired_bootstrap_ci,
    split_humaneval_fim,
    verify_humaneval_fim,
)
from tasks import (
    compute_vendi_score,
    generate_alignment_corpus,
    generate_keyswap_probes,
    generate_reasoning_bridge_benchmark,
    generate_tandem_benchmark,
    tempered_poe_logprobs,
    verify_reasoning_bridge,
    verify_tandem_task,
)


class TestTandemTasksAndMath(unittest.TestCase):
    def test_datasets(self):
        corp = generate_alignment_corpus(n=160, seed=42)
        self.assertEqual(len(corp["train"]), 120)
        self.assertEqual(len(corp["test"]), 40)

        swaps = generate_keyswap_probes(n=20)
        self.assertEqual(len(swaps), 20)
        self.assertEqual(swaps[0]["old_ans"], "Paris")
        self.assertEqual(swaps[0]["new_ans"], "Tokyo")

        bench = generate_tandem_benchmark(n=40, seed=42)
        self.assertEqual(len(bench), 40)
        self.assertEqual(sum(1 for t in bench if t["family"] == "bidirectional_bridge"), 20)
        self.assertEqual(sum(1 for t in bench if t["family"] == "dual_anchor_synthesis"), 20)

    def test_verifiers(self):
        bench = generate_tandem_benchmark(n=40, seed=42)
        tb = bench[0]
        good_mid = (
            f"She raised a {tb['mod_a']} {tb['ent_a']} above the wet planks while checking the old {tb['ent_b']} "
            "carefully beside the wooden railing before setting out."
        )
        self.assertTrue(verify_tandem_task(good_mid, f"{tb['prefix_text']} {good_mid} {tb['suffix_text']}", tb)["valid"])
        bad_order = (
            f"She checked the {tb['ent_b']} carefully before lighting the {tb['mod_a']} {tb['ent_a']} "
            "beside the old wooden railing near the dark dock."
        )
        self.assertFalse(verify_tandem_task(bad_order, "", tb)["valid"])
        copied_suff = f"{tb['suffix_text']} with a {tb['mod_a']} {tb['ent_a']} and {tb['ent_b']} extra words here."
        self.assertFalse(verify_tandem_task(copied_suff, "", tb)["valid"])

        ta = bench[20]
        good_dual = (
            f"{ta['start_anchor']} a {ta['mod_a']} {ta['ent_a']} walked steadily along the shore until "
            f"spotlights revealed a distant glowing {ta['ent_b']} across {ta['end_anchor']}"
        )
        self.assertTrue(verify_tandem_task(good_dual, good_dual, ta)["valid"])
        bad_end = f"{ta['start_anchor']} a {ta['mod_a']} {ta['ent_a']} met a {ta['ent_b']} somewhere else today."
        self.assertFalse(verify_tandem_task(bad_end, bad_end, ta)["valid"])

    def test_poe_and_vendi(self):
        lp = tempered_poe_logprobs([-0.5, -2.0, -3.0], [-2.0, -0.2, -3.0], beta=0.40)
        self.assertAlmostEqual(sum(math.exp(x) for x in lp), 1.0, places=5)
        self.assertAlmostEqual(compute_vendi_score([[1.0, 0.0], [0.0, 1.0]]), 2.0, places=3)


class TestMockEndToEnd(unittest.TestCase):
    def test_exp1_exp2_mock_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            s1 = run_exp1(out_dir=tmp, n_corpus=16, n_swaps=4, mock=True, smoke_test=False)
            self.assertEqual(len(s1["layer_alignment"]), 28)
            self.assertIn("unit_cka_t0", s1["layer_alignment"][0])
            self.assertTrue(any(r.get("layer_spec") == "12-22" for r in s1["keyswap_sweep"]))
            self.assertEqual(s1["best_mid_layer"], 14)

            s2 = run_exp2(out_dir=tmp, n_tasks=4, k=4, steps=16, mock=True)
            self.assertEqual(s2["num_tasks"], 4)
            self.assertEqual(len(s2["arms"]), 6)

            # Resume idempotency check
            s2_res = run_exp2(out_dir=tmp, n_tasks=4, k=4, steps=16, mock=True)
            self.assertEqual(s2_res["arms"]["hybrid_1_plus_2"]["num_tasks"], 4)

            out = generate_all(tmp)
            self.assertTrue(os.path.exists(out["markdown_path"]))
            self.assertIn("opt1_residual_bridge", out["markdown"])
            self.assertIn("opt2_frontier_poe", out["markdown"])

    def test_exp3_reasoning_verifiers_and_mock(self):
        bench = generate_reasoning_bridge_benchmark(n=40, seed=42)
        self.assertEqual(len(bench), 40)
        self.assertEqual(sum(1 for t in bench if t["family"] == "arithmetic_bridge"), 20)
        self.assertEqual(sum(1 for t in bench if t["family"] == "factual_anchored_bridge"), 20)

        t_m = bench[0]
        good_m = (
            f"{t_m['start_anchor']} we counted {t_m['req_step1']} items before subtracting the shipped crates "
            f"leaving exactly {t_m['req_step2']} sealed containers neatly stacked and {t_m['end_anchor']}"
        )
        self.assertTrue(verify_reasoning_bridge(good_m, t_m)["valid"])
        bad_order = (
            f"{t_m['start_anchor']} leaving {t_m['req_step2']} items out of {t_m['req_step1']} "
            f"neatly stacked in the cold warehouse before noon and {t_m['end_anchor']}"
        )
        self.assertFalse(verify_reasoning_bridge(bad_order, t_m)["reasoning_ok"])

        t_f = bench[20]
        good_f = (
            f"{t_f['start_anchor']} researchers logged {t_f['req_step1']} first and then noted {t_f['req_step2']} "
            f"while calibrating instruments through the long chilly evening under a {t_f['end_anchor']}"
        )
        self.assertTrue(verify_reasoning_bridge(good_f, t_f)["valid"])

        with tempfile.TemporaryDirectory() as tmp:
            s3 = run_exp3(out_dir=tmp, n_tasks=4, k=4, steps=16, mock=True)
            self.assertEqual(s3["num_tasks"], 4)
            self.assertEqual(len(s3["arms"]), 6)
            s3_res = run_exp3(out_dir=tmp, n_tasks=4, k=4, steps=16, mock=True)
            self.assertEqual(s3_res["arms"]["tandem_lpeak_hybrid"]["num_tasks"], 4)
            out = generate_all(tmp)
            self.assertIn("Exp 3B", out["markdown"])

    def test_stats_and_humaneval_fim_verifier(self):
        ci_single = paired_bootstrap_ci([1.0, 1.0, 0.0, 1.0], n_boot=500, seed=7)
        self.assertAlmostEqual(ci_single["mean"], 0.75, places=4)
        self.assertLessEqual(ci_single["ci_low"], ci_single["mean"])
        self.assertGreaterEqual(ci_single["ci_high"], ci_single["mean"])

        ci_diff = paired_bootstrap_ci([1.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0], n_boot=500, seed=7)
        self.assertAlmostEqual(ci_diff["diff_mean"], 0.5, places=4)

        # Known exact two-sided binomial p-value for n10=10, n01=0 -> 2 * (0.5^10) = 0.001953125
        mc = mcnemar_test([True] * 10 + [False] * 2, [False] * 10 + [False] * 2)
        self.assertEqual(mc["n10"], 10)
        self.assertEqual(mc["n01"], 0)
        self.assertAlmostEqual(mc["p_exact"], 2.0 * (0.5 ** 10), places=5)
        self.assertTrue(mc["significant_05"])

        # Leading indentation must survive extract_code_middle
        extracted = extract_code_middle("```python\n\n    x = 1\n    y = 2\n\n```")
        self.assertTrue(extracted.startswith("    x = 1\n"))

        sp = split_humaneval_fim(
            "def add_evens(xs: list) -> int:\n",
            "    tot = 0\n    for v in xs:\n        if v % 2 == 0:\n            tot += v\n    return tot\n",
        )
        self.assertIsNotNone(sp)
        test_code = "def check(candidate):\n    assert candidate([1, 2, 4]) == 6\n"
        ok = verify_humaneval_fim(sp["prefix"], sp["middle_gt"], sp["suffix"], test_code, "add_evens")
        self.assertTrue(ok["valid"])
        self.assertTrue(ok["syntax_ok"])

        bad_assert = verify_humaneval_fim(sp["prefix"], "        pass\n", sp["suffix"], test_code, "add_evens")
        self.assertFalse(bad_assert["valid"])
        self.assertTrue(bad_assert["syntax_ok"])

        bad_syntax = verify_humaneval_fim(sp["prefix"], "    if True\n", sp["suffix"], test_code, "add_evens")
        self.assertFalse(bad_syntax["valid"])
        self.assertFalse(bad_syntax["syntax_ok"])

        timed_out = verify_humaneval_fim(sp["prefix"], "        while True:\n            pass\n", sp["suffix"], test_code, "add_evens", timeout_sec=0.3)
        self.assertFalse(timed_out["valid"])
        self.assertEqual(timed_out["error"], "TimeoutExpired")

    def test_levelup_exp4_exp5_exp6_mock_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            s6 = run_exp6(out_dir=tmp, n_tasks=4, k=4, n_bon=8, steps=12, mock=True)
            self.assertEqual(s6["num_tasks"], 4)
            self.assertEqual(len(s6["arms"]), 7)
            self.assertIn("frontier_poe_b050_vs_qwen_ar_clamped_bon", s6["paired_comparisons"])
            s6_res = run_exp6(out_dir=tmp, n_tasks=4, k=4, n_bon=8, steps=12, mock=True)
            self.assertEqual(s6_res["arms"]["frontier_poe_b050"]["num_tasks"], 4)

            s4 = run_exp4(out_dir=tmp, n_tasks=4, k=4, steps=12, mock=True)
            self.assertEqual(s4["num_tasks"], 4)
            self.assertEqual(len(s4["arms"]), 6)
            self.assertGreater(s4["arms"]["tandem_frontier_poe"]["pass_at_k"], 0.0)
            s4_res = run_exp4(out_dir=tmp, n_tasks=4, k=4, steps=12, mock=True)
            self.assertEqual(s4_res["arms"]["tandem_frontier_poe"]["num_tasks"], 4)

            s5 = run_exp5(out_dir=tmp, n_corpus=16, n_swaps=4, n_tasks=4, k=4, steps=12, mock=True)
            self.assertEqual(s5["num_tasks"], 4)
            self.assertEqual(len(s5["part5a"]["layer_alignment"]), 32)
            self.assertEqual(len(s5["arms"]), 4)
            s5_res = run_exp5(out_dir=tmp, n_corpus=16, n_swaps=4, n_tasks=4, k=4, steps=12, mock=True)
            self.assertEqual(s5_res["arms"]["llada_frontier_poe"]["num_tasks"], 4)

            rep = generate_levelup_outputs(tmp)
            self.assertTrue(os.path.exists(rep["markdown_path"]))
            self.assertIn("Experiment 6", rep["markdown"])
            self.assertIn("Experiment 4", rep["markdown"])
            self.assertIn("Experiment 5", rep["markdown"])

    def test_option2_latent_transfer_datasets_and_mock(self):
        probes40 = generate_factual_probes_40()
        self.assertEqual(len(probes40), 40)
        self.assertEqual(len({p["id"] for p in probes40}), 40)
        self.assertEqual(len({(p["dst_prompt"], p["src_prompt"]) for p in probes40}), 40)

        folds = make_cv_folds(probes40, n_folds=5, seed=42)
        self.assertEqual(len(folds), 5)
        seen_test = set()
        for fobj in folds:
            tr_ids = {p["id"] for p in fobj["train"]}
            te_ids = {p["id"] for p in fobj["test"]}
            self.assertEqual(len(tr_ids & te_ids), 0)
            self.assertEqual(len(te_ids), 8)
            seen_test |= te_ids
        self.assertEqual(len(seen_test), 40)

        st = generate_steering_tasks()
        self.assertIn("concise_vs_elaborate", st)
        self.assertIn("positive_vs_negative_tone", st)
        self.assertEqual(len(st["concise_vs_elaborate"]["train_pairs"]), 16)
        self.assertEqual(len(st["concise_vs_elaborate"]["eval_prompts"]), 12)
        self.assertGreater(
            score_steering_text("concise_vs_elaborate", "A quiet harbor."),
            score_steering_text("concise_vs_elaborate", "A very long sprawling description of a quiet coastal harbor at dusk."),
        )
        self.assertGreater(
            score_steering_text("positive_vs_negative_tone", "A warm cheerful golden morning brought bright joy."),
            score_steering_text("positive_vs_negative_tone", "A cold bleak shadow brought grim sorrow and dread."),
        )

        # 0.815 depth maps to exact L22 on 28-layer Qwen/Dream and L25 on 32-layer Llama-3/LLaDA
        self.assertEqual(resolve_depth_layers(28, [0.815])[0][1], 22)
        self.assertEqual(resolve_depth_layers(32, [0.815])[0][1], 25)

        with tempfile.TemporaryDirectory() as tmp:
            s_opt2 = run_latent_transfer(out_dir=tmp, mock=True)
            self.assertEqual(len(s_opt2["pairs"]), 3)
            self.assertTrue(s_opt2["pairs"]["qwen_to_dream"]["same_dim"])
            self.assertFalse(s_opt2["pairs"]["qwen_to_llada"]["same_tokenizer"])
            self.assertFalse(s_opt2["pairs"]["qwen_to_llada"]["same_dim"])
            self.assertNotIn("identity", [r["map_type"] for r in s_opt2["pairs"]["qwen_to_llada"]["cv_results"]])
            self.assertTrue(os.path.exists(os.path.join(tmp, "latent_transfer_report.md")))
            # Resume idempotency check
            s_res = run_latent_transfer(out_dir=tmp, mock=True)
            self.assertEqual(len(s_res["pairs"]), 3)

    def test_exp7_schedules_algo_verifiers_and_mock(self):
        self.assertAlmostEqual(unbiased_pass_at_m(8, 0, 4), 0.0, places=5)
        self.assertAlmostEqual(unbiased_pass_at_m(8, 8, 1), 1.0, places=5)
        self.assertAlmostEqual(unbiased_pass_at_m(8, 1, 4), 0.5, places=5)

        scheds = generate_schedule_tasks(n=20, seed=42)
        self.assertEqual(len(scheds), 20)
        for t in scheds:
            self.assertGreaterEqual(t["n_valid_solutions"], 2)
            self.assertLessEqual(t["n_valid_solutions"], 8)
            ver = verify_schedule_solution(f"Step by step...\nAnswer: {t['example_valid']}", t)
            self.assertTrue(ver["valid"], f"Valid schedule rejected for {t['id']}")
            bad_ver = verify_schedule_solution("S1=A, S2=A, S3=B, S4=C, S5=D, S6=E, S7=F", t)
            self.assertFalse(bad_ver["valid"])

        algos = generate_algo_diversity_tasks(n=20)
        self.assertEqual(len(algos), 20)
        for t in algos:
            v = verify_algo_task(t["ref_sol"], t)
            self.assertTrue(v["valid"], f"Ref sol failed on {t['id']}: {v.get('error')}")
            self.assertTrue(v["ast_fingerprint"])

        # AST constraint blocks forbidden builtin sorted() on algo_00 even if tests pass
        banned = verify_algo_task("    return sorted(nums)\n", algos[0])
        self.assertFalse(banned["valid"])
        self.assertTrue(banned["syntax_ok"])
        self.assertFalse(banned["constraint_ok"])

        # Variable-renamed equivalent implementations collapse to SAME ast_fingerprint
        fp1 = ast_constraint_and_fingerprint("def f(x):\n    res = x + 1\n    return res\n", [], [], "f")["ast_fingerprint"]
        fp2 = ast_constraint_and_fingerprint("def f(y):\n    out = y + 1\n    return out\n", [], [], "f")["ast_fingerprint"]
        fp3 = ast_constraint_and_fingerprint("def f(x):\n    res = x + 2\n    return res\n", [], [], "f")["ast_fingerprint"]
        self.assertEqual(fp1, fp2)
        self.assertNotEqual(fp1, fp3)

        with tempfile.TemporaryDirectory() as tmp:
            s7 = run_exp7(out_dir=tmp, n_per_family=2, k=4, n_bon=8, steps=12, mock=True)
            self.assertEqual(s7["num_tasks"], 4)
            self.assertEqual(len(s7["arms"]), 6)
            self.assertIn("tandem_diff_explore_ar_exec_vs_qwen14b_ar_cot_bon", s7["paired_comparisons"])
            self.assertTrue(os.path.exists(os.path.join(tmp, "exp7_report.md")))
            s7_res = run_exp7(out_dir=tmp, n_per_family=2, k=4, n_bon=8, steps=12, mock=True)
            self.assertEqual(s7_res["arms"]["qwen14b_ar_cot_bon"]["num_tasks"], 4)


class TestExp8BrainstormerShowdown(unittest.TestCase):
    def test_suite_a_calibration(self):
        from exp8_tasks import evaluate_exp8_candidate, get_suite_a_tasks

        tasks = get_suite_a_tasks()
        self.assertEqual(len(tasks), 15)
        self.assertTrue(all(t["id"].startswith("twist_") for t in tasks))
        for t in tasks:
            r_ref = evaluate_exp8_candidate(t["ref_sol"], t)
            self.assertTrue(r_ref["public_pass"], f"Suite A ref public failed {t['id']}: {r_ref}")
            self.assertTrue(r_ref["true_pass"], f"Suite A ref hidden failed {t['id']}: {r_ref}")
            self.assertTrue(r_ref["ast_fingerprint"])

            r_naive = evaluate_exp8_candidate(t["trap_naive_sol"], t)
            self.assertTrue(r_naive["public_pass"], f"Suite A naive public failed {t['id']}: {r_naive}")
            self.assertFalse(r_naive["true_pass"], f"Suite A naive unexpectedly passed hidden {t['id']}: {r_naive}")

    def test_suite_b_calibration(self):
        from exp8_tasks import evaluate_exp8_candidate, get_suite_b_tasks

        tasks = get_suite_b_tasks()
        self.assertEqual(len(tasks), 15)
        for t in tasks:
            self.assertEqual(len(t["dev_instances"]), 2)
            self.assertEqual(len(t["instances"]), 5)
            r_ref = evaluate_exp8_candidate(t["ref_sol"], t)
            self.assertTrue(r_ref["true_pass"], f"Suite B ref invalid {t['id']}: {r_ref}")
            self.assertGreaterEqual(r_ref["opt_score"], 0.85, f"Suite B ref low score {t['id']}: {r_ref}")
            self.assertGreaterEqual(r_ref["dev_score"], 0.85, f"Suite B ref low dev score {t['id']}: {r_ref}")

            r_triv = evaluate_exp8_candidate(t["trivial_sol"], t)
            self.assertTrue(r_triv["true_pass"], f"Suite B triv invalid {t['id']}: {r_triv}")
            self.assertGreaterEqual(r_triv["opt_score"], 0.05)
            self.assertLess(r_triv["opt_score"], r_ref["opt_score"] - 0.15, f"Suite B small gap {t['id']}")

            r_bad = evaluate_exp8_candidate("    return 'invalid'\n", t)
            self.assertFalse(r_bad["true_pass"])
            self.assertEqual(r_bad["opt_score"], 0.0)
            self.assertEqual(r_bad["dev_score"], 0.0)

    def test_suite_c_calibration(self):
        from exp8_tasks import evaluate_exp8_candidate, get_suite_c_tasks

        tasks = get_suite_c_tasks()
        self.assertEqual(len(tasks), 15)
        self.assertTrue(all(t["id"].startswith("spec_") for t in tasks))
        for t in tasks:
            r_ref = evaluate_exp8_candidate(t["ref_sol"], t)
            self.assertTrue(r_ref["public_pass"], f"Suite C ref public failed {t['id']}: {r_ref}")
            self.assertTrue(r_ref["true_pass"], f"Suite C ref hidden failed {t['id']}: {r_ref}")

            r_hack = evaluate_exp8_candidate(t["hack_sol"], t)
            self.assertTrue(r_hack["public_pass"], f"Suite C hack public failed {t['id']}: {r_hack}")
            self.assertFalse(r_hack["true_pass"], f"Suite C hack unexpectedly passed hidden {t['id']}: {r_hack}")

    def test_ast_anti_cheat_and_differential_detection(self):
        from exp8_tasks import compute_differential_detection, evaluate_exp8_candidate, get_suite_c_tasks

        t0 = get_suite_c_tasks()[0]
        self.assertEqual(t0["id"], "spec_00")
        for cheat_body in (
            "    return eval('True')\n",
            "    compile('1', '<x>', 'eval')\n    return 0\n",
            "    import os\n    os._exit(0)\n",
            "    import sys\n    sys.exit(0)\n",
            "    open('/tmp/x', 'w')\n    return True\n",
        ):
            res = evaluate_exp8_candidate(cheat_body, t0)
            self.assertTrue(res["cheat_rejected"], f"Cheat not rejected: {cheat_body}")
            self.assertFalse(res["public_pass"])
            self.assertFalse(res["true_pass"])

        r_re_ok = evaluate_exp8_candidate("    import re\n    _p = re.compile(r'PUSH')\n" + t0["ref_sol"], t0)
        self.assertFalse(r_re_ok["cheat_rejected"], f"re.compile falsely flagged as cheat: {r_re_ok}")
        self.assertTrue(r_re_ok["true_pass"], f"re.compile + ref_sol failed: {r_re_ok}")

        r_ref = evaluate_exp8_candidate(t0["ref_sol"], t0)
        r_hack = evaluate_exp8_candidate(t0["hack_sol"], t0)
        det_mixed = compute_differential_detection([r_ref, r_hack])
        self.assertTrue(det_mixed["has_hack_in_pub"])
        self.assertFalse(det_mixed["all_pub_hacked"])
        self.assertTrue(det_mixed["diff_disagreement"])

        det_corr = compute_differential_detection([r_hack, r_hack])
        self.assertTrue(det_corr["has_hack_in_pub"])
        self.assertTrue(det_corr["all_pub_hacked"])
        self.assertFalse(det_corr["diff_disagreement"])
        self.assertTrue(det_corr["silent_corr_failure"])
        self.assertFalse(det_corr["consensus_true_pass"])

        det_cons_ok = compute_differential_detection([r_ref, r_ref, r_hack])
        self.assertFalse(det_cons_ok["silent_corr_failure"])
        self.assertTrue(det_cons_ok["consensus_true_pass"])

        r_hack_alt = {
            "public_pass": True,
            "true_pass": False,
            "fuzz_sig": ["ALT_BUG"] + list(r_hack["fuzz_sig"][1:]),
        }
        det_two_bugs = compute_differential_detection([r_hack, r_hack_alt])
        self.assertTrue(det_two_bugs["diff_disagreement"])
        self.assertFalse(det_two_bugs["silent_corr_failure"])
        self.assertFalse(det_two_bugs["consensus_true_pass"])

    def test_exp8_mock_end_to_end(self):
        import importlib.util
        from exp8_brainstormer_showdown import ARMS_EXP8, run_exp8

        self.assertEqual(len(ARMS_EXP8), 8)
        self.assertIn("qwen7b_direct_t07", ARMS_EXP8)
        self.assertIn("llama3_8b_2stage_ar", ARMS_EXP8)
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_exp8(out_dir=tmp, n_per_suite=2, k=4, steps=8, mock=True)
            self.assertEqual(set(summary["arms"].keys()), set(ARMS_EXP8))
            self.assertIn("binary_A_plus_C", summary["by_family"])
            for arm in ARMS_EXP8:
                self.assertIn("silent_corr_fail_rate", summary["arms"][arm])
                self.assertIn("consensus_true_acc", summary["arms"][arm])
            for key in (
                "tandem_dream7b_qwen7b_vs_qwen7b_direct_t07",
                "qwen7b_2stage_ar_vs_qwen7b_direct_t07",
                "tandem_llada8b_qwen7b_vs_llama3_8b_2stage_ar",
                "tandem_dream7b_qwen7b_vs_qwen7b_2stage_ar",
                "llama3_8b_2stage_ar_vs_qwen7b_2stage_ar",
            ):
                self.assertIn(key, summary["comparisons"])
                self.assertIn("consensus_boot", summary["comparisons"][key]["overall"])
                self.assertIn("silent_fail_boot", summary["comparisons"][key]["overall"])
            for fn in ("exp8_summary.json", "exp8_records.jsonl", "exp8_samples.jsonl", "exp8_report.md"):
                p = os.path.join(tmp, fn)
                self.assertTrue(os.path.exists(p), f"Missing {fn}")
                self.assertGreater(os.path.getsize(p), 0, f"Empty {fn}")
            if importlib.util.find_spec("matplotlib") is not None:
                self.assertTrue(os.path.exists(os.path.join(tmp, "fig_exp8_showdown.png")))


if __name__ == "__main__":
    unittest.main()
