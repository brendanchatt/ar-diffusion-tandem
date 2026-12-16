"""Unit and end-to-end mock tests for the Bet 1 falsification pipeline."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metrics import compute_vendi_score  # noqa: E402
import plot_pareto  # noqa: E402
import run_falsification  # noqa: E402
from samplers import align_shifted_logits_list  # noqa: E402
from tasks import (  # noqa: E402
    canonicalize_ast,
    find_countdown_solutions,
    generate_countdown_dataset,
    generate_infill_dataset,
    verify_countdown,
    verify_infill,
)


class TestCountdownTask(unittest.TestCase):
    def test_generate_countdown_dataset_has_6_plus_solutions(self) -> None:
        ds = generate_countdown_dataset(n=10, seed=42)
        self.assertEqual(len(ds), 10)
        for item in ds:
            sols = find_countdown_solutions(item["numbers"], item["target"], min_stop=6)
            self.assertGreaterEqual(len(sols), 6, f"Failed for {item['id']}")
            for expr in sols:
                ver = verify_countdown(f"\\boxed{{{expr}}}", item["numbers"], item["target"])
                self.assertTrue(ver["valid"], f"Solver expr invalid: {expr} ({ver})")

    def test_verify_countdown_canonicalization_and_edge_cases(self) -> None:
        c1 = canonicalize_ast(ast.parse("(2 + 3) * 5", mode="eval"))
        c2 = canonicalize_ast(ast.parse("5 * (3 + 2)", mode="eval"))
        self.assertEqual(c1, c2)

        nums = [2, 3, 5, 10]
        target = 25

        # Extraction from \boxed and Answer:
        r_box = verify_countdown("Reasoning... \\boxed{(2+3)*5 = 25}", nums, target)
        self.assertTrue(r_box["valid"])
        r_ans = verify_countdown("Step 1...\nAnswer: 5 * (3 + 2)", nums, target)
        self.assertTrue(r_ans["valid"])
        self.assertEqual(r_box["canonical_expr"], r_ans["canonical_expr"])

        # Reusing a number more than allowed
        r_reuse = verify_countdown("\\boxed{5 * 5}", nums, target)
        self.assertFalse(r_reuse["valid"])
        self.assertIn("invalid_number_usage", r_reuse["reason"])

        # Division by zero
        r_div0 = verify_countdown("\\boxed{10 / (5 - 5)}", nums, target)
        self.assertFalse(r_div0["valid"])
        self.assertEqual(r_div0["reason"], "division_by_zero")

        # Disallowed AST / code injection
        r_inj = verify_countdown("Answer: __import__('os').system('ls')", nums, target)
        self.assertFalse(r_inj["valid"])

        # Single number without operation
        r_single = verify_countdown("Answer: 25", [25, 1, 2, 3], 25)
        self.assertFalse(r_single["valid"])


class TestInfillTask(unittest.TestCase):
    def test_generate_and_verify_infill(self) -> None:
        ds = generate_infill_dataset(n=10, seed=42)
        self.assertEqual(len(ds), 10)
        item = ds[0]
        opening = item["opening"]
        closing = item["closing"]
        k1, k2, k3 = item["required_keywords"]

        good_para = (
            f"{opening} Along the quiet path, {k1} drifted past the old stone wall while "
            f"someone carried a {k2} carefully through the narrow courtyard before the {k3} "
            f"shifted unexpectedly in the cool night air as distant shadows faded. {closing}"
        )
        res_good = verify_infill(good_para, item)
        self.assertTrue(res_good["valid"], f"Expected valid, got {res_good}")
        self.assertAlmostEqual(res_good["constraint_score"], 1.0)

        # Missing keyword
        bad_kw = good_para.replace(k3, "stone")
        res_kw = verify_infill(bad_kw, item)
        self.assertFalse(res_kw["valid"])
        self.assertFalse(res_kw["details"]["all_keywords"])

        # Too short (word budget violation)
        short_para = f"{opening} {k1} {k2} {k3}. {closing}"
        res_short = verify_infill(short_para, item)
        self.assertFalse(res_short["valid"])
        self.assertFalse(res_short["details"]["in_word_budget"])

        # Repetitive loop
        loop_words = "the brass key turned softly " * 12
        rep_para = f"{opening} {k1} {k2} {k3} {loop_words} {closing}"
        res_rep = verify_infill(rep_para, item)
        self.assertFalse(res_rep["valid"])
        self.assertFalse(res_rep["details"]["no_repetition"])


class TestMetricsAndSamplers(unittest.TestCase):
    def test_vendi_score_invariants(self) -> None:
        # Identical unit vectors -> 1.0
        same = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        self.assertAlmostEqual(compute_vendi_score(same), 1.0, places=5)

        # Orthonormal vectors -> k
        ortho = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        self.assertAlmostEqual(compute_vendi_score(ortho), 4.0, places=5)

        # Intermediate correlation -> strictly between 1 and k
        mixed = [
            [1.0, 0.0],
            [0.8, 0.6],
            [0.0, 1.0],
        ]
        v_mixed = compute_vendi_score(mixed)
        self.assertGreater(v_mixed, 1.0)
        self.assertLess(v_mixed, 3.0)

    def test_align_shifted_logits_list(self) -> None:
        raw = [
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
            [7.0, 8.0],
        ]
        aligned = align_shifted_logits_list(raw)
        self.assertEqual(len(aligned), len(raw))
        self.assertEqual(aligned[0], raw[0])
        for i in range(1, len(raw)):
            self.assertEqual(aligned[i], raw[i - 1])


class TestEndToEndMockPipeline(unittest.TestCase):
    def test_mock_smoke_test_and_resume_idempotency(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            summary1 = run_falsification.main(
                ["--mock", "--smoke-test", "--output-dir", str(out_dir)]
            )
            self.assertIn("countdown", summary1["results"])
            self.assertIn("infill", summary1["results"])
            self.assertTrue((out_dir / "summary.json").exists())

            countdown_jsonl = out_dir / "countdown_ar_guided_dlm.jsonl"
            self.assertTrue(countdown_jsonl.exists())
            lines_before = countdown_jsonl.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines_before), 3)

            # Re-run to verify resume does not duplicate JSONL lines
            summary2 = run_falsification.main(
                ["--mock", "--smoke-test", "--output-dir", str(out_dir)]
            )
            lines_after = countdown_jsonl.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines_after), 3)
            self.assertEqual(
                summary1["results"]["countdown"]["ar_guided_dlm"]["pass_at_1"],
                summary2["results"]["countdown"]["ar_guided_dlm"]["pass_at_1"],
            )

            # Verify summary.json parses cleanly and plot_pareto runs cleanly
            loaded = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["config"]["num_prompts"], 3)
            plot_pareto.main(["--output-dir", str(out_dir)])


if __name__ == "__main__":
    unittest.main()
