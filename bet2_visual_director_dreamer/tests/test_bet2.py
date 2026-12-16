"""Unit and end-to-end mock tests for the Bet 2 falsification suite."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion_runner import tweedie_x0_scalar  # noqa: E402
from director import build_soft_mask_2d, parse_director_response  # noqa: E402
from metrics import compute_vendi_score  # noqa: E402
import plot_bet2  # noqa: E402
import run_bet2  # noqa: E402
from tasks import (  # noqa: E402
    apply_nms,
    evaluate_compositional_predicates,
    generate_compositional_dataset,
)


class TestCompositionalTasks(unittest.TestCase):
    def test_generate_compositional_dataset(self) -> None:
        ds = generate_compositional_dataset(n=30, seed=42)
        self.assertEqual(len(ds), 30)
        spatial = [x for x in ds if x["family"] == "spatial_binding"]
        counting = [x for x in ds if x["family"] == "counting"]
        self.assertEqual(len(spatial), 20)
        self.assertEqual(len(counting), 10)
        for item in ds:
            self.assertEqual(len(item["objects"]), 2)
            a, b = item["objects"]
            self.assertNotEqual(a["label"], b["label"])
            self.assertNotEqual(a["color"], b["color"])
            self.assertIn("checklist_text", item)

    def test_nms_and_predicate_evaluator(self) -> None:
        boxes = [
            [0.10, 0.20, 0.30, 0.50],
            [0.11, 0.21, 0.31, 0.51],  # heavy overlap -> suppressed
            [0.60, 0.20, 0.85, 0.55],  # distinct
        ]
        scores = [0.9, 0.7, 0.8]
        kept = apply_nms(boxes, scores, iou_thresh=0.5)
        self.assertEqual(kept, [0, 2])

        ds = generate_compositional_dataset(n=30, seed=42)
        spatial_left = next(
            x for x in ds if x["relation"] and x["relation"]["type"] == "left_of"
        )
        subj = spatial_left["objects"][0]
        obj = spatial_left["objects"][1]

        # Valid left_of + valid colors
        dets_ok = {
            subj["label"]: [{"box": [0.1, 0.3, 0.3, 0.7], "score": 0.9}],
            obj["label"]: [{"box": [0.6, 0.3, 0.8, 0.7], "score": 0.9}],
        }
        cprobs_ok = {
            subj["label"]: [{subj["color"]: 0.9, subj["alt_color"]: 0.1}],
            obj["label"]: [{obj["color"]: 0.9, obj["alt_color"]: 0.1}],
        }
        res_ok = evaluate_compositional_predicates(dets_ok, cprobs_ok, spatial_left)
        self.assertTrue(res_ok["valid"])
        self.assertAlmostEqual(res_ok["predicate_score"], 1.0)

        # Swapped left/right fails relation
        dets_swapped = {
            subj["label"]: [{"box": [0.65, 0.3, 0.85, 0.7], "score": 0.9}],
            obj["label"]: [{"box": [0.1, 0.3, 0.3, 0.7], "score": 0.9}],
        }
        res_rel_fail = evaluate_compositional_predicates(dets_swapped, cprobs_ok, spatial_left)
        self.assertFalse(res_rel_fail["valid"])
        self.assertFalse(res_rel_fail["checks"]["relation_left_of"])

        # Color swap fails color check
        cprobs_bad_color = {
            subj["label"]: [{subj["color"]: 0.2, subj["alt_color"]: 0.8}],
            obj["label"]: [{obj["color"]: 0.9, obj["alt_color"]: 0.1}],
        }
        res_col_fail = evaluate_compositional_predicates(dets_ok, cprobs_bad_color, spatial_left)
        self.assertFalse(res_col_fail["valid"])
        self.assertFalse(res_col_fail["checks"][f"color_{subj['label']}"])

        # Exact counting check
        counting_item = next(x for x in ds if x["family"] == "counting")
        c_subj = counting_item["objects"][0]
        c_obj = counting_item["objects"][1]
        n_exp = c_subj["expected_count"]
        dets_count_ok = {
            c_subj["label"]: [{"box": [0.1 * i, 0.2, 0.1 * i + 0.08, 0.5], "score": 0.8} for i in range(n_exp)],
            c_obj["label"]: [{"box": [0.7, 0.2, 0.9, 0.5], "score": 0.9}],
        }
        cprobs_count_ok = {
            c_subj["label"]: [{c_subj["color"]: 0.9, c_subj["alt_color"]: 0.1} for _ in range(n_exp)],
            c_obj["label"]: [{c_obj["color"]: 0.9, c_obj["alt_color"]: 0.1}],
        }
        self.assertTrue(
            evaluate_compositional_predicates(dets_count_ok, cprobs_count_ok, counting_item)["valid"]
        )
        # Wrong count (off by 1) fails
        dets_count_bad = {
            c_subj["label"]: dets_count_ok[c_subj["label"]][:-1],
            c_obj["label"]: dets_count_ok[c_obj["label"]],
        }
        self.assertFalse(
            evaluate_compositional_predicates(dets_count_bad, cprobs_count_ok, counting_item)["valid"]
        )


class TestDirectorAndMath(unittest.TestCase):
    def test_parse_director_response_variants(self) -> None:
        # 0..1 normalized
        r1 = parse_director_response(
            '{"satisfied": false, "violation": "missing mug", "fix_prompt": "a blue mug", "bbox": [0.5, 0.2, 0.9, 0.8]}'
        )
        self.assertFalse(r1["satisfied"])
        self.assertEqual(r1["fix_prompt"], "a blue mug")
        self.assertIsNotNone(r1["bbox"])
        self.assertTrue(all(0.0 <= v <= 1.0 for v in r1["bbox"]))

        # 0..512 pixel coords inside markdown fence
        r2 = parse_director_response(
            '```json\n{"satisfied": false, "violation": "wrong color", "fix_prompt": "a red hat", "bbox": [256, 128, 460, 384]}\n```',
            image_size=512,
        )
        self.assertFalse(r2["satisfied"])
        self.assertGreaterEqual(r2["bbox"][0], 0.45)
        self.assertLessEqual(r2["bbox"][2], 0.95)

        # 0..1000 coords
        r3 = parse_director_response(
            '{"satisfied": false, "violation": "x", "fix_prompt": "a green vase", "bbox": [600, 200, 900, 800]}',
            image_size=512,
        )
        self.assertFalse(r3["satisfied"])
        self.assertTrue(0.5 <= r3["bbox"][0] <= 0.6)

        # Malformed JSON falls back safely to satisfied=True
        r_bad = parse_director_response("Sorry, I cannot determine the box.")
        self.assertTrue(r_bad["satisfied"])
        self.assertFalse(r_bad["parse_ok"])
        self.assertIsNone(r_bad["bbox"])

    def test_build_soft_mask_2d(self) -> None:
        mask = build_soft_mask_2d([0.3, 0.3, 0.7, 0.7], height=32, width=32, sigma=2.5)
        self.assertEqual(len(mask), 32)
        self.assertEqual(len(mask[0]), 32)
        flat = [v for row in mask for v in row]
        self.assertGreaterEqual(min(flat), 0.0)
        self.assertLessEqual(max(flat), 1.0)
        self.assertAlmostEqual(mask[16][16], 1.0, places=3)
        self.assertLess(mask[0][0], 0.05)

    def test_tweedie_x0_scalar(self) -> None:
        x0 = 1.375
        eps = -0.625
        alpha_bar = 0.64
        z_t = math.sqrt(alpha_bar) * x0 + math.sqrt(1.0 - alpha_bar) * eps
        recovered = tweedie_x0_scalar(z_t, eps, alpha_bar)
        self.assertAlmostEqual(recovered, x0, places=9)

    def test_vendi_score_invariants(self) -> None:
        same = [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]]
        self.assertAlmostEqual(compute_vendi_score(same), 1.0, places=5)
        ortho = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        self.assertAlmostEqual(compute_vendi_score(ortho), 4.0, places=5)


class TestEndToEndMockBet2(unittest.TestCase):
    def test_mock_smoke_test_resume_and_plot(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            s1 = run_bet2.main(["--mock", "--smoke-test", "--output-dir", str(out_dir)])
            self.assertIn("localized_director", s1["results"])
            self.assertTrue((out_dir / "summary.json").exists())

            loc_jsonl = out_dir / "localized_director.jsonl"
            self.assertTrue(loc_jsonl.exists())
            self.assertEqual(len(loc_jsonl.read_text(encoding="utf-8").splitlines()), 3)

            # Resume idempotency check
            s2 = run_bet2.main(["--mock", "--smoke-test", "--output-dir", str(out_dir)])
            self.assertEqual(len(loc_jsonl.read_text(encoding="utf-8").splitlines()), 3)
            self.assertEqual(
                s1["results"]["localized_director"]["pass_at_1"],
                s2["results"]["localized_director"]["pass_at_1"],
            )

            loaded = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(loaded["config"]["num_prompts"], 3)
            plot_bet2.main(["--output-dir", str(out_dir)])


if __name__ == "__main__":
    unittest.main()
