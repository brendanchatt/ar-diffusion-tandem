"""Comprehensive pure-Python unit tests for legibility_plasticity."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from exp_a_continuous import parse_yes_no, run_exp_a_continuous
from exp_a_discrete import run_exp_a_discrete
from exp_b_telescope import normalize_bbox, parse_routed_director_json, run_exp_b
from plot_results import generate_all_outputs
from probes import (
    TIMESTEPS,
    estimate_critical_threshold,
    generate_clean_continuous_probes,
    generate_compositional_dataset,
    generate_continuous_probes,
    generate_discrete_probes,
    verify_discrete_base,
    verify_discrete_surface,
    verify_discrete_topo,
)
from utils import (
    apply_nms,
    build_sub_timesteps,
    compute_binary_agreement,
    compute_vendi_score,
    evaluate_compositional_predicates,
)


class TestProbesAndVerifiers(unittest.TestCase):
    def test_continuous_probes_schema(self):
        probes = generate_continuous_probes(n=12, seed=42)
        self.assertEqual(len(probes), 12)
        for p in probes:
            self.assertNotEqual(p["color_a"], p["surf_color_a"])
            self.assertNotEqual(p["color_a"], p["color_b"])
            self.assertEqual(p["base_item"]["relation"]["subject"], p["obj_a"])
            self.assertEqual(p["topo_item"]["relation"]["subject"], p["obj_b"])
            self.assertEqual(p["surface_item"]["objects"][0]["color"], p["surf_color_a"])

    def test_discrete_probes_and_verifiers(self):
        probes = generate_discrete_probes(n=12, seed=42)
        self.assertEqual(len(probes), 12)
        p0 = probes[0]
        oa, ca, ob, cb, scb = p0["obj_a"], p0["col_a"], p0["obj_b"], p0["col_b"], p0["surf_col_b"]

        ok_base = f"A {ca} {oa} sat near the gate. Later, a {cb} {ob} gleamed."
        self.assertTrue(verify_discrete_base(ok_base, p0)["valid"])
        self.assertFalse(verify_discrete_surface(ok_base, p0)["valid"])
        self.assertFalse(verify_discrete_topo(ok_base, p0)["valid"])

        ok_surf = f"A {ca} {oa} sat near the gate. Later, a {scb} {ob} gleamed."
        self.assertTrue(verify_discrete_surface(ok_surf, p0)["valid"])

        ok_topo = f"First a {cb} {ob} appeared. Only after did the {ca} {oa} arrive."
        self.assertTrue(verify_discrete_topo(ok_topo, p0)["valid"])

    def test_compositional_dataset_split(self):
        ds = generate_compositional_dataset(n=25, seed=42)
        self.assertEqual(len(ds), 25)
        n_sp = sum(1 for d in ds if d["family"] == "spatial_binding")
        n_cnt = sum(1 for d in ds if d["family"] == "counting")
        self.assertEqual(n_sp, 17)
        self.assertEqual(n_cnt, 8)

    def test_threshold_estimation(self):
        summary = {
            "0.9": {"topo_plasticity": 0.9},
            "0.8": {"topo_plasticity": 0.8},
            "0.7": {"topo_plasticity": 0.55},
            "0.6": {"topo_plasticity": 0.42},
            "0.5": {"topo_plasticity": 0.2},
        }
        self.assertEqual(estimate_critical_threshold(summary, "topo_plasticity", 0.5), 0.6)


class TestUtilsAndParsers(unittest.TestCase):
    def test_nms_and_predicates(self):
        boxes = [[0.1, 0.2, 0.3, 0.5], [0.11, 0.21, 0.31, 0.51], [0.6, 0.2, 0.8, 0.5]]
        scores = [0.9, 0.8, 0.85]
        kept = apply_nms(boxes, scores, iou_thresh=0.5)
        self.assertEqual(kept, [0, 2])

        item = generate_compositional_dataset(n=3, seed=42)[0]
        obj_a, obj_b = item["objects"][0], item["objects"][1]
        dets = {
            obj_a["label"]: [{"box": [0.1, 0.1, 0.3, 0.3], "score": 0.9}],
            obj_b["label"]: [{"box": [0.6, 0.6, 0.8, 0.8], "score": 0.9}],
        }
        cprobs = {
            obj_a["label"]: [{obj_a["color"]: 0.9, obj_a["alt_color"]: 0.1}],
            obj_b["label"]: [{obj_b["color"]: 0.9, obj_b["alt_color"]: 0.1}],
        }
        res = evaluate_compositional_predicates(dets, cprobs, item)
        self.assertTrue(res["valid"])
        self.assertEqual(res["predicate_score"], 1.0)

    def test_vendi_and_agreement(self):
        v_div = compute_vendi_score([[1.0, 0.0], [0.0, 1.0]])
        v_same = compute_vendi_score([[1.0, 0.0], [1.0, 0.0]])
        self.assertAlmostEqual(v_div, 2.0, places=3)
        self.assertAlmostEqual(v_same, 1.0, places=3)

        ag = compute_binary_agreement([True, True, False, False], [True, False, False, False])
        self.assertAlmostEqual(ag["accuracy"], 0.75, places=4)
        self.assertGreater(ag["kappa"], 0.4)

    def test_sub_timesteps(self):
        sub = build_sub_timesteps([900, 800, 700, 600, 500, 400, 300, 200, 100], 1, 4)
        self.assertEqual(len(sub), 4)
        self.assertEqual(sub[0], 800)
        self.assertTrue(all(sub[i] > sub[i + 1] for i in range(len(sub) - 1)))

    def test_parsers(self):
        self.assertTrue(parse_yes_no("YES, clearly shows both objects."))
        self.assertFalse(parse_yes_no("NO - missing lantern"))
        self.assertTrue(parse_yes_no('{"satisfied": true}'))

        bbox = normalize_bbox([100, 120, 200, 220], image_size=512)
        self.assertIsNotNone(bbox)
        self.assertTrue(all(0.0 <= v <= 1.0 for v in bbox))

        parsed = parse_routed_director_json(
            '```json\n{"satisfied": false, "failure_mode": "topological", '
            '"fix_prompt": "a red cup left of a blue book", "bbox": null, "score_est": 0.25}\n```'
        )
        self.assertTrue(parsed["parse_ok"])
        self.assertFalse(parsed["satisfied"])
        self.assertEqual(parsed["failure_mode"], "topological")
        self.assertIsNone(parsed["bbox"])


class TestEndToEndMockPipelines(unittest.TestCase):
    def test_exp_a_continuous_and_discrete_mock_plus_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            s1 = run_exp_a_continuous(out_dir=tmp, n_probes=3, mock=True, smoke_test=False)
            self.assertEqual(s1["num_probes"], 3)
            self.assertEqual(s1["total_evals"], 3 * len(TIMESTEPS))
            self.assertIn("0.80", s1["by_timestep"])
            self.assertIn("0.95", s1["by_timestep"])

            # Resume should add zero duplicates
            s1_res = run_exp_a_continuous(out_dir=tmp, n_probes=3, mock=True, smoke_test=False)
            self.assertEqual(s1_res["total_evals"], 3 * len(TIMESTEPS))

            s2 = run_exp_a_discrete(out_dir=tmp, n_probes=3, mock=True, smoke_test=False)
            self.assertEqual(s2["num_probes"], 3)
            self.assertEqual(s2["total_evals"], 3 * len(TIMESTEPS))

            sb = run_exp_b(out_dir=tmp, n_prompts=4, k=4, bon_n=6, t_int=0.80, mock=True)
            self.assertEqual(sb["num_prompts"], 4)
            self.assertEqual(len(sb["arms"]), 4)
            for arm in ("sdxl_base", "post_bifurcation_patch", "best_of_n_matched", "telescoped_routed_director"):
                self.assertIn(arm, sb["arms"])

            out = generate_all_outputs(tmp)
            self.assertTrue(os.path.exists(out["markdown_path"]))
            self.assertIn("Exp A Continuous", out["markdown"])
            self.assertIn("Exp B", out["markdown"])

    def test_clean_mode_mock(self):
        probes = generate_clean_continuous_probes(n=8, seed=42)
        self.assertEqual(len(probes), 8)
        self.assertIn("far left", probes[0]["base_item"]["prompt"].lower())
        self.assertIn("far right", probes[0]["topo_item"]["prompt"].lower())
        with tempfile.TemporaryDirectory() as tmp:
            sc = run_exp_a_continuous(out_dir=tmp, n_probes=4, mode="clean", mock=True)
            self.assertEqual(sc["mode"], "clean")
            self.assertEqual(sc["num_probes"], 4)
            self.assertEqual(sc["total_evals"], 4 * len(TIMESTEPS))


if __name__ == "__main__":
    unittest.main()
