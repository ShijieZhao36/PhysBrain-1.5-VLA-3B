"""Synthetic fixtures for the native Memory results reader."""

import json
import tempfile
import unittest
from pathlib import Path

if __package__:
    from .score import summarize
else:
    from score import summarize


TASKS = ("cover_blocks", "match_and_pick_from_conveyor", "swap_T",
         "press_by_number", "imitate_sorting_sequence", "swap_blocks")


def sample(wins):
    # One failure earned 0.25 partial credit. Native SR is a fraction.
    return {
        "eval_time": 50,
        "success_rate": wins / 50,
        "score": 2 * wins + 0.5,
        "details": {
            str(i): {"layout_id": i, "success": i < wins,
                     "score": 1 if i < wins else 0.25 if i == wins else 0}
            for i in range(50)
        },
    }


class TestMemoryScores(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "run"
        self.paths = {}
        for seed in (0, 1, 2):
            for index, task in enumerate(TASKS):
                lane = self.root / f"seed_{seed}" / task
                path = (
                    lane / "eval_result" / "RoboDojo" / task / "PhysBrainVLA" / "arx_x5"
                    / f"{seed}_ckpt_name=pb-default,action_type=joint" / f"run_s{seed}" / "_result.json"
                )
                path.parent.mkdir(parents=True)
                (lane / "sim.log").write_text("finished\n")
                path.write_text(json.dumps(sample(10 * seed + index)))
                self.paths[seed, task] = path
        self.path = self.paths[1, "cover_blocks"]

    def assert_incomplete(self, valid):
        report = summarize(self.root, [1, 0, 2])
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["complete"])
        self.assertEqual(report["valid"], valid)
        self.assertEqual(report["expected"], 900)
        self.assertTrue(report["by_seed"]["1"]["tasks"]["cover_blocks"]["errors"])
        self.assertTrue(report["by_seed"]["0"]["complete"])
        for key in ("success_rate_pct", "score_100", "memory"):
            self.assertNotIn(key, report)

    def test_three_seeds_and_replacement_layouts(self):
        for name, replacement in (("cover_blocks", 54), ("imitate_sorting_sequence", 64)):
            path = self.paths[1, name]
            data = json.loads(path.read_text())
            data["details"]["0"]["layout_id"] = replacement
            path.write_text(json.dumps(data))
        report = summarize(self.root, [2, 1, 0])
        self.assertTrue(report["complete"])
        self.assertEqual(report["valid"], 900)
        self.assertEqual(report["memory"]["successes"], 225)
        self.assertAlmostEqual(report["memory"]["success_rate_pct"], 25)
        self.assertAlmostEqual(report["memory"]["score_100"], 25.5)
        self.assertAlmostEqual(report["by_task"]["swap_T"]["score_100"], 24.5)
        task = report["by_seed"]["1"]["tasks"]["cover_blocks"]
        self.assertEqual(task["layout_ids"], [54] + list(range(1, 50)))
        self.assertEqual(self.root / task["result_path"], self.path)

    def test_subset_metrics_do_not_claim_full_benchmark(self):
        self.path.unlink()
        self.assert_incomplete(850)
        for seeds, rate in (([0], 5), ([0, 2], 25)):
            report = summarize(self.root, seeds)
            self.assertTrue(report["complete"])
            self.assertEqual(report["expected"], 300 * len(seeds))
            self.assertAlmostEqual(report["success_rate_pct"], rate)
            self.assertAlmostEqual(report["score_100"], rate + 0.5)
            self.assertNotIn("memory", report)

    def test_reject_bad_seed_selections(self):
        for seeds in ([], [1, 1], [3], [-1], [True], ["1"]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                summarize(self.root, seeds)

    def test_corrupt_or_ambiguous_result(self):
        for body in ("{", "[]", '{"details":null}', '{"details":{}, "details":{}}'):
            with self.subTest(body=body):
                self.path.write_text(body)
                self.assert_incomplete(850)

    def test_partial_progress_and_bad_layouts(self):
        data = sample(10)
        del data["details"]["18"]
        self.path.write_text(json.dumps(data))
        self.assert_incomplete(899)
        for change in (
            {"layout_id": 1}, {"layout_id": False}, {"layout_id": 55}, {"layout_id": -1},
            {"success": 1}, {"score": True}, {"score": 0.75}, {"score": float("nan")},
            {"score": float("inf")}, {"score": -0.1}, {"score": 2}, {"error": "failed"},
        ):
            with self.subTest(change=change):
                data = sample(10)
                data["details"]["0"].update(change)
                self.path.write_text(json.dumps(data))
                self.assert_incomplete(899)

    def test_reject_native_total_mismatch(self):
        for change in (
            {"eval_time": 49}, {"score": 0.205}, {"success_rate": 20},
            {"score": float("nan")}, {"success_rate": 0.18},
        ):
            with self.subTest(change=change):
                self.path.write_text(json.dumps({**sample(10), **change}))
                self.assert_incomplete(900)

    def test_failed_or_missing_log(self):
        log = self.root / "seed_1" / "cover_blocks" / "sim.log"
        log.write_text("[Eval] unhandled exception during evaluation\n")
        self.assert_incomplete(900)
        log.write_text("CUDA error 900: cudaErrorStreamCaptureUnsupported")
        self.assert_incomplete(900)
        self.assertEqual(summarize(self.root, [0,1,2])["accepted"], 850)
        log.unlink()
        self.assert_incomplete(900)


if __name__ == "__main__":
    unittest.main()
