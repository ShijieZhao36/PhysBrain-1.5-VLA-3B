"""End-to-end filesystem tests for two-host gates and isolated retries."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import dual
from dual import read, write_json


class TestDual(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name) / "benchmark"
        self.out.mkdir()
        self.cards = [dict(uuid=f"GPU-{n:08x}-uuid") for n in range(8)]
        self.probes = {k: dict(id="probe"+k, host=k, code="first", pid=1, model_revision="r")
                       for k in dual.SLOTS}

    def fake_job(self, root, cache, out, lane, seed, probe=False):
        task = lane["task"]
        folder = out / f"seed_{seed}" / task
        folder.mkdir(parents=True)
        write_json(folder / "exit.json", dict(**lane, seed=seed, ok=True, process_ok=True, result_ok=True,
                                              returncode=0, regression=probe, renderer_verified="now",
                                              port=1, policy_pid=3))
        write_json(folder / "ready.json", dict(pid=3, port=1, visible=lane["policy"], task_name=task,
                                               seed=seed, action_type="joint", policy_seed=42,
                                               contract=dict(action_mode="absolute", action_horizon=32,
                                                             execute_steps=16, denoise_steps=10,
                                                             history_frames=250, control_frequency_hz=25)))
        (folder/"sim.log").write_text(f"| gpu | Yes: 0 |\n| {lane['sim'][4:12]}.. |\n")
        n = 5 if probe else 50
        start = 45 if task == dual.BELT and probe else 0
        native = out / dual.audit_task(out, seed, task, n)["result_path"]
        native.parent.mkdir(parents=True)
        write_json(native, dict(eval_time=n, success_rate=0., score=0.,
                                details={str(i):dict(success=False, score=0., layout_id=i+start)
                                         for i in range(n)}))
        write_json(folder/"audit.json", dual.audit_task(out, seed, task, n))
        return True

    def test_probes_need_valid_data_not_high_success(self):
        root = self.out
        for k, task in (("a", dual.SORT), ("b", dual.BELT)):
            out = root / "checks" / self.probes[k]["id"]
            out.mkdir(parents=True)
            write_json(out/"exit.json", dict(run_id=out.name, ok=True, ended="now"))
            write_json(out/"object-audit.json", dict(ok=True))
            write_json(out/"started.json", dict(run_id=out.name, controller_pid=1, host=k, code="first",
                                                regression=task, seeds=[0], episodes=5, num_envs=5,
                                                policy_seed=42, model_revision="r"))
            self.fake_job(None, None, out, dict(task=task, sim=self.cards[0]["uuid"], policy="P"), 0, True)
        results = dual.gate(root, dict(probes=self.probes))
        self.assertEqual([r["audit"]["successes"] for r in results], [0,0])
        self.assertEqual(results[1]["audit"]["layout_ids"], list(range(45,50)))
        (out / "seed_0" / task / "sim.log").write_text("CUDA error")
        with self.assertRaises(RuntimeError):
            dual.gate(root, dict(probes=self.probes))

    def test_complete_and_retry(self):
        dual.validate_schedule()
        def unreliable(root, cache, out, lane, seed):
            self.fake_job(root, cache, out, lane, seed)
            if lane["task"] == dual.SORT and seed == 0 and lane["slot"] == 1:
                (out/"seed_0"/dual.SORT/"ready.json").write_text("{}")
            return True
        for k in dual.SLOTS:
            work = self.out / "nodes" / k
            work.mkdir(parents=True)
            lanes = dual.assign(self.cards, k)
            for item in lanes:
                item["renderer"] = item["slot"]
            plan = dict(lanes=lanes, gpus=self.cards, pid=1, gate=["a","b"], host=k, node=k,
                        code="second", run_id=self.out.name)
            write_json(work/"started.json", plan)
            write_json(work/"object-audit.json", dict(ok=True))
            with patch.object(dual.run,"pair",side_effect=unreliable):
                jobs = dual.evaluate(None, self.out, work, None, plan)
            write_json(work/"exit.json", dict(ok=True, jobs=jobs, pid=1, run_id=self.out.name))
        self.assertTrue((self.out/"nodes/a/failed/s0_imitate_sorting_sequence_attempt1/verification-error.json").exists())
        dual.finish(self.out, dict(code="second", probes=self.probes))
        self.assertEqual(read(self.out/"summary.json")["accepted"], 900)
        self.assertEqual(read(self.out/"seed_1/summary.json")["accepted"], 300)
        (self.out/"seed_0"/dual.BELT/"audit.json").write_text("{}")
        with self.assertRaises(RuntimeError):
            dual.finish(self.out, dict(code="second", probes=self.probes))
