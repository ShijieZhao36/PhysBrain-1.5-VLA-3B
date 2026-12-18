"""Controller checks with stub processes and no CUDA/Isaac Sim requirement."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import run


class ControllerTests(unittest.TestCase):
    def test_gpu_order_and_mapping(self):
        raw = "\n".join(f"{i}, GPU-{i}, Test GPU, 0:{i}, 570, 81920" for i in reversed(range(8)))
        with patch.object(run, "output", return_value=raw), patch.dict(os.environ, clear=True):
            lanes = run.plan(run.inventory())
            self.assertEqual([lane["sim"] for lane in lanes], [f"GPU-{i}" for i in range(6)])
            self.assertEqual([lane["policy"] for lane in lanes], ["GPU-6", "GPU-7"] * 3)
            os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
            with self.assertRaises(RuntimeError):
                run.inventory()

    def test_exclude_renderer(self):
        cards = [{"uuid": str(i)} for i in range(8)]
        lanes = run.plan(cards, [1, 2, 3, 4, 5])
        self.assertEqual([lane["slot"] for lane in lanes], [1, 2, 3, 4, 5, 1])
        self.assertEqual([lane["sim"] for lane in lanes], list("123451"))
        self.assertEqual({lane["task"] for lane in lanes}, set(run.TASKS))
        for slots in [[], [1, 1], [6], [-1]]:
            with self.assertRaises(RuntimeError):
                run.plan(cards, slots)

    def test_duplicate_gpu(self):
        with patch.object(run, "output", return_value="0, GPU-0, GPU, 0, 570, 81920\n"*8):
            with self.assertRaises(RuntimeError):
                run.inventory()

    def test_renderer_crash(self):
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "sim.log"
            log.write_text("Skipping NVIDIA GPU due CUDA being in bad state")
            run.check_gpu_failure(log)
            log.write_text("x"*300000 + "VkResult: ERROR_DEVICE_LOST")
            with self.assertRaisesRegex(RuntimeError, "ERROR_DEVICE_LOST"):
                run.check_gpu_failure(log)

    def test_renderer(self):
        with tempfile.TemporaryDirectory() as temp:
            file = Path(temp) / "sim.log"
            file.write_text("waiting for renderer")
            self.assertFalse(run.check_renderer(file, "GPU-12345678"))
            file.write_text("| 3 | Example | Yes: 0 |\n| | | 12345678.. |\n")
            self.assertTrue(run.check_renderer(file, "GPU-12345678"))
            with self.assertRaises(RuntimeError):
                run.check_renderer(file, "GPU-12345679")

    def test_kit_inventory(self):
        cards = [dict(uuid=f"GPU-{i:08x}-dev") for i in range(8)]
        with tempfile.TemporaryDirectory() as temp:
            log = Path(temp) / "probe.log"
            log.write_text("".join(f"| {7-i}  | NVIDIA example |\n|   | {i:08x}.. |\n"
                                   for i in range(8)))
            slots = run.kit_slots(log, cards)
            self.assertEqual(slots[cards[0]["uuid"]], 7)
            log.write_text("")
            with self.assertRaises(RuntimeError):
                run.kit_slots(log, cards)

    def test_pair(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(run, "HERE", Path(temp)):
            here = Path(temp)
            (here / "worker.sh").write_text("""set -eu
case $1 in
    policy)
        printf '{"pid":%d,"visible":"%s","port":15000}' "$$" "$8" >ready.tmp
        mv ready.tmp ready.json
        exec sleep 30
        ;;
    sim)
        [[ $9 = 15000 && $7 = 1 && $8 = GPU-12345678 ]]
        echo '| 1 | Example | Yes: 0 |'
        echo '| | | 12345678.. |'
        ;;
    *) exit 1 ;;
esac
""")
            lane = dict(task="cover_blocks", slot=1, sim="GPU-12345678", policy="GPU-7")
            self.assertFalse(run.pair(here, here, here, lane, 1))
            receipt = json.loads((here / "seed_1/cover_blocks/exit.json").read_text())
            self.assertFalse(receipt["ok"])
            self.assertTrue(receipt["process_ok"])
            self.assertFalse(receipt["result_ok"])
            self.assertIn("Cannot read _result.json", receipt["error"])
            self.assertEqual(receipt["port"], 15000)
            with self.assertRaises(FileExistsError):
                run.pair(here, here, here, lane, 1)


if __name__ == "__main__":
    unittest.main()
