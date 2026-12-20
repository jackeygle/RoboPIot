import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from robopilot import episodes
from robopilot.analysis.compare_strategies import first_difference, load, validate
from robopilot.analysis.paired_video import check_pair, latency
from robopilot.analysis.replay_check import reset_for_replay
from robopilot.recovery.policy import choose, is_motion
from robopilot.recovery.qwen_chooser import parse


class TestRecovery(unittest.TestCase):
    def test_hybrid(self):
        history = []
        model = Mock()
        model.choose.return_value = {
            "name": "return_home",
            "chooser": "qwen",
            "parsed": True,
        }

        def go():
            return choose("hybrid", model, {}, {"type": "slip"}, history, [], 2)

        self.assertEqual(go()["chooser"], "fixed")
        model.choose.assert_not_called()
        cmd = go()
        self.assertEqual((cmd["requested"], cmd["name"]), ("return_home", "lift_open"))
        self.assertEqual(go()["chooser"], "budget")
        self.assertEqual(len(history), 2)
        model.choose.assert_called_once()

    def test_no_motion(self):
        for name in ("continue", "stop", "return_home"):
            self.assertFalse(
                is_motion({"type": "recovery", "name": name, "t": 8, "t_end": 8})
            )
        self.assertTrue(
            is_motion({"type": "recovery", "name": "lift_open", "t": 8, "t_end": 12})
        )
        history = []
        chooser = Mock()
        chooser.choose.return_value = {"name": "continue", "chooser": "qwen"}
        for expected in ("continue", "stop"):
            self.assertEqual(
                choose("qwen", chooser, {}, {"type": "slip"}, history, [], 1)["name"],
                expected,
            )
        self.assertFalse(parse("invalid")["parsed"])
        self.assertTrue(parse('{"action":"shift","direction":"left"}')["parsed"])

    def test_same_primitive_different_direction(self):
        history = [{"name": "shift_approach", "params": {"dx": 0.03}}]
        chooser = Mock()
        chooser.choose.return_value = {
            "name": "shift_approach",
            "params": {"dx": -0.03},
        }
        cmd = choose("qwen", chooser, {}, {"type": "slip"}, history, [], 2)
        self.assertNotIn("override", cmd)


class TestEpisode(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.spec = {
            "task_id": 0,
            "trial_id": 0,
            "suite": "libero_object",
            "max_steps": 280,
            "init_dir": None,
            "perturb": None,
            "name": "t0_s00",
        }
        self.folder = self.root / self.spec["name"]
        self.rows = [{"t": -1}, {"t": 0, "done": True}]
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        self.frames = [(img, img)] * 2
        self.meta = dict(self.spec, video=True, success=True, finish_step=1)

    def test_rebuild_corrupt_index_and_preserve_broken_video(self):
        episodes.commit(self.folder, self.meta, self.rows, self.frames)
        (self.root / "episodes.jsonl").write_text("truncated")
        self.assertEqual(
            episodes.resume(self.root, [self.spec], True), ([], [self.meta])
        )
        self.assertEqual(load(self.root), {"t0_s00": self.meta})
        (self.folder / "rollout.mp4").write_bytes(b"corrupt")
        self.assertEqual(
            episodes.resume(self.root, [self.spec], True), ([self.spec], [])
        )
        self.assertEqual(len(list((self.root / ".incomplete").iterdir())), 1)
        self.assertEqual((self.root / "episodes.jsonl").read_text(), "")

    def test_broken_log(self):
        episodes.commit(self.folder, dict(self.meta, video=False), self.rows, [])
        (self.folder / "steps.jsonl").write_text('{"t":-1}\n')
        with self.assertRaises(ValueError):
            episodes.read_episode(self.folder)

    def test_video_failure_does_not_publish(self):
        with (
            patch("imageio.v2.get_writer", side_effect=OSError("disk")),
            self.assertRaises(OSError),
        ):
            episodes.commit(self.folder, self.meta, self.rows, self.frames)
        self.assertFalse((self.folder / "episode.json").exists())
        self.assertEqual(
            episodes.resume(self.root, [self.spec], True), ([self.spec], [])
        )

    def test_config_and_lock(self):
        args = SimpleNamespace(perturb="", strategy="fixed", init_dir="", max_steps=280)
        with episodes.run_lock(self.root):
            episodes.prepare(self.root, args, [])
            with self.assertRaises(RuntimeError), episodes.run_lock(self.root):
                pass
            args.max_steps = 320
            with self.assertRaisesRegex(ValueError, "max_steps"):
                episodes.prepare(self.root, args, [])

    def test_pairing_guards(self):
        row = dict(self.spec, instruction="milk")
        check_pair(row, row)
        with self.assertRaises(ValueError):
            check_pair(row, dict(row, trial_id=1))
        with self.assertRaises(ValueError):
            check_pair(dict(row, init_dir="shift"), row)
        runs = [self.root, self.root]
        with self.assertRaisesRegex(ValueError, "max_steps"):
            validate(runs, [{"x": row}, {"x": dict(row, max_steps=320)}])
        with self.assertRaisesRegex(ValueError, "Unpaired"):
            validate(runs, [{"x": row}, {"y": row}])
        (self.root / "episodes.jsonl").write_text((json.dumps(row) + "\n") * 2)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            load(self.root)

    def test_command_pairing_stops_at_intervention(self):
        other = self.root / "other"
        for root, actions in [(self.root, [1, 2]), (other, [1, 3])]:
            d = root / self.spec["name"]
            d.mkdir(parents=True)
            steps = [{"t": -1}] + [
                {"t": i, "action": [a]} for i, a in enumerate(actions)
            ]
            (d / "steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in steps))
        row = dict(self.spec, finish_step=2, events=[])
        self.assertEqual(first_difference(other, self.root, row, row), 1)
        intervened = dict(row, events=[{"type": "recovery", "t": 1}])
        self.assertIsNone(first_difference(other, self.root, intervened, row))

    def test_timing(self):
        ep = {
            "finish_step": 4,
            "policy_calls": 2,
            "call_times": [{"start": 0, "seconds": 1}, {"start": 2, "seconds": 3}],
        }
        wait, label = latency(ep, 0.6)
        np.testing.assert_array_equal(wait, [0, 1, 1, 4, 4])
        self.assertIn("logged", label)
        self.assertIn("estimate", latency({"finish_step": 3}, 0.6)[1])


class TestReplay(unittest.TestCase):
    def test_headless_reset_order_and_cleanup(self):
        calls = []

        def original():
            calls.append("internal")

        base = SimpleNamespace(
            sim=SimpleNamespace(forward=lambda: calls.append("forward")),
            _reset_internal=original,
        )

        def reset():
            calls.append("create")
            base._reset_internal()

        env = SimpleNamespace(env=base, reset=reset)
        reset_for_replay(env, rendering=False)
        self.assertEqual(calls, ["create", "forward", "internal"])
        self.assertIs(base._reset_internal, original)
        calls.clear()
        reset_for_replay(env, rendering=True)
        self.assertEqual(calls, ["create", "internal"])

    def test_reset_failure_restores_hook(self):
        base = Mock()
        original = base._reset_internal
        env = SimpleNamespace(
            env=base, reset=Mock(side_effect=RuntimeError("reset failed"))
        )
        with self.assertRaises(RuntimeError):
            reset_for_replay(env, rendering=False)
        self.assertIs(base._reset_internal, original)
