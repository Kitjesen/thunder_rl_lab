"""Dependency-free CLI boundary checks: python -m unittest tests.test_launch."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


class LaunchTests(unittest.TestCase):
    def plan(self, *args, success=True):
        entry = Path(__file__).resolve().parents[1] / "scripts/rsl_rl/launch.py"
        result = subprocess.run([sys.executable, str(entry), *args, "--urdf", "robot.urdf"],
                                capture_output=True, text=True)
        if success:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)
        self.assertNotEqual(result.returncode, 0)

    def test_fresh_training_never_loads_checkpoint(self):
        plan = self.plan("train", "--updates", "2", "--run-name", "smoke")
        self.assertIsNone(plan["checkpoint_source"])
        self.assertNotIn("--resume", plan["argv"])
        self.assertNotIn("--checkpoint", plan["argv"])
        self.assertIn("Thunder-Locomotion-v0", plan["argv"])
        self.assertEqual(plan["training_state"], "fresh_random_initialization_from_0")

    def test_resume_is_explicit(self):
        plan = self.plan("train", "--updates", "2", "--resume", "--checkpoint", "model_2.pt")
        self.assertIn("--resume", plan["argv"])
        self.plan("train", "--updates", "2", "--checkpoint", "model_2.pt", success=False)
        self.plan("train", "--updates", "2", "--resume", success=False)
        self.plan("train", "--updates", "2", "--legacy", success=False)

    def test_full_official_budget_is_accepted_but_excess_is_rejected(self):
        plan=self.plan("train", "--updates", "100000")
        self.assertIn("100000",plan["argv"])
        self.plan("train", "--updates", "100001",success=False)
        self.plan("train", "--updates", "0",success=False)

    def test_environment_count_uses_task_default_until_explicitly_overridden(self):
        default = self.plan("train", "--updates", "2")
        self.assertIsNone(default["warmstart_lr"])
        self.assertIsNone(default["warmstart_critic_warmup"])
        self.assertNotIn("--num_envs", default["argv"])
        explicit = self.plan("train", "--updates", "2", "--num-envs", "32")
        index = explicit["argv"].index("--num_envs")
        self.assertEqual(explicit["argv"][index + 1], "32")
        for invalid in ("0", "-4", "3", "6"):
            with self.subTest(invalid=invalid):
                self.plan("train", "--updates", "2", "--num-envs", invalid, success=False)
        self.assertEqual(default["cumulative_target"], 100000)

    def test_play_requires_model_and_distinguishes_legacy(self):
        self.plan("play", success=False)
        fresh = self.plan("play", "--checkpoint", "model_2.pt", "--terrain", "stairs_up", "--level", "9")
        self.assertIn("Thunder-Locomotion-v0", fresh["argv"])
        self.assertNotIn("--seed", fresh["argv"])
        old = self.plan("play", "--checkpoint", "model_19538.pt", "--legacy")
        self.assertIn("Thunder-Newpose-Newton3-v0", old["argv"])
        self.assertEqual(old['cumulative_target'],20000)
        self.assertNotIn("--num_envs", fresh["argv"])
        self.assertNotIn("--num_envs", old["argv"])

    def test_default_urdf_warmstart_and_all_eight_playback_terrains(self):
        entry = Path(__file__).resolve().parents[1] / "scripts/rsl_rl/launch.py"
        result = subprocess.run([sys.executable, str(entry), "train", "--updates", "2"],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        plan = json.loads(result.stdout)
        self.assertTrue(plan["urdf"].endswith("thunder_v5.urdf"))
        self.assertTrue(Path(plan["urdf"]).is_file())

        warm = self.plan("train", "--updates", "100", "--warmstart", "--checkpoint", "model_50000.pt")
        self.assertIn("--resume", warm["argv"])
        self.assertIn("--checkpoint", warm["argv"])
        self.assertEqual(warm["training_state"], "warmstart_weights_only_from_0")
        self.assertFalse(warm["allow_urdf_change"])
        warm_urdf = self.plan("train", "--updates", "100", "--warmstart", "--allow-urdf-change", "--checkpoint", "model_50000.pt")
        self.assertTrue(warm_urdf["allow_urdf_change"])
        warm_sched = self.plan(
            "train", "--updates", "100", "--warmstart", "--checkpoint", "model_3501.pt",
            "--prior-updates", "20507", "--speed-start-iter", "3502", "--speed-catchup-rate", "5.0",
            "--warmstart-min-std", "0.75", "--warmstart-lr", "2e-5", "--warmstart-critic-warmup", "0",
        )
        self.assertEqual(warm["warmstart_critic_warmup"], 15)
        self.assertIsNone(warm["warmstart_lr"])
        self.assertEqual(warm_sched["prior_updates"], 20507)
        self.assertEqual(warm_sched["warmstart_min_std"], 0.75)
        self.assertEqual(warm_sched["warmstart_lr"], 2e-5)
        self.assertEqual(warm_sched["warmstart_critic_warmup"], 0)
        self.assertIsNone(warm["warmstart_min_std"])
        self.assertEqual(warm_sched["speed_start_iter"], 3502.0)
        self.assertEqual(warm_sched["speed_catchup_rate"], 5.0)
        for bad_args in (
            ("train", "--updates", "100", "--prior-updates", "10"),
            ("train", "--updates", "100", "--speed-start-iter", "10"),
            ("train", "--updates", "100", "--speed-catchup-rate", "2"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--prior-updates", "-1"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--speed-start-iter", "-1"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--speed-catchup-rate", "-0.5"),
            ("train", "--updates", "100", "--warmstart-min-std", "0.75"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--warmstart-min-std", "0"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--warmstart-min-std", "-0.5"),
            ("train", "--updates", "100", "--warmstart-lr", "2e-5"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--warmstart-lr", "0"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--warmstart-lr", "-1e-4"),
            ("train", "--updates", "100", "--warmstart-critic-warmup", "5"),
            ("train", "--updates", "100", "--warmstart", "--checkpoint", "m.pt", "--warmstart-critic-warmup", "-1"),
        ):
            self.plan(*bad_args, success=False)
        self.plan("train", "--updates", "100", "--allow-urdf-change", success=False)
        self.plan("train", "--updates", "100", "--resume", "--allow-urdf-change", "--checkpoint", "m.pt", success=False)
        self.plan("train", "--updates", "100", "--warmstart", success=False)
        self.plan("train", "--updates", "100", "--warmstart", "--resume", "--checkpoint", "m.pt", success=False)
        self.plan("play", "--warmstart", "--checkpoint", "m.pt", success=False)

        for terrain in ("mixed", "flat", "stairs_up", "stairs_down", "boxes",
                        "random_rough", "slope_down", "slope_up", "wave"):
            with self.subTest(terrain=terrain):
                level_args = () if terrain == "flat" else ("--level", "9")
                p = self.plan("play", "--checkpoint", "model_2.pt", "--terrain", terrain, *level_args)
                self.assertEqual(p["play_terrain"], terrain)


if __name__ == "__main__":
    unittest.main()
