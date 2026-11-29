"""Integration tests for Milestone 2 Online SAC Training Loop & ReplayBuffer batching."""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.models.sac import ReplayBuffer, SACAgent


def _load_train_script():
    script_path = project_root / "scripts" / "08_train_llm_persona_sac.py"
    spec = importlib.util.spec_from_file_location("train_m2_script", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMilestone2TrainingLoop(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        raw = np.random.randn(40, 32).astype(np.float32)
        self.item_embs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        self.item_ids = list(range(40))
        self.item_metadata = {
            str(i): {
                "title": f"Movie {i}",
                "year": 2000,
                "genres": ["Drama"],
                "synopsis": f"Plot {i}.",
            }
            for i in range(40)
        }
        self.archetypes = [
            {
                "archetype_id": i,
                "user_id": 500 + i,
                "u_emb": self.item_embs[i % 40].copy(),
                "tau_quit": 2.0,
                "system_prompt": f"System prompt {i}.",
                "top_genres": ["Drama"],
            }
            for i in range(8)
        ]

    def test_replay_buffer_add_batch_wraparound(self):
        """ReplayBuffer.add_batch correctly wraps circular pointer across capacity boundary."""
        buf = ReplayBuffer(obs_dim=202, act_dim=32, capacity=10)
        for batch_i in range(3):
            obs = np.full((4, 202), float(batch_i), dtype=np.float32)
            acts = np.zeros((4, 32), dtype=np.float32)
            rews = np.full(4, float(batch_i), dtype=np.float32)
            nobs = obs + 1.0
            dones = np.array([False, True, False, False])
            buf.add_batch(obs, acts, rews, nobs, dones)

        self.assertEqual(len(buf), 10)
        self.assertEqual(buf.ptr, 2)  # 12 % 10 == 2
        # Indices 0, 1 should contain batch_i == 2
        self.assertAlmostEqual(float(buf.rew_buf[0, 0]), 2.0)
        self.assertAlmostEqual(float(buf.rew_buf[1, 0]), 2.0)

    def test_cold_start_and_warmstart_end_to_end_training(self):
        """Runs complete local mock training pipeline for both cold-start and warm-start."""
        mod = _load_train_script()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)

            # 1. Cold-start run (with intermediate checkpoint)
            cold_ckpt = tmp / "cold_final.pt"
            cold_metrics = tmp / "cold_metrics"
            cold_plot = tmp / "cold_curve.png"

            summary_cold = mod.run_training(
                item_embeddings=self.item_embs,
                item_metadata=self.item_metadata,
                archetypes=self.archetypes,
                item_ids=self.item_ids,
                backend="mock",
                total_steps=160,
                warmup_steps=64,
                batch_size=32,
                gradient_steps=2,
                hidden_dim=64,
                max_ep_steps=5,
                num_envs=8,
                warmstart_checkpoint=None,
                cold_start=True,
                checkpoint_freq=80,
                save_path=cold_ckpt,
                metrics_dir=cold_metrics,
                plot_path=cold_plot,
                seed=42,
            )

            self.assertFalse(summary_cold["warmstarted"])
            self.assertEqual(summary_cold["total_transitions"], 160)
            self.assertGreater(summary_cold["total_episodes"], 0)
            self.assertTrue(cold_ckpt.exists())
            self.assertTrue((cold_metrics / "checkpoints" / "sac_llm_step_80.pt").exists())
            self.assertTrue((cold_metrics / "train_metrics.csv").exists())
            self.assertTrue((cold_metrics / "episodes.csv").exists())
            self.assertTrue((cold_metrics / "train_metrics.json").exists())
            self.assertTrue(cold_plot.exists() and cold_plot.stat().st_size > 1000)

            with open(cold_metrics / "train_metrics.json", "r", encoding="utf-8") as f:
                loaded_summary = json.load(f)
            self.assertTrue(np.isfinite(loaded_summary["final_policy_entropy"]))
            self.assertGreater(len(loaded_summary["update_logs"]), 0)

            # 2. Warm-start run from the saved checkpoint
            warm_ckpt = tmp / "warm_final.pt"
            warm_metrics = tmp / "warm_metrics"
            warm_plot = tmp / "warm_curve.png"

            summary_warm = mod.run_training(
                item_embeddings=self.item_embs,
                item_metadata=self.item_metadata,
                archetypes=self.archetypes,
                item_ids=self.item_ids,
                backend="mock",
                total_steps=96,
                warmup_steps=32,
                batch_size=32,
                gradient_steps=2,
                hidden_dim=64,
                max_ep_steps=5,
                num_envs=8,
                warmstart_checkpoint=cold_ckpt,
                cold_start=False,
                checkpoint_freq=0,
                save_path=warm_ckpt,
                metrics_dir=warm_metrics,
                plot_path=warm_plot,
                seed=42,
            )

            self.assertTrue(summary_warm["warmstarted"])
            self.assertTrue(warm_ckpt.exists())

            # Verify saved checkpoint reloads into fresh SACAgent
            reloaded = SACAgent(obs_dim=202, action_dim=32, hidden_dim=64)
            reloaded.load(warm_ckpt)
            obs = np.zeros(202, dtype=np.float32)
            act = reloaded.sample_action(obs, evaluate=True, return_log_prob=False)
            self.assertEqual(act.shape, (32,))

    def test_resolve_vllm_url_from_host_file(self):
        """resolve_vllm_url reads artifacts/vllm_host.txt when explicit URL omitted."""
        mod = _load_train_script()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            (tmp / "vllm_host.txt").write_text("gpu-node-042\n", encoding="utf-8")
            self.assertEqual(mod.resolve_vllm_url(tmp, None), "http://gpu-node-042:8000/v1")
            self.assertEqual(
                mod.resolve_vllm_url(tmp, "http://custom:9000/v1/"),
                "http://custom:9000/v1",
            )


if __name__ == "__main__":
    unittest.main()
