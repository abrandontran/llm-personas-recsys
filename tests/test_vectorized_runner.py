"""Unit tests for VectorizedPersonaEnv batched parallel stepping."""

from http.server import HTTPServer
import sys
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.envs.llm_persona_env import BasePersonaFeedbackProvider, MockFeedbackProvider
from src.envs.vectorized_persona_env import VectorizedPersonaEnv
from tests.test_llm_persona_env import _StubVLLMHandler


class _CountingSpyProvider(BasePersonaFeedbackProvider):
    """Spy wrapper counting how many batched calls occur and verifying batch sizes."""

    def __init__(self, inner: BasePersonaFeedbackProvider) -> None:
        self.inner = inner
        self.call_batch_sizes: List[int] = []

    def score_batch(
        self,
        requests: List[Dict[str, Any]],
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        self.call_batch_sizes.append(len(requests))
        return self.inner.score_batch(requests)


class TestVectorizedPersonaEnv(unittest.TestCase):
    def setUp(self):
        np.random.seed(123)
        raw = np.random.randn(50, 32).astype(np.float32)
        self.item_embs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        self.archetypes = [
            {
                "archetype_id": i,
                "user_id": 2000 + i,
                "u_emb": self.item_embs[i % 50].copy(),
                "tau_quit": 2.0,
                "system_prompt": f"Persona prompt for archetype {i}.",
                "top_genres": ["Drama"],
            }
            for i in range(32)
        ]

    def test_single_batched_call_per_step_across_32_archetypes(self):
        """Each vec_env.step() issues exactly 1 batched provider call of size 32."""
        spy = _CountingSpyProvider(MockFeedbackProvider(seed=42))
        vec_env = VectorizedPersonaEnv(
            item_embeddings=self.item_embs,
            archetypes=self.archetypes,
            num_envs=32,
            backend="mock",
            max_steps=5,
            pin_archetypes=True,
            seed=42,
            feedback_provider=spy,
        )

        obs, infos = vec_env.reset(seed=42)
        self.assertEqual(obs.shape, (32, 202))
        self.assertEqual([inf["archetype_id"] for inf in infos], list(range(32)))

        for step_idx in range(3):
            actions = np.random.uniform(-1.0, 1.0, size=(32, 32)).astype(np.float32)
            next_obs, rewards, terms, truncs, step_infos = vec_env.step(actions)
            self.assertEqual(next_obs.shape, (32, 202))
            self.assertEqual(rewards.shape, (32,))
            self.assertEqual(terms.shape, (32,))
            self.assertEqual(truncs.shape, (32,))
            self.assertEqual(len(step_infos), 32)

        self.assertEqual(spy.call_batch_sizes, [32, 32, 32])

    def test_auto_reset_preserves_final_observation_and_episode_stats(self):
        """Auto-reset populates final_observation & episode stats while resetting obs_batch[k]."""
        # Force truncation at max_steps=3 on all workers
        vec_env = VectorizedPersonaEnv(
            item_embeddings=self.item_embs,
            archetypes=self.archetypes[:4],
            num_envs=4,
            backend="mock",
            max_steps=3,
            pin_archetypes=True,
            seed=99,
        )
        # Set tau_quit very low so workers don't churn early before truncation
        for env in vec_env.envs:
            env.archetypes[env.current_archetype["archetype_id"]]["tau_quit"] = 0.5
        vec_env.reset(seed=99)

        # Match actions to archetype embeddings so ratings are high (no churn)
        actions = np.stack([env.u_emb for env in vec_env.envs], axis=0)
        for _ in range(2):
            _, _, terms, truncs, infos = vec_env.step(actions)
            self.assertFalse(np.any(terms))
            self.assertFalse(np.any(truncs))

        # Step 3 should trigger truncation
        next_obs, _, terms, truncs, infos = vec_env.step(actions)
        self.assertTrue(np.all(truncs))
        for k in range(4):
            self.assertIn("final_observation", infos[k])
            self.assertIn("episode", infos[k])
            self.assertEqual(infos[k]["episode"]["l"], 3)
            # Final observation has populated history slots [32:66], while reset obs_batch[k][32:] is all zeros
            self.assertGreater(float(np.abs(infos[k]["final_observation"][32:]).sum()), 0.0)
            self.assertAlmostEqual(float(np.abs(next_obs[k, 32:]).sum()), 0.0, places=6)

    def test_invalid_action_shape_raises(self):
        vec_env = VectorizedPersonaEnv(
            item_embeddings=self.item_embs,
            archetypes=self.archetypes[:4],
            num_envs=4,
            backend="mock",
            seed=42,
        )
        vec_env.reset()
        with self.assertRaises(ValueError):
            vec_env.step(np.zeros((2, 32), dtype=np.float32))

    def test_vectorized_vllm_http_integration(self):
        """VectorizedPersonaEnv(backend='vllm') batches all K workers into 1 HTTP POST."""
        _StubVLLMHandler.fail_requests = False
        _StubVLLMHandler.reverse_choices = False
        _StubVLLMHandler.captured_payloads = []

        server = HTTPServer(("127.0.0.1", 0), _StubVLLMHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            url = f"http://127.0.0.1:{port}/v1"
            vec_env = VectorizedPersonaEnv(
                item_embeddings=self.item_embs,
                archetypes=self.archetypes[:8],
                num_envs=8,
                backend="vllm",
                vllm_url=url,
                max_steps=4,
                seed=7,
            )
            vec_env.reset()
            actions = np.random.uniform(-1.0, 1.0, size=(8, 32)).astype(np.float32)
            next_obs, rewards, _, _, infos = vec_env.step(actions)
            self.assertEqual(next_obs.shape, (8, 202))
            self.assertEqual(len(_StubVLLMHandler.captured_payloads), 1)
            self.assertEqual(len(_StubVLLMHandler.captured_payloads[0]["prompt"]), 8)
            self.assertTrue(all(inf["backend"] == "vllm" for inf in infos))
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
