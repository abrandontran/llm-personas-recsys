"""Unit and integration tests for Milestone 3 OPE, KuaiRec Multi-Step, Behavioral Synthesis, and Live Fidelity."""

import importlib.util
import json
import pickle
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.data.archetypes import CANONICAL_GENRES
from src.metrics.ope import (
    bootstrap_paired_metric,
    evaluate_doubly_robust,
    evaluate_doubly_robust_per_trajectory,
    evaluate_kuairec_multistep,
    evaluate_snips,
    evaluate_snips_per_trajectory,
)
from src.models.cql import CQLAgent
from src.models.sac import SACAgent
from scripts.evaluate_fidelity_ablation import run_fidelity_ablation_evaluation


class _FakeHTTPResponse:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False


def _load_script(rel_path: str, mod_name: str):
    path = project_root / rel_path
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestMilestone3Eval(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)
        raw = np.random.randn(30, 32).astype(np.float32)
        self.item_embs = raw / np.linalg.norm(raw, axis=1, keepdims=True)

    def test_bootstrap_paired_metric(self):
        """Paired bootstrap handles single arrays, identical pairs, and clear shifts."""
        a = [1.0, 2.0, 3.0, 4.0, 5.0]
        res_single = bootstrap_paired_metric(a, num_resamples=500, seed=42)
        self.assertAlmostEqual(res_single["mean"], 3.0, places=5)
        self.assertLessEqual(res_single["ci_low"], 3.0)
        self.assertGreaterEqual(res_single["ci_high"], 3.0)

        res_same = bootstrap_paired_metric(a, a, num_resamples=500, seed=42)
        self.assertAlmostEqual(res_same["diff"], 0.0, places=6)
        self.assertAlmostEqual(res_same["p_value"], 1.0, places=6)

        rng = np.random.default_rng(42)
        x = rng.normal(1.5, 0.2, size=80)
        y = rng.normal(0.5, 0.2, size=80)
        res_diff = bootstrap_paired_metric(x, y, num_resamples=1000, seed=42)
        self.assertGreater(res_diff["diff"], 0.8)
        self.assertGreater(res_diff["diff_ci_low"], 0.8)
        self.assertLess(res_diff["p_value"], 0.01)

    def test_per_trajectory_ope_consistency(self):
        """Per-trajectory SNIPS and DR estimators match scalar versions cleanly."""
        trajs = []
        for _ in range(10):
            t_len = 4
            traj = []
            for t in range(t_len):
                obs = np.random.randn(202).astype(np.float32)
                idx = int(np.random.randint(0, 30))
                act = self.item_embs[idx]
                rew = float(np.random.uniform(-0.5, 1.25))
                traj.append({"obs": obs, "action": act, "reward": rew, "item_idx": idx})
            trajs.append(traj)

        cql = CQLAgent(obs_dim=202, action_dim=32, hidden_dim=32)
        pol_fn = lambda o: o[:32]

        g_snips, t_snips = evaluate_snips_per_trajectory(trajs, pol_fn, self.item_embs, tau_pi=0.2)
        s_snips = evaluate_snips(trajs, pol_fn, item_embeddings=self.item_embs, tau_pi=0.2)
        self.assertAlmostEqual(g_snips, s_snips, places=5)
        self.assertEqual(t_snips.shape, (10,))

        g_dr, t_dr = evaluate_doubly_robust_per_trajectory(
            trajs, pol_fn, cql, self.item_embs, tau_pi=0.2, normalize_per_step=True
        )
        s_dr = evaluate_doubly_robust(
            trajs, pol_fn, cql, item_embeddings=self.item_embs, tau_pi=0.2, normalize_per_step=True
        )
        self.assertAlmostEqual(g_dr, s_dr, places=5)
        self.assertEqual(t_dr.shape, (10,))

    def test_kuairec_multistep_churn_and_history(self):
        """KuaiRec multi-step rollout updates FIFO history, masks repeats, and detects churn."""
        num_users, num_items = 12, 30
        # Row 0..5 love all items (rating 4.5 -> never churn); Row 6..11 dislike all (rating 1.0 -> immediate churn)
        kr_mat = np.zeros((num_users, num_items), dtype=np.float32)
        kr_mat[:6, :] = 4.5
        kr_mat[6:, :] = 1.0

        obs_history_seen = []

        def tracking_policy(obs: np.ndarray) -> np.ndarray:
            obs_history_seen.append(obs.copy())
            return np.ones(32, dtype=np.float32)

        res = evaluate_kuairec_multistep(
            policy=tracking_policy,
            kuairec_embs=self.item_embs,
            kuairec_matrix=kr_mat,
            max_steps=5,
            tau_quit=2.0,
            rating_threshold=3.0,
        )
        self.assertEqual(res["num_users"], 12)
        # First 6 users complete 5 steps; last 6 churn on step 1 -> mean length 3.0, churn rate 0.5
        self.assertAlmostEqual(res["mean_length"], 3.0, places=5)
        self.assertAlmostEqual(res["churn_rate"], 0.5, places=5)
        self.assertAlmostEqual(res["hit_rate"], 0.5, places=5)
        # Step 1 for user 0 has zero history; step 2 has populated rating in slot 32+32=64
        self.assertAlmostEqual(float(obs_history_seen[0][64]), 0.0)
        self.assertAlmostEqual(float(obs_history_seen[1][64]), 4.5)

    def test_behavioral_metrics_computation(self):
        m3_mod = _load_script("scripts/11_evaluate_milestone3.py", "m3_eval_mod")
        genre_mat = np.zeros((4, 18), dtype=np.float32)
        genre_mat[0, 0] = 1.0  # Action
        genre_mat[1, 1] = 1.0  # Adventure
        genre_mat[2, 2] = 1.0  # Animation
        genre_mat[3, 0] = 1.0  # Action repeat

        diverse_ep = [[0, 1, 2]]
        repetitive_ep = [[0, 3, 0]]
        b_div = m3_mod.compute_episode_behavioral_metrics(diverse_ep, genre_mat)
        b_rep = m3_mod.compute_episode_behavioral_metrics(repetitive_ep, genre_mat)

        self.assertGreater(b_div["mean_genre_entropy"], b_rep["mean_genre_entropy"])
        self.assertEqual(b_div["mean_unique_genres"], 3.0)
        self.assertEqual(b_div["repeat_genre_rate"], 0.0)
        self.assertEqual(b_rep["repeat_genre_rate"], 1.0)

    def test_full_live_fidelity_ablation_batched_bootstrap(self):
        """Upgraded fidelity evaluator runs batched full-live scoring + bootstrap p-values."""
        def fake_urlopen(req, timeout=5.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/models"):
                return _FakeHTTPResponse({"data": [{"id": "stub-llama3-8b"}]})
            body = json.loads(req.data.decode("utf-8"))
            prompts = body.get("prompt", [])
            if isinstance(prompts, str):
                prompts = [prompts]
            choices = [
                {
                    "index": idx,
                    "text": "4",
                    "logprobs": {"top_logprobs": [{"1": -6.0, "2": -5.0, "3": -2.0, "4": -0.3, "5": -2.0}]},
                }
                for idx in range(len(prompts))
            ]
            return _FakeHTTPResponse({"choices": choices})

        user_embs = np.random.randn(6, 32).astype(np.float32)
        item_ids = [10 + i for i in range(30)]
        user_ids = list(range(6))
        meta = {
            str(iid): {"title": f"Film {iid}", "year": 2001, "genres": [CANONICAL_GENRES[idx % 4]]}
            for idx, iid in enumerate(item_ids)
        }
        train_inter = {uid: [(item_ids[k], 4.0, k) for k in range(5)] for uid in user_ids}
        eval_inter = {uid: [(item_ids[5 + k], float(3 + (k % 3)), 10 + k) for k in range(16)] for uid in user_ids}
        splits = {
            "user_ids": user_ids,
            "item_ids": item_ids,
            "train_interactions": train_inter,
            "eval_interactions": eval_inter,
        }
        archs = [{"archetype_id": 0, "u_emb": user_embs[0], "system_prompt": "Test critic."}]

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = run_fidelity_ablation_evaluation(
                data_splits=splits,
                item_metadata=meta,
                archetypes=archs,
                item_embeddings=self.item_embs,
                user_embeddings=user_embs,
                num_eval_users=6,
                seed=42,
                vllm_url="http://mock-vllm:8000/v1",
                full_live=True,
                batch_size=8,
                num_bootstrap=100,
            )
        self.assertTrue(res["metadata"]["full_live"])
        # 6 users * 16 items * 3 regimes = 288 live vLLM queries
        self.assertEqual(res["metadata"]["live_vllm_queries"], 288)
        self.assertIn("pairwise_bootstrap", res)
        self.assertIn("psi_u_vs_psi_generic", res["pairwise_bootstrap"])
        self.assertIn("p_value", res["pairwise_bootstrap"]["psi_u_vs_psi_empty"]["ndcg_at_10"])

    def test_end_to_end_milestone3_pipeline_and_plotting(self):
        """Full Milestone 3 eval + plotting pipeline executes cleanly in mock mode."""
        m3_mod = _load_script("scripts/11_evaluate_milestone3.py", "m3_eval_mod")
        plot_mod = _load_script("scripts/12_plot_milestone3_figures.py", "m3_plot_mod")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            art = tmp / "artifacts"
            art.mkdir()

            num_users, num_items = 12, 30
            user_ids = list(range(num_users))
            item_ids = [100 + i for i in range(num_items)]
            user_embs = np.random.randn(num_users, 32).astype(np.float32)

            meta = {
                str(iid): {
                    "title": f"Movie {iid}",
                    "year": 2002,
                    "genres": [CANONICAL_GENRES[i % 5]],
                    "synopsis": "Plot summary.",
                }
                for i, iid in enumerate(item_ids)
            }
            train_inter = {uid: [(item_ids[k % num_items], 4.0, k) for k in range(6)] for uid in user_ids}
            eval_inter = {uid: [(item_ids[(k + 6) % num_items], 3.5, k + 10) for k in range(5)] for uid in user_ids}
            splits = {
                "user_ids": user_ids,
                "item_ids": item_ids,
                "train_interactions": train_inter,
                "eval_interactions": eval_inter,
            }
            with open(art / "data_splits.pkl", "wb") as f:
                pickle.dump(splits, f)
            with open(art / "item_metadata.json", "w", encoding="utf-8") as f:
                json.dump(meta, f)

            archs = [
                {
                    "archetype_id": i,
                    "user_id": i,
                    "u_emb": self.item_embs[i].tolist(),
                    "tau_quit": 2.0,
                    "system_prompt": f"Persona {i}",
                    "top_genres": [CANONICAL_GENRES[i % 5]],
                }
                for i in range(4)
            ]
            with open(art / "user_archetypes_k32.json", "w", encoding="utf-8") as f:
                json.dump(archs, f)

            np.save(art / "item_embeddings_d32.npy", self.item_embs)
            np.save(art / "user_embeddings_d32.npy", user_embs)
            np.save(art / "kuairec_embeddings_d32.npy", self.item_embs)
            np.save(art / "kuairec_matrix.npy", np.full((15, num_items), 3.5, dtype=np.float32))

            cql = CQLAgent(obs_dim=202, action_dim=32, hidden_dim=256)
            cql.save(art / "cql_baseline.pt")
            sac1 = SACAgent(obs_dim=202, action_dim=32, hidden_dim=256)
            sac1.save(art / "sac_recsim_baseline.pt")
            sac2 = SACAgent(obs_dim=202, action_dim=32, hidden_dim=256)
            sac2.save(art / "sac_llm_persona.pt")

            out_json = art / "m3_evaluation" / "milestone3_results.json"
            res = m3_mod.run_milestone3_evaluation(
                artifacts_dir=art,
                output_file=out_json,
                backend="mock",
                num_eval_trajs=12,
                kuairec_max_steps=5,
                kuairec_max_users=10,
                n_rollouts_per_archetype=1,
                num_bootstrap=50,
                max_ep_steps=5,
                seed=42,
            )

            self.assertTrue(out_json.exists())
            for pname in ["Random", "Offline CQL", "RecSim SAC", "LLM SAC"]:
                self.assertIn(pname, res["movielens_ope"]["uniform"])
                self.assertIn(pname, res["kuairec"])
                self.assertIn(pname, res["cross_simulator"]["M_LLM"])
                self.assertIn(pname, res["transfer_gaps"])

            figs = plot_mod.render_milestone3_figures(
                results_json=out_json,
                output_dir=art / "m3_evaluation",
                fidelity_json=art / "nonexistent_fidelity.json",
            )
            self.assertEqual(len(figs), 2)
            for fp in figs:
                self.assertTrue(fp.exists() and fp.stat().st_size > 1000)

    def test_fidelity_ablation_uses_llama3_chat_and_differentiates_regimes(self):
        """Verifies live fidelity ablation sends Llama-3 chat prompts across psi_u, psi_generic, psi_empty and records diagnostics."""
        sent_prompts = []

        def fake_urlopen(req, timeout=5.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/v1/models"):
                return _FakeHTTPResponse({"data": [{"id": "meta-llama/Meta-Llama-3-8B-Instruct"}]})
            body = json.loads(req.data.decode("utf-8"))
            if url.endswith("/tokenize"):
                digit_map = {"1": 16, "2": 17, "3": 18, "4": 19, "5": 20, "<|begin_of_text|>": 128000}
                txt = body["prompt"]
                if txt in digit_map:
                    return _FakeHTTPResponse({"tokens": [digit_map[txt]]})
                return _FakeHTTPResponse({"tokens": [128000, 999]})

            prompts = body.get("prompt", [])
            sent_prompts.extend(prompts)
            choices = []
            for idx, p in enumerate(prompts):
                if "Toy Story 2" in p:
                    lp = {"1": -8.0, "2": -6.0, "3": -4.0, "4": -1.5, "5": -0.2}
                elif "Saw III" in p:
                    lp = {"1": -0.2, "2": -1.5, "3": -4.0, "4": -6.0, "5": -8.0}
                elif "Test critic." in p:
                    lp = {"1": -6.0, "2": -5.0, "3": -3.0, "4": -0.3, "5": -1.5}
                elif "average movie viewer" in p:
                    lp = {"1": -4.0, "2": -2.0, "3": -0.4, "4": -2.0, "5": -4.0}
                else:
                    lp = {"1": -0.5, "2": -1.5, "3": -2.5, "4": -4.0, "5": -5.0}
                choices.append({"index": idx, "text": "4", "logprobs": {"top_logprobs": [lp]}})
            return _FakeHTTPResponse({"choices": choices})

        user_embs = np.random.randn(5, 32).astype(np.float32)
        item_ids = [10 + i for i in range(30)]
        user_ids = list(range(5))
        meta = {
            str(iid): {"title": f"Film {iid}", "year": 2001, "genres": [CANONICAL_GENRES[idx % 4]]}
            for idx, iid in enumerate(item_ids)
        }
        train_inter = {uid: [(item_ids[k], 4.0, k) for k in range(5)] for uid in user_ids}
        eval_inter = {uid: [(item_ids[5 + k], float(4 if k % 2 == 0 else 2), 10 + k) for k in range(16)] for uid in user_ids}
        splits = {
            "user_ids": user_ids,
            "item_ids": item_ids,
            "train_interactions": train_inter,
            "eval_interactions": eval_inter,
        }
        archs = [{"archetype_id": 0, "u_emb": user_embs[0], "system_prompt": "Test critic."}]

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            res = run_fidelity_ablation_evaluation(
                data_splits=splits,
                item_metadata=meta,
                archetypes=archs,
                item_embeddings=self.item_embs,
                user_embeddings=user_embs,
                num_eval_users=5,
                seed=42,
                vllm_url="http://mock-vllm:8000/v1",
                full_live=True,
                batch_size=16,
                num_bootstrap=50,
            )

        self.assertTrue(res["metadata"]["vllm_health_probe"]["healthy"])
        self.assertEqual(res["metadata"]["vllm_diagnostics"]["full_5_digit_rate"], 1.0)
        self.assertNotAlmostEqual(res["psi_u"]["user_mean_rmse"], res["psi_empty"]["user_mean_rmse"], places=3)
        self.assertTrue(any("<|start_header_id|>system<|end_header_id|>" in p for p in sent_prompts))
        self.assertTrue(any(p.startswith("<|start_header_id|>user<|end_header_id|>") for p in sent_prompts))


if __name__ == "__main__":
    unittest.main()
