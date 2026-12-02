"""Unit tests for LLMPersonaEnv, APC Prompt Builder, Mock/VLLM Providers."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import json
import sys
import threading
import unittest
from unittest.mock import patch
import urllib.error
from pathlib import Path

import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.envs.base_env import RecEnv
from src.envs.llm_persona_env import (
    LLMPersonaEnv,
    MockFeedbackProvider,
    VLLMFeedbackProvider,
    build_persona_messages,
    build_persona_prompt,
    extract_logprobs_from_choice,
    extract_logprobs_with_diagnostics,
    format_candidate_item_record,
    format_llama3_chat_prompt,
)


class _StubVLLMHandler(BaseHTTPRequestHandler):
    """Lightweight local HTTP handler emulating OpenAI /v1/models & /v1/completions."""

    fail_requests = False
    reverse_choices = False
    captured_payloads = []

    def log_message(self, format, *args):  # noqa: A002
        pass  # Silence HTTP logs during unit tests

    def do_GET(self):
        if self.path.endswith("/models"):
            body = json.dumps({"data": [{"id": "stub-llama3-8b"}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.__class__.fail_requests:
            self.send_response(500)
            self.end_headers()
            self.wfile.write(b"Internal Server Error")
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length)
        payload = json.loads(raw.decode("utf-8"))
        self.__class__.captured_payloads.append(payload)

        prompts = payload.get("prompt", [])
        if isinstance(prompts, str):
            prompts = [prompts]

        choices = []
        for idx, _ in enumerate(prompts):
            # Alternate leading space token keys ("4" vs " 4") to test parser robustness
            if idx % 2 == 0:
                top_lp = {"1": -6.0, "2": -5.0, "3": -3.0, "4": -0.3, "5": -2.0}
            else:
                top_lp = {" 1": -5.0, " 2": -4.0, " 3": -2.0, " 4": -1.5, " 5": -0.4}
            choices.append({"index": idx, "text": "4", "logprobs": {"top_logprobs": [top_lp]}})

        if self.__class__.reverse_choices:
            choices = list(reversed(choices))

        body = json.dumps({"choices": choices}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)


class TestLLMPersonaEnv(unittest.TestCase):
    def setUp(self):
        np.random.seed(42)
        raw = np.random.randn(30, 32).astype(np.float32)
        self.item_embs = raw / np.linalg.norm(raw, axis=1, keepdims=True)
        self.item_ids = [100 + i for i in range(30)]
        self.item_metadata = {
            str(100 + i): {
                "title": f"Test Film {i}",
                "year": 1995 + (i % 10),
                "genres": ["Drama", "Thriller"] if i % 2 == 0 else ["Comedy"],
                "synopsis": f"Synopsis for film {i}.",
            }
            for i in range(30)
        }
        self.archetypes = [
            {
                "archetype_id": 0,
                "user_id": 1001,
                "u_emb": self.item_embs[0].copy(),
                "tau_quit": 2.2,
                "system_prompt": "You are a film critic who loves Test Film 0.",
                "top_genres": ["Drama", "Thriller"],
            },
            {
                "archetype_id": 1,
                "user_id": 1002,
                "u_emb": -self.item_embs[0].copy(),
                "tau_quit": 3.5,
                "system_prompt": "You are a viewer with strict taste.",
                "top_genres": ["Comedy"],
            },
        ]

    def test_prompt_prefix_invariance_for_apc(self):
        """System prompt remains verbatim prefix across history steps for vLLM APC."""
        rec1 = format_candidate_item_record(100, self.item_metadata)
        rec2 = format_candidate_item_record(101, self.item_metadata)
        sys_prompt = self.archetypes[0]["system_prompt"]

        p0 = build_persona_prompt(self.archetypes[0], rec1, history_items=None)
        p1 = build_persona_prompt(
            self.archetypes[0],
            rec2,
            history_items=[("Test Film 0", 5)],
        )

        self.assertTrue(p0.startswith(sys_prompt))
        self.assertTrue(p1.startswith(sys_prompt))
        self.assertIn("Recent Viewing History:", p1)
        self.assertIn("Test Film 0 (Rated 5/5)", p1)
        self.assertIn("[Title: Test Film 1", p1)

    def test_extract_logprobs_handles_leading_spaces(self):
        """Parser handles both 'k' and ' k' token keys and produces valid probabilities."""
        choice = {
            "logprobs": {
                "top_logprobs": [{" 1": -10.0, " 2": -8.0, " 3": -5.0, " 4": -2.0, " 5": -0.2}]
            }
        }
        logits, probs, exp_r = extract_logprobs_from_choice(choice, temperature=1.0)
        self.assertEqual(logits.shape, (5,))
        self.assertEqual(probs.shape, (5,))
        self.assertAlmostEqual(float(np.sum(probs)), 1.0, places=5)
        self.assertGreater(exp_r, 4.0)
        self.assertLessEqual(exp_r, 5.0)

    def test_mock_env_lifecycle_and_churn(self):
        """LLMPersonaEnv(backend='mock') inherits RecEnv, tracks history, and churns."""
        env = LLMPersonaEnv(
            item_embeddings=self.item_embs,
            archetypes=self.archetypes,
            item_metadata=self.item_metadata,
            item_ids=self.item_ids,
            backend="mock",
            max_steps=10,
            seed=42,
        )
        self.assertIsInstance(env, RecEnv)

        obs, info = env.reset(seed=42, options={"archetype_idx": 0})
        self.assertEqual(obs.shape, (202,))
        self.assertEqual(info["archetype_id"], 0)

        act = self.item_embs[0].copy()
        next_obs, reward, term, trunc, step_info = env.step(act)
        self.assertEqual(next_obs.shape, (202,))
        self.assertGreaterEqual(reward, -1.0)
        self.assertLessEqual(reward, 1.25)
        self.assertEqual(step_info["recommended_item"], 0)
        self.assertEqual(step_info["item_id"], 100)
        self.assertEqual(len(env.prompt_history), 1)
        self.assertEqual(env.prompt_history[0][0], "Test Film 0")

        # Verify prepare_step + apply_feedback consistency
        prep = env.prepare_step(self.item_embs[1])
        logits, probs, exp_r = env.provider.score_batch([prep])[0]
        obs2, rew2, term2, trunc2, info2 = env.apply_feedback(prep, logits, probs, exp_r)
        self.assertEqual(obs2.shape, (202,))
        self.assertEqual(info2["recommended_item"], 1)

    def test_vllm_provider_http_batching_and_reordering(self):
        """VLLMFeedbackProvider sends batched prompts and reorders out-of-order choices."""
        _StubVLLMHandler.fail_requests = False
        _StubVLLMHandler.reverse_choices = True
        _StubVLLMHandler.captured_payloads = []

        server = HTTPServer(("127.0.0.1", 0), _StubVLLMHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            url = f"http://127.0.0.1:{port}/v1"
            provider = VLLMFeedbackProvider(vllm_url=url, timeout=3.0, max_retries=2, retry_backoff=0.01)

            env = LLMPersonaEnv(
                item_embeddings=self.item_embs,
                archetypes=self.archetypes,
                item_metadata=self.item_metadata,
                item_ids=self.item_ids,
                backend="vllm",
                vllm_url=url,
                feedback_provider=provider,
                seed=7,
            )
            env.reset(options={"archetype_idx": 0})
            p0 = env.prepare_step(self.item_embs[0])
            p1 = env.prepare_step(self.item_embs[1])

            res = provider.score_batch([p0, p1])
            self.assertEqual(len(res), 2)
            # p0 had index 0 (mode at "4"), p1 had index 1 (mode at " 5")
            _, probs0, exp0 = res[0]
            _, probs1, exp1 = res[1]
            self.assertEqual(int(np.argmax(probs0)), 3)  # rating 4
            self.assertEqual(int(np.argmax(probs1)), 4)  # rating 5
            self.assertLess(exp0, exp1)

            # Verify payload structure
            self.assertEqual(len(_StubVLLMHandler.captured_payloads), 1)
            sent = _StubVLLMHandler.captured_payloads[0]
            self.assertEqual(sent["model"], "stub-llama3-8b")
            self.assertEqual(sent["max_tokens"], 1)
            self.assertIsInstance(sent["prompt"], list)
            self.assertEqual(len(sent["prompt"]), 2)

            # Test strict error vs fallback_to_mock
            _StubVLLMHandler.fail_requests = True
            with self.assertRaises(RuntimeError):
                provider.score_batch([p0])

            fallback_provider = VLLMFeedbackProvider(
                vllm_url=url,
                model_name="stub-llama3-8b",
                max_retries=1,
                retry_backoff=0.01,
                fallback_to_mock=True,
                mock_provider=MockFeedbackProvider(seed=1),
            )
            fb_res = fallback_provider.score_batch([p0])
            self.assertEqual(len(fb_res), 1)
        finally:
            server.shutdown()
            server.server_close()

    def test_format_llama3_chat_prompt_and_apc_invariance(self):
        """Llama-3 chat template preserves APC static system prefix and handles unconditioned mode."""
        sys_p, usr_p0 = build_persona_messages(
            self.archetypes[0], format_candidate_item_record(100, self.item_metadata), history_items=None
        )
        _, usr_p1 = build_persona_messages(
            self.archetypes[0],
            format_candidate_item_record(101, self.item_metadata),
            history_items=[("Test Film 0", 5)],
        )
        c0 = format_llama3_chat_prompt(sys_p, usr_p0, include_bos=False)
        c1 = format_llama3_chat_prompt(sys_p, usr_p1, include_bos=False)

        expected_prefix = f"<|start_header_id|>system<|end_header_id|>\n\n{sys_p}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        self.assertTrue(c0.startswith(expected_prefix))
        self.assertTrue(c1.startswith(expected_prefix))
        self.assertTrue(c0.endswith("<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"))

        empty_p = format_llama3_chat_prompt(None, usr_p0, include_bos=True)
        self.assertTrue(empty_p.startswith("<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"))
        self.assertNotIn("<|start_header_id|>system<|end_header_id|>", empty_p)

    def test_vllm_tokenize_allowed_token_ids_and_bos_dedup(self):
        """VLLMFeedbackProvider discovers digit token IDs via /tokenize, sets allowed_token_ids, and deduplicates BOS."""
        captured = []

        class _FakeResp:
            def __init__(self, obj):
                self._b = json.dumps(obj).encode("utf-8")

            def read(self):
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        digit_map = {"1": 16, "2": 17, "3": 18, "4": 19, "5": 20}

        def fake_urlopen(req, timeout=5.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/v1/models"):
                return _FakeResp({"data": [{"id": "meta-llama/Meta-Llama-3-8B-Instruct"}]})
            body = json.loads(req.data.decode("utf-8"))
            if url.endswith("/tokenize"):
                txt = body["prompt"]
                if txt in digit_map:
                    return _FakeResp({"tokens": [digit_map[txt]]})
                if txt == "<|begin_of_text|>":
                    return _FakeResp({"tokens": [128000]})
                # Default add_special_tokens=True prepends BOS 128000 automatically
                return _FakeResp({"tokens": [128000, 9999]})
            captured.append(body)
            choices = []
            for idx, p in enumerate(body["prompt"]):
                if "Toy Story 2" in p:
                    lp = {"1": -8.0, "2": -6.0, "3": -4.0, "4": -1.5, "5": -0.3}
                else:
                    lp = {"1": -0.2, "2": -1.8, "3": -4.0, "4": -7.0, "5": -9.0}
                choices.append({"index": idx, "text": "5", "logprobs": {"top_logprobs": [lp]}})
            return _FakeResp({"choices": choices})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            provider = VLLMFeedbackProvider(
                vllm_url="http://mock-vllm:8000/v1",
                max_retries=1,
                constraint_mode="allowed_token_ids",
            )
            health = provider.verify_live_health()

        self.assertTrue(health["healthy"])
        self.assertEqual(health["constraint_mode"], "allowed_token_ids")
        self.assertEqual(health["rating_token_ids"], [16, 17, 18, 19, 20])
        self.assertFalse(health["include_bos"])
        self.assertGreater(health["rating_contrast"], 2.0)

        sent = captured[0]
        self.assertEqual(sent["allowed_token_ids"], [16, 17, 18, 19, 20])
        self.assertFalse(sent["prompt"][0].startswith("<|begin_of_text|>"))
        self.assertIn("<|start_header_id|>assistant<|end_header_id|>\n\n", sent["prompt"][0])

    def test_vllm_downgrade_from_allowed_token_ids_to_logit_bias(self):
        """HTTP 400 on allowed_token_ids downgrades cleanly to logit_bias without exhausting max_retries=1."""
        modes_seen = []

        class _FakeResp:
            def __init__(self, obj):
                self._b = json.dumps(obj).encode("utf-8")

            def read(self):
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        digit_map = {"1": 16, "2": 17, "3": 18, "4": 19, "5": 20}

        def fake_urlopen(req, timeout=5.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/v1/models"):
                return _FakeResp({"data": [{"id": "stub-llama3"}]})
            body = json.loads(req.data.decode("utf-8"))
            if url.endswith("/tokenize"):
                txt = body["prompt"]
                if txt in digit_map:
                    return _FakeResp({"tokens": [digit_map[txt]]})
                return _FakeResp({"tokens": [128000]})
            if "allowed_token_ids" in body:
                modes_seen.append("allowed_token_ids")
                raise urllib.error.HTTPError(url, 400, "allowed_token_ids unsupported", {}, io.BytesIO(b"unsupported"))
            modes_seen.append("logit_bias" if "logit_bias" in body else "other")
            return _FakeResp(
                {
                    "choices": [
                        {
                            "index": i,
                            "text": "4",
                            "logprobs": {"top_logprobs": [{"1": -6.0, "2": -5.0, "3": -2.0, "4": -0.3, "5": -2.0}]},
                        }
                        for i in range(len(body["prompt"]))
                    ]
                }
            )

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            provider = VLLMFeedbackProvider(
                vllm_url="http://mock-vllm:8000/v1",
                max_retries=1,
                constraint_mode="allowed_token_ids",
            )
            res = provider.score_batch([{"system_prompt": "Sys", "user_prompt": "Usr", "prompt": "Sys\n\nUsr"}])

        self.assertEqual(modes_seen, ["allowed_token_ids", "logit_bias"])
        self.assertEqual(len(res), 1)
        self.assertEqual(provider.get_diagnostics()["constraint_mode"], "logit_bias")
        self.assertEqual(provider.get_diagnostics()["full_5_digit_rate"], 1.0)

    def test_vllm_health_check_rejects_uniform_fallback(self):
        """verify_live_health raises RuntimeError if top_logprobs omit all digits '1'..'5'."""
        class _FakeResp:
            def __init__(self, obj):
                self._b = json.dumps(obj).encode("utf-8")

            def read(self):
                return self._b

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(req, timeout=5.0):
            url = req.full_url if hasattr(req, "full_url") else str(req)
            if url.endswith("/v1/models"):
                return _FakeResp({"data": [{"id": "stub-llama3"}]})
            if url.endswith("/tokenize"):
                raise urllib.error.HTTPError(url, 404, "Not Found", {}, io.BytesIO(b""))
            body = json.loads(req.data.decode("utf-8"))
            choices = [
                {
                    "index": idx,
                    "text": "\n",
                    "logprobs": {"top_logprobs": [{" ": -0.1, "\n": -2.0, "I": -3.0, "Sure": -4.0, "Based": -5.0}]},
                }
                for idx in range(len(body["prompt"]))
            ]
            return _FakeResp({"choices": choices})

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            provider = VLLMFeedbackProvider(vllm_url="http://mock-vllm:8000/v1", max_retries=1)
            with self.assertRaises(RuntimeError):
                provider.verify_live_health()


if __name__ == "__main__":
    unittest.main()
