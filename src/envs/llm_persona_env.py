"""Unified LLM Persona Gymnasium Simulation Environment (LLMPersonaEnv).

Supports dual execution backends through a pluggable feedback provider interface:
1. 'mock': Local CPU simulation using latent cosine similarity with calibrated
   Gaussian + Dirichlet token logit noise (zero network/GPU latency).
2. 'vllm': High-throughput batched HTTP client querying a live vLLM endpoint
   with Automatic Prefix Caching (APC) and single-pass logprob extraction.

Designed for both single-environment stepping and batched vectorized stepping
across k=32 parallel user archetypes via prepare_step() -> score_batch() -> apply_feedback().
"""

from abc import ABC, abstractmethod
import json
import logging
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

from src.envs.base_env import RecEnv

logger = logging.getLogger(__name__)

RATING_TOKENS: List[str] = ["1", "2", "3", "4", "5"]
RATING_VALUES: np.ndarray = np.array([1, 2, 3, 4, 5], dtype=np.int64)


def format_candidate_item_record(
    item_id: Any,
    item_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Formats a catalog item into a structured semantic prompt record.

    Args:
        item_id: Item identifier key in item_metadata.
        item_metadata: Optional mapping from item ID (str or int) to metadata dict.

    Returns:
        Formatted string '[Title: ... | Year: ... | Genres: ... | Synopsis: ...]'.
    """
    meta: Dict[str, Any] = {}
    if item_metadata is not None:
        meta = item_metadata.get(str(item_id)) or item_metadata.get(item_id) or {}

    title = meta.get("title", f"Movie #{item_id}")
    year = meta.get("year", "N/A")
    genres_list = meta.get("genres", ["Drama"])
    genres = ", ".join(genres_list) if isinstance(genres_list, list) else str(genres_list)
    synopsis = meta.get("synopsis", "A feature film.")
    return f"[Title: {title} | Year: {year} | Genres: {genres} | Synopsis: {synopsis}]"


def _extract_item_title(
    item_id: Any,
    item_metadata: Optional[Dict[str, Any]] = None,
) -> str:
    """Extracts human-readable movie title for interaction history prompts."""
    if item_metadata is not None:
        meta = item_metadata.get(str(item_id)) or item_metadata.get(item_id) or {}
        if "title" in meta:
            return str(meta["title"])
    return f"Movie #{item_id}"


def build_persona_prompt(
    archetype: Dict[str, Any],
    item_record: str,
    history_items: Optional[List[Tuple[str, int]]] = None,
) -> str:
    """Constructs an APC-aligned persona scoring prompt.

    Places the static archetype `system_prompt` verbatim at the beginning of the
    prompt string so vLLM Automatic Prefix Caching (APC) achieves a 100% KV-cache
    hit rate across steps for each archetype worker.

    Args:
        archetype: User archetype dictionary containing 'system_prompt'.
        item_record: Formatted semantic record of the candidate item.
        history_items: Optional list of recent (title, rating) tuples (newest first).

    Returns:
        Prompt string ready for single-token rating logprob extraction.
    """
    system_prompt = archetype.get("system_prompt")
    if not system_prompt:
        top_genres = ", ".join(archetype.get("top_genres", ["Drama", "Comedy"]))
        tau_quit = float(archetype.get("tau_quit", 3.0))
        system_prompt = (
            f"You are a movie viewer with specific personal tastes.\n"
            f"Favorite Genres: {top_genres}\n"
            f"Rating Style: You quit watching recommendations when movies fall below rating {tau_quit:.1f}/5.0.\n"
            f"Rate recommended movies realistically on a 1.0 to 5.0 scale reflecting your taste."
        )

    parts: List[str] = [system_prompt]

    if history_items:
        hist_lines = ["Recent Viewing History:"]
        for title, rating in history_items[:5]:
            hist_lines.append(f"- {title} (Rated {int(rating)}/5)")
        parts.append("\n".join(hist_lines))

    parts.append(
        f"Candidate Recommendation: {item_record}\n"
        f"Rate this movie (1, 2, 3, 4, or 5). Respond with a single integer digit only:"
    )

    return "\n\n".join(parts)


def extract_logprobs_from_choice(
    choice: Dict[str, Any],
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Extracts 5-class rating logits, probabilities, and expected rating from a vLLM choice.

    Args:
        choice: Single choice dict from OpenAI-compatible /v1/completions response.
        temperature: Softmax temperature scaling factor (> 0).

    Returns:
        Tuple of (logits [5], probs [5], expected_rating in [1.0, 5.0]).
    """
    logprobs_obj = choice.get("logprobs") or {}
    top_list = logprobs_obj.get("top_logprobs") or [{}]
    top_logprobs: Dict[str, float] = top_list[0] if (len(top_list) > 0 and top_list[0]) else {}

    raw_lps: List[float] = []
    for tok in RATING_TOKENS:
        lp = top_logprobs.get(tok, top_logprobs.get(f" {tok}", -20.0))
        raw_lps.append(float(lp))

    temp = max(1e-5, float(temperature))
    scaled_logits = (np.array(raw_lps, dtype=np.float64) / temp)

    max_l = float(np.max(scaled_logits))
    exp_l = np.exp(scaled_logits - max_l)
    probs_64 = exp_l / float(np.sum(exp_l))
    probs_64 /= np.sum(probs_64)

    expected_rating = float(np.clip(np.sum(RATING_VALUES.astype(np.float64) * probs_64), 1.0, 5.0))
    return scaled_logits.astype(np.float32), probs_64.astype(np.float32), expected_rating


class BasePersonaFeedbackProvider(ABC):
    """Abstract provider interface for scoring candidate movie recommendations."""

    @abstractmethod
    def score_batch(
        self,
        requests: List[Dict[str, Any]],
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        """Scores a batch of candidate recommendations.

        Args:
            requests: List of dicts produced by LLMPersonaEnv.prepare_step().

        Returns:
            List of (logits [5], probs [5], expected_rating) tuples matching request order.
        """
        raise NotImplementedError


class MockFeedbackProvider(BasePersonaFeedbackProvider):
    """Fast local CPU feedback provider emulating LLM rating logit distributions."""

    def __init__(
        self,
        noise_std: float = 0.25,
        dirichlet_alpha: float = 0.2,
        dirichlet_eps: float = 0.05,
        temperature: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        self.noise_std = float(noise_std)
        self.dirichlet_alpha = float(dirichlet_alpha)
        self.dirichlet_eps = float(dirichlet_eps)
        self.temperature = float(temperature)
        self.np_random = np.random.default_rng(seed)

    def score_batch(
        self,
        requests: List[Dict[str, Any]],
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        if not requests:
            return []

        ratings_grid = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        scale = max(0.1, self.noise_std * 2.0)
        temp = max(1e-5, self.temperature)

        # Vectorized cosine similarity computation across the batch
        u_mat = np.stack([req["u_emb"] for req in requests], axis=0).astype(np.float64)
        i_mat = np.stack([req["item_emb"] for req in requests], axis=0).astype(np.float64)
        cos_sims = np.sum(u_mat * i_mat, axis=1)  # (B,)
        expected_ratings = np.clip(3.0 + 2.0 * cos_sims, 1.0, 5.0)

        results: List[Tuple[np.ndarray, np.ndarray, float]] = []
        for idx, req in enumerate(requests):
            exp_r = float(expected_ratings[idx])
            rng = req.get("rng") or self.np_random

            base_logits = -0.5 * ((ratings_grid - exp_r) / scale) ** 2
            max_l = float(np.max(base_logits))
            exp_l = np.exp(base_logits - max_l)
            base_probs = exp_l / float(np.sum(exp_l))

            if self.dirichlet_eps > 0.0:
                diri_noise = rng.dirichlet(np.full(5, self.dirichlet_alpha))
                probs = (1.0 - self.dirichlet_eps) * base_probs + self.dirichlet_eps * diri_noise
            else:
                probs = base_probs

            probs = probs / float(np.sum(probs))
            probs /= float(np.sum(probs))
            logits = (np.log(np.clip(probs, 1e-12, 1.0)) / temp).astype(np.float32)

            results.append((logits, probs.astype(np.float32), exp_r))

        return results


class VLLMFeedbackProvider(BasePersonaFeedbackProvider):
    """High-throughput batched HTTP client for live vLLM /v1/completions inference."""

    def __init__(
        self,
        vllm_url: str = "http://127.0.0.1:8000/v1",
        model_name: Optional[str] = None,
        temperature: float = 1.0,
        timeout: float = 15.0,
        max_retries: int = 3,
        retry_backoff: float = 0.5,
        fallback_to_mock: bool = False,
        mock_provider: Optional[MockFeedbackProvider] = None,
    ) -> None:
        self.vllm_url = vllm_url.rstrip("/")
        self.model_name = model_name
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.max_retries = int(max(1, max_retries))
        self.retry_backoff = float(retry_backoff)
        self.fallback_to_mock = bool(fallback_to_mock)
        self.mock_provider = mock_provider or MockFeedbackProvider(temperature=self.temperature)

    def resolve_model_name(self) -> str:
        """Queries /v1/models to discover the served model ID if not explicitly configured."""
        if self.model_name:
            return self.model_name

        endpoint = f"{self.vllm_url}/models"
        try:
            req = urllib.request.Request(endpoint)
            with urllib.request.urlopen(req, timeout=min(5.0, self.timeout)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                models = data.get("data", [])
                if models and isinstance(models[0], dict) and "id" in models[0]:
                    self.model_name = str(models[0]["id"])
                    logger.info(f"Resolved vLLM served model ID: '{self.model_name}'")
                    return self.model_name
        except Exception as exc:
            logger.debug(f"Could not auto-detect vLLM model from {endpoint}: {exc}")

        self.model_name = "meta-llama/Meta-Llama-3-8B-Instruct"
        return self.model_name

    def score_batch(
        self,
        requests: List[Dict[str, Any]],
    ) -> List[Tuple[np.ndarray, np.ndarray, float]]:
        if not requests:
            return []

        model_id = self.resolve_model_name()
        prompts = [req["prompt"] for req in requests]
        endpoint = f"{self.vllm_url}/completions"
        payload = {
            "model": model_id,
            "prompt": prompts,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": 5,
        }
        encoded = json.dumps(payload).encode("utf-8")

        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                endpoint,
                data=encoded,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    res = json.loads(resp.read().decode("utf-8"))

                choices = res.get("choices", [])
                if len(choices) != len(requests):
                    raise ValueError(
                        f"vLLM returned {len(choices)} choices for batch size {len(requests)}"
                    )

                # Re-align choices by 'index' to ensure exact prompt ordering
                ordered: List[Optional[Dict[str, Any]]] = [None] * len(requests)
                has_indices = all("index" in ch for ch in choices)
                if has_indices:
                    for ch in choices:
                        idx = int(ch["index"])
                        if not (0 <= idx < len(requests)):
                            raise ValueError(f"Out-of-bounds choice index {idx}")
                        ordered[idx] = ch
                else:
                    ordered = list(choices)

                results: List[Tuple[np.ndarray, np.ndarray, float]] = []
                for ch in ordered:
                    if ch is None:
                        raise ValueError("Missing choice entry in vLLM batched response")
                    results.append(extract_logprobs_from_choice(ch, temperature=self.temperature))
                return results

            except (
                urllib.error.URLError,
                urllib.error.HTTPError,
                TimeoutError,
                ConnectionError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_error = exc
                if attempt < self.max_retries - 1:
                    sleep_s = self.retry_backoff * (2 ** attempt)
                    logger.warning(
                        f"vLLM batch request attempt {attempt + 1}/{self.max_retries} failed ({exc}); "
                        f"retrying in {sleep_s:.2f}s..."
                    )
                    time.sleep(sleep_s)

        if self.fallback_to_mock:
            logger.warning(
                f"vLLM failed after {self.max_retries} attempts ({last_error}); "
                "falling back to MockFeedbackProvider."
            )
            return self.mock_provider.score_batch(requests)

        raise RuntimeError(
            f"vLLM batched request failed after {self.max_retries} attempts: {last_error}"
        )


class LLMPersonaEnv(RecEnv):
    """Unified Gymnasium Environment coupling RL policies to in silico LLM personas."""

    def __init__(
        self,
        item_embeddings: Optional[np.ndarray] = None,
        archetypes: Optional[List[Dict[str, Any]]] = None,
        item_metadata: Optional[Dict[str, Any]] = None,
        item_ids: Optional[List[Any]] = None,
        backend: str = "mock",
        vllm_url: Optional[str] = None,
        vllm_model: Optional[str] = None,
        max_steps: int = 20,
        alpha_retention: float = 0.25,
        temperature: float = 1.0,
        noise_std: float = 0.25,
        dirichlet_alpha: float = 0.2,
        dirichlet_eps: float = 0.05,
        include_prompt_history: bool = True,
        fallback_to_mock: bool = False,
        seed: Optional[int] = None,
        feedback_provider: Optional[BasePersonaFeedbackProvider] = None,
        item_embs: Optional[np.ndarray] = None,
        **kwargs: Any,
    ) -> None:
        if item_embeddings is None:
            if item_embs is not None:
                item_embeddings = item_embs
            else:
                raise ValueError("Must provide either item_embeddings or item_embs.")

        super().__init__(item_embeddings=item_embeddings, seed=seed)

        if not archetypes:
            self.archetypes: List[Dict[str, Any]] = [
                {
                    "archetype_id": 0,
                    "user_id": 0,
                    "u_emb": np.zeros(32, dtype=np.float32),
                    "tau_quit": 3.0,
                    "top_genres": ["Drama", "Comedy"],
                }
            ]
        else:
            self.archetypes = list(archetypes)

        self.item_metadata = item_metadata
        if item_ids is not None:
            self._idx_to_item_id: List[Any] = list(item_ids)
        elif item_metadata is not None and len(item_metadata) >= self.num_items:
            self._idx_to_item_id = list(item_metadata.keys())[: self.num_items]
        else:
            self._idx_to_item_id = list(range(self.num_items))

        self.backend = backend.lower().strip()
        self.max_steps = int(max_steps)
        self.alpha_retention = float(alpha_retention)
        self.include_prompt_history = bool(include_prompt_history)

        if feedback_provider is not None:
            self.provider: BasePersonaFeedbackProvider = feedback_provider
        elif self.backend == "mock":
            self.provider = MockFeedbackProvider(
                noise_std=noise_std,
                dirichlet_alpha=dirichlet_alpha,
                dirichlet_eps=dirichlet_eps,
                temperature=temperature,
                seed=seed,
            )
        elif self.backend == "vllm":
            self.provider = VLLMFeedbackProvider(
                vllm_url=vllm_url or "http://127.0.0.1:8000/v1",
                model_name=vllm_model,
                temperature=temperature,
                fallback_to_mock=fallback_to_mock,
            )
        else:
            raise ValueError(f"Unsupported backend '{backend}'. Must be 'mock' or 'vllm'.")

        # Dynamic state
        self.current_archetype: Dict[str, Any] = self.archetypes[0]
        self.tau_quit: float = 3.0
        self.consecutive_low_ratings: int = 0
        self.prompt_history: List[Tuple[str, int]] = []
        self.current_step: int = 0

    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed, options=options)

        if options and "archetype_id" in options:
            matched = [a for a in self.archetypes if a.get("archetype_id") == options["archetype_id"]]
            self.current_archetype = matched[0] if matched else self.archetypes[0]
        elif options and "archetype_idx" in options:
            idx = int(options["archetype_idx"]) % len(self.archetypes)
            self.current_archetype = self.archetypes[idx]
        elif options and "user_id" in options:
            matched = [a for a in self.archetypes if a.get("user_id") == options["user_id"]]
            self.current_archetype = matched[0] if matched else self.archetypes[0]
        else:
            idx = int(self.np_random.integers(0, len(self.archetypes)))
            self.current_archetype = self.archetypes[idx]

        raw_u = self.current_archetype.get("u_emb", np.zeros(32, dtype=np.float32))
        u_arr = np.asarray(raw_u, dtype=np.float32).reshape(32)
        norm_u = float(np.linalg.norm(u_arr))
        if norm_u > 1e-8:
            self.u_emb = (u_arr / norm_u).astype(np.float32)
        else:
            self.u_emb = u_arr.copy()

        self.tau_quit = float(self.current_archetype.get("tau_quit", 3.0))
        self.consecutive_low_ratings = 0
        self.prompt_history.clear()
        self.current_step = 0

        obs = self._get_observation()
        info: Dict[str, Any] = {
            "user_id": self.current_archetype.get("user_id"),
            "archetype_id": self.current_archetype.get("archetype_id"),
            "step": 0,
            "tau_quit": self.tau_quit,
            "backend": self.backend,
        }
        return obs, info

    def prepare_step(self, action: np.ndarray) -> Dict[str, Any]:
        """Selects candidate item via MIPS and prepares scoring request without calling provider."""
        item_idx = self.mips_cosine_selection(action)
        self.consumed_items.add(item_idx)
        item_emb = self.item_embeddings[item_idx]

        item_id = (
            self._idx_to_item_id[item_idx]
            if item_idx < len(self._idx_to_item_id)
            else item_idx
        )
        item_record = format_candidate_item_record(item_id, self.item_metadata)
        prompt = build_persona_prompt(
            archetype=self.current_archetype,
            item_record=item_record,
            history_items=self.prompt_history if self.include_prompt_history else None,
        )

        return {
            "item_idx": int(item_idx),
            "item_id": item_id,
            "item_emb": item_emb,
            "u_emb": self.u_emb,
            "prompt": prompt,
            "rng": self.np_random,
        }

    def apply_feedback(
        self,
        prepared: Dict[str, Any],
        logits: np.ndarray,
        probs: np.ndarray,
        expected_rating: float,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Updates environment state from scored rating distribution and checks churn."""
        item_idx = int(prepared["item_idx"])
        item_id = prepared["item_id"]
        e_it = prepared["item_emb"]

        p_sample = np.asarray(probs, dtype=np.float64)
        p_sample /= float(np.sum(p_sample))
        r_t = int(self.np_random.choice(RATING_VALUES, p=p_sample))

        if r_t <= 2:
            self.consecutive_low_ratings += 1
        else:
            self.consecutive_low_ratings = 0

        c_t = 1 if (expected_rating >= self.tau_quit and self.consecutive_low_ratings < 2) else 0
        terminated = bool(c_t == 0)

        reward = float((float(r_t) - 3.0) / 2.0 + self.alpha_retention * float(c_t))
        reward = float(np.clip(reward, -1.0, 1.25))

        # Update 202-D POMDP observation history
        self.history.insert(0, (e_it, float(r_t)))
        if len(self.history) > 5:
            self.history.pop()

        # Update text prompt history
        title = _extract_item_title(item_id, self.item_metadata)
        self.prompt_history.insert(0, (title, r_t))
        if len(self.prompt_history) > 5:
            self.prompt_history.pop()

        self.current_step += 1
        truncated = bool(
            self.current_step >= self.max_steps
            or len(self.consumed_items) >= self.num_items
        )

        next_obs = self._get_observation()
        info: Dict[str, Any] = {
            "recommended_item": item_idx,
            "item_id": item_id,
            "expected_rating": float(expected_rating),
            "rating": r_t,
            "logits": logits,
            "probs": probs,
            "continuation": int(c_t),
            "consecutive_low_ratings": int(self.consecutive_low_ratings),
            "step": int(self.current_step),
            "user_id": self.current_archetype.get("user_id"),
            "archetype_id": self.current_archetype.get("archetype_id"),
            "backend": self.backend,
        }

        return next_obs, reward, terminated, truncated, info

    def step(
        self,
        action: np.ndarray,
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        prepared = self.prepare_step(action)
        logits, probs, expected_rating = self.provider.score_batch([prepared])[0]
        return self.apply_feedback(prepared, logits, probs, expected_rating)
