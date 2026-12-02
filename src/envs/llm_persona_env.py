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
RATING_INSTRUCTION: str = (
    "Predict the integer rating from 1 (strongly dislike) to 5 (love it) that you would give this movie.\n"
    "Reply with ONLY a single digit (1, 2, 3, 4, or 5) and no other text."
)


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


def build_persona_messages(
    archetype: Dict[str, Any],
    item_record: str,
    history_items: Optional[List[Tuple[str, int]]] = None,
) -> Tuple[str, str]:
    """Constructs separated (system_prompt, user_prompt) messages for a persona step."""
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

    user_parts: List[str] = []
    if history_items:
        hist_lines = ["Recent Viewing History:"]
        for title, rating in history_items[:5]:
            hist_lines.append(f"- {title} (Rated {int(rating)}/5)")
        user_parts.append("\n".join(hist_lines))

    user_parts.append(f"Candidate Recommendation: {item_record}\n{RATING_INSTRUCTION}")
    return str(system_prompt), "\n\n".join(user_parts)


def format_llama3_chat_prompt(
    system_prompt: Optional[str],
    user_prompt: str,
    include_bos: bool = False,
) -> str:
    """Formats system and user messages with Meta-Llama-3-Instruct header delimiters.

    Preserves APC prefix invariance by placing any static `system_prompt` verbatim
    at the front of the formatted prompt before variable history and candidate items.
    """
    parts: List[str] = ["<|begin_of_text|>"] if include_bos else []
    if system_prompt:
        parts.append(
            f"<|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>"
        )
    parts.append(
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_prompt}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n"
    )
    return "".join(parts)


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
    system_prompt, user_prompt = build_persona_messages(
        archetype=archetype,
        item_record=item_record,
        history_items=history_items,
    )
    return f"{system_prompt}\n\n{user_prompt}"


def extract_logprobs_with_diagnostics(
    choice: Dict[str, Any],
    temperature: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float, int]:
    """Extracts 5-class rating logits, probabilities, expected rating, and found digit count."""
    logprobs_obj = choice.get("logprobs") or {}
    top_list = logprobs_obj.get("top_logprobs") or [{}]
    top_logprobs: Dict[str, float] = top_list[0] if (len(top_list) > 0 and top_list[0]) else {}

    raw_lps: List[float] = []
    found_count = 0
    for tok in RATING_TOKENS:
        if tok in top_logprobs:
            lp = top_logprobs[tok]
            found_count += 1
        elif f" {tok}" in top_logprobs:
            lp = top_logprobs[f" {tok}"]
            found_count += 1
        else:
            lp = -20.0
        raw_lps.append(float(lp))

    temp = max(1e-5, float(temperature))
    scaled_logits = np.array(raw_lps, dtype=np.float64) / temp

    max_l = float(np.max(scaled_logits))
    exp_l = np.exp(scaled_logits - max_l)
    probs_64 = exp_l / float(np.sum(exp_l))
    probs_64 /= np.sum(probs_64)

    expected_rating = float(np.clip(np.sum(RATING_VALUES.astype(np.float64) * probs_64), 1.0, 5.0))
    return scaled_logits.astype(np.float32), probs_64.astype(np.float32), expected_rating, found_count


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
    logits, probs, expected_rating, _ = extract_logprobs_with_diagnostics(choice, temperature=temperature)
    return logits, probs, expected_rating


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
        use_chat_template: bool = True,
        constraint_mode: str = "auto",
    ) -> None:
        self.vllm_url = vllm_url.rstrip("/")
        self.model_name = model_name
        self.temperature = float(temperature)
        self.timeout = float(timeout)
        self.max_retries = int(max(1, max_retries))
        self.retry_backoff = float(retry_backoff)
        self.fallback_to_mock = bool(fallback_to_mock)
        self.mock_provider = mock_provider or MockFeedbackProvider(temperature=self.temperature)
        self.use_chat_template = bool(use_chat_template)
        self.constraint_mode = str(constraint_mode)

        self._capabilities_resolved = False
        self._rating_token_ids: Optional[List[int]] = None
        self._include_bos = False
        self._active_constraint_mode = "unconstrained"
        self._logprobs_k = 5
        self._warned_uniform_fallback = False
        self.stats: Dict[str, Any] = {
            "total_scored": 0,
            "digits_found_sum": 0,
            "full_5_digit_queries": 0,
            "uniform_fallback_queries": 0,
        }

    def _base_server_url(self) -> str:
        """Returns server root URL without trailing '/v1' for utility endpoints like /tokenize."""
        if self.vllm_url.endswith("/v1"):
            return self.vllm_url[:-3]
        return self.vllm_url

    def _tokenize_text(
        self,
        model_id: str,
        text: str,
        add_special_tokens: Optional[bool] = None,
    ) -> Optional[List[int]]:
        """Queries vLLM POST /tokenize utility endpoint if available."""
        root = self._base_server_url()
        endpoint = f"{root}/tokenize"
        body: Dict[str, Any] = {"model": model_id, "prompt": text}
        if add_special_tokens is not None:
            body["add_special_tokens"] = bool(add_special_tokens)
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=min(5.0, self.timeout)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                tokens = data.get("tokens") or data.get("token_ids")
                if isinstance(tokens, list) and len(tokens) > 0 and all(isinstance(t, int) for t in tokens):
                    return [int(t) for t in tokens]
        except Exception as exc:
            logger.debug(f"vLLM /tokenize probe skipped or failed ({endpoint}): {exc}")
        return None

    def _ensure_capabilities_resolved(self) -> str:
        """Resolves served model ID, digit token IDs for constrained scoring, and BOS behavior."""
        model_id = self.resolve_model_name()
        if self._capabilities_resolved:
            return model_id

        self._capabilities_resolved = True
        if self.constraint_mode != "none":
            digit_ids: List[int] = []
            for tok in RATING_TOKENS:
                toks = self._tokenize_text(model_id, tok, add_special_tokens=False)
                if toks:
                    digit_ids.append(int(toks[-1]))
            if len(digit_ids) == 5 and len(set(digit_ids)) == 5:
                self._rating_token_ids = digit_ids
                bos_toks = self._tokenize_text(model_id, "<|begin_of_text|>", add_special_tokens=False)
                probe_toks = self._tokenize_text(model_id, "rating_probe", add_special_tokens=True)
                if bos_toks and probe_toks and probe_toks[0] == bos_toks[0]:
                    # Endpoint auto-prepends BOS; omit duplicate literal <|begin_of_text|>
                    self._include_bos = False
                elif bos_toks:
                    self._include_bos = True

                if self.constraint_mode == "allowed_token_ids":
                    self._active_constraint_mode = "allowed_token_ids"
                    self._logprobs_k = 5
                else:
                    self._active_constraint_mode = "logit_bias"
                    self._logprobs_k = 10
                logger.info(
                    f"Resolved vLLM digit token IDs {self._rating_token_ids} "
                    f"(constraint_mode={self._active_constraint_mode}, include_bos={self._include_bos})"
                )
            else:
                self._rating_token_ids = None
                self._active_constraint_mode = "unconstrained"
                self._logprobs_k = 20

        return model_id

    def _format_request_prompt(self, req: Dict[str, Any]) -> str:
        """Applies Llama-3-Instruct chat delimiters when appropriate while preserving APC prefixes."""
        raw_prompt = str(req["prompt"])
        if not self.use_chat_template or "<|start_header_id|>" in raw_prompt:
            return raw_prompt

        if "system_prompt" in req or "user_prompt" in req:
            return format_llama3_chat_prompt(
                system_prompt=req.get("system_prompt"),
                user_prompt=str(req.get("user_prompt", raw_prompt)),
                include_bos=self._include_bos,
            )

        return format_llama3_chat_prompt(
            system_prompt=None,
            user_prompt=raw_prompt,
            include_bos=self._include_bos,
        )

    def _build_completion_payload(self, model_id: str, prompts: List[str]) -> Dict[str, Any]:
        """Constructs the JSON payload for /v1/completions based on active constraint mode."""
        payload: Dict[str, Any] = {
            "model": model_id,
            "prompt": prompts,
            "max_tokens": 1,
            "temperature": 0.0,
            "logprobs": self._logprobs_k,
        }
        if self._rating_token_ids:
            if self._active_constraint_mode == "allowed_token_ids":
                payload["allowed_token_ids"] = list(self._rating_token_ids)
                payload["logprobs"] = 5
            elif self._active_constraint_mode == "logit_bias":
                payload["logit_bias"] = {str(tid): 50.0 for tid in self._rating_token_ids}
                payload["logprobs"] = min(20, max(5, self._logprobs_k))
        return payload

    def get_diagnostics(self) -> Dict[str, Any]:
        """Returns cumulative live vLLM logprob extraction diagnostics."""
        total = int(self.stats["total_scored"])
        denom = max(1, total)
        return {
            "model_name": self.model_name,
            "constraint_mode": self._active_constraint_mode,
            "rating_token_ids": self._rating_token_ids,
            "include_bos": bool(self._include_bos),
            "total_scored": total,
            "mean_digits_found": round(float(self.stats["digits_found_sum"]) / denom, 4),
            "full_5_digit_rate": round(float(self.stats["full_5_digit_queries"]) / denom, 4),
            "uniform_fallback_rate": round(float(self.stats["uniform_fallback_queries"]) / denom, 4),
        }

    def verify_live_health(self, require_contrast: Optional[bool] = None) -> Dict[str, Any]:
        """Runs a fast two-prompt contrastive probe to verify non-degenerate rating logprobs."""
        pos_req = {
            "system_prompt": (
                "You are a movie viewer with specific personal tastes.\n"
                "Favorite Genres: Animation, Children's, Comedy\n"
                "Adored Titles: Toy Story (1995), Monsters, Inc. (2001)\n"
                "Rate recommended movies realistically on a 1.0 to 5.0 scale reflecting your taste."
            ),
            "user_prompt": (
                "Recent Viewing History:\n"
                "- Toy Story (1995) (Rated 5/5)\n\n"
                "Candidate Recommendation: [Title: Toy Story 2 | Year: 1999 | Genres: Animation, Children's, Comedy | "
                "Synopsis: Woody is stolen by a toy collector and Buzz Lightyear leads a joyful rescue mission.]\n"
                f"{RATING_INSTRUCTION}"
            ),
            "prompt": "",
        }
        neg_req = {
            "system_prompt": pos_req["system_prompt"],
            "user_prompt": (
                "Recent Viewing History:\n"
                "- The Shining (1980) (Rated 1/5)\n\n"
                "Candidate Recommendation: [Title: Saw III | Year: 2006 | Genres: Horror, Thriller | "
                "Synopsis: A gruesome torture dungeon filled with graphic gore and sadistic traps.]\n"
                f"{RATING_INSTRUCTION}"
            ),
            "prompt": "",
        }

        prev_total = int(self.stats["total_scored"])
        prev_digits = int(self.stats["digits_found_sum"])
        prev_uniform = int(self.stats["uniform_fallback_queries"])

        scored = self.score_batch([pos_req, neg_req])
        pos_logits, _, pos_exp = scored[0]
        neg_logits, _, neg_exp = scored[1]

        delta_total = max(1, int(self.stats["total_scored"]) - prev_total)
        probe_digits_avg = (int(self.stats["digits_found_sum"]) - prev_digits) / delta_total
        probe_uniform = int(self.stats["uniform_fallback_queries"]) - prev_uniform

        contrast = float(pos_exp - neg_exp)
        use_contrast = (self._rating_token_ids is not None) if require_contrast is None else bool(require_contrast)

        if probe_uniform > 0 or (np.std(pos_logits) < 1e-4 and np.std(neg_logits) < 1e-4):
            raise RuntimeError(
                "Live vLLM health probe failed: received degenerate uniform fallback logprobs "
                f"(digits_avg={probe_digits_avg:.2f}/5, mode={self._active_constraint_mode}, "
                f"pos_E[r]={pos_exp:.4f}, neg_E[r]={neg_exp:.4f})."
            )
        if use_contrast and contrast <= 0.10:
            raise RuntimeError(
                "Live vLLM health probe failed contrastive taste check: "
                f"pos_E[r]={pos_exp:.4f} vs neg_E[r]={neg_exp:.4f} (diff={contrast:.4f})."
            )

        report = {
            "healthy": True,
            "model_name": self.model_name,
            "constraint_mode": self._active_constraint_mode,
            "rating_token_ids": self._rating_token_ids,
            "include_bos": bool(self._include_bos),
            "probe_digits_avg": round(float(probe_digits_avg), 2),
            "positive_expected_rating": round(float(pos_exp), 4),
            "negative_expected_rating": round(float(neg_exp), 4),
            "rating_contrast": round(contrast, 4),
        }
        logger.info(f"[vLLM HEALTH OK] {json.dumps(report)}")
        return report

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

        model_id = self._ensure_capabilities_resolved()
        prompts = [self._format_request_prompt(req) for req in requests]
        endpoint = f"{self.vllm_url}/completions"

        last_error: Optional[Exception] = None
        attempt = 0
        downgrades = 0
        while attempt < self.max_retries:
            payload = self._build_completion_payload(model_id, prompts)
            encoded = json.dumps(payload).encode("utf-8")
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
                    logits, probs, exp_r, found_cnt = extract_logprobs_with_diagnostics(
                        ch, temperature=self.temperature
                    )
                    self.stats["total_scored"] += 1
                    self.stats["digits_found_sum"] += found_cnt
                    if found_cnt == 5:
                        self.stats["full_5_digit_queries"] += 1
                    if found_cnt == 0:
                        self.stats["uniform_fallback_queries"] += 1
                        if not self._warned_uniform_fallback:
                            self._warned_uniform_fallback = True
                            logger.warning(
                                "vLLM response omitted all rating digits '1'..'5' in top_logprobs "
                                "(falling back to uniform probabilities). Check constraint_mode/logprobs."
                            )
                    results.append((logits, probs, exp_r))
                return results

            except urllib.error.HTTPError as exc:
                last_error = exc
                if exc.code in (400, 422) and downgrades < 3:
                    if self._active_constraint_mode == "allowed_token_ids":
                        logger.warning(
                            f"vLLM rejected allowed_token_ids (HTTP {exc.code}); downgrading to logit_bias."
                        )
                        self._active_constraint_mode = "logit_bias"
                        self._logprobs_k = 10
                        downgrades += 1
                        continue
                    if self._active_constraint_mode == "logit_bias":
                        logger.warning(
                            f"vLLM rejected logit_bias (HTTP {exc.code}); downgrading to unconstrained logprobs=20."
                        )
                        self._active_constraint_mode = "unconstrained"
                        self._logprobs_k = 20
                        downgrades += 1
                        continue
                    if self._logprobs_k > 5:
                        self._logprobs_k = 5
                        downgrades += 1
                        continue
                attempt += 1
                if attempt < self.max_retries:
                    sleep_s = self.retry_backoff * (2 ** (attempt - 1))
                    logger.warning(
                        f"vLLM batch HTTP {exc.code} attempt {attempt}/{self.max_retries}; retrying in {sleep_s:.2f}s..."
                    )
                    time.sleep(sleep_s)

            except (
                urllib.error.URLError,
                TimeoutError,
                ConnectionError,
                json.JSONDecodeError,
                ValueError,
            ) as exc:
                last_error = exc
                attempt += 1
                if attempt < self.max_retries:
                    sleep_s = self.retry_backoff * (2 ** (attempt - 1))
                    logger.warning(
                        f"vLLM batch request attempt {attempt}/{self.max_retries} failed ({exc}); "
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
        hist = self.prompt_history if self.include_prompt_history else None
        sys_prompt, user_prompt = build_persona_messages(
            archetype=self.current_archetype,
            item_record=item_record,
            history_items=hist,
        )
        prompt = f"{sys_prompt}\n\n{user_prompt}"

        return {
            "item_idx": int(item_idx),
            "item_id": item_id,
            "item_emb": item_emb,
            "u_emb": self.u_emb,
            "system_prompt": sys_prompt,
            "user_prompt": user_prompt,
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
