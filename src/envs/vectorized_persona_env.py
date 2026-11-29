"""Vectorized Batched Runner for Parallel LLM Persona Environments.

Manages K parallel LLMPersonaEnv workers (default K=32 matching k=32 archetypes).
At each step, gathers all K candidate actions, issues a single batched call to the
feedback provider (one HTTP POST to vLLM /v1/completions or one vectorized NumPy pass),
and handles standard Gymnasium auto-reset with final_observation preservation.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.envs.llm_persona_env import (
    BasePersonaFeedbackProvider,
    LLMPersonaEnv,
    MockFeedbackProvider,
    VLLMFeedbackProvider,
)


class VectorizedPersonaEnv:
    """Synchronous batched runner over K parallel LLMPersonaEnv instances."""

    def __init__(
        self,
        item_embeddings: np.ndarray,
        archetypes: Optional[List[Dict[str, Any]]] = None,
        item_metadata: Optional[Dict[str, Any]] = None,
        item_ids: Optional[List[Any]] = None,
        num_envs: Optional[int] = None,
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
        pin_archetypes: bool = True,
        seed: Optional[int] = None,
        feedback_provider: Optional[BasePersonaFeedbackProvider] = None,
    ) -> None:
        if not archetypes:
            archetype_list: List[Dict[str, Any]] = [
                {
                    "archetype_id": 0,
                    "user_id": 0,
                    "u_emb": np.zeros(32, dtype=np.float32),
                    "tau_quit": 3.0,
                    "top_genres": ["Drama", "Comedy"],
                }
            ]
        else:
            archetype_list = list(archetypes)

        self.num_envs: int = int(num_envs) if num_envs is not None else len(archetype_list)
        if self.num_envs <= 0:
            raise ValueError(f"num_envs must be >= 1, got {self.num_envs}")

        self.backend = backend.lower().strip()
        self.pin_archetypes = bool(pin_archetypes)

        # Shared single provider across all workers for batched inference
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

        # Instantiate parallel sub-environments sharing the single provider
        self.envs: List[LLMPersonaEnv] = []
        for idx in range(self.num_envs):
            worker_seed = (seed + idx) if seed is not None else None
            env = LLMPersonaEnv(
                item_embeddings=item_embeddings,
                archetypes=archetype_list,
                item_metadata=item_metadata,
                item_ids=item_ids,
                backend=self.backend,
                max_steps=max_steps,
                alpha_retention=alpha_retention,
                temperature=temperature,
                include_prompt_history=include_prompt_history,
                seed=worker_seed,
                feedback_provider=self.provider,
            )
            self.envs.append(env)

        self.single_observation_space = self.envs[0].observation_space
        self.single_action_space = self.envs[0].action_space

        # Running episode accumulators per worker
        self._ep_returns = np.zeros(self.num_envs, dtype=np.float64)
        self._ep_lengths = np.zeros(self.num_envs, dtype=np.int64)
        self._ep_rating_sums = np.zeros(self.num_envs, dtype=np.float64)

    def reset(
        self,
        seed: Optional[int] = None,
    ) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
        """Resets all parallel workers and returns stacked observations (K, 202)."""
        obs_list: List[np.ndarray] = []
        infos: List[Dict[str, Any]] = []

        for idx, env in enumerate(self.envs):
            worker_seed = (seed + idx) if seed is not None else None
            options = {"archetype_idx": idx} if self.pin_archetypes else None
            obs, info = env.reset(seed=worker_seed, options=options)
            obs_list.append(obs)
            infos.append(info)

        self._ep_returns.fill(0.0)
        self._ep_lengths.fill(0)
        self._ep_rating_sums.fill(0.0)

        return np.stack(obs_list, axis=0).astype(np.float32), infos

    def step(
        self,
        actions: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[Dict[str, Any]]]:
        """Steps all K environments simultaneously with a single batched provider call.

        Args:
            actions: Array of shape (num_envs, 32) containing continuous actions.

        Returns:
            Tuple of (next_obs [K, 202], rewards [K], terminateds [K], truncateds [K], infos).
            When a worker finishes (terminated or truncated), it auto-resets:
            `next_obs[k]` holds the new episode's initial observation, while
            `infos[k]["final_observation"]` stores the terminal state for the replay buffer
            and `infos[k]["episode"]` reports completed episode diagnostics.
        """
        actions_arr = np.asarray(actions, dtype=np.float32)
        if actions_arr.shape != (self.num_envs, 32):
            raise ValueError(
                f"Expected actions shape ({self.num_envs}, 32), got {actions_arr.shape}"
            )

        # 1. Prepare MIPS selection and prompts across all workers
        prepared_list = [
            self.envs[k].prepare_step(actions_arr[k]) for k in range(self.num_envs)
        ]

        # 2. Issue ONE batched call to the provider across all K workers
        scored_batch = self.provider.score_batch(prepared_list)

        # 3. Apply feedback and handle auto-reset
        next_obs_batch = np.zeros((self.num_envs, 202), dtype=np.float32)
        rewards = np.zeros(self.num_envs, dtype=np.float32)
        terminateds = np.zeros(self.num_envs, dtype=bool)
        truncateds = np.zeros(self.num_envs, dtype=bool)
        infos: List[Dict[str, Any]] = []

        for k in range(self.num_envs):
            logits, probs, expected_rating = scored_batch[k]
            next_obs, reward, terminated, truncated, info = self.envs[k].apply_feedback(
                prepared_list[k], logits, probs, expected_rating
            )

            rewards[k] = float(reward)
            terminateds[k] = bool(terminated)
            truncateds[k] = bool(truncated)

            self._ep_returns[k] += float(reward)
            self._ep_lengths[k] += 1
            self._ep_rating_sums[k] += float(info["rating"])

            if terminated or truncated:
                ep_len = int(self._ep_lengths[k])
                info["final_observation"] = next_obs.copy()
                info["episode"] = {
                    "r": float(self._ep_returns[k]),
                    "l": ep_len,
                    "mean_rating": float(self._ep_rating_sums[k] / max(1, ep_len)),
                    "archetype_id": info.get("archetype_id"),
                    "terminated_by_churn": bool(terminated),
                    "truncated": bool(truncated),
                }

                # Auto-reset worker k
                reset_opts = {"archetype_idx": k} if self.pin_archetypes else None
                reset_obs, _ = self.envs[k].reset(options=reset_opts)
                next_obs_batch[k] = reset_obs

                self._ep_returns[k] = 0.0
                self._ep_lengths[k] = 0
                self._ep_rating_sums[k] = 0.0
            else:
                next_obs_batch[k] = next_obs

            infos.append(info)

        return next_obs_batch, rewards, terminateds, truncateds, infos
