#!/usr/bin/env python3
"""Script 11: Milestone 3 Counterfactual & Sim-to-Real Transfer Evaluation Suite.

Compares 4 policies (Random, Offline CQL, RecSim SAC, LLM SAC) across:
  1. Held-Out MovieLens-1M OPE (D_eval): Per-trajectory SNIPS & normalized DR
     with B=1000 paired bootstrap CIs & p-values (uniform & empirical priors).
  2. KuaiRec Zero-Shot Multi-Step Transfer (H=20): Dense 1,411 x 3,327 rollouts
     with FIFO history, item masking, churn, and B=1000 paired bootstrap CIs.
  3. Cross-Simulator Transfer Matrix (M_stat vs M_LLM) & Simulation Lemma:
     Measures true policy transfer gaps |V_tgt - V_sim| alongside proxy
     divergences (D_JS, W_1) and qualitative behavioral dynamics (genre Shannon
     entropy, unique genre rotation, consecutive repeat-genre rate).

Supports '--backend mock' for fast local verification and '--backend vllm' for
live Meta-Llama-3-8B-Instruct evaluation on Yale Bouchet HPC.
"""

import argparse
import importlib.util
import json
import logging
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial.distance import jensenshannon
from scipy.stats import wasserstein_distance
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.archetypes import GENRE_TO_IDX
from src.envs.llm_persona_env import BasePersonaFeedbackProvider
from src.envs.recsim_stat_env import ParametricRecSimEnv
from src.envs.vectorized_persona_env import VectorizedPersonaEnv
from src.metrics.ope import (
    bootstrap_paired_metric,
    evaluate_doubly_robust_per_trajectory,
    evaluate_kuairec_multistep,
    evaluate_kuairec_zeroshot,
    evaluate_snips_per_trajectory,
)
from src.models.cql import CQLAgent
from src.models.sac import SACAgent

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("11_evaluate_milestone3")


def _load_cql_helpers():
    script_path = Path(__file__).resolve().parent / "05_train_offline_cql.py"
    spec = importlib.util.spec_from_file_location("m3_cql_helpers", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_genre_matrix(
    item_metadata: Dict[str, Any],
    item_ids: Optional[List[Any]],
    num_items: int,
) -> np.ndarray:
    """Builds binary multi-hot (num_items, 18) genre matrix aligned with item embeddings."""
    genre_mat = np.zeros((num_items, 18), dtype=np.float32)
    keys = item_ids if (item_ids is not None and len(item_ids) >= num_items) else list(item_metadata.keys())
    for idx in range(min(num_items, len(keys))):
        iid = keys[idx]
        meta = item_metadata.get(str(iid)) or item_metadata.get(iid) or {}
        for g in meta.get("genres", []):
            if g in GENRE_TO_IDX:
                genre_mat[idx, GENRE_TO_IDX[g]] = 1.0
    return genre_mat


def compute_episode_behavioral_metrics(
    item_indices_per_ep: List[List[int]],
    genre_matrix: np.ndarray,
) -> Dict[str, float]:
    """Computes qualitative behavioral metrics across rolled-out episodes.

    Returns:
        - mean_genre_entropy: Average Shannon entropy of consumed genres within episodes.
        - mean_unique_genres: Average number of distinct genres visited per episode.
        - repeat_genre_rate: Fraction of adjacent steps sharing the same primary genre.
    """
    entropies: List[float] = []
    unique_counts: List[float] = []
    repeat_flags: List[float] = []

    for items in item_indices_per_ep:
        if not items:
            continue
        sub = genre_matrix[np.asarray(items, dtype=np.int64)]  # (L, 18)
        genre_sums = np.sum(sub, axis=0)
        tot = float(np.sum(genre_sums))
        if tot > 0.0:
            probs = genre_sums / tot
            pos = probs > 0.0
            ent = float(-np.sum(probs[pos] * np.log(probs[pos])))
        else:
            ent = 0.0
        entropies.append(ent)
        unique_counts.append(float(np.sum(genre_sums > 0.0)))

        # Primary genre consecutive repetition rate
        prim = [int(np.argmax(row)) if np.max(row) > 0.0 else -1 for row in sub]
        for t in range(1, len(prim)):
            if prim[t] >= 0 and prim[t - 1] >= 0:
                repeat_flags.append(1.0 if prim[t] == prim[t - 1] else 0.0)

    return {
        "mean_genre_entropy": float(np.mean(entropies)) if entropies else 0.0,
        "mean_unique_genres": float(np.mean(unique_counts)) if unique_counts else 0.0,
        "repeat_genre_rate": float(np.mean(repeat_flags)) if repeat_flags else 0.0,
    }


def make_policy_fns(
    item_embeddings: np.ndarray,
    sac_recsim: Optional[SACAgent],
    sac_llm: Optional[SACAgent],
    cql_agent: Optional[CQLAgent],
    seed: int = 42,
    project_sac_to_item: bool = False,
) -> Dict[str, Callable[[np.ndarray], np.ndarray]]:
    """Creates unified deterministic/eval policy callables obs -> action [32].

    When project_sac_to_item=True (used for OPE Q-evaluation), SAC's continuous
    intent vector is mapped via Cosine MIPS to the nearest unit catalog item
    embedding, matching the CQL critic's unit-norm action domain.
    """
    rng = np.random.default_rng(seed)

    def random_fn(obs: np.ndarray) -> np.ndarray:
        idx = int(rng.integers(0, len(item_embeddings)))
        return item_embeddings[idx]

    policies: Dict[str, Callable[[np.ndarray], np.ndarray]] = {"Random": random_fn}

    if cql_agent is not None:
        @torch.no_grad()
        def cql_fn(obs: np.ndarray) -> np.ndarray:
            u_vec = obs[:32]
            sims = item_embeddings @ u_vec
            k_top = min(50, len(item_embeddings))
            top_idx = np.argpartition(sims, -k_top)[-k_top:]
            cands = torch.as_tensor(item_embeddings[top_idx], dtype=torch.float32, device=cql_agent.device)
            obs_rep = torch.as_tensor(obs, dtype=torch.float32, device=cql_agent.device).unsqueeze(0).repeat(k_top, 1)
            q_vals = cql_agent.get_q_values(obs_rep, cands)
            best = top_idx[int(torch.argmax(q_vals).item())]
            return item_embeddings[best]

        policies["Offline CQL"] = cql_fn

    def _wrap_sac(agent: SACAgent) -> Callable[[np.ndarray], np.ndarray]:
        @torch.no_grad()
        def _sac_fn(obs: np.ndarray) -> np.ndarray:
            act = agent.sample_action(obs, evaluate=True, return_log_prob=False)
            if not project_sac_to_item:
                return act
            norm = float(np.linalg.norm(act)) + 1e-8
            best_idx = int(np.argmax(item_embeddings @ (act / norm)))
            return item_embeddings[best_idx]

        return _sac_fn

    if sac_recsim is not None:
        policies["RecSim SAC"] = _wrap_sac(sac_recsim)

    if sac_llm is not None:
        policies["LLM SAC"] = _wrap_sac(sac_llm)

    return policies


def rollout_recsim_episodes(
    env: ParametricRecSimEnv,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    archetypes: List[Dict[str, Any]],
    genre_matrix: np.ndarray,
    n_rollouts_per_archetype: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Rolls out a policy in ParametricRecSimEnv across all archetypes."""
    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    ep_churns: List[float] = []
    all_ratings: List[float] = []
    ep_items: List[List[int]] = []
    genre_weights = np.zeros(18, dtype=np.float64)

    for rep in range(n_rollouts_per_archetype):
        for arch_idx in range(len(archetypes)):
            obs, _ = env.reset(
                seed=seed + rep * 1000 + arch_idx,
                options={"archetype_idx": arch_idx},
            )
            ep_ret = 0.0
            ep_len = 0
            items_seq: List[int] = []
            terminated = False
            truncated = False

            while not (terminated or truncated):
                act = policy_fn(obs)
                obs, rew, terminated, truncated, info = env.step(act)
                ep_ret += float(rew)
                ep_len += 1
                item_idx = int(info["recommended_item"])
                rating = float(info["rating"])
                items_seq.append(item_idx)
                all_ratings.append(rating)
                genre_weights += rating * genre_matrix[item_idx]

            ep_returns.append(ep_ret)
            ep_lengths.append(ep_len)
            ep_churns.append(1.0 if terminated else 0.0)
            ep_items.append(items_seq)

    beh = compute_episode_behavioral_metrics(ep_items, genre_matrix)
    return {
        "ep_returns": ep_returns,
        "ep_lengths": ep_lengths,
        "ep_churns": ep_churns,
        "all_ratings": all_ratings,
        "genre_dist": (genre_weights / max(1e-8, float(np.sum(genre_weights)))).tolist(),
        "mean_return": float(np.mean(ep_returns)) if ep_returns else 0.0,
        "mean_length": float(np.mean(ep_lengths)) if ep_lengths else 0.0,
        "mean_rating": float(np.mean(all_ratings)) if all_ratings else 0.0,
        "churn_rate": float(np.mean(ep_churns)) if ep_churns else 0.0,
        **beh,
    }


def rollout_llm_env_episodes(
    vec_env: VectorizedPersonaEnv,
    policy_fn: Callable[[np.ndarray], np.ndarray],
    genre_matrix: np.ndarray,
    n_rollouts_per_archetype: int = 3,
    seed: int = 42,
) -> Dict[str, Any]:
    """Rolls out a policy in VectorizedPersonaEnv across all parallel archetypes."""
    k_envs = vec_env.num_envs
    target_episodes = k_envs * int(n_rollouts_per_archetype)

    obs_batch, _ = vec_env.reset(seed=seed)
    ep_returns: List[float] = []
    ep_lengths: List[int] = []
    ep_churns: List[float] = []
    all_ratings: List[float] = []
    ep_items: List[List[int]] = []
    active_items: List[List[int]] = [[] for _ in range(k_envs)]
    genre_weights = np.zeros(18, dtype=np.float64)

    max_safety_iters = 500
    iters = 0
    while len(ep_returns) < target_episodes and iters < max_safety_iters:
        iters += 1
        actions = np.stack([policy_fn(obs_batch[k]) for k in range(k_envs)], axis=0).astype(np.float32)
        next_obs_batch, _, _, _, infos = vec_env.step(actions)

        for k in range(k_envs):
            inf = infos[k]
            item_idx = int(inf["recommended_item"])
            rating = float(inf["rating"])
            active_items[k].append(item_idx)
            all_ratings.append(rating)
            genre_weights += rating * genre_matrix[item_idx]

            if "episode" in inf:
                ep = inf["episode"]
                if len(ep_returns) < target_episodes:
                    ep_returns.append(float(ep["r"]))
                    ep_lengths.append(int(ep["l"]))
                    ep_churns.append(1.0 if ep.get("terminated_by_churn", False) else 0.0)
                    ep_items.append(list(active_items[k]))
                active_items[k] = []

        obs_batch = next_obs_batch

    beh = compute_episode_behavioral_metrics(ep_items, genre_matrix)
    return {
        "ep_returns": ep_returns,
        "ep_lengths": ep_lengths,
        "ep_churns": ep_churns,
        "all_ratings": all_ratings,
        "genre_dist": (genre_weights / max(1e-8, float(np.sum(genre_weights)))).tolist(),
        "mean_return": float(np.mean(ep_returns)) if ep_returns else 0.0,
        "mean_length": float(np.mean(ep_lengths)) if ep_lengths else 0.0,
        "mean_rating": float(np.mean(all_ratings)) if all_ratings else 0.0,
        "churn_rate": float(np.mean(ep_churns)) if ep_churns else 0.0,
        **beh,
    }


def run_milestone3_evaluation(
    artifacts_dir: Path,
    output_file: Path,
    backend: str = "mock",
    vllm_url: Optional[str] = None,
    num_eval_trajs: int = 300,
    kuairec_max_steps: int = 20,
    kuairec_max_users: Optional[int] = None,
    n_rollouts_per_archetype: int = 3,
    num_bootstrap: int = 1000,
    max_ep_steps: int = 20,
    seed: int = 42,
    feedback_provider: Optional[BasePersonaFeedbackProvider] = None,
) -> Dict[str, Any]:
    """Runs the complete Milestone 3 evaluation suite and writes structured JSON."""
    t_start = time.time()
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 1. Load Core Artifacts
    with open(artifacts_dir / "data_splits.pkl", "rb") as f:
        splits = pickle.load(f)
    with open(artifacts_dir / "item_metadata.json", "r", encoding="utf-8") as f:
        item_metadata = json.load(f)
    with open(artifacts_dir / "user_archetypes_k32.json", "r", encoding="utf-8") as f:
        archetypes = json.load(f)

    item_embeddings = np.load(artifacts_dir / "item_embeddings_d32.npy")
    user_embeddings = np.load(artifacts_dir / "user_embeddings_d32.npy")
    kuairec_embs = np.load(artifacts_dir / "kuairec_embeddings_d32.npy")
    kuairec_matrix = np.load(artifacts_dir / "kuairec_matrix.npy")

    item_ids = splits["item_ids"]
    user_ids = splits["user_ids"]
    genre_matrix = build_genre_matrix(item_metadata, item_ids, item_embeddings.shape[0])

    # Initialize M_LLM environment early so vLLM pre-flight fails fast if unhealthy
    llm_vec_env = VectorizedPersonaEnv(
        item_embeddings=item_embeddings,
        archetypes=archetypes,
        item_metadata=item_metadata,
        item_ids=item_ids,
        num_envs=len(archetypes),
        backend=backend,
        vllm_url=vllm_url,
        max_steps=max_ep_steps,
        pin_archetypes=True,
        seed=seed,
        feedback_provider=feedback_provider,
    )
    vllm_health: Optional[Dict[str, Any]] = None
    if backend == "vllm" and hasattr(llm_vec_env.provider, "verify_live_health"):
        vllm_health = llm_vec_env.provider.verify_live_health()

    # Compute training item popularities for empirical OPE propensity option
    i_map = {iid: idx for idx, iid in enumerate(item_ids)}
    item_pop = np.zeros(item_embeddings.shape[0], dtype=np.float64)
    for inters in splits["train_interactions"].values():
        for x in inters:
            if x[0] in i_map:
                item_pop[i_map[x[0]]] += 1.0

    # Empirical D_eval rating and genre baseline distributions (for Simulation Lemma)
    eval_ratings_emp: List[float] = []
    eval_genre_weights = np.zeros(18, dtype=np.float64)
    for inters in splits["eval_interactions"].values():
        for x in inters:
            if x[0] in i_map:
                r = float(x[1])
                eval_ratings_emp.append(r)
                eval_genre_weights += r * genre_matrix[i_map[x[0]]]
    eval_ratings_arr = np.asarray(eval_ratings_emp, dtype=np.float32)
    p_eval_genre = eval_genre_weights / max(1e-8, float(np.sum(eval_genre_weights)))

    # 2. Load Trained Agents
    cql_agent: Optional[CQLAgent] = None
    if (artifacts_dir / "cql_baseline.pt").exists():
        cql_agent = CQLAgent(obs_dim=202, action_dim=32, hidden_dim=256)
        cql_agent.load(artifacts_dir / "cql_baseline.pt")

    sac_recsim: Optional[SACAgent] = None
    if (artifacts_dir / "sac_recsim_baseline.pt").exists():
        sac_recsim = SACAgent(obs_dim=202, action_dim=32, hidden_dim=256)
        sac_recsim.load(artifacts_dir / "sac_recsim_baseline.pt")

    sac_llm: Optional[SACAgent] = None
    if (artifacts_dir / "sac_llm_persona.pt").exists():
        sac_llm = SACAgent(obs_dim=202, action_dim=32, hidden_dim=256)
        sac_llm.load(artifacts_dir / "sac_llm_persona.pt")

    ml_policies = make_policy_fns(
        item_embeddings, sac_recsim, sac_llm, cql_agent, seed=seed, project_sac_to_item=False
    )
    ope_policies = make_policy_fns(
        item_embeddings, sac_recsim, sac_llm, cql_agent, seed=seed, project_sac_to_item=True
    )

    # KuaiRec-catalog CQL/Random wrappers (top-50 Cosine candidate pruning for fast evaluation)
    def kuairec_random(obs: np.ndarray) -> np.ndarray:
        return kuairec_embs[int(np.random.randint(0, len(kuairec_embs)))]

    kr_policies: Dict[str, Any] = {"Random": kuairec_random}
    if cql_agent is not None:
        @torch.no_grad()
        def cql_kuairec_fn(obs: np.ndarray) -> np.ndarray:
            u_vec = obs[:32]
            sims = kuairec_embs @ u_vec
            k_top = min(50, len(kuairec_embs))
            top_idx = np.argpartition(sims, -k_top)[-k_top:]
            cands = torch.as_tensor(kuairec_embs[top_idx], dtype=torch.float32, device=cql_agent.device)
            obs_rep = torch.as_tensor(obs, dtype=torch.float32, device=cql_agent.device).unsqueeze(0).repeat(k_top, 1)
            q_vals = cql_agent.get_q_values(obs_rep, cands)
            best = top_idx[int(torch.argmax(q_vals).item())]
            return kuairec_embs[best]

        kr_policies["Offline CQL"] = cql_kuairec_fn
    if sac_recsim is not None:
        kr_policies["RecSim SAC"] = sac_recsim
    if sac_llm is not None:
        kr_policies["LLM SAC"] = sac_llm

    # --------------------------------------------------------------------------
    # BENCHMARK 1: Held-Out MovieLens-1M OPE (Uniform + Empirical Priors)
    # --------------------------------------------------------------------------
    logger.info("Running Benchmark 1: Held-Out MovieLens-1M OPE (SNIPS + Normalized DR)...")
    cql_helpers = _load_cql_helpers()
    eval_trajs = cql_helpers.build_eval_trajectories(
        eval_interactions=splits["eval_interactions"],
        user_ids=user_ids,
        item_ids=item_ids,
        user_embeddings=user_embeddings,
        item_embeddings=item_embeddings,
        max_users=num_eval_trajs,
        seed=seed,
    )

    ope_summary: Dict[str, Dict[str, Any]] = {"uniform": {}, "empirical": {}}
    ope_per_traj: Dict[str, Dict[str, Dict[str, np.ndarray]]] = {"uniform": {}, "empirical": {}}

    for pname, pfn in ope_policies.items():
        # Cache policy actions keyed by id(obs) so 6 calls become 1 evaluation per step
        act_cache: Dict[int, np.ndarray] = {}

        def _cached_pfn(obs: np.ndarray, _fn=pfn, _cache=act_cache) -> np.ndarray:
            key = id(obs)
            if key not in _cache:
                _cache[key] = _fn(obs)
            return _cache[key]

        for prior_name, pop_vec in [("uniform", None), ("empirical", item_pop)]:
            snips_g, snips_t = evaluate_snips_per_trajectory(
                eval_trajectories=eval_trajs,
                eval_policy=_cached_pfn,
                item_embeddings=item_embeddings,
                tau_pi=0.1,
                gamma=0.99,
                item_popularities=pop_vec,
            )
            dr_val, dr_t = evaluate_doubly_robust_per_trajectory(
                eval_trajectories=eval_trajs,
                eval_policy_fn=_cached_pfn,
                q_model=cql_agent,
                item_embeddings=item_embeddings,
                tau_pi=0.1,
                gamma=0.99,
                normalize_per_step=True,
                item_popularities=pop_vec,
            )
            ope_per_traj[prior_name][pname] = {"snips": snips_t, "dr": dr_t}
            ope_summary[prior_name][pname] = {
                "snips_global": round(snips_g, 4),
                "snips_traj_boot": bootstrap_paired_metric(snips_t, num_resamples=num_bootstrap, seed=seed),
                "dr_normalized": round(dr_val, 4),
                "dr_boot": bootstrap_paired_metric(dr_t, num_resamples=num_bootstrap, seed=seed),
            }
            logger.info(
                f"  OPE [{prior_name:9s}] {pname:12s} | SNIPS={snips_g:+.4f} | Norm-DR={dr_val:+.4f}"
            )

    ope_paired: Dict[str, Any] = {}
    if "LLM SAC" in ml_policies:
        for prior_name in ["uniform", "empirical"]:
            ope_paired[prior_name] = {}
            for base_name in [k for k in ml_policies if k != "LLM SAC"]:
                ope_paired[prior_name][f"LLM SAC vs {base_name}"] = {
                    "snips": bootstrap_paired_metric(
                        ope_per_traj[prior_name]["LLM SAC"]["snips"],
                        ope_per_traj[prior_name][base_name]["snips"],
                        num_resamples=num_bootstrap,
                        seed=seed,
                    ),
                    "dr_normalized": bootstrap_paired_metric(
                        ope_per_traj[prior_name]["LLM SAC"]["dr"],
                        ope_per_traj[prior_name][base_name]["dr"],
                        num_resamples=num_bootstrap,
                        seed=seed,
                    ),
                }

    # --------------------------------------------------------------------------
    # BENCHMARK 2: KuaiRec Zero-Shot (Step-0 & H=20 Multi-Step Rollouts)
    # --------------------------------------------------------------------------
    logger.info(f"Running Benchmark 2: KuaiRec Zero-Shot Multi-Step (H={kuairec_max_steps})...")
    kuairec_summary: Dict[str, Any] = {}
    kuairec_raw: Dict[str, Dict[str, Any]] = {}

    for pname, pobj in kr_policies.items():
        step0 = evaluate_kuairec_zeroshot(
            policy=pobj,
            kuairec_embs=kuairec_embs,
            kuairec_matrix=kuairec_matrix,
            rating_threshold=3.0,
        )
        mstep = evaluate_kuairec_multistep(
            policy=pobj,
            kuairec_embs=kuairec_embs,
            kuairec_matrix=kuairec_matrix,
            max_steps=kuairec_max_steps,
            tau_quit=2.0,
            rating_threshold=3.0,
            max_users=kuairec_max_users,
            seed=seed,
        )
        kuairec_raw[pname] = mstep
        kuairec_summary[pname] = {
            "step0": step0,
            "multistep": {
                "mean_return": round(mstep["mean_return"], 4),
                "return_boot": bootstrap_paired_metric(mstep["user_returns"], num_resamples=num_bootstrap, seed=seed),
                "mean_length": round(mstep["mean_length"], 4),
                "length_boot": bootstrap_paired_metric(mstep["user_lengths"], num_resamples=num_bootstrap, seed=seed),
                "hit_rate": round(mstep["hit_rate"], 4),
                "hit_rate_boot": bootstrap_paired_metric(mstep["user_hit_rates"], num_resamples=num_bootstrap, seed=seed),
                "mean_rating": round(mstep["mean_rating"], 4),
                "churn_rate": round(mstep["churn_rate"], 4),
                "num_users": mstep["num_users"],
            },
        }
        logger.info(
            f"  KuaiRec (H={kuairec_max_steps}) {pname:12s} | Ret={mstep['mean_return']:+.3f} | "
            f"Len={mstep['mean_length']:.2f} | Hit={mstep['hit_rate']*100:.1f}% | Churn={mstep['churn_rate']*100:.1f}%"
        )

    kuairec_paired: Dict[str, Any] = {}
    if "LLM SAC" in kr_policies:
        for base_name in [k for k in kr_policies if k != "LLM SAC"]:
            kuairec_paired[f"LLM SAC vs {base_name}"] = {
                "mean_return": bootstrap_paired_metric(
                    kuairec_raw["LLM SAC"]["user_returns"],
                    kuairec_raw[base_name]["user_returns"],
                    num_resamples=num_bootstrap,
                    seed=seed,
                ),
                "hit_rate": bootstrap_paired_metric(
                    kuairec_raw["LLM SAC"]["user_hit_rates"],
                    kuairec_raw[base_name]["user_hit_rates"],
                    num_resamples=num_bootstrap,
                    seed=seed,
                ),
                "mean_length": bootstrap_paired_metric(
                    kuairec_raw["LLM SAC"]["user_lengths"],
                    kuairec_raw[base_name]["user_lengths"],
                    num_resamples=num_bootstrap,
                    seed=seed,
                ),
            }

    # --------------------------------------------------------------------------
    # BENCHMARK 3: Cross-Simulator Transfer & Qualitative Behavioral Synthesis
    # --------------------------------------------------------------------------
    logger.info(f"Running Benchmark 3: Cross-Simulator Evaluation (M_stat vs M_LLM backend={backend})...")
    recsim_env = ParametricRecSimEnv(
        item_embeddings=item_embeddings,
        item_genres=genre_matrix,
        archetypes=archetypes,
        max_steps=max_ep_steps,
        seed=seed,
    )

    cross_sim: Dict[str, Any] = {"M_stat": {}, "M_LLM": {}}
    stat_ratings_all: List[float] = []
    llm_ratings_all: List[float] = []
    stat_genre_accum = np.zeros(18, dtype=np.float64)
    llm_genre_accum = np.zeros(18, dtype=np.float64)

    for pname, pfn in ml_policies.items():
        res_stat = rollout_recsim_episodes(
            recsim_env, pfn, archetypes, genre_matrix, n_rollouts_per_archetype=n_rollouts_per_archetype, seed=seed
        )
        res_llm = rollout_llm_env_episodes(
            llm_vec_env, pfn, genre_matrix, n_rollouts_per_archetype=n_rollouts_per_archetype, seed=seed
        )

        stat_ratings_all.extend(res_stat["all_ratings"])
        llm_ratings_all.extend(res_llm["all_ratings"])
        stat_genre_accum += np.asarray(res_stat["genre_dist"], dtype=np.float64)
        llm_genre_accum += np.asarray(res_llm["genre_dist"], dtype=np.float64)

        cross_sim["M_stat"][pname] = {
            "mean_return": round(res_stat["mean_return"], 4),
            "return_boot": bootstrap_paired_metric(res_stat["ep_returns"], num_resamples=num_bootstrap, seed=seed),
            "mean_length": round(res_stat["mean_length"], 4),
            "mean_rating": round(res_stat["mean_rating"], 4),
            "churn_rate": round(res_stat["churn_rate"], 4),
            "mean_genre_entropy": round(res_stat["mean_genre_entropy"], 4),
            "mean_unique_genres": round(res_stat["mean_unique_genres"], 4),
            "repeat_genre_rate": round(res_stat["repeat_genre_rate"], 4),
        }
        cross_sim["M_LLM"][pname] = {
            "mean_return": round(res_llm["mean_return"], 4),
            "return_boot": bootstrap_paired_metric(res_llm["ep_returns"], num_resamples=num_bootstrap, seed=seed),
            "mean_length": round(res_llm["mean_length"], 4),
            "mean_rating": round(res_llm["mean_rating"], 4),
            "churn_rate": round(res_llm["churn_rate"], 4),
            "mean_genre_entropy": round(res_llm["mean_genre_entropy"], 4),
            "mean_unique_genres": round(res_llm["mean_unique_genres"], 4),
            "repeat_genre_rate": round(res_llm["repeat_genre_rate"], 4),
        }
        logger.info(
            f"  Cross-Sim {pname:12s} | M_stat Ret={res_stat['mean_return']:+.3f} (Ent={res_stat['mean_genre_entropy']:.2f}) | "
            f"M_LLM Ret={res_llm['mean_return']:+.3f} (Ent={res_llm['mean_genre_entropy']:.2f})"
        )

    # --------------------------------------------------------------------------
    # BENCHMARK 4: Policy Transfer Gaps & Simulation Lemma Diagnostics
    # --------------------------------------------------------------------------
    transfer_gaps: Dict[str, Any] = {}
    for pname in ml_policies:
        v_stat = cross_sim["M_stat"][pname]["mean_return"]
        v_llm = cross_sim["M_LLM"][pname]["mean_return"]
        # Per-step normalized returns for cross-environment comparability
        v_stat_step = v_stat / max(1.0, cross_sim["M_stat"][pname]["mean_length"])
        v_llm_step = v_llm / max(1.0, cross_sim["M_LLM"][pname]["mean_length"])
        v_ml_dr = ope_summary["uniform"][pname]["dr_normalized"]
        v_kuai = kuairec_summary[pname]["multistep"]["mean_return"] if pname in kuairec_summary else 0.0

        transfer_gaps[pname] = {
            "gap_stat_to_llm_ep": round(abs(v_llm - v_stat), 4),
            "gap_stat_to_llm_per_step": round(abs(v_llm_step - v_stat_step), 4),
            "gap_stat_to_movielens_dr": round(abs(v_ml_dr - v_stat_step), 4),
            "gap_llm_to_movielens_dr": round(abs(v_ml_dr - v_llm_step), 4),
            "kuairec_multistep_return": round(v_kuai, 4),
        }

    p_stat_g = stat_genre_accum / max(1e-8, float(np.sum(stat_genre_accum)))
    p_llm_g = llm_genre_accum / max(1e-8, float(np.sum(llm_genre_accum)))
    simulator_divergences = {
        "M_stat_vs_eval": {
            "d_js_genre": round(float(jensenshannon(p_eval_genre, p_stat_g, base=2.0)), 4),
            "w1_rating": round(float(wasserstein_distance(eval_ratings_arr, np.asarray(stat_ratings_all, dtype=np.float32))), 4) if stat_ratings_all else 0.0,
        },
        "M_LLM_vs_eval": {
            "d_js_genre": round(float(jensenshannon(p_eval_genre, p_llm_g, base=2.0)), 4),
            "w1_rating": round(float(wasserstein_distance(eval_ratings_arr, np.asarray(llm_ratings_all, dtype=np.float32))), 4) if llm_ratings_all else 0.0,
        },
    }

    results: Dict[str, Any] = {
        "metadata": {
            "backend": backend,
            "num_eval_trajs": int(len(eval_trajs)),
            "kuairec_max_steps": int(kuairec_max_steps),
            "n_rollouts_per_archetype": int(n_rollouts_per_archetype),
            "bootstrap_resamples": int(num_bootstrap),
            "duration_sec": round(time.time() - t_start, 3),
            "vllm_health_probe": vllm_health,
            "vllm_diagnostics": (
                llm_vec_env.provider.get_diagnostics() if hasattr(llm_vec_env.provider, "get_diagnostics") else None
            ),
        },
        "movielens_ope": ope_summary,
        "movielens_ope_paired": ope_paired,
        "kuairec": kuairec_summary,
        "kuairec_paired": kuairec_paired,
        "cross_simulator": cross_sim,
        "transfer_gaps": transfer_gaps,
        "simulator_divergences": simulator_divergences,
    }

    output_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_file.with_suffix(".json.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    tmp_path.replace(output_file)
    logger.info(f"Saved Milestone 3 evaluation results to {output_file}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Milestone 3 Counterfactual & Sim-to-Real Evaluation Suite.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--output-file", type=str, default="artifacts/m3_evaluation/milestone3_results.json")
    parser.add_argument("--backend", type=str, choices=["mock", "vllm"], default="mock")
    parser.add_argument("--vllm-url", type=str, default=None)
    parser.add_argument("--num-eval-trajs", type=int, default=300)
    parser.add_argument("--kuairec-max-steps", type=int, default=20)
    parser.add_argument("--kuairec-max-users", type=int, default=None)
    parser.add_argument("--n-rollouts-per-archetype", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--max-ep-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    artifacts_dir = Path(args.artifacts_dir)

    vllm_url = args.vllm_url
    if args.backend == "vllm" and (not vllm_url or vllm_url == "auto"):
        host_file = artifacts_dir / "vllm_host.txt"
        host = host_file.read_text(encoding="utf-8").strip() if host_file.exists() else "127.0.0.1"
        vllm_url = f"http://{host or '127.0.0.1'}:8000/v1"

    run_milestone3_evaluation(
        artifacts_dir=artifacts_dir,
        output_file=Path(args.output_file),
        backend=args.backend,
        vllm_url=vllm_url,
        num_eval_trajs=args.num_eval_trajs,
        kuairec_max_steps=args.kuairec_max_steps,
        kuairec_max_users=args.kuairec_max_users,
        n_rollouts_per_archetype=args.n_rollouts_per_archetype,
        num_bootstrap=args.bootstrap,
        max_ep_steps=args.max_ep_steps,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
