"""Off-Policy Evaluation (OPE) estimators and counterfactual benchmarks (Bucket 5).

Includes:
- compute_snips_score: Low-level Self-Normalized Importance Sampling (SNIPS) calculator.
- evaluate_snips: High-level SNIPS trajectory evaluator with automatic propensity computation.
- compute_policy_propensities: Vectorized Boltzmann importance weight calculator.
- evaluate_doubly_robust: Doubly Robust (DR) off-policy policy evaluator.
- evaluate_kuairec_zeroshot: Zero-shot counterfactual evaluation on KuaiRec ground-truth matrix.
"""

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


@torch.no_grad()
def compute_policy_propensities(
    trajectories: Sequence[Sequence[Union[Dict[str, Any], Sequence[Any]]]],
    policy_fn: Callable[[np.ndarray], np.ndarray],
    item_embeddings: np.ndarray,
    tau_pi: float = 0.1,
    base_tau: float = 1.0,
    clip_weight: Optional[float] = 20.0,
    item_popularities: Optional[np.ndarray] = None,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Computes importance weights rho_{m, t} = pi_e(a_{m, t} | o_{m, t}) / pi_b(a_{m, t} | o_{m, t}).

    Uses Boltzmann softmax distribution over catalog embeddings.

    Args:
        trajectories: Sequence of trajectories containing transition dicts or tuples.
        policy_fn: Callable taking obs -> action vector in [-1, 1]^32.
        item_embeddings: Array of shape (N_items, 32) containing catalog embeddings.
        tau_pi: Evaluation policy Boltzmann temperature (default: 0.1).
        base_tau: Behavior policy temperature; if > 0 and uniform, pi_b = 1/N (default: 1.0).
        clip_weight: Optional upper bound on importance weights (default: 20.0).
        item_popularities: Optional array of shape (N_items,) with item frequencies for empirical pi_b.

    Returns:
        tuple of (traj_rewards, traj_weights) where each is a list of lists of floats.
    """
    embs = np.asarray(item_embeddings, dtype=np.float32)
    num_items = embs.shape[0]

    # Compute behavior policy propensities pi_b
    if item_popularities is not None and len(item_popularities) == num_items:
        pop = np.asarray(item_popularities, dtype=np.float64)
        pop_sum = float(np.sum(pop))
        if pop_sum > 0:
            pi_b_vec = (pop / pop_sum).astype(np.float32)
            # Smooth with small uniform floor to prevent division by zero
            pi_b_vec = 0.9 * pi_b_vec + 0.1 * (1.0 / float(num_items))
        else:
            pi_b_vec = np.full(num_items, 1.0 / float(num_items), dtype=np.float32)
    else:
        pi_b_vec = np.full(num_items, 1.0 / float(max(1, num_items)), dtype=np.float32)

    traj_rewards: List[List[float]] = []
    traj_weights: List[List[float]] = []

    for traj in trajectories:
        r_list: List[float] = []
        w_list: List[float] = []

        for step in traj:
            if isinstance(step, dict):
                obs = step["obs"]
                reward = float(step["reward"])
                if "item_idx" in step:
                    target_idx = int(step["item_idx"])
                else:
                    action_vec = np.asarray(step["action"], dtype=np.float32).reshape(-1)
                    norm_a = float(np.linalg.norm(action_vec)) + 1e-8
                    sims_target = embs @ (action_vec / norm_a)
                    target_idx = int(np.argmax(sims_target))
            else:
                obs = step[0]
                action_vec = np.asarray(step[1], dtype=np.float32).reshape(-1)
                norm_a = float(np.linalg.norm(action_vec)) + 1e-8
                sims_target = embs @ (action_vec / norm_a)
                target_idx = int(np.argmax(sims_target))
                reward = float(step[2])

            # Policy continuous action vector
            action = policy_fn(obs)
            action = np.asarray(action, dtype=np.float32).reshape(-1)
            norm = float(np.linalg.norm(action)) + 1e-8
            a_norm = action / norm

            # Boltzmann distribution: logits = embs @ a_norm / tau_pi
            logits = (embs @ a_norm) / float(max(1e-6, tau_pi))
            max_logit = float(np.max(logits))
            exp_logits = np.exp(logits - max_logit)
            sum_exp = float(np.sum(exp_logits))
            pi_e_val = float(exp_logits[target_idx] / max(1e-12, sum_exp))

            # Importance weight rho = pi_e / pi_b
            pi_b_target = float(pi_b_vec[target_idx])
            rho = float(pi_e_val / max(1e-12, pi_b_target))
            if clip_weight is not None and clip_weight > 0.0:
                rho = min(max(rho, 0.0), float(clip_weight))

            r_list.append(reward)
            w_list.append(rho)

        traj_rewards.append(r_list)
        traj_weights.append(w_list)

    return traj_rewards, traj_weights


def compute_snips_score(
    trajectories_rewards: Sequence[Sequence[float]],
    importance_weights: Sequence[Sequence[float]],
    gamma: float = 0.99,
    clip_weight: Optional[float] = 20.0,
) -> float:
    """Calculates Self-Normalized Importance Sampling (SNIPS) policy value score.

    Formula:
        V_SNIPS = (sum_m sum_t gamma^t * w_{m, t} * r_{m, t}) / (sum_m sum_t gamma^t * w_{m, t})

    Args:
        trajectories_rewards: Nested sequences of rewards [m][t] across M trajectories.
        importance_weights: Nested sequences of per-step importance weights [m][t].
        gamma: Discount factor in [0.0, 1.0] (default: 0.99).
        clip_weight: Maximum allowed importance weight to prevent high variance (default: 20.0).

    Returns:
        float scalar SNIPS estimate.
    """
    numerator = 0.0
    denominator = 0.0

    for m in range(len(trajectories_rewards)):
        r_seq = trajectories_rewards[m]
        w_seq = importance_weights[m]
        t_len = min(len(r_seq), len(w_seq))

        for t in range(t_len):
            w = float(w_seq[t])
            if clip_weight is not None and clip_weight > 0.0:
                w = min(max(w, 0.0), float(clip_weight))

            discount = float(gamma**t)
            weighted_discount = discount * w

            numerator += weighted_discount * float(r_seq[t])
            denominator += weighted_discount

    if denominator <= 0.0:
        return 0.0

    return float(numerator / denominator)


@torch.no_grad()
def evaluate_snips(
    eval_trajectories: Sequence[Sequence[Union[Dict[str, Any], Sequence[Any]]]],
    eval_policy: Callable[[np.ndarray], np.ndarray],
    item_embeddings: Optional[np.ndarray] = None,
    tau_pi: float = 0.1,
    gamma: float = 0.99,
    clip_weight: Optional[float] = 20.0,
) -> float:
    """Evaluates policy using Self-Normalized Importance Sampling (SNIPS).

    Extracts rewards and weights directly if present in transitions; otherwise, computes
    propensities using item_embeddings and tau_pi via Boltzmann distribution.

    Args:
        eval_trajectories: Trajectories of interaction steps.
        eval_policy: Callable taking obs -> action vector.
        item_embeddings: Optional catalog item embeddings (|I|, 32) for propensity calculation.
        tau_pi: Temperature parameter for Boltzmann policy (default: 0.1).
        gamma: Discount factor (default: 0.99).
        clip_weight: Maximum allowed importance weight (default: 20.0).

    Returns:
        float scalar SNIPS estimate.
    """
    if not eval_trajectories:
        return 0.0

    # Check if first transition already contains importance weights
    first_step = next((t[0] for t in eval_trajectories if len(t) > 0), None)
    has_weights = False
    if isinstance(first_step, dict):
        has_weights = ("importance_weight" in first_step or "rho" in first_step)
    elif isinstance(first_step, (list, tuple)):
        has_weights = (len(first_step) > 3)

    if has_weights or item_embeddings is None:
        rewards_list: List[List[float]] = []
        weights_list: List[List[float]] = []
        for traj in eval_trajectories:
            r_traj = []
            w_traj = []
            for step in traj:
                if isinstance(step, dict):
                    r_traj.append(float(step.get("reward", 0.0)))
                    w_traj.append(float(step.get("importance_weight", step.get("rho", 1.0))))
                else:
                    r_traj.append(float(step[2]))
                    w_traj.append(float(step[3]) if len(step) > 3 else 1.0)
            rewards_list.append(r_traj)
            weights_list.append(w_traj)
    else:
        rewards_list, weights_list = compute_policy_propensities(
            trajectories=eval_trajectories,
            policy_fn=eval_policy,
            item_embeddings=item_embeddings,
            tau_pi=tau_pi,
            clip_weight=clip_weight,
        )

    return compute_snips_score(
        trajectories_rewards=rewards_list,
        importance_weights=weights_list,
        gamma=gamma,
        clip_weight=clip_weight,
    )


@torch.no_grad()
def evaluate_doubly_robust(
    eval_trajectories: Sequence[Sequence[Union[Dict[str, Any], Sequence[Any]]]],
    eval_policy_fn: Callable[[np.ndarray], np.ndarray],
    q_model: Any,
    item_embeddings: Optional[np.ndarray] = None,
    tau_pi: float = 0.1,
    gamma: float = 0.99,
    clip_weight: Optional[float] = 20.0,
    normalize_per_step: bool = False,
) -> float:
    """Calculates Doubly Robust (DR) off-policy value estimate across trajectories.

    Formula:
        V_DR = 1/M * sum_{m=1}^M sum_{t=0}^{H_m-1} gamma^t [ Q_hat(o_{m,t}, a_{m,t}^{pi_e})
               + rho_{m,t} * (r_{m,t} - Q_hat(o_{m,t}, a_{m,t})) ]

    Args:
        eval_trajectories: List of trajectories, where each trajectory is a sequence of
            transition dicts (or tuples) containing 'obs', 'action', 'reward', and optional
            'importance_weight' or 'rho'.
        eval_policy_fn: Callable taking obs -> evaluation action vector in [-1, 1]^32.
        q_model: Trained Q-function (CQLModel, CQLAgent, Critic, or callable) evaluating (obs, act).
        item_embeddings: Optional catalog embeddings (|I|, 32) to compute propensities if missing.
        tau_pi: Boltzmann temperature hyperparameter (default: 0.1).
        gamma: Discount factor (default: 0.99).
        clip_weight: Upper bound for clipping importance weight rho (default: 20.0).
        normalize_per_step: If True, normalizes by effective trajectory horizon sum_t gamma^t
            to return average per-step DR value matching the scale of per-step rewards (default: False).

    Returns:
        float scalar Doubly Robust policy value estimate.
    """
    m_trajectories = len(eval_trajectories)
    if m_trajectories == 0:
        return 0.0

    # Check if importance weights are already present
    first_step = next((t[0] for t in eval_trajectories if len(t) > 0), None)
    has_weights = False
    if isinstance(first_step, dict):
        has_weights = ("importance_weight" in first_step or "rho" in first_step)
    elif isinstance(first_step, (list, tuple)):
        has_weights = (len(first_step) > 3)

    computed_weights = None
    if not has_weights and item_embeddings is not None:
        _, computed_weights = compute_policy_propensities(
            trajectories=eval_trajectories,
            policy_fn=eval_policy_fn,
            item_embeddings=item_embeddings,
            tau_pi=tau_pi,
            clip_weight=clip_weight,
        )

    total_dr_value = 0.0

    for m_idx, trajectory in enumerate(eval_trajectories):
        traj_val = 0.0
        effective_horizon = 0.0
        for t, trans in enumerate(trajectory):
            if isinstance(trans, dict):
                obs = trans["obs"]
                act = trans["action"]
                rew = float(trans["reward"])
                if has_weights:
                    rho = float(trans.get("importance_weight", trans.get("rho", 1.0)))
                elif computed_weights is not None:
                    rho = float(computed_weights[m_idx][t])
                else:
                    rho = 1.0
            else:
                obs = trans[0]
                act = trans[1]
                rew = float(trans[2])
                if has_weights:
                    rho = float(trans[3]) if len(trans) > 3 else 1.0
                elif computed_weights is not None:
                    rho = float(computed_weights[m_idx][t])
                else:
                    rho = 1.0

            if clip_weight is not None and clip_weight > 0.0:
                rho = min(max(rho, 0.0), float(clip_weight))

            # Action selected by evaluation policy
            eval_act = eval_policy_fn(obs) if eval_policy_fn is not None else act

            # Evaluate Q-values
            if hasattr(q_model, "get_q_values"):
                q_eval = q_model.get_q_values(obs, eval_act)
                q_logged = q_model.get_q_values(obs, act)
            elif callable(q_model):
                q_eval = q_model(obs, eval_act)
                q_logged = q_model(obs, act)
            else:
                raise TypeError(f"Unsupported q_model type: {type(q_model)}")

            q_eval_val = float(q_eval.item() if isinstance(q_eval, torch.Tensor) else q_eval)
            q_logged_val = float(q_logged.item() if isinstance(q_logged, torch.Tensor) else q_logged)

            residual = rew - q_logged_val
            step_dr = q_eval_val + rho * residual

            discount = float(gamma**t)
            traj_val += discount * step_dr
            effective_horizon += discount

        if normalize_per_step and effective_horizon > 0.0:
            total_dr_value += traj_val / effective_horizon
        else:
            total_dr_value += traj_val

    return float(total_dr_value / m_trajectories)


def bootstrap_paired_metric(
    values_a: Sequence[float],
    values_b: Optional[Sequence[float]] = None,
    num_resamples: int = 1000,
    seed: int = 42,
) -> Dict[str, float]:
    """Computes mean, 95% CI, and optional paired two-sided bootstrap p-value.

    Args:
        values_a: Per-user or per-trajectory scalar metric values for policy/regime A.
        values_b: Optional paired baseline values of identical length for policy/regime B.
        num_resamples: Number of bootstrap resamples B (default: 1000).
        seed: Random seed for reproducibility.

    Returns:
        Dict with 'mean', 'ci_low', 'ci_high', 'se', plus 'mean_b', 'diff',
        'diff_ci_low', 'diff_ci_high', 'p_value' if values_b is provided.
    """
    arr_a = np.asarray(values_a, dtype=np.float64)
    n = len(arr_a)
    if n == 0:
        out: Dict[str, float] = {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "se": 0.0}
        if values_b is not None:
            out.update({"mean_b": 0.0, "diff": 0.0, "diff_ci_low": 0.0, "diff_ci_high": 0.0, "p_value": 1.0})
        return out

    rng = np.random.default_rng(seed)
    idx_mat = rng.integers(0, n, size=(int(max(1, num_resamples)), n))
    boot_a = arr_a[idx_mat].mean(axis=1)

    result: Dict[str, float] = {
        "mean": float(np.mean(arr_a)),
        "ci_low": float(np.percentile(boot_a, 2.5)),
        "ci_high": float(np.percentile(boot_a, 97.5)),
        "se": float(np.std(boot_a, ddof=1)) if len(boot_a) > 1 else 0.0,
    }

    if values_b is not None:
        arr_b = np.asarray(values_b, dtype=np.float64)
        if len(arr_b) != n:
            raise ValueError(f"Paired bootstrap requires equal lengths, got {n} vs {len(arr_b)}")
        diffs = arr_a - arr_b
        observed_diff = float(np.mean(diffs))
        boot_diffs = diffs[idx_mat].mean(axis=1)

        # Two-sided paired permutation/centered bootstrap p-value under H0: E[diff] = 0
        centered_boot = boot_diffs - observed_diff
        p_val = float(np.mean(np.abs(centered_boot) >= abs(observed_diff))) if abs(observed_diff) > 0.0 else 1.0

        result.update(
            {
                "mean_b": float(np.mean(arr_b)),
                "diff": observed_diff,
                "diff_ci_low": float(np.percentile(boot_diffs, 2.5)),
                "diff_ci_high": float(np.percentile(boot_diffs, 97.5)),
                "p_value": p_val,
            }
        )

    return result


@torch.no_grad()
def evaluate_snips_per_trajectory(
    eval_trajectories: Sequence[Sequence[Union[Dict[str, Any], Sequence[Any]]]],
    eval_policy: Callable[[np.ndarray], np.ndarray],
    item_embeddings: np.ndarray,
    tau_pi: float = 0.1,
    gamma: float = 0.99,
    clip_weight: Optional[float] = 20.0,
    item_popularities: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Computes global SNIPS value alongside per-trajectory self-normalized returns for bootstrapping."""
    if not eval_trajectories:
        return 0.0, np.zeros(0, dtype=np.float64)

    rewards_list, weights_list = compute_policy_propensities(
        trajectories=eval_trajectories,
        policy_fn=eval_policy,
        item_embeddings=item_embeddings,
        tau_pi=tau_pi,
        clip_weight=clip_weight,
        item_popularities=item_popularities,
    )
    global_snips = compute_snips_score(
        trajectories_rewards=rewards_list,
        importance_weights=weights_list,
        gamma=gamma,
        clip_weight=clip_weight,
    )

    per_traj = np.zeros(len(rewards_list), dtype=np.float64)
    for m in range(len(rewards_list)):
        num = 0.0
        den = 0.0
        for t, (r, w) in enumerate(zip(rewards_list[m], weights_list[m])):
            disc_w = (gamma ** t) * float(w)
            num += disc_w * float(r)
            den += disc_w
        per_traj[m] = (num / den) if den > 0.0 else 0.0

    return float(global_snips), per_traj


@torch.no_grad()
def evaluate_doubly_robust_per_trajectory(
    eval_trajectories: Sequence[Sequence[Union[Dict[str, Any], Sequence[Any]]]],
    eval_policy_fn: Callable[[np.ndarray], np.ndarray],
    q_model: Any,
    item_embeddings: np.ndarray,
    tau_pi: float = 0.1,
    gamma: float = 0.99,
    clip_weight: Optional[float] = 20.0,
    normalize_per_step: bool = True,
    item_popularities: Optional[np.ndarray] = None,
) -> Tuple[float, np.ndarray]:
    """Computes Doubly Robust (DR) estimate returning both global mean and per-trajectory array."""
    m_trajectories = len(eval_trajectories)
    if m_trajectories == 0:
        return 0.0, np.zeros(0, dtype=np.float64)

    _, computed_weights = compute_policy_propensities(
        trajectories=eval_trajectories,
        policy_fn=eval_policy_fn,
        item_embeddings=item_embeddings,
        tau_pi=tau_pi,
        clip_weight=clip_weight,
        item_popularities=item_popularities,
    )

    per_traj = np.zeros(m_trajectories, dtype=np.float64)
    for m_idx, trajectory in enumerate(eval_trajectories):
        traj_val = 0.0
        eff_horizon = 0.0
        for t, trans in enumerate(trajectory):
            obs = trans["obs"] if isinstance(trans, dict) else trans[0]
            act = trans["action"] if isinstance(trans, dict) else trans[1]
            rew = float(trans["reward"] if isinstance(trans, dict) else trans[2])
            rho = float(computed_weights[m_idx][t])
            if clip_weight is not None and clip_weight > 0.0:
                rho = min(max(rho, 0.0), float(clip_weight))

            eval_act = eval_policy_fn(obs) if eval_policy_fn is not None else act
            if hasattr(q_model, "get_q_values"):
                q_eval = q_model.get_q_values(obs, eval_act)
                q_logged = q_model.get_q_values(obs, act)
            elif callable(q_model):
                q_eval = q_model(obs, eval_act)
                q_logged = q_model(obs, act)
            else:
                raise TypeError(f"Unsupported q_model type: {type(q_model)}")

            q_eval_val = float(q_eval.item() if isinstance(q_eval, torch.Tensor) else q_eval)
            q_logged_val = float(q_logged.item() if isinstance(q_logged, torch.Tensor) else q_logged)

            disc = float(gamma ** t)
            traj_val += disc * (q_eval_val + rho * (rew - q_logged_val))
            eff_horizon += disc

        if normalize_per_step and eff_horizon > 0.0:
            per_traj[m_idx] = traj_val / eff_horizon
        else:
            per_traj[m_idx] = traj_val

    return float(np.mean(per_traj)), per_traj


@torch.no_grad()
def evaluate_kuairec_multistep(
    policy: Any,
    kuairec_embs: np.ndarray,
    kuairec_matrix: np.ndarray,
    user_embs: Optional[np.ndarray] = None,
    max_steps: int = 20,
    tau_quit: float = 2.0,
    rating_threshold: float = 3.0,
    alpha_retention: float = 0.25,
    max_users: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Evaluates policy zero-shot across H-step sequential rollouts on KuaiRec.

    Maintains a 202-D POMDP observation state with 5-step FIFO history, masks
    already-recommended items via Cosine MIPS, looks up ground-truth ratings
    from the dense KuaiRec matrix, and applies endogenous churn when
    r_t < tau_quit or after 2 consecutive ratings <= 2.0.

    Returns:
        Dict with summary scalar metrics plus per-user arrays ('user_returns',
        'user_lengths', 'user_hit_rates', 'user_mean_ratings', 'user_churned').
    """
    matrix = np.asarray(kuairec_matrix, dtype=np.float32)
    embs = np.asarray(kuairec_embs, dtype=np.float32)
    norms = np.linalg.norm(embs, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    embs = (embs / norms).astype(np.float32)

    num_users, num_items = matrix.shape
    if user_embs is None:
        proj = matrix @ embs
        u_norms = np.linalg.norm(proj, axis=1, keepdims=True) + 1e-8
        user_embs_arr = (proj / u_norms).astype(np.float32)
    else:
        user_embs_arr = np.asarray(user_embs, dtype=np.float32)

    if max_users is not None and max_users < num_users:
        rng = np.random.default_rng(seed)
        eval_user_indices = rng.choice(num_users, size=int(max_users), replace=False)
    else:
        eval_user_indices = np.arange(num_users)

    user_returns: List[float] = []
    user_lengths: List[int] = []
    user_hit_rates: List[float] = []
    user_mean_ratings: List[float] = []
    user_churned: List[float] = []

    for u in eval_user_indices:
        u_vec = user_embs_arr[int(u)]
        consumed: set = set()
        history: List[Tuple[np.ndarray, float]] = []
        ep_ret = 0.0
        ep_hits = 0
        ep_ratings: List[float] = []
        consecutive_low = 0
        churned = False

        for _ in range(int(max_steps)):
            if len(consumed) >= num_items:
                break

            obs = np.zeros(202, dtype=np.float32)
            obs[:32] = u_vec
            for k in range(min(len(history), 5)):
                e_k, r_k = history[k]
                slot = 32 + k * 34
                obs[slot : slot + 32] = e_k
                obs[slot + 32] = float(r_k)
                obs[slot + 33] = float((k + 1) / 5.0)

            if hasattr(policy, "sample_action"):
                act = policy.sample_action(obs, evaluate=True, return_log_prob=False)
            elif hasattr(policy, "select_action"):
                act = policy.select_action(obs, candidate_actions=embs)
            elif callable(policy):
                act = policy(obs)
            else:
                raise TypeError(f"Unsupported policy type: {type(policy)}")

            if isinstance(act, torch.Tensor):
                act = act.cpu().numpy()
            act_arr = np.clip(np.nan_to_num(np.asarray(act, dtype=np.float32).reshape(-1), nan=0.0), -1.0, 1.0)
            a_norm = act_arr / (float(np.linalg.norm(act_arr)) + 1e-8)

            sims = embs @ a_norm
            if consumed:
                c_arr = np.fromiter(consumed, dtype=np.int64)
                sims[c_arr] = -np.inf
            chosen = int(np.argmax(sims))
            consumed.add(chosen)

            r_true = float(matrix[int(u), chosen])
            ep_ratings.append(r_true)
            if r_true >= rating_threshold:
                ep_hits += 1

            if r_true <= 2.0:
                consecutive_low += 1
            else:
                consecutive_low = 0

            c_t = 1 if (r_true >= tau_quit and consecutive_low < 2) else 0
            rew = float(np.clip((r_true - 3.0) / 2.0 + alpha_retention * float(c_t), -1.0, 1.25))
            ep_ret += rew

            history.insert(0, (embs[chosen], r_true))
            if len(history) > 5:
                history.pop()

            if c_t == 0:
                churned = True
                break

        steps_taken = max(1, len(ep_ratings))
        user_returns.append(ep_ret)
        user_lengths.append(len(ep_ratings))
        user_hit_rates.append(float(ep_hits / steps_taken))
        user_mean_ratings.append(float(np.mean(ep_ratings)) if ep_ratings else 0.0)
        user_churned.append(1.0 if churned else 0.0)

    return {
        "mean_return": float(np.mean(user_returns)),
        "mean_length": float(np.mean(user_lengths)),
        "hit_rate": float(np.mean(user_hit_rates)),
        "mean_rating": float(np.mean(user_mean_ratings)),
        "churn_rate": float(np.mean(user_churned)),
        "num_users": int(len(eval_user_indices)),
        "user_returns": user_returns,
        "user_lengths": user_lengths,
        "user_hit_rates": user_hit_rates,
        "user_mean_ratings": user_mean_ratings,
        "user_churned": user_churned,
    }


@torch.no_grad()
def evaluate_kuairec_zeroshot(
    policy: Any,
    kuairec_embs: np.ndarray,
    kuairec_matrix: np.ndarray,
    user_embs: Optional[np.ndarray] = None,
    rating_threshold: float = 3.0,
) -> Dict[str, float]:
    """Evaluates policy zero-shot on the fully-observed KuaiRec ground-truth matrix.

    Maps policy actions to KuaiRec items via Cosine MIPS, looks up ground-truth ratings
    directly from kuairec_matrix (1411 x 3327), and computes mean reward and hit rate.

    Args:
        policy: Evaluated policy (SACAgent, CQLAgent, or callable obs -> action).
        kuairec_embs: Matrix of shape (N_items, 32) containing unit-normalized item embeddings.
        kuairec_matrix: Dense array of shape (N_users, N_items) containing true ratings/watch ratios.
        user_embs: Optional user representations of shape (N_users, 32). If None, derived
            via rating-weighted projection onto kuairec_embs.
        rating_threshold: Numerical rating cutoff for hit rate classification (default: 3.0).

    Returns:
        dict containing 'mean_reward', 'mean_rating', 'hit_rate', 'hit_rate_observed', 'num_users'.
    """
    matrix = np.asarray(kuairec_matrix, dtype=np.float32)
    embs = np.asarray(kuairec_embs, dtype=np.float32)
    num_users, num_items = matrix.shape

    if user_embs is None:
        # Project observed user interactions onto item embedding space
        proj = matrix @ embs
        norms = np.linalg.norm(proj, axis=1, keepdims=True) + 1e-8
        user_embs = (proj / norms).astype(np.float32)
    else:
        user_embs = np.asarray(user_embs, dtype=np.float32)

    ratings: List[float] = []
    rewards: List[float] = []
    hits: List[float] = []
    observed_hits: List[float] = []

    for u in range(num_users):
        u_vec = user_embs[u]
        # Construct standard 202-dim POMDP observation at step 0
        obs = np.zeros(202, dtype=np.float32)
        obs[:32] = u_vec

        # Policy action selection
        if hasattr(policy, "sample_action"):
            # SACAgent
            act = policy.sample_action(obs, evaluate=True, return_log_prob=False)
        elif hasattr(policy, "select_action"):
            # CQLAgent with candidate action scoring
            act = policy.select_action(obs, candidate_actions=embs)
        elif callable(policy):
            act = policy(obs)
        else:
            raise TypeError(f"Unsupported policy type: {type(policy)}")

        if isinstance(act, torch.Tensor):
            act = act.cpu().numpy()

        act = np.asarray(act, dtype=np.float32).reshape(-1)

        # Cosine MIPS against KuaiRec item catalog
        norm = float(np.linalg.norm(act)) + 1e-8
        sims = embs @ (act / norm)
        chosen_item = int(np.argmax(sims))

        # Look up true rating from matrix
        r_true = float(matrix[u, chosen_item])
        ratings.append(r_true)

        # Metrics
        is_hit = 1.0 if r_true >= rating_threshold else 0.0
        hits.append(is_hit)
        observed_hits.append(1.0 if r_true > 0.0 else 0.0)

        # Composite reward formula: (r - 3.0) / 2.0 + 0.25 * I(r >= threshold)
        rew = (r_true - 3.0) / 2.0 + 0.25 * is_hit
        rewards.append(float(np.clip(rew, -1.0, 1.25)))

    return {
        "mean_reward": float(np.mean(rewards)),
        "mean_rating": float(np.mean(ratings)),
        "hit_rate": float(np.mean(hits)),
        "hit_rate_observed": float(np.mean(observed_hits)),
        "num_users": num_users,
    }
