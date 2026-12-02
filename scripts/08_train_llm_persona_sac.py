#!/usr/bin/env python3
"""Script 08: Online Soft Actor-Critic (SAC) Training Against In Silico LLM Personas.

Milestone 2: Closed-loop vectorized online RL training loop.
Supports dual execution backends:
  - '--backend mock': Fast local CPU emulation via MockFeedbackProvider for rapid
    development, unit/integration verification, and smoke testing.
  - '--backend vllm': Live batched HTTP inference against Meta-Llama-3-8B-Instruct
    served via vLLM with Automatic Prefix Caching (APC) on Yale Bouchet HPC.

Supports warm-starting from Milestone 1 RecSim weights (sac_recsim_baseline.pt) or
cold-start initialization via --cold-start. Tracks episode returns, endogenous churn
lengths, twin critic loss, actor loss, policy entropy H(pi_theta), and temperature alpha.
"""

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Add project root to Python module search path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.envs.llm_persona_env import BasePersonaFeedbackProvider
from src.envs.vectorized_persona_env import VectorizedPersonaEnv
from src.models.sac import SACAgent

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("08_train_llm_persona_sac")


def resolve_vllm_url(
    artifacts_dir: Path,
    vllm_url: Optional[str] = None,
) -> str:
    """Resolves vLLM base URL from CLI flag or artifacts/vllm_host.txt."""
    if vllm_url:
        return vllm_url.rstrip("/")

    host_file = artifacts_dir / "vllm_host.txt"
    if host_file.exists():
        host = host_file.read_text(encoding="utf-8").strip()
        if host:
            return f"http://{host}:8000/v1"

    return "http://127.0.0.1:8000/v1"


def load_training_artifacts(
    artifacts_dir: Path,
) -> Tuple[np.ndarray, Dict[str, Any], List[Dict[str, Any]], Optional[List[Any]]]:
    """Loads precomputed embeddings, item metadata, archetypes, and item ID ordering."""
    item_emb_path = artifacts_dir / "item_embeddings_d32.npy"
    item_meta_path = artifacts_dir / "item_metadata.json"
    archetypes_path = artifacts_dir / "user_archetypes_k32.json"
    splits_path = artifacts_dir / "data_splits.pkl"

    for p in [item_emb_path, item_meta_path, archetypes_path]:
        if not p.exists():
            raise FileNotFoundError(f"Missing required Milestone 1 artifact: {p}")

    item_embeddings = np.load(item_emb_path)
    with open(item_meta_path, "r", encoding="utf-8") as f:
        item_metadata = json.load(f)
    with open(archetypes_path, "r", encoding="utf-8") as f:
        archetypes = json.load(f)

    item_ids: Optional[List[Any]] = None
    if splits_path.exists():
        import pickle
        with open(splits_path, "rb") as f:
            splits = pickle.load(f)
            if isinstance(splits, dict) and "item_ids" in splits:
                item_ids = list(splits["item_ids"])

    return item_embeddings, item_metadata, archetypes, item_ids


def plot_m2_training_curves(
    episode_logs: List[Dict[str, Any]],
    update_logs: List[Dict[str, Any]],
    output_path: Path,
    title_suffix: str = "",
) -> None:
    """Renders a 4-panel (2x2) diagnostic summary figure for Milestone 2 training."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    ep_rewards = [e["return"] for e in episode_logs]
    ep_lengths = [e["length"] for e in episode_logs]

    # --- Panel 1 (Top-Left): Cumulative Episode Return ---
    ax1 = axes[0, 0]
    if ep_rewards:
        ax1.plot(ep_rewards, alpha=0.20, color="steelblue", label="Raw Episode Return")
        if len(ep_rewards) >= 5:
            w = max(3, min(64, len(ep_rewards) // 10))
            rolling = np.convolve(ep_rewards, np.ones(w) / w, mode="valid")
            ax1.plot(
                range(w - 1, len(ep_rewards)),
                rolling,
                color="navy",
                linewidth=2.0,
                label=f"Rolling Mean (w={w})",
            )
    ax1.set_title(f"Episode Return{title_suffix}", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Completed Episodes (All 32 Archetypes)")
    ax1.set_ylabel("Cumulative Return")
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.legend(loc="lower right")

    # --- Panel 2 (Top-Right): Session Longevity / Endogenous Churn ---
    ax2 = axes[0, 1]
    if ep_lengths:
        ax2.plot(ep_lengths, alpha=0.20, color="coral", label="Raw Session Length")
        if len(ep_lengths) >= 5:
            w = max(3, min(64, len(ep_lengths) // 10))
            rolling_len = np.convolve(ep_lengths, np.ones(w) / w, mode="valid")
            ax2.plot(
                range(w - 1, len(ep_lengths)),
                rolling_len,
                color="darkred",
                linewidth=2.0,
                label=f"Rolling Mean (w={w})",
            )
    ax2.set_title("Session Longevity (Endogenous Churn)", fontsize=12, fontweight="bold")
    ax2.set_xlabel("Completed Episodes")
    ax2.set_ylabel("Interaction Steps")
    ax2.grid(True, linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right")

    # --- Panel 3 (Bottom-Left): Twin Critic & Actor Losses ---
    ax3 = axes[1, 0]
    if update_logs:
        steps_x = [u["total_steps"] for u in update_logs]
        c_losses = [u["critic_loss"] for u in update_logs]
        a_losses = [u["actor_loss"] for u in update_logs]
        ax3.plot(steps_x, c_losses, color="crimson", linewidth=1.6, label="Critic Loss")
        ax3.plot(steps_x, a_losses, color="forestgreen", linewidth=1.6, label="Actor Loss")
        ax3.legend(loc="upper right")
    else:
        ax3.text(0.5, 0.5, "No Gradient Updates Logged", ha="center", va="center")
    ax3.set_title("Critic & Actor Loss Dynamics", fontsize=12, fontweight="bold")
    ax3.set_xlabel("Total Environment Interactions")
    ax3.set_ylabel("Loss")
    ax3.grid(True, linestyle="--", alpha=0.45)

    # --- Panel 4 (Bottom-Right): Policy Entropy & Alpha ---
    ax4 = axes[1, 1]
    if update_logs:
        steps_x = [u["total_steps"] for u in update_logs]
        entropies = [u["policy_entropy"] for u in update_logs]
        alphas = [u["alpha"] for u in update_logs]

        l1 = ax4.plot(steps_x, entropies, color="teal", linewidth=1.8, label=r"Policy Entropy $\mathcal{H}(\pi_\theta)$")
        ax4.set_xlabel("Total Environment Interactions")
        ax4.set_ylabel(r"Policy Entropy $\mathcal{H}$", color="teal")
        ax4.tick_params(axis="y", labelcolor="teal")
        ax4.grid(True, linestyle="--", alpha=0.45)

        ax4_twin = ax4.twinx()
        l2 = ax4_twin.plot(steps_x, alphas, color="purple", linestyle="--", linewidth=1.6, label=r"Temp $\alpha$")
        ax4_twin.set_ylabel(r"Temperature $\alpha$", color="purple")
        ax4_twin.tick_params(axis="y", labelcolor="purple")

        lines = l1 + l2
        labels = [line.get_label() for line in lines]
        ax4.legend(lines, labels, loc="upper right")
    else:
        ax4.text(0.5, 0.5, "No Entropy Data Logged", ha="center", va="center")
    ax4.set_title(r"Policy Entropy & Temperature $\alpha$", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info(f"Saved Milestone 2 training diagnostic curves to {output_path}")


def _save_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    """Writes a list of flat dictionaries to a CSV file atomically."""
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".csv.tmp")
    fieldnames = list(rows[0].keys())
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    tmp_path.replace(path)


def run_training(
    item_embeddings: np.ndarray,
    item_metadata: Dict[str, Any],
    archetypes: List[Dict[str, Any]],
    item_ids: Optional[List[Any]] = None,
    backend: str = "mock",
    vllm_url: Optional[str] = None,
    vllm_model: Optional[str] = None,
    total_steps: int = 50000,
    warmup_steps: int = 1000,
    batch_size: int = 256,
    gradient_steps: int = 8,
    lr: float = 3e-4,
    hidden_dim: int = 256,
    max_ep_steps: int = 20,
    num_envs: Optional[int] = None,
    warmstart_checkpoint: Optional[Path] = Path("artifacts/sac_recsim_baseline.pt"),
    cold_start: bool = False,
    checkpoint_freq: int = 10000,
    save_path: Path = Path("artifacts/sac_llm_persona.pt"),
    metrics_dir: Path = Path("artifacts/m2_training"),
    plot_path: Path = Path("artifacts/sac_llm_persona_curve.png"),
    seed: int = 42,
    device: Optional[str] = None,
    fallback_to_mock: bool = False,
    feedback_provider: Optional[BasePersonaFeedbackProvider] = None,
) -> Dict[str, Any]:
    """Executes the full Milestone 2 vectorized online SAC training loop."""
    t_start = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    if device is None:
        torch_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_device = torch.device(device)

    vec_env = VectorizedPersonaEnv(
        item_embeddings=item_embeddings,
        archetypes=archetypes,
        item_metadata=item_metadata,
        item_ids=item_ids,
        num_envs=num_envs,
        backend=backend,
        vllm_url=vllm_url,
        vllm_model=vllm_model,
        max_steps=max_ep_steps,
        fallback_to_mock=fallback_to_mock,
        pin_archetypes=True,
        seed=seed,
        feedback_provider=feedback_provider,
    )
    k_envs = vec_env.num_envs
    logger.info(
        f"Initialized VectorizedPersonaEnv: num_envs={k_envs}, backend={backend}, "
        f"max_ep_steps={max_ep_steps}, device={torch_device}"
    )

    vllm_health: Optional[Dict[str, Any]] = None
    if backend == "vllm" and hasattr(vec_env.provider, "verify_live_health"):
        try:
            vllm_health = vec_env.provider.verify_live_health()
        except Exception as exc:
            if not fallback_to_mock:
                raise
            logger.warning(f"Live vLLM pre-flight health check failed ({exc}); continuing with fallback_to_mock=True.")

    agent = SACAgent(
        obs_dim=202,
        action_dim=32,
        hidden_dim=hidden_dim,
        lr=lr,
        gamma=0.99,
        tau=0.005,
        target_entropy=-32.0,
        buffer_capacity=100_000,
        device=torch_device,
    )

    loaded_warmstart = False
    if not cold_start and warmstart_checkpoint is not None and Path(warmstart_checkpoint).exists():
        agent.load(warmstart_checkpoint)
        loaded_warmstart = True
        logger.info(f"Warm-started SACAgent from checkpoint: {warmstart_checkpoint}")
    else:
        logger.info("Initialized fresh SACAgent weights (cold start).")

    episode_logs: List[Dict[str, Any]] = []
    update_logs: List[Dict[str, Any]] = []

    obs_batch, _ = vec_env.reset(seed=seed)
    total_transitions = 0
    next_checkpoint = checkpoint_freq if checkpoint_freq > 0 else total_steps + 1
    log_interval = max(k_envs, (total_steps // 20 // k_envs) * k_envs)
    if log_interval <= 0:
        log_interval = k_envs

    step_iter = 0
    t_loop = time.time()

    while total_transitions < total_steps:
        step_iter += 1
        if total_transitions < warmup_steps:
            actions = rng.uniform(-1.0, 1.0, size=(k_envs, 32)).astype(np.float32)
        else:
            actions = agent.sample_action(obs_batch, evaluate=False, return_log_prob=False)

        next_obs_batch, rewards, terminateds, truncateds, infos = vec_env.step(actions)

        # Preserve true terminal observations for replay buffer bootstrapping
        buffer_next_obs = np.empty_like(next_obs_batch)
        for k in range(k_envs):
            done = bool(terminateds[k] or truncateds[k])
            if done and "final_observation" in infos[k]:
                buffer_next_obs[k] = infos[k]["final_observation"]
            else:
                buffer_next_obs[k] = next_obs_batch[k]

            if "episode" in infos[k]:
                ep_info = infos[k]["episode"]
                episode_logs.append(
                    {
                        "episode_idx": len(episode_logs) + 1,
                        "total_steps": total_transitions + k_envs,
                        "archetype_id": ep_info.get("archetype_id"),
                        "return": round(float(ep_info["r"]), 5),
                        "length": int(ep_info["l"]),
                        "mean_rating": round(float(ep_info["mean_rating"]), 5),
                        "terminated_by_churn": bool(ep_info["terminated_by_churn"]),
                    }
                )

        agent.replay_buffer.add_batch(
            obs=obs_batch,
            actions=actions,
            rewards=rewards,
            next_obs=buffer_next_obs,
            dones=terminateds,
        )
        obs_batch = next_obs_batch
        total_transitions += k_envs

        # Perform batched SAC gradient updates after warmup
        if total_transitions >= warmup_steps and len(agent.replay_buffer) >= batch_size:
            batch_losses: List[Dict[str, float]] = []
            for _ in range(gradient_steps):
                res = agent.update(batch_size=batch_size)
                if res:
                    batch_losses.append(res)

            if batch_losses:
                recent_eps = episode_logs[-k_envs:] if episode_logs else []
                mean_ret = float(np.mean([e["return"] for e in recent_eps])) if recent_eps else 0.0
                mean_len = float(np.mean([e["length"] for e in recent_eps])) if recent_eps else 0.0
                mean_rat = float(np.mean([e["mean_rating"] for e in recent_eps])) if recent_eps else 0.0

                update_logs.append(
                    {
                        "total_steps": total_transitions,
                        "critic_loss": float(np.mean([x["critic_loss"] for x in batch_losses])),
                        "actor_loss": float(np.mean([x["actor_loss"] for x in batch_losses])),
                        "alpha_loss": float(np.mean([x["alpha_loss"] for x in batch_losses])),
                        "alpha": float(batch_losses[-1]["alpha"]),
                        "policy_entropy": float(np.mean([x["policy_entropy"] for x in batch_losses])),
                        "mean_episode_return": mean_ret,
                        "mean_episode_length": mean_len,
                        "mean_rating": mean_rat,
                    }
                )

        # Periodic checkpointing
        if total_transitions >= next_checkpoint and total_transitions < total_steps:
            ckpt_dir = metrics_dir / "checkpoints"
            ckpt_path = ckpt_dir / f"sac_llm_step_{total_transitions}.pt"
            agent.save(ckpt_path)
            logger.info(f"Saved intermediate checkpoint at {total_transitions} steps -> {ckpt_path}")
            next_checkpoint += checkpoint_freq

        # Periodic diagnostic logging
        if total_transitions % log_interval == 0 or total_transitions >= total_steps:
            elapsed = max(1e-5, time.time() - t_loop)
            sps = total_transitions / elapsed
            last_u = update_logs[-1] if update_logs else {}
            recent_eps = episode_logs[-k_envs:] if episode_logs else []
            mean_ret = float(np.mean([e["return"] for e in recent_eps])) if recent_eps else 0.0
            mean_len = float(np.mean([e["length"] for e in recent_eps])) if recent_eps else 0.0

            logger.info(
                f"Steps {total_transitions:6d}/{total_steps} | "
                f"Eps: {len(episode_logs):4d} | "
                f"Ret: {mean_ret:6.3f} | "
                f"Len: {mean_len:4.1f} | "
                f"Q_loss: {last_u.get('critic_loss', 0.0):6.3f} | "
                f"Pi_loss: {last_u.get('actor_loss', 0.0):6.3f} | "
                f"H(pi): {last_u.get('policy_entropy', 0.0):6.2f} | "
                f"Alpha: {last_u.get('alpha', agent.alpha):5.3f} | "
                f"Speed: {sps:6.1f} steps/s"
            )

    # Save final checkpoint, metrics, and training curves
    agent.save(save_path)
    logger.info(f"Saved final Milestone 2 SAC checkpoint to {save_path}")

    metrics_dir.mkdir(parents=True, exist_ok=True)
    _save_csv(update_logs, metrics_dir / "train_metrics.csv")
    _save_csv(episode_logs, metrics_dir / "episodes.csv")

    summary: Dict[str, Any] = {
        "backend": backend,
        "warmstarted": loaded_warmstart,
        "total_transitions": int(total_transitions),
        "total_episodes": int(len(episode_logs)),
        "num_envs": int(k_envs),
        "duration_sec": round(time.time() - t_start, 3),
        "final_mean_return": float(np.mean([e["return"] for e in episode_logs[-k_envs:]])) if episode_logs else 0.0,
        "final_mean_length": float(np.mean([e["length"] for e in episode_logs[-k_envs:]])) if episode_logs else 0.0,
        "final_mean_rating": float(np.mean([e["mean_rating"] for e in episode_logs[-k_envs:]])) if episode_logs else 0.0,
        "final_alpha": float(agent.alpha),
        "final_policy_entropy": float(update_logs[-1]["policy_entropy"]) if update_logs else 0.0,
        "vllm_health_probe": vllm_health,
        "vllm_diagnostics": (
            vec_env.provider.get_diagnostics() if hasattr(vec_env.provider, "get_diagnostics") else None
        ),
        "update_logs": update_logs,
        "episode_count_by_churn": int(sum(1 for e in episode_logs if e["terminated_by_churn"])),
    }

    summary_path = metrics_dir / "train_metrics.json"
    tmp_json = summary_path.with_suffix(".json.tmp")
    with open(tmp_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    tmp_json.replace(summary_path)
    logger.info(f"Saved Milestone 2 training summary to {summary_path}")

    title_suffix = f" ({'vLLM Live' if backend == 'vllm' else 'Mock CPU'}, {'Warm-Start' if loaded_warmstart else 'Cold-Start'})"
    plot_m2_training_curves(
        episode_logs=episode_logs,
        update_logs=update_logs,
        output_path=plot_path,
        title_suffix=title_suffix,
    )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Milestone 2: Train SAC Agent Online Against In Silico LLM Personas."
    )
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--backend", type=str, choices=["mock", "vllm"], default="mock")
    parser.add_argument("--vllm-url", type=str, default=None)
    parser.add_argument("--vllm-model", type=str, default=None)
    parser.add_argument("--steps", type=int, default=50000)
    parser.add_argument("--warmup-steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gradient-steps", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--max-ep-steps", type=int, default=20)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--warmstart-checkpoint", type=str, default="artifacts/sac_recsim_baseline.pt")
    parser.add_argument("--cold-start", action="store_true")
    parser.add_argument("--checkpoint-freq", type=int, default=10000)
    parser.add_argument("--save-path", type=str, default="artifacts/sac_llm_persona.pt")
    parser.add_argument("--metrics-dir", type=str, default="artifacts/m2_training")
    parser.add_argument("--plot-path", type=str, default="artifacts/sac_llm_persona_curve.png")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--fallback-to-mock", action="store_true")

    args = parser.parse_args()
    artifacts_dir = Path(args.artifacts_dir)

    item_embeddings, item_metadata, archetypes, item_ids = load_training_artifacts(artifacts_dir)
    resolved_url = resolve_vllm_url(artifacts_dir, args.vllm_url) if args.backend == "vllm" else None

    run_training(
        item_embeddings=item_embeddings,
        item_metadata=item_metadata,
        archetypes=archetypes,
        item_ids=item_ids,
        backend=args.backend,
        vllm_url=resolved_url,
        vllm_model=args.vllm_model,
        total_steps=args.steps,
        warmup_steps=args.warmup_steps,
        batch_size=args.batch_size,
        gradient_steps=args.gradient_steps,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        max_ep_steps=args.max_ep_steps,
        num_envs=args.num_envs,
        warmstart_checkpoint=Path(args.warmstart_checkpoint) if args.warmstart_checkpoint else None,
        cold_start=args.cold_start,
        checkpoint_freq=args.checkpoint_freq,
        save_path=Path(args.save_path),
        metrics_dir=Path(args.metrics_dir),
        plot_path=Path(args.plot_path),
        seed=args.seed,
        device=args.device,
        fallback_to_mock=args.fallback_to_mock,
    )


if __name__ == "__main__":
    main()
