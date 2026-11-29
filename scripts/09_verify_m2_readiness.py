#!/usr/bin/env python3
"""Script 09: Milestone 2 Local Readiness & Pre-Flight Verification.

Verifies:
1. All Milestone 1 prerequisite artifacts are present and valid.
2. Slurm training script (slurm/03_train_llm_sac.sh) contains required directives.
3. Full end-to-end vectorized online SAC loop executes cleanly locally in mock mode
   using real precomputed artifacts and warm-start checkpoint.
4. Prints cluster launch instructions for Milestone 2 execution on Yale Bouchet.
"""

import argparse
import importlib.util
import logging
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("09_verify_m2_readiness")

REQUIRED_M1_ARTIFACTS = [
    "data_splits.pkl",
    "item_metadata.json",
    "item_embeddings_d32.npy",
    "user_archetypes_k32.json",
    "sac_recsim_baseline.pt",
]


def _load_train_module():
    script_path = Path(__file__).resolve().parent / "08_train_llm_persona_sac.py"
    spec = importlib.util.spec_from_file_location("train_m2_mod", script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {script_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_readiness(artifacts_dir: Path, slurm_dir: Path) -> bool:
    """Runs local pre-flight checks and an end-to-end mock smoke test."""
    logger.info("=== Milestone 2 Local Readiness Verification ===")
    all_ok = True

    # 1. Check Milestone 1 artifacts
    for name in REQUIRED_M1_ARTIFACTS:
        p = artifacts_dir / name
        if not p.exists() or p.stat().st_size == 0:
            logger.error(f"[FAIL] Missing or empty prerequisite artifact: {p}")
            all_ok = False
        else:
            logger.info(f"[OK] Found prerequisite artifact: {p} ({p.stat().st_size / 1024:.1f} KB)")

    # 2. Check Slurm script
    slurm_script = slurm_dir / "03_train_llm_sac.sh"
    if not slurm_script.exists():
        logger.error(f"[FAIL] Missing Slurm script: {slurm_script}")
        all_ok = False
    else:
        content = slurm_script.read_text(encoding="utf-8")
        for directive in ["#!/bin/bash", "#SBATCH --job-name", "#SBATCH --partition", "08_train_llm_persona_sac.py"]:
            if directive not in content:
                logger.error(f"[FAIL] Slurm script missing expected content: {directive}")
                all_ok = False
        if all_ok:
            logger.info(f"[OK] Verified Slurm script directives: {slurm_script}")

    if not all_ok:
        return False

    # 3. Run end-to-end local mock smoke check on real Milestone 1 artifacts
    train_mod = _load_train_module()
    item_embeddings, item_metadata, archetypes, item_ids = train_mod.load_training_artifacts(artifacts_dir)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        save_path = tmp / "smoke_sac_llm.pt"
        metrics_dir = tmp / "metrics"
        plot_path = tmp / "smoke_curve.png"

        logger.info("Running 640-step local mock smoke test across 32 archetypes (warm-started)...")
        summary = train_mod.run_training(
            item_embeddings=item_embeddings,
            item_metadata=item_metadata,
            archetypes=archetypes,
            item_ids=item_ids,
            backend="mock",
            total_steps=640,
            warmup_steps=256,
            batch_size=128,
            gradient_steps=4,
            max_ep_steps=10,
            warmstart_checkpoint=artifacts_dir / "sac_recsim_baseline.pt",
            cold_start=False,
            checkpoint_freq=320,
            save_path=save_path,
            metrics_dir=metrics_dir,
            plot_path=plot_path,
            seed=42,
        )

        expected_files = [
            save_path,
            metrics_dir / "train_metrics.csv",
            metrics_dir / "episodes.csv",
            metrics_dir / "train_metrics.json",
            plot_path,
        ]
        for fpath in expected_files:
            if not fpath.exists() or fpath.stat().st_size == 0:
                logger.error(f"[FAIL] Smoke test failed to generate: {fpath}")
                all_ok = False
            else:
                logger.info(f"[OK] Smoke test verified artifact: {fpath.name} ({fpath.stat().st_size} B)")

        if summary["total_transitions"] < 640 or summary["total_episodes"] <= 0:
            logger.error(f"[FAIL] Unexpected smoke summary counts: {summary}")
            all_ok = False
        else:
            logger.info(
                f"[OK] Smoke run summary: {summary['total_transitions']} transitions, "
                f"{summary['total_episodes']} episodes, "
                f"mean_ret={summary['final_mean_return']:.3f}, "
                f"duration={summary['duration_sec']:.2f}s"
            )

    if all_ok:
        print("\n=== Yale Bouchet HPC Launch Instructions (Milestone 2) ===")
        print("1. Launch vLLM server (if not already running):")
        print("     sbatch slurm/01_launch_vllm.sh")
        print("2. Wait for artifacts/vllm_host.txt to appear, then submit M2 training:")
        print("     sbatch slurm/03_train_llm_sac.sh")
        print("==========================================================\n")

    return all_ok


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Milestone 2 Local Readiness.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    parser.add_argument("--slurm-dir", type=str, default="slurm")
    args = parser.parse_args()

    ok = verify_readiness(Path(args.artifacts_dir), Path(args.slurm_dir))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
