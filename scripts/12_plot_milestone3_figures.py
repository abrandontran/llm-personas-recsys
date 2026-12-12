#!/usr/bin/env python3
"""Script 12: Render Publication-Grade Milestone 3 Evaluation Figures.

Consumes:
  - artifacts/m3_evaluation/milestone3_results.json
  - (Optional) artifacts/fidelity_ablation_results.json

Outputs:
  - artifacts/m3_evaluation/milestone3_fig1_transfer_and_kuairec.png
  - artifacts/m3_evaluation/milestone3_fig2_behavioral_and_fidelity.png
"""

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


POLICY_ORDER = ["Random", "RecSim SAC", "Offline CQL", "LLM SAC"]
POLICY_COLORS = {
    "Random": "#8c8c8c",
    "RecSim SAC": "#d95f02",
    "Offline CQL": "#7570b3",
    "LLM SAC": "#1b9e77",
}


def render_milestone3_figures(
    results_json: Path,
    output_dir: Path,
    fidelity_json: Path = Path("artifacts/fidelity_ablation_results.json"),
) -> List[Path]:
    with open(results_json, "r", encoding="utf-8") as f:
        res = json.load(f)

    output_dir.mkdir(parents=True, exist_ok=True)
    generated: List[Path] = []

    present_policies = [p for p in POLICY_ORDER if p in res.get("movielens_ope", {}).get("uniform", {})]
    if not present_policies:
        present_policies = list(res.get("movielens_ope", {}).get("uniform", {}).keys())

    x_idx = np.arange(len(present_policies))

    # ==========================================================================
    # Figure 1: Held-Out MovieLens SNIPS + Synthetic Pipeline Check + Cross-Sim
    # ==========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))

    # Panel A: MovieLens Held-Out SNIPS (Uniform & Empirical Traj. 95% CI + Global SNIPS)
    ax0 = axes[0]
    w = 0.36
    uni_g = [res["movielens_ope"]["uniform"][p]["snips_global"] for p in present_policies]
    uni_t = [res["movielens_ope"]["uniform"][p]["snips_traj_boot"]["mean"] for p in present_policies]
    uni_err = np.array([
        [
            max(0.0, res["movielens_ope"]["uniform"][p]["snips_traj_boot"]["mean"] - res["movielens_ope"]["uniform"][p]["snips_traj_boot"]["ci_low"]),
            max(0.0, res["movielens_ope"]["uniform"][p]["snips_traj_boot"]["ci_high"] - res["movielens_ope"]["uniform"][p]["snips_traj_boot"]["mean"]),
        ]
        for p in present_policies
    ]).T

    emp_g = [res["movielens_ope"]["empirical"][p]["snips_global"] for p in present_policies]
    emp_t = [res["movielens_ope"]["empirical"][p]["snips_traj_boot"]["mean"] for p in present_policies]
    emp_err = np.array([
        [
            max(0.0, res["movielens_ope"]["empirical"][p]["snips_traj_boot"]["mean"] - res["movielens_ope"]["empirical"][p]["snips_traj_boot"]["ci_low"]),
            max(0.0, res["movielens_ope"]["empirical"][p]["snips_traj_boot"]["ci_high"] - res["movielens_ope"]["empirical"][p]["snips_traj_boot"]["mean"]),
        ]
        for p in present_policies
    ]).T

    ax0.bar(x_idx - w / 2, uni_t, width=w, yerr=uni_err, capsize=3.5, color="#4c78a8", alpha=0.92, label="Uniform Prior (Traj. 95% CI)")
    ax0.bar(x_idx + w / 2, emp_t, width=w, yerr=emp_err, capsize=3.5, color="#e68a2e", alpha=0.92, label="Empirical Prior (Traj. 95% CI)")
    ax0.scatter(x_idx - w / 2, uni_g, marker="D", s=45, color="#17324d", zorder=5, label="Global SNIPS")
    ax0.scatter(x_idx + w / 2, emp_g, marker="D", s=45, color="#8a4408", zorder=5)

    ax0.set_ylabel("SNIPS Score (Reward Units)")
    ax0.set_ylim(0.0, 0.86)
    ax0.set_xticks(x_idx)
    ax0.set_xticklabels(present_policies, rotation=15, ha="right")
    ax0.set_title("MovieLens-1M Held-Out SNIPS", fontsize=12, fontweight="bold")
    ax0.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax0.legend(loc="upper left", fontsize=8.0)

    # Panel B: Synthetic Uniform(0.5, 4.5) Pipeline Sanity Check
    ax1 = axes[1]
    kr_policies = [p for p in present_policies if p in res.get("kuairec", {})]
    kr_x = np.arange(len(kr_policies))
    kr_rets = [res["kuairec"][p]["multistep"]["mean_return"] for p in kr_policies]
    kr_errs = np.array([
        [
            max(0.0, res["kuairec"][p]["multistep"]["return_boot"]["mean"] - res["kuairec"][p]["multistep"]["return_boot"]["ci_low"]),
            max(0.0, res["kuairec"][p]["multistep"]["return_boot"]["ci_high"] - res["kuairec"][p]["multistep"]["return_boot"]["mean"]),
        ]
        for p in kr_policies
    ]).T
    kr_hits = [res["kuairec"][p]["multistep"]["hit_rate"] * 100.0 for p in kr_policies]

    bars_ret = ax1.bar(
        kr_x,
        kr_rets,
        width=0.5,
        yerr=kr_errs,
        capsize=4,
        color=[POLICY_COLORS.get(p, "#336699") for p in kr_policies],
        alpha=0.88,
        edgecolor="black",
        linewidth=0.6,
    )
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_xticks(kr_x)
    ax1.set_xticklabels(kr_policies, rotation=15, ha="right")
    ax1.set_title("Synthetic Pipeline Check (Uniform(0.5, 4.5))", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Cumulative Return (H=20)")
    ax1.grid(True, axis="y", linestyle="--", alpha=0.4)
    min_y = min(kr_rets) - max(kr_errs[0]) if len(kr_rets) else -0.3
    max_y = max(kr_rets) + max(kr_errs[1]) if len(kr_rets) else 0.1
    ax1.set_ylim(min(min_y * 1.15, -0.05), max(max_y * 1.15, 0.03))

    for b, hit_pct in zip(bars_ret, kr_hits):
        h = b.get_height()
        label_y = h * 0.45 if abs(h) > 0.06 else (0.015 if h >= 0 else -0.025)
        ax1.text(
            b.get_x() + b.get_width() / 2,
            label_y,
            f"{hit_pct:.1f}% Hit",
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="white" if abs(h) > 0.06 else "black",
        )

    # Panel C: Cross-Simulator Return (M_stat vs M_LLM)
    ax2 = axes[2]
    stat_rets = [res["cross_simulator"]["M_stat"][p]["mean_return"] for p in present_policies]
    llm_rets = [res["cross_simulator"]["M_LLM"][p]["mean_return"] for p in present_policies]
    llm_errs = np.array([
        [
            max(0.0, res["cross_simulator"]["M_LLM"][p]["return_boot"]["mean"] - res["cross_simulator"]["M_LLM"][p]["return_boot"]["ci_low"]),
            max(0.0, res["cross_simulator"]["M_LLM"][p]["return_boot"]["ci_high"] - res["cross_simulator"]["M_LLM"][p]["return_boot"]["mean"]),
        ]
        for p in present_policies
    ]).T
    ax2.bar(x_idx - w / 2, stat_rets, width=w, color="#d95f02", alpha=0.88, label=r"Statistical Sim ($\mathcal{M}_{\mathrm{stat}}$)")
    ax2.bar(x_idx + w / 2, llm_rets, width=w, yerr=llm_errs, capsize=3.5, color="#1b9e77", alpha=0.88, label=r"LLM Persona Sim ($\mathcal{M}_{\mathrm{LLM}}$)")
    ax2.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(present_policies, rotation=15, ha="right")
    ax2.set_title(r"Cross-Simulator Return ($\mathcal{M}_{\mathrm{stat}}$ vs. $\mathcal{M}_{\mathrm{LLM}}$)", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Mean Episode Return")
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="upper left", fontsize=8.5)

    plt.tight_layout()
    fig1_path = output_dir / "milestone3_fig1_transfer_and_kuairec.png"
    plt.savefig(fig1_path, dpi=180)
    plt.close(fig)
    generated.append(fig1_path)

    # ==========================================================================
    # Figure 2: Qualitative Behavioral Synthesis + Fidelity Bootstrap Comparison
    # ==========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Panel A: Behavioral Synthesis inside M_LLM (Genre Entropy vs Repeat Rate)
    ax_b = axes2[0]
    ent_vals = [res["cross_simulator"]["M_LLM"][p]["mean_genre_entropy"] for p in present_policies]
    rep_vals = [res["cross_simulator"]["M_LLM"][p]["repeat_genre_rate"] * 100.0 for p in present_policies]

    ax_b.bar(x_idx - w / 2, ent_vals, width=w, color="#3b7a57", alpha=0.9, label="Genre Shannon Entropy")
    ax_b.set_ylabel("Mean Episode Genre Entropy (nats)", color="#3b7a57")
    ax_b.tick_params(axis="y", labelcolor="#3b7a57")
    ax_b.set_ylim(0.0, max(ent_vals) * 1.28 if max(ent_vals) > 0 else 1.5)
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels(present_policies, rotation=15, ha="right")
    ax_b.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax_b_twin = ax_b.twinx()
    ax_b_twin.bar(x_idx + w / 2, rep_vals, width=w, color="#c0392b", alpha=0.82, label="Consecutive Repeat-Genre (%)")
    ax_b_twin.set_ylabel("Consecutive Genre Repetition (%)", color="#c0392b")
    ax_b_twin.tick_params(axis="y", labelcolor="#c0392b")
    ax_b_twin.set_ylim(0.0, max(rep_vals) * 1.28 if max(rep_vals) > 0 else 35.0)

    l1, lb1 = ax_b.get_legend_handles_labels()
    l2, lb2 = ax_b_twin.get_legend_handles_labels()
    ax_b.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8.5)
    ax_b.set_title(r"Behavioral Diversity & Satiation Avoidance in $\mathcal{M}_{\mathrm{LLM}}$", fontsize=11.5, fontweight="bold")

    # Panel B: Persona Fidelity Comparison (or Transfer Gap if fidelity JSON absent)
    ax_f = axes2[1]
    if fidelity_json.exists():
        with open(fidelity_json, "r", encoding="utf-8") as f:
            fid = json.load(f)
        regs = ["psi_u", "psi_generic", "psi_empty"]
        reg_labels = [r"Full Persona ($\psi_u$)", r"Generic ($\psi_{\mathrm{gen}}$)", r"Uncond. ($\psi_\emptyset$)"]
        rx = np.arange(len(regs))
        rmses = [fid[r]["rmse"] for r in regs]
        ndcgs = [fid[r]["ndcg_at_10"] for r in regs]

        ax_f.bar(rx - w / 2, rmses, width=w, color="#4c72b0", alpha=0.9, label="Rating RMSE (lower better)")
        ax_f.bar(rx + w / 2, ndcgs, width=w, color="#55a868", alpha=0.9, label="NDCG@10 (higher better)")
        ax_f.set_xticks(rx)
        ax_f.set_xticklabels(reg_labels)
        ax_f.set_ylim(0.0, max(rmses + ndcgs) * 1.25 if (rmses or ndcgs) else 1.6)
        ax_f.set_title("3-Way Persona Fidelity Conditioning Benchmark", fontsize=11.5, fontweight="bold")
        ax_f.set_ylabel("Metric Score")
        ax_f.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax_f.legend(loc="upper left", fontsize=9)
    else:
        gaps_ml = [res["transfer_gaps"][p]["gap_llm_to_movielens_dr"] for p in present_policies]
        gaps_st = [res["transfer_gaps"][p]["gap_stat_to_movielens_dr"] for p in present_policies]
        ax_f.bar(x_idx - w / 2, gaps_st, width=w, color="#d95f02", alpha=0.88, label=r"$|V_{\mathrm{DR}} - V_{\mathcal{M}_{\mathrm{stat}}}|$")
        ax_f.bar(x_idx + w / 2, gaps_ml, width=w, color="#1b9e77", alpha=0.88, label=r"$|V_{\mathrm{DR}} - V_{\mathcal{M}_{\mathrm{LLM}}}|$")
        ax_f.set_xticks(x_idx)
        ax_f.set_xticklabels(present_policies, rotation=15, ha="right")
        ax_f.set_title("Policy Transfer Gaps vs. Held-Out MovieLens DR", fontsize=11.5, fontweight="bold")
        ax_f.set_ylabel("Absolute Per-Step Value Gap")
        ax_f.grid(True, axis="y", linestyle="--", alpha=0.4)
        ax_f.legend(loc="best", fontsize=9)

    plt.tight_layout()
    fig2_path = output_dir / "milestone3_fig2_behavioral_and_fidelity.png"
    plt.savefig(fig2_path, dpi=180)
    plt.close(fig2)
    generated.append(fig2_path)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Render Milestone 3 comparative figures.")
    parser.add_argument("--results-json", type=str, default="artifacts/m3_evaluation/milestone3_results.json")
    parser.add_argument("--output-dir", type=str, default="artifacts/m3_evaluation")
    parser.add_argument("--fidelity-json", type=str, default="artifacts/fidelity_ablation_results.json")
    args = parser.parse_args()

    paths = render_milestone3_figures(
        results_json=Path(args.results_json),
        output_dir=Path(args.output_dir),
        fidelity_json=Path(args.fidelity_json),
    )
    for p in paths:
        print(f"Generated figure: {p}")


if __name__ == "__main__":
    main()
