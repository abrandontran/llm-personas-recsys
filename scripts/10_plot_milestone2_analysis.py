#!/usr/bin/env python3
"""Script 10: Analyze Milestone 2 Training Logs and Render Diagnostic Figure 2.

Reads:
  - artifacts/m2_training/episodes.csv
  - artifacts/m2_training/train_metrics.json
  - artifacts/user_archetypes_k32.json

Outputs:
  - Milestone 2/figures/milestone2_fig2_archetype_analysis.png
  - artifacts/m2_training/analysis_summary.json
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_and_plot(
    episodes_csv: Path,
    metrics_json: Path,
    archetypes_json: Path,
    fig_out: Path,
    summary_out: Path,
) -> Dict[str, Any]:
    df = pd.read_csv(episodes_csv)
    with open(metrics_json, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    with open(archetypes_json, "r", encoding="utf-8") as f:
        archetypes = json.load(f)

    tau_map = {int(a["archetype_id"]): float(a["tau_quit"]) for a in archetypes}
    df["tau_quit"] = df["archetype_id"].map(tau_map)

    # 1. Per-archetype breakdown
    arch_grp = (
        df.groupby("archetype_id")
        .agg(
            n_episodes=("return", "count"),
            mean_return=("return", "mean"),
            std_return=("return", "std"),
            mean_length=("length", "mean"),
            mean_rating=("mean_rating", "mean"),
            churn_rate=("terminated_by_churn", "mean"),
            tau_quit=("tau_quit", "first"),
        )
        .reset_index()
        .sort_values("tau_quit")
    )
    arch_grp["se_return"] = arch_grp["std_return"] / np.sqrt(arch_grp["n_episodes"])

    # Correlation between tau_quit and mean_return / mean_length
    corr_tau_ret = float(np.corrcoef(arch_grp["tau_quit"], arch_grp["mean_return"])[0, 1])
    corr_tau_len = float(np.corrcoef(arch_grp["tau_quit"], arch_grp["mean_length"])[0, 1])

    # 2. Quartile progression (Q1..Q4)
    n = len(df)
    bounds = [0, n // 4, n // 2, (3 * n) // 4, n]
    quartiles: List[Dict[str, Any]] = []
    for idx in range(4):
        sub = df.iloc[bounds[idx] : bounds[idx + 1]]
        m_ret = float(sub["return"].mean())
        se_ret = float(sub["return"].std(ddof=1) / np.sqrt(len(sub)))
        m_len = float(sub["length"].mean())
        se_len = float(sub["length"].std(ddof=1) / np.sqrt(len(sub)))
        m_rat = float(sub["mean_rating"].mean())
        c_rate = float(sub["terminated_by_churn"].mean())
        trunc_rate = float((sub["length"] == 20).mean())
        quartiles.append(
            {
                "quartile": f"Q{idx + 1}",
                "step_range": f"{int(sub['total_steps'].min())}--{int(sub['total_steps'].max())}",
                "n_episodes": int(len(sub)),
                "mean_return": m_ret,
                "ci95_return": 1.96 * se_ret,
                "mean_length": m_len,
                "ci95_length": 1.96 * se_len,
                "mean_rating": m_rat,
                "churn_rate": c_rate,
                "trunc_rate": trunc_rate,
            }
        )

    # 3. Update log key milestones
    u_logs = metrics.get("update_logs", [])
    peak_alpha_entry = max(u_logs, key=lambda x: x["alpha"]) if u_logs else {}
    peak_ent_entry = max(u_logs, key=lambda x: x["policy_entropy"]) if u_logs else {}
    min_ent_entry = min(u_logs, key=lambda x: x["policy_entropy"]) if u_logs else {}

    summary: Dict[str, Any] = {
        "total_transitions": int(metrics["total_transitions"]),
        "total_episodes": int(len(df)),
        "duration_sec": float(metrics["duration_sec"]),
        "throughput_sps": float(metrics["total_transitions"] / metrics["duration_sec"]),
        "overall_mean_return": float(df["return"].mean()),
        "overall_ci95_return": float(1.96 * df["return"].std(ddof=1) / np.sqrt(len(df))),
        "overall_mean_length": float(df["length"].mean()),
        "overall_ci95_length": float(1.96 * df["length"].std(ddof=1) / np.sqrt(len(df))),
        "overall_mean_rating": float(df["mean_rating"].mean()),
        "overall_churn_rate": float(df["terminated_by_churn"].mean()),
        "overall_trunc_rate": float((df["length"] == 20).mean()),
        "corr_tau_quit_vs_return": corr_tau_ret,
        "corr_tau_quit_vs_length": corr_tau_len,
        "peak_alpha": peak_alpha_entry,
        "peak_entropy": peak_ent_entry,
        "min_entropy": min_ent_entry,
        "first_update": u_logs[0] if u_logs else {},
        "last_update": u_logs[-1] if u_logs else {},
        "quartiles": quartiles,
        "top3_archetypes": arch_grp.sort_values("mean_return", ascending=False).head(3).to_dict("records"),
        "bottom3_archetypes": arch_grp.sort_values("mean_return", ascending=True).head(3).to_dict("records"),
    }

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    # 4. Render 2-Panel Publication Figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))

    # Left panel: Per-Archetype Mean Return vs. tau_quit
    sc = ax1.scatter(
        arch_grp["tau_quit"],
        arch_grp["mean_return"],
        s=arch_grp["mean_length"] * 22.0,
        c=arch_grp["churn_rate"] * 100.0,
        cmap="coolwarm",
        alpha=0.88,
        edgecolors="black",
        linewidth=0.7,
    )
    cbar = plt.colorbar(sc, ax=ax1)
    cbar.set_label("Endogenous Churn Rate (%)", fontsize=10)

    # Linear trendline
    z = np.polyfit(arch_grp["tau_quit"], arch_grp["mean_return"], 1)
    x_line = np.linspace(arch_grp["tau_quit"].min(), arch_grp["tau_quit"].max(), 50)
    ax1.plot(
        x_line,
        np.polyval(z, x_line),
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label=f"OLS Trend ($r = {corr_tau_ret:.2f}$)",
    )
    ax1.axhline(0.0, color="gray", linestyle=":", linewidth=1.0)
    ax1.set_title("Archetype Return vs. Quit Threshold (32 Personas)", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"Empirical Quit Threshold $\tau_{\mathrm{quit}}(u)$", fontsize=11)
    ax1.set_ylabel("Mean Episode Return", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(loc="upper right", fontsize=9.5)

    # Right panel: Q1-Q4 Quartile Mean Return (95% CI) & Session Length
    q_labels = [q["quartile"] for q in quartiles]
    q_rets = [q["mean_return"] for q in quartiles]
    q_ret_errs = [q["ci95_return"] for q in quartiles]
    q_lens = [q["mean_length"] for q in quartiles]
    q_len_errs = [q["ci95_length"] for q in quartiles]

    x_pos = np.arange(len(q_labels))
    width = 0.36

    bars1 = ax2.bar(
        x_pos - width / 2,
        q_rets,
        width,
        yerr=q_ret_errs,
        capsize=4,
        color="#2b5c8f",
        alpha=0.9,
        label="Mean Return (95% CI)",
    )
    ax2.set_ylabel("Mean Episode Return", color="#2b5c8f", fontsize=11)
    ax2.tick_params(axis="y", labelcolor="#2b5c8f")
    top_ret = max(r + e for r, e in zip(q_rets, q_ret_errs))
    ax2.set_ylim(0.0, max(0.85, top_ret * 1.25))
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels([f"{q['quartile']}\n({q['n_episodes']} eps)" for q in quartiles], fontsize=10)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    ax2_twin = ax2.twinx()
    bars2 = ax2_twin.bar(
        x_pos + width / 2,
        q_lens,
        width,
        yerr=q_len_errs,
        capsize=4,
        color="#c0504d",
        alpha=0.85,
        label="Mean Session Length (95% CI)",
    )
    ax2_twin.set_ylabel("Mean Session Length (Steps)", color="#c0504d", fontsize=11)
    ax2_twin.tick_params(axis="y", labelcolor="#c0504d")
    top_len = max(l + e for l, e in zip(q_lens, q_len_errs))
    ax2_twin.set_ylim(0.0, max(4.5, top_len * 1.25))

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=9)
    ax2.set_title("Training Quartile Progression (64k Live Steps)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    fig_out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_out, dpi=180)
    plt.close(fig)

    return summary


if __name__ == "__main__":
    summary = compute_and_plot(
        episodes_csv=Path("artifacts/m2_training/episodes.csv"),
        metrics_json=Path("artifacts/m2_training/train_metrics.json"),
        archetypes_json=Path("artifacts/user_archetypes_k32.json"),
        fig_out=Path("Milestone 2/figures/milestone2_fig2_archetype_analysis.png"),
        summary_out=Path("artifacts/m2_training/analysis_summary.json"),
    )
    print(json.dumps(summary, indent=2))
