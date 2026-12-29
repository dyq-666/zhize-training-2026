#!/usr/bin/env python3
"""Generate report figures from the recorded CSV summaries."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
IMAGES = ROOT / "images"
IMAGES.mkdir(exist_ok=True)


def read_rows(name: str) -> list[dict[str, str]]:
    with (RESULTS / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_validation_curves() -> None:
    rows = read_rows("validation_curves.csv")
    runs: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        bucket = runs.setdefault(
            row["run_key"], {"steps": [], "mean": [], "std": []}
        )
        bucket["steps"].append(float(row["timestep"]) / 1_000_000)
        bucket["mean"].append(float(row["eval_mean"]))
        bucket["std"].append(float(row["eval_std"]))

    styles = {
        "base_1m": ("Base 1M (clean)", "#4C72B0", "-", 4),
        "real_exp1": ("Real exp1: original reward", "#55A868", "-", 1),
        "real_exp2": ("Real exp2: + compliance bonus", "#C44E52", "--", 2),
        "real_exp3": ("Real exp3: bonus + timeout penalty", "#8172B2", "--", 3),
        "real_exp4": ("Real exp4: original reward, 2M steps", "#DD8452", "-", 5),
        "real_exp5": (
            "Real exp5: original + per-step penalty",
            "#64B5CD",
            "--",
            4,
        ),
    }

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), sharey=True)
    panels = [
        (["base_1m"], "Base environment"),
        (["real_exp1", "real_exp4"], "Real environment, original reward"),
        (
            ["real_exp1", "real_exp2", "real_exp3", "real_exp5"],
            "Real environment, reward experiments",
        ),
    ]
    for ax, (keys, title) in zip(axes, panels):
        for key in keys:
            label, color, linestyle, zorder = styles[key]
            if key not in runs:
                continue
            steps = np.asarray(runs[key]["steps"])
            mean = np.asarray(runs[key]["mean"])
            std = np.asarray(runs[key]["std"])
            ax.plot(
                steps,
                mean,
                label=label,
                color=color,
                linestyle=linestyle,
                linewidth=1.8,
                zorder=zorder,
            )
            ax.fill_between(
                steps,
                mean - std,
                mean + std,
                color=color,
                alpha=0.12,
                zorder=zorder - 0.1,
            )
        ax.axhline(200, color="gray", linewidth=1, linestyle=":", label="200-point reference")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Environment steps (millions)")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8, loc="lower right")
    axes[0].set_ylabel("Validation mean return (20 episodes)")
    fig.suptitle(
        "PPO validation curves (shaded bands: +/- 1 standard deviation; "
        "exp2/exp3/exp5 use modified reward scales)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(IMAGES / "validation_rewards.png", dpi=170)
    plt.close(fig)


def plot_real_comparison() -> None:
    rows = read_rows("experiment_summary.csv")
    rows = [row for row in rows if row["kind"] == "real_trained"]
    labels = [row["label"].replace(" | ", "\n") for row in rows]
    x = np.arange(len(rows))

    completion = [float(row["mean_completion_rate"]) * 100 for row in rows]
    final_score = [float(row["mean_final_score"]) for row in rows]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    width = 0.36
    axes[0].bar(
        x - width / 2, completion, width, label="Completion rate (%)", color="#4C72B0"
    )
    axes[0].bar(
        x + width / 2, final_score, width, label="Final score", color="#DD8452"
    )
    axes[0].set_xticks(x, labels, fontsize=9)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Score / percent")
    axes[0].set_title("100-episode Real evaluation: completion and final score")
    axes[0].legend(fontsize=9)
    axes[0].grid(axis="y", alpha=0.25)
    for index in x:
        axes[0].text(
            index - width / 2,
            completion[index] + 1.5,
            f"{completion[index]:.1f}",
            ha="center",
            fontsize=8,
        )
        axes[0].text(
            index + width / 2,
            final_score[index] + 1.5,
            f"{final_score[index]:.1f}",
            ha="center",
            fontsize=8,
        )

    width2 = 0.25
    for offset, field, label, color in [
        (-width2, "mean_fuel_score", "Fuel", "#55A868"),
        (0.0, "mean_precision_score", "Precision", "#C44E52"),
        (width2, "mean_stability_score", "Stability", "#8172B2"),
    ]:
        values = [float(row[field]) for row in rows]
        axes[1].bar(x + offset, values, width2, label=label, color=color)
    axes[1].set_xticks(x, labels, fontsize=9)
    axes[1].set_ylim(0, 100)
    axes[1].set_ylabel("Sub-score (0-100)")
    axes[1].set_title("100-episode Real evaluation: weighted sub-scores")
    axes[1].legend(fontsize=9)
    axes[1].grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(IMAGES / "real_100ep_comparison.png", dpi=170)
    plt.close(fig)


def plot_failure_breakdown() -> None:
    rows = read_rows("failure_breakdown.csv")
    categories = [row["category"] for row in rows]
    x = np.arange(len(categories))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.6, 4.8))
    series = [
        ("exp1_count", "exp1: 1M, original reward", -width, "#55A868"),
        ("exp2_count", "exp2: 1M, + compliance bonus", 0.0, "#C44E52"),
        ("exp4_count", "exp4: 2M, original reward", width, "#DD8452"),
    ]
    arrays = {}
    for field, label, offset, color in series:
        values = np.asarray([float(row[field]) for row in rows])
        arrays[field] = values
        ax.bar(x + offset, values, width, label=label, color=color)
    ax.set_xticks(x, categories, fontsize=9)
    ax.set_ylabel("Number of episodes (out of 100)")
    ax.set_title("Failure-category breakdown of one final model on Real")
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.25)
    for field, _, offset, _ in series:
        values = arrays[field]
        for index in x:
            ax.text(
                index + offset,
                values[index] + 0.8,
                f"{int(values[index])}",
                ha="center",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(IMAGES / "exp2_failure_breakdown.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    plot_validation_curves()
    plot_real_comparison()
    plot_failure_breakdown()
    print("Figures written to:", IMAGES)
