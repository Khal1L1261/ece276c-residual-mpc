"""Regenerate the paper figures from the archived evaluation records."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
OUT = ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COLORS = ["#474e59", "#aa641a", "#167f89"]


def stats(rows, condition, controller, key="ee_rmse_mm"):
    values = [r[key] for r in rows if r["test"] == condition and r["ctrl"] == controller]
    return np.mean(values), np.std(values)


def save(fig, stem):
    fig.tight_layout(pad=0.85)
    fig.savefig(OUT / (stem + ".pdf"))
    fig.savefig(OUT / (stem + ".png"), dpi=220)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    old = json.loads((RESULTS / "residual/eval_metrics_v2.json").read_text())
    new = json.loads((RESULTS / "episode_split/eval_metrics_episode.json").read_text())
    stages = json.loads((RESULTS / "residual/eval_metrics.json").read_text())
    config = ["nominal", "mass x1.15", "mass x1.3", "mass x1.45", "mass x1.6", "mass x1.8"]
    scales = [1, 1.15, 1.3, 1.45, 1.6, 1.8]
    fig, ax = plt.subplots(figsize=(4.05, 2.25))
    ax.axvspan(0.9, 1.7, color="#dcebe9", alpha=.55, label="Training range")
    for ctrl, label, color, marker in zip(
        ["nominal", "mixed", "mixed-ctx"], ["Nominal MPC", "Mixed", "Mixed + history"],
        COLORS, ["o", "s", "^"],
    ):
        mu, std = np.array([stats(new, t, ctrl) for t in config]).T
        ax.errorbar(scales, mu, yerr=std, label=label, color=color, marker=marker, capsize=2)
    ax.set(xlabel="Mass and inertia multiplier", ylabel="End-effector RMSE (mm)",
           xlim=(.97, 1.84), ylim=(0, 13))
    ax.legend(loc="upper left", fontsize=7.4, ncol=2)
    ax.grid(axis="y", alpha=.23)
    save(fig, "mass_sweep")

    fig, ax = plt.subplots(figsize=(4.05, 2.1))
    for idx, ctrl in enumerate(["nominal", "residual"]):
        scenarios = ["mass x1.0", "mass x1.3"]
        mus, stds = np.array([stats(stages, t, ctrl) for t in scenarios]).T
        bars = ax.bar(np.arange(2) + (idx - .5) * .35, mus, .35, yerr=stds,
                      capsize=2, color=COLORS[idx], label=["Nominal MPC", "Fixed-plant residual"][idx])
        for bar, val, err in zip(bars, mus, stds):
            ax.text(bar.get_x() + bar.get_width()/2, val + err + .12, f"{val:.2f}",
                    ha="center", fontsize=8)
    ax.set(xticks=[0, 1], xticklabels=["Nominal plant", "Mass and inertia ×1.3"],
           ylabel="End-effector RMSE (mm)", ylim=(0, 7))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.23)
    save(fig, "fixed_plant")

    scenarios = ["nominal", "mass x1.3", "mass x1.6", "mass x1.8", "combined unseen", "extreme"]
    fig, ax = plt.subplots(figsize=(4.05, 2.08))
    x = np.arange(len(scenarios))
    for rows, label, color, marker in [(old, "Earlier block split", COLORS[0], "o"),
                                       (new, "Episode split", COLORS[2], "^")]:
        ax.plot(x, [stats(rows, t, "mixed-ctx")[0] for t in scenarios],
                marker=marker, color=color, label=label)
    ax.set(xticks=x, xticklabels=["Nom.", "×1.3", "×1.6", "×1.8", "Held-out\ncomb.", "Extreme"],
           ylabel="End-effector RMSE (mm)", ylim=(1.3, 2.38))
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=.23)
    save(fig, "split_comparison")

    trace_path = RESULTS / "episode_split" / "eval_logs_episode.npy"
    if trace_path.exists():
        from sys import path
        path.insert(0, str(ROOT))
        from rmpc.reference import circle, smooth_start

        logs = np.load(trace_path, allow_pickle=True).item()
        fig, axs = plt.subplots(2, 1, figsize=(4.05, 3.7), sharex=True)
        for ctrl, label, color in zip(
            ["nominal", "mixed", "mixed-ctx"], ["Nominal MPC", "Mixed", "Mixed + history"], COLORS
        ):
            log = logs["mass x1.8", "circle", ctrl]
            t = log["t"]
            error = 1e3 * np.linalg.norm(log["ee"] - circle(smooth_start(t, 1.0)), axis=1)
            axs[0].plot(t, error, label=label, color=color, linewidth=1.1)
            axs[1].plot(t[1:], np.mean(np.abs(np.diff(log["tau"], axis=0)), axis=1),
                        color=color, linewidth=0.9)
        axs[0].set_ylabel("Position error (mm)")
        axs[0].legend(fontsize=7, ncol=3)
        axs[1].set(xlabel="Simulated time (s)", ylabel="Mean joint |Δtorque| (N·m)")
        for ax in axs:
            ax.grid(alpha=.2)
        save(fig, "tracking_trace")


if __name__ == "__main__":
    main()
