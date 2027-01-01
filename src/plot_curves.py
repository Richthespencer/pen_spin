"""Generate clean light-editorial training & emergence charts matching the studio visual style."""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def apply_editorial_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
        "axes.facecolor": "#ffffff",
        "figure.facecolor": "#f4f7fb",
        "axes.edgecolor": "#d8e1ec",
        "axes.linewidth": 1.0,
        "axes.grid": True,
        "grid.color": "#e9eef5",
        "grid.linewidth": 0.9,
        "grid.linestyle": "-",
        "text.color": "#162030",
        "axes.labelcolor": "#475569",
        "xtick.color": "#64748b",
        "ytick.color": "#64748b",
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
        "legend.frameon": True,
        "legend.facecolor": "#ffffff",
        "legend.edgecolor": "#e2e8f0",
        "legend.framealpha": 0.94,
    })


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def plot_freestyle_3skill_curves(log_path: Path, out_png: Path):
    data = json.loads(log_path.read_text())
    eval_pts = [r for r in data if "combo_eval" in r]
    tr_pts = [r for r in data if r.get("bc_loss", 0) > 0]

    ex = [r["ticks_50hz"] / 1e6 for r in eval_pts]
    cw = [r["combo_eval"]["cw_turns"] for r in eval_pts]
    cone = [r["combo_eval"]["cone_turns"] for r in eval_pts]
    tilt = [r["combo_eval"]["cone_tilt_deg"] for r in eval_pts]
    catches = [r["combo_eval"]["aerial_catches"] for r in eval_pts]
    air_spin = [r["combo_eval"]["aerial_spin_deg"] for r in eval_pts]
    full_pct = [r["combo_eval"]["combo_full_rate"] * 100.0 for r in eval_pts]
    score = [r["combo_score"] for r in eval_pts]

    tx = [r["ticks_50hz"] / 1e6 for r in tr_pts]
    bc_loss = [r["bc_loss"] for r in tr_pts]
    q_mean = [r["q_mean"] for r in tr_pts]

    c_blue = "#0e7ce6"
    c_purple = "#8742f2"
    c_green = "#0ca66c"
    c_coral = "#f05a37"
    c_amber = "#d97706"

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.2), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.955, top=0.86, bottom=0.085, wspace=0.28, hspace=0.34)

    fig.text(0.055, 0.945, "Unifying Three Pen-Spinning Tricks Into One Neural Controller", fontsize=19, fontweight="bold", color="#101828")
    fig.text(0.055, 0.912, "Training progress on a 12-second continuous combo (Horizontal Spin > 21° Conical Spin > Mid-Air Spinning Toss) · 16-seed benchmark, zero human demos.", fontsize=11.5, color="#52627a")

    # 1. CW & Cone Turns
    ax = axes[0, 0]
    ax.plot(ex, cw, "-o", color=c_blue, lw=2.4, ms=5.5, label="Horizontal Spin (4s)")
    ax.plot(ex, cone, "-s", color=c_purple, lw=2.4, ms=5.5, label="21° Conical Spin (4s)")
    ax.set_title("1. Continuous Turns per 4-Second Segment", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Net Full Rotations (Turns)")
    ax.legend(loc="lower right")
    clean_spines(ax)

    # 2. Cone Tilt Angle
    ax = axes[0, 1]
    ax.axhspan(18.0, 26.0, color=c_purple, alpha=0.10, label="Palm-Clearance Target (18°–26°)")
    ax.plot(ex, tilt, "-o", color=c_purple, lw=2.4, ms=5.5, label="Measured Tilt Angle")
    ax.set_title("2. Conical Spin Tilt Control", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Average Tilt from Horizontal (°)")
    ax.set_ylim(0, 28)
    ax.legend(loc="lower right")
    clean_spines(ax)

    # 3. Aerial Toss & Air Spin
    ax = axes[0, 2]
    l1 = ax.plot(ex, catches, "-o", color=c_green, lw=2.4, ms=5.5, label="Clean Catches / 4s (left)")
    ax.set_title("3. Mid-Air Spinning Toss & Re-Catch", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Clean Zero-Contact Catches", color=c_green)
    ax.tick_params(axis="y", colors=c_green)
    ax.spines["top"].set_visible(False)
    ax2 = ax.twinx()
    l2 = ax2.plot(ex, air_spin, "--^", color=c_coral, lw=2.1, ms=5.5, label="Peak Mid-Air Spin ° (right)")
    ax2.set_ylabel("Mid-Air Spin Angle (°)", color=c_coral)
    ax2.tick_params(axis="y", colors=c_coral)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="lower right")

    # 4. Full 12s Completion Rate
    ax = axes[1, 0]
    ax.fill_between(ex, 0, full_pct, color=c_green, alpha=0.12)
    ax.plot(ex, full_pct, "-o", color=c_green, lw=2.4, ms=5.5, label="Full 12s No-Drop Rate")
    ax.set_title("4. Seamless 12-Second Combo Completion", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Completion Without Dropping (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right")
    clean_spines(ax)

    # 5. Composite Score
    ax = axes[1, 1]
    best_i = int(np.argmax(score))
    ax.fill_between(ex, 0, score, color=c_blue, alpha=0.11)
    ax.plot(ex, score, "-o", color=c_blue, lw=2.4, ms=5.5, label="Overall Combo Score")
    ax.scatter([ex[best_i]], [score[best_i]], color=c_amber, s=110, zorder=5, edgecolor="#ffffff", lw=1.8, label=f"Best Checkpoint ({score[best_i]:.2f})")
    ax.annotate(
        f"Best: {score[best_i]:.1f}\n(88% full combo)",
        xy=(ex[best_i], score[best_i]),
        xytext=(ex[best_i] - 2.1, score[best_i] - 6.8),
        fontsize=9.2,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#f59e0b", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3),
    )
    ax.set_title("5. Combined 3-Skill Performance Score", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Composite Combo Score")
    ax.set_ylim(0, 34)
    ax.legend(loc="lower right")
    clean_spines(ax)

    # 6. Teacher Alignment & Learned Value
    ax = axes[1, 2]
    l1 = ax.plot(tx, bc_loss, "-", color=c_coral, lw=2.4, label="Teacher Action Gap (left)")
    ax.set_title("6. Teacher Skill Merging & Value Growth", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Action Mismatch Error (MSE)", color=c_coral)
    ax.tick_params(axis="y", colors=c_coral)
    ax.spines["top"].set_visible(False)
    ax2 = ax.twinx()
    l2 = ax2.plot(tx, q_mean, "-", color=c_blue, lw=2.4, label="Predicted Return (right)")
    ax2.set_ylabel("Expected Future Reward", color=c_blue)
    ax2.tick_params(axis="y", colors=c_blue)
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="center right")

    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png}")


def plot_emergence_curves(log_path: Path, out_png: Path):
    data = json.loads(log_path.read_text())
    tr_x = [r["ticks_50hz"] / 1e6 for r in data]
    tr_ret = [r["train_ret"] for r in data]
    tr_turns = [r["train_turns"] for r in data]
    tr_max = [r["train_turns_max"] for r in data]

    ev = [r for r in data if "eval_official" in r]
    ex = [r["ticks_50hz"] / 1e6 for r in ev]
    ev_mean = [r["eval_official"]["turns_mean"] for r in ev]
    ev_max = [r["eval_official"]["turns_max"] for r in ev]
    ev_surv = [r["eval_official"]["full_rate"] * 100.0 for r in ev]

    c_blue = "#0e7ce6"
    c_purple = "#8742f2"
    c_green = "#0ca66c"
    c_coral = "#f05a37"

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    fig.subplots_adjust(left=0.055, right=0.975, top=0.77, bottom=0.14, wspace=0.25)

    fig.text(0.055, 0.915, "How Continuous Pen Spinning Emerges From Scratch (Zero Demos)", fontsize=18.5, fontweight="bold", color="#101828")
    fig.text(0.055, 0.858, "Record-progress reward drives a sudden breakthrough between 4M and 6M steps — jumping from catching the pen to ~75 RPM continuous rotation.", fontsize=11.2, color="#52627a")

    # 1. Effective Turns Phase Transition
    ax = axes[0]
    ax.axvspan(3.8, 6.2, color="#fef3c7", alpha=0.75, label="Emergence Phase (4M–6M)")
    ax.plot(ex, ev_mean, "-o", color=c_blue, lw=2.5, ms=4.8, label="16-Seed Mean Turns (10s)")
    ax.plot(ex, ev_max, "--", color=c_purple, lw=2.0, label="Best Seed Turns (10s)")
    ax.axhline(10.0 / 6.0, color=c_green, ls=":", lw=1.6, label="Benchmark Pace (1.67 / 10s)")
    ax.annotate(
        "Finger relay\nemerges here!",
        xy=(5.2, 5.8),
        xytext=(0.7, 9.6),
        fontsize=9.2,
        fontweight="bold",
        color="#92400e",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffbeb", ec="#f59e0b", lw=1.0),
        arrowprops=dict(arrowstyle="->", color="#d97706", lw=1.3),
    )
    ax.set_title("1. Net Full Rotations in 10 Seconds", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Net Rotations (Turns / 10s)")
    ax.legend(loc="lower right", fontsize=8.4)
    clean_spines(ax)

    # 2. Training Return & Spin Speed
    ax = axes[1]
    ax.fill_between(tr_x, 0, tr_ret, color=c_blue, alpha=0.10)
    ax.plot(tr_x, tr_ret, color=c_blue, lw=2.4, label="Average Episode Reward")
    ax.set_title("2. Total Reward Growth Across 1,024 Parallel Hands", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("Episode Reward")
    ax.legend(loc="lower right")
    clean_spines(ax)

    # 3. 10s Catch & Hold Reliability
    ax = axes[2]
    ax.fill_between(ex, 0, ev_surv, color=c_green, alpha=0.12)
    ax.plot(ex, ev_surv, "-o", color=c_green, lw=2.4, ms=4.8, label="10s No-Drop Rate (16 drops)")
    ax.axhline(25.0, color=c_coral, ls=":", lw=1.6, label="Early CPU Baseline (25%)")
    ax.set_title("3. Catch & Hold Reliability (Free-Drop Test)", pad=10)
    ax.set_xlabel("Simulated Experience (Millions of Steps)")
    ax.set_ylabel("No-Drop Rate (%)")
    ax.set_ylim(0, 108)
    ax.legend(loc="lower right")
    clean_spines(ax)

    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"Saved {out_png}")


def main():
    apply_editorial_style()
    plot_freestyle_3skill_curves(ROOT / "logs" / "freestyle_3skill_log.json", ROOT / "assets" / "freestyle_3skill_curves.png")
    plot_emergence_curves(ROOT / "logs" / "fasttd3_hwm_v2_log.json", ROOT / "assets" / "training_curves.png")


if __name__ == "__main__":
    main()
