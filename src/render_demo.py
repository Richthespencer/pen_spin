"""Render clean RL-only training curves, 2x2 RL evolution video, and HD demo video + keyframes."""

import json
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from eval_60s import ACTION_REPEAT, CONTROL_HZ, FINGERTIP_BODIES, build_obs, load_policy, pen_axis, reset_drop  # noqa: E402
from train_ppo_gsde import CPGgSDEActorCritic, PenSpinEnvV4  # noqa: E402


def plot_fasttd3_curves(log_path: Path, out_png: Path):
    data = json.loads(log_path.read_text())
    ticks_m = np.array([r["ticks_50hz"] for r in data]) / 1e6
    ret = np.array([r["train_ret"] for r in data], dtype=float)
    tr_turns = np.array([r["train_turns"] for r in data], dtype=float)
    tr_max = np.array([r["train_turns_max"] for r in data], dtype=float)
    tr_surv = np.array([r["train_surv"] for r in data], dtype=float)
    q_mean = np.array([r["q_mean"] for r in data], dtype=float)
    q_loss = np.array([r["q_loss"] for r in data], dtype=float)

    ev_pts = [r for r in data if "eval_official" in r]
    ev_m = np.array([r["ticks_50hz"] for r in ev_pts]) / 1e6
    in_turns = np.array([r["eval_inhand"]["turns_mean"] for r in ev_pts])
    off_turns = np.array([r["eval_official"]["turns_mean"] for r in ev_pts])
    off_max = np.array([r["eval_official"]["turns_max"] for r in ev_pts])
    in_surv = np.array([r["eval_inhand"]["surv_mean"] for r in ev_pts])
    off_surv = np.array([r["eval_official"]["surv_mean"] for r in ev_pts])
    off_full = np.array([r["eval_official"]["full_rate"] * 100.0 for r in ev_pts])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.6), dpi=160)
    fig.patch.set_facecolor("#0f141c")
    fig.suptitle(
        f"FastTD3 HWM v2 (GPU MuJoCo Warp, 1,024 Envs) on Unitree Dex5-S Pen Spinning ({ticks_m[-1]:.1f}M 50Hz Ticks)",
        fontsize=14.2,
        fontweight="bold",
        color="#eef2f7",
        y=0.97,
    )

    def style_ax(ax, title, ylabel, xlabel="Simulated 50 Hz Control Ticks (Millions)"):
        ax.set_facecolor("#151c26")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#e6edf5", pad=8)
        ax.set_xlabel(xlabel, fontsize=9.5, color="#b6c2d1")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#b6c2d1")
        ax.grid(True, color="#263140", linewidth=0.7, alpha=0.8)
        ax.tick_params(colors="#9fb0c3", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#2e3b4e")

    ax = axes[0, 0]
    style_ax(ax, "1. HWM Training Episode Return", "Episode Return")
    ax.plot(ticks_m, ret, color="#72efdd", linewidth=2.3, label="FastTD3 HWM v2 Return")
    ax.legend(fontsize=8, frameon=False, loc="upper left")

    ax = axes[0, 1]
    style_ax(ax, "2. Effective Turns (10s CPU Ground Truth)", "Effective Turns (10s)")
    ax.plot(ev_m, in_turns, color="#ff9f1c", marker="s", markersize=4, linewidth=2.0, label="In-Hand Eval mean")
    ax.plot(ev_m, off_turns, color="#72efdd", marker="o", markersize=4.5, linewidth=2.4, label="Drop-Catch Eval mean")
    ax.plot(ev_m, off_max, color="#c77dff", linestyle="--", linewidth=1.6, label="Drop-Catch Eval max")
    ax.axhline(1.67, color="#6ede8a", linestyle="--", linewidth=1.2, alpha=0.85, label="Pass pace (10 turns / 60s)")
    ax.axhline(0.30, color="#ff6b6b", linestyle=":", linewidth=1.5, label="CPU PPO v4 baseline (0.30)")
    ax.legend(fontsize=7.4, frameon=False, loc="upper left")

    ax = axes[0, 2]
    style_ax(ax, "3. Training Rollout Turns (1,024 GPU Envs)", "Effective Turns (10s)")
    ax.plot(ticks_m, tr_turns, color="#4ea8de", linewidth=2.2, label="Train mean turns")
    ax.plot(ticks_m, tr_max, color="#ff758f", alpha=0.8, linewidth=1.6, label="Train max turns")
    ax.axhline(1.67, color="#6ede8a", linestyle="--", linewidth=1.2, alpha=0.85, label="Pass pace (1.67 / 10s)")
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")

    ax = axes[1, 0]
    style_ax(ax, "4. Survival Time (max 10s)", "Seconds")
    ax.plot(ticks_m, tr_surv, color="#4ea8de", alpha=0.55, linewidth=1.4, label="Train mean")
    ax.plot(ev_m, in_surv, color="#ff9f1c", marker="s", markersize=3.5, linewidth=1.9, label="In-Hand Eval")
    ax.plot(ev_m, off_surv, color="#72efdd", marker="o", markersize=4.5, linewidth=2.2, label="Drop-Catch Eval")
    ax.set_ylim(0, 10.6)
    ax.legend(fontsize=7.8, frameon=False, loc="lower right")

    ax = axes[1, 1]
    style_ax(ax, "5. 10s No-Drop Rate (16 Fixed Drops)", "Full 10s Survival (%)")
    ax.fill_between(ev_m, 0, off_full, color="#6ede8a", alpha=0.18)
    ax.plot(ev_m, off_full, color="#6ede8a", marker="o", markersize=4.5, linewidth=2.2, label="FastTD3 HWM v2 (%)")
    ax.axhline(25.0, color="#ff6b6b", linestyle=":", linewidth=1.4, label="CPU PPO v4 baseline (25%)")
    ax.set_ylim(0, 106)
    ax.legend(fontsize=8, frameon=False, loc="lower right")

    ax = axes[1, 2]
    style_ax(ax, "6. Calibrated C51 Critic Q & Loss", "Mean Q-Value")
    ax.plot(ticks_m, q_mean, color="#4cc9f0", linewidth=2.1, label="Mean Q (left)")
    ax2 = ax.twinx()
    ax2.plot(ticks_m, q_loss, color="#f8961e", linewidth=1.6, alpha=0.85, label="C51 KL Loss (right)")
    ax2.set_ylabel("C51 Loss", fontsize=9.5, color="#f8961e")
    ax2.tick_params(colors="#f8961e", labelsize=8.5)
    ax2.spines["right"].set_color("#2e3b4e")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.8, frameon=False, loc="center right")

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_png}")


def plot_ppo_curves(log_path: Path, out_png: Path):
    data = json.loads(log_path.read_text())
    ticks_k = np.array([r["steps"] for r in data]) / 1000.0

    def smooth(y, w=7):
        y = np.asarray(y, dtype=float)
        return np.array([np.nanmean(y[max(0, i - w + 1) : i + 1]) for i in range(len(y))])

    ret = np.array([r["ep_return_mean"] for r in data], dtype=float)
    surv = np.array([r["survived_s_mean"] for r in data], dtype=float)
    turns = np.array([r["turns_mean"] for r in data], dtype=float)
    ent = np.array([r["entropy"] for r in data], dtype=float)
    kl = np.array([r["approx_kl"] for r in data], dtype=float)
    ev = [r for r in data if "eval_turns_mean" in r]
    ev_k = np.array([r["steps"] for r in ev]) / 1000.0
    ev_turns = np.array([r["eval_turns_mean"] for r in ev])
    ev_surv = np.array([r["eval_surv_mean"] for r in ev])
    ev_full = np.array([r["eval_full_rate"] * 100.0 for r in ev])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2), dpi=160)
    fig.patch.set_facecolor("#0f141c")
    fig.suptitle(
        f"Baseline: CPU gSDE + CPG PPO v4 on Unitree Dex5-S ({ticks_k[-1]:.0f}k 50Hz Ticks)",
        fontsize=14.2,
        fontweight="bold",
        color="#eef2f7",
        y=0.97,
    )

    def style_ax(ax, title, ylabel):
        ax.set_facecolor("#151c26")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#e6edf5", pad=8)
        ax.set_xlabel("Control Ticks (k, 50 Hz)", fontsize=9.5, color="#b6c2d1")
        ax.set_ylabel(ylabel, fontsize=9.5, color="#b6c2d1")
        ax.grid(True, color="#263140", linewidth=0.7, alpha=0.8)
        ax.tick_params(colors="#9fb0c3", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#2e3b4e")

    style_ax(axes[0, 0], "1. Pure-Spin Episode Return", "Return")
    axes[0, 0].plot(ticks_k, ret, color="#4ea8de", alpha=0.35, linewidth=0.9)
    axes[0, 0].plot(ticks_k, smooth(ret), color="#72efdd", linewidth=2.2)

    style_ax(axes[0, 1], "2. Survival Time (max 10s)", "Seconds")
    axes[0, 1].plot(ticks_k, smooth(surv), color="#f9c74f", linewidth=1.6, label="Train stochastic")
    axes[0, 1].plot(ev_k, ev_surv, color="#72efdd", marker="o", markersize=4, linewidth=2.2, label="Eval det.")
    axes[0, 1].set_ylim(0, 10.6)
    axes[0, 1].legend(fontsize=8, frameon=False)

    style_ax(axes[0, 2], "3. Effective Turns (10s)", "Turns")
    axes[0, 2].plot(ticks_k, smooth(turns), color="#ff9f1c", linewidth=1.6, label="Train mean")
    axes[0, 2].plot(ev_k, ev_turns, color="#72efdd", marker="o", markersize=4, linewidth=2.2, label="Eval mean")
    axes[0, 2].legend(fontsize=8, frameon=False)

    style_ax(axes[1, 0], "4. 10s No-Drop Rate (%)", "Survival (%)")
    axes[1, 0].fill_between(ev_k, 0, ev_full, color="#6ede8a", alpha=0.18)
    axes[1, 0].plot(ev_k, ev_full, color="#6ede8a", marker="o", markersize=4, linewidth=2.2)
    axes[1, 0].set_ylim(0, 105)

    style_ax(axes[1, 1], "5. Policy Entropy (gSDE)", "Nats")
    axes[1, 1].plot(ticks_k, ent, color="#4cc9f0", linewidth=2.2)

    style_ax(axes[1, 2], "6. Approx KL Divergence", "Approx KL")
    axes[1, 2].plot(ticks_k, smooth(kl, 5), color="#f72585", linewidth=2.0)
    axes[1, 2].axhline(0.025, color="#ffffff", linestyle=":", linewidth=1.0, alpha=0.5)

    plt.tight_layout(rect=[0, 0.01, 1, 0.93])
    plt.savefig(out_png, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved {out_png}")


def rollout_frames(kind: str, label: str, ckpt_path: Path | None, seed: int, seconds: float, width: int, height: int, fps: int):
    with np.load(ROOT / "assets" / "scene.npz") as s:
        m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
        static, dynamic, speed = s["static"].copy(), s["dynamic"].copy(), float(s["speed"])
    diff = static - dynamic
    m.vis.global_.offwidth = max(m.vis.global_.offwidth, width)
    m.vis.global_.offheight = max(m.vis.global_.offheight, height)
    d = mujoco.MjData(m)
    (pen_geom,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = float(m.geom_size[pen_geom, 0]), float(m.geom_size[pen_geom, 1])
    act_low = m.jnt_range[:22, 0].astype(np.float32)
    act_high = m.jnt_range[:22, 1].astype(np.float32)
    q_base = (0.48 * 0.5 * (act_low + act_high)).astype(np.float32)
    cradle = np.array([-0.10, 0.0, 0.130], dtype=np.float32)

    actor = obs_norm = ppo_agent = ppo_mean = ppo_var = ppo_env = None
    if kind == "fasttd3":
        actor, obs_norm = load_policy(ckpt_path)
    elif kind == "ppo":
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ppo_agent = CPGgSDEActorCritic(PenSpinEnvV4.OBS_DIM, PenSpinEnvV4.ACT_DIM)
        ppo_agent.load_state_dict(ckpt["model"])
        ppo_agent.eval()
        ppo_mean, ppo_var = ckpt["obs_norm"]["mean"], ckpt["obs_norm"]["var"]
        ppo_env = PenSpinEnvV4(str(ROOT / "assets" / "scene.npz"), max_macro_steps=200, seed=seed)
        ppo_env.m.vis.global_.offwidth = max(ppo_env.m.vis.global_.offwidth, width)
        ppo_env.m.vis.global_.offheight = max(ppo_env.m.vis.global_.offheight, height)
        ppo_env.reset(seed=seed, official=True)
        m, d = ppo_env.m, ppo_env.d

    if kind != "ppo":
        m.dof_frictionloss[:22] = static
        reset_drop(m, d, seed)

    renderer = mujoco.Renderer(m, height=height, width=width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = [-0.07, 0, 0.19]
    cam.distance = 0.60
    cam.azimuth, cam.elevation = 27.0, -44.0
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 16)
        font_sm = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13)
    except Exception:
        font = font_sm = ImageFont.load_default()

    total_ticks = int(round(seconds * CONTROL_HZ))
    frame_every = max(1, round(CONTROL_HZ / fps))
    frames = []
    q_target = q_base.copy()
    q_start = q_desired = q_base.copy()
    ax0 = pen_axis(d.qpos[25:])
    prev_xy = complex(float(ax0[0]), float(ax0[1]))
    cum = 0.0
    touched = dropped_once = False
    frozen_turns = 0.0
    rng = np.random.default_rng(seed)

    for tick in range(total_ticks):
        t_sec = tick / CONTROL_HZ
        if tick % frame_every == 0:
            renderer.update_scene(d, camera=cam)
            img = Image.fromarray(renderer.render()).convert("RGBA")
            ov = Image.new("RGBA", (width, 54), (15, 18, 24, 185))
            img.paste(ov, (0, 0), ov)
            dr = ImageDraw.Draw(img)
            turns_now = frozen_turns if dropped_once else abs(cum) / (2.0 * np.pi)
            if dropped_once:
                status, col = "DROPPED", (235, 80, 80)
            elif touched:
                status, col = ("SPINNING" if turns_now >= 0.4 else "HOLDING"), (60, 210, 130)
            else:
                status, col = "FALLING", (240, 195, 70)
            dr.text((12, 7), label, fill=(240, 244, 250), font=font)
            dr.text((12, 30), f"t={t_sec:5.2f}s  turns={turns_now:5.2f}  z={float(d.qpos[24])*100:4.1f}cm", fill=(195, 205, 220), font=font_sm)
            dr.text((width - 96, 16), status, fill=col, font=font)
            frames.append(img.convert("RGB"))

        if kind == "random":
            if tick % 2 == 0:
                a = rng.uniform(-0.6, 0.6, size=22).astype(np.float32)
                q_target = 0.30 * q_target + 0.70 * np.clip(q_base + 0.95 * a, act_low, act_high)
            d.ctrl[::2] = q_target
        elif kind == "fasttd3":
            if tick % ACTION_REPEAT == 0:
                obs = build_obs(d, q_target, cradle)
                with torch.no_grad():
                    a = actor(obs_norm(torch.from_numpy(obs).unsqueeze(0))).squeeze(0).numpy()
                q_target = 0.30 * q_target + 0.70 * np.clip(q_base + 0.95 * a, act_low, act_high)
            d.ctrl[::2] = q_target
        elif kind == "ppo":
            k = tick % 6
            if k == 0:
                raw_obs = ppo_env._get_obs()
                nobs = np.empty_like(raw_obs, dtype=np.float32)
                n = ppo_mean.shape[0]
                nobs[:n] = np.clip((raw_obs[:n] - ppo_mean) / np.sqrt(ppo_var + 1e-8), -10.0, 10.0)
                nobs[n:] = raw_obs[n:]
                with torch.no_grad():
                    a = np.clip(ppo_agent.get_mean(torch.from_numpy(nobs).unsqueeze(0)).squeeze(0).numpy(), -1.0, 1.0)
                q_start = ppo_env.q_target.copy()
                q_desired = np.clip(ppo_env.q_base + ppo_env.action_scale * a, ppo_env.act_low, ppo_env.act_high)
            w = (k + 1) / 6.0
            ppo_env.q_target = (1.0 - w) * q_start + w * q_desired
            d.ctrl[::2] = ppo_env.q_target

        for _ in range(4):
            m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
            mujoco.mj_step(m, d)
            c = d.contact
            if len(c.geom) > 0:
                hand = (m.geom_bodyid[c.geom] != 0).all(axis=1)
                if (hand & (c.geom == pen_geom).any(axis=1) & (c.dist <= 0)).any():
                    touched = True
            ax = pen_axis(d.qpos[25:])
            bottom = float(d.qpos[24]) - r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2))) - half * abs(float(ax[2]))
            if not dropped_once and bottom <= 0.0:
                dropped_once = True
                frozen_turns = abs(cum) / (2.0 * np.pi)
            xy = complex(float(ax[0]), float(ax[1]))
            if not dropped_once:
                cum += (np.conj(prev_xy) * xy).imag
            prev_xy = xy
        if kind == "ppo" and tick % 6 == 5:
            ppo_env.macro_step += 1

    renderer.close()
    print(f"Panel '{label}': dropped={dropped_once}, turns={frozen_turns if dropped_once else abs(cum)/(2*np.pi):.2f}")
    return frames


def write_mp4(frames, out_path: Path, fps: int):
    w, h = frames[0].size
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-crf", "19", "-preset", "fast", "-movflags", "+faststart", str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(f.tobytes())
    proc.stdin.close()
    err = proc.stderr.read()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(err.decode())
    print(f"Saved {out_path}")


def main():
    assets = ROOT / "assets"
    ckpts = ROOT / "checkpoints"
    logs = ROOT / "logs"

    # 1. Clean RL-only training curves
    plot_fasttd3_curves(logs / "fasttd3_hwm_v2_log.json", assets / "training_curves.png")
    plot_ppo_curves(logs / "ppo_v4_log.json", assets / "ppo_v4_curves.png")

    # 2. HD 15s demo video + 8-frame keyframe strip on passing seed 845245 (74.12 turns / 60s!)
    demo_frames = rollout_frames(
        "fasttd3", "FastTD3 HWM v2 (100% Pure RL) | seed 845245",
        ckpts / "fasttd3_hwm_v2_best.pt", seed=845245, seconds=15.0, width=720, height=540, fps=25,
    )
    write_mp4(demo_frames, assets / "fasttd3_spin_demo.mp4", fps=25)

    snap_ts = [0.0, 0.36, 0.80, 1.20, 1.60, 2.00, 3.00, 5.00]
    tw, th = 400, 300
    sheet = Image.new("RGB", (4 * tw, 2 * th), (15, 18, 24))
    for idx, st in enumerate(snap_ts):
        fi = min(len(demo_frames) - 1, int(round(st * 25)))
        r_i, c_i = divmod(idx, 4)
        sheet.paste(demo_frames[fi].resize((tw, th), Image.Resampling.LANCZOS), (c_i * tw, r_i * th))
    sheet.save(assets / "fasttd3_spin_keyframes.png")
    print(f"Saved {assets / 'fasttd3_spin_keyframes.png'}")

    # 3. 2x2 RL Algorithm Evolution Video (Random | PPO v4 | FastTD3 Run 1 | FastTD3 HWM v2) on seed 845245
    pw, ph, fps, secs = 512, 384, 25, 12.0
    p0 = rollout_frames("random",  "Stage 0: Untrained Random",         None,                            seed=845245, seconds=secs, width=pw, height=ph, fps=fps)
    p1 = rollout_frames("ppo",     "Stage 1: CPU gSDE+CPG PPO (983k)",  ckpts / "ppo_v4_best.pt",        seed=845245, seconds=secs, width=pw, height=ph, fps=fps)
    p2 = rollout_frames("fasttd3", "Stage 2: FastTD3 Run 1 (12M)",      ckpts / "fasttd3_run1_best.pt",  seed=845245, seconds=secs, width=pw, height=ph, fps=fps)
    p3 = rollout_frames("fasttd3", "Stage 3: FastTD3 HWM v2 (24M)",     ckpts / "fasttd3_hwm_v2_best.pt", seed=845245, seconds=secs, width=pw, height=ph, fps=fps)

    grids = []
    for i in range(min(len(p0), len(p1), len(p2), len(p3))):
        g = Image.new("RGB", (pw * 2, ph * 2), (15, 18, 24))
        g.paste(p0[i], (0, 0))
        g.paste(p1[i], (pw, 0))
        g.paste(p2[i], (0, ph))
        g.paste(p3[i], (pw, ph))
        dr = ImageDraw.Draw(g)
        dr.line([(pw, 0), (pw, ph * 2)], fill=(65, 78, 98), width=2)
        dr.line([(0, ph), (pw * 2, ph)], fill=(65, 78, 98), width=2)
        grids.append(g)
    write_mp4(grids, assets / "fasttd3_evolution.mp4", fps=fps)


if __name__ == "__main__":
    main()
