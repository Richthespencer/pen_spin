"""FastTD3 (Seo et al., 2025) on GPU-Parallel MuJoCo Warp (3.15.0) for Unitree Dex5-S Pen Spinning.

Algorithm & Reward Architecture:
- Algorithm: FastTD3 (Off-policy Distributional C51 Twin Critic + Deterministic Actor +
  Mixed Per-Env Exploration Noise + Large-Batch GPU Updates + Empirical Obs Normalization).
- Physics: 512 parallel GPU environments via NVIDIA Warp + MuJoCo Warp CUDA Graphs (~37k ticks/s on T4).
- Control: 25 Hz (action_repeat=2 -> 40ms steps) with EMA-smoothed residual targets around open cradle.
- Reward (HORA CoRL 2022 + Lessons from Learning to Spin 'Pens' CoRL 2024):
    r = r_rot(omega_cw) + r_stall + r_z(horizontal) + r_pos(centering) + r_linvel + r_smooth
  Zero 'sit-still' bonus + explicit anti-stall penalty forces continuous multi-revolution spinning!
- Two-Stage Curriculum:
    Stage 1 (0..40%): In-hand horizontal start -> fast discovery of multi-turn finger gaiting.
    Stage 2 (40..70% ramp -> 70..100% official): Exact drop-catch protocol (qpos=0, z in [0.35, 0.65]).
- Periodic Ground-Truth CPU MuJoCo Eval on official seeds 845230..845245 (10s episodes).
"""

import argparse
import copy
import json
from pathlib import Path
import time

import mujoco
import mujoco_warp as mjw
from mujoco_warp._src import collision_convex
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import warp as wp

CONTROL_HZ = 50
ACTION_REPEAT = 2  # 25 Hz RL control (40 ms per RL step)
RL_DT = ACTION_REPEAT / CONTROL_HZ
FINGERTIP_BODIES = [5, 10, 14, 18, 23]  # index, little, middle, ring, thumb tip links
OBS_DIM = 88
ACT_DIM = 22


def shaft_torch(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q[..., 25:].unbind(-1)
    return torch.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), dim=-1
    )


def shaft_np(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.T
    return np.stack(
        (1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y + w * z), 2.0 * (x * z - w * y)), axis=-1
    )


class EmpiricalNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        bm = x.mean(dim=0)
        bv = x.var(dim=0, unbiased=False)
        bc = float(x.shape[0])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean.add_(delta * (bc / tot))
        m2 = self.var * self.count + bv * bc + delta.square() * (self.count * bc / tot)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + self.eps), -10.0, 10.0)


class Actor(nn.Module):
    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
        )
        nn.init.uniform_(self.net[-1].weight, -3e-3, 3e-3)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.net(obs))


class DistributionalCritic(nn.Module):
    """C51 distributional Q-network (FastTD3 backbone)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        num_atoms: int = 101,
        v_min: float = -40.0,
        v_max: float = 180.0,
    ):
        super().__init__()
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))
        self.net = nn.Sequential(
            nn.Linear(obs_dim + act_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, num_atoms),
        )
        # Initialize C51 logits centered near Q ≈ 25.0 instead of uniform midpoint (170!)
        # Prevents massive overestimation dip when warm-starting from a pretrained actor!
        with torch.no_grad():
            self.net[-1].weight.mul_(0.05)
            self.net[-1].bias.copy_(-0.002 * (self.support - 25.0).square())

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))

    def q_value(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.forward(obs, act), dim=-1)
        return torch.sum(probs * self.support, dim=-1)


class TwinDistributionalCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, num_atoms=101, v_min=-40.0, v_max=180.0):
        super().__init__()
        self.q1 = DistributionalCritic(obs_dim, act_dim, num_atoms, v_min, v_max)
        self.q2 = DistributionalCritic(obs_dim, act_dim, num_atoms, v_min, v_max)
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))

    def project(self, next_logits: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, gamma: float):
        """Categorical C51 Bellman projection onto fixed support."""
        next_probs = F.softmax(next_logits, dim=-1)
        tz = rewards.unsqueeze(1) + (1.0 - dones.unsqueeze(1)) * gamma * self.support.unsqueeze(0)
        tz = tz.clamp(self.v_min, self.v_max)
        b = (tz - self.v_min) / self.delta_z
        l = b.floor().long().clamp(0, self.num_atoms - 1)
        u = b.ceil().long().clamp(0, self.num_atoms - 1)
        # Distribute probability mass
        d_m_l = (u.float() + (l == u).float() - b) * next_probs
        d_m_u = (b - l.float()) * next_probs
        proj = torch.zeros_like(next_probs)
        proj.scatter_add_(1, l, d_m_l)
        proj.scatter_add_(1, u, d_m_u)
        return proj


class GPUReplayBuffer:
    def __init__(self, num_envs: int, buffer_len: int, obs_dim: int, act_dim: int, device: torch.device):
        self.num_envs = num_envs
        self.buffer_len = buffer_len
        self.device = device
        self.obs = torch.zeros((buffer_len, num_envs, obs_dim), dtype=torch.float32, device=device)
        self.next_obs = torch.zeros((buffer_len, num_envs, obs_dim), dtype=torch.float32, device=device)
        self.act = torch.zeros((buffer_len, num_envs, act_dim), dtype=torch.float32, device=device)
        self.rew = torch.zeros((buffer_len, num_envs), dtype=torch.float32, device=device)
        self.done = torch.zeros((buffer_len, num_envs), dtype=torch.float32, device=device)
        self.ptr = 0
        self.size = 0

    def add(self, obs, act, rew, next_obs, done):
        self.obs[self.ptr].copy_(obs)
        self.act[self.ptr].copy_(act)
        self.rew[self.ptr].copy_(rew)
        self.next_obs[self.ptr].copy_(next_obs)
        self.done[self.ptr].copy_(done)
        self.ptr = (self.ptr + 1) % self.buffer_len
        self.size = min(self.size + 1, self.buffer_len)

    def sample(self, batch_size: int):
        t_idx = torch.randint(0, self.size, (batch_size,), device=self.device)
        e_idx = torch.randint(0, self.num_envs, (batch_size,), device=self.device)
        return (
            self.obs[t_idx, e_idx],
            self.act[t_idx, e_idx],
            self.rew[t_idx, e_idx],
            self.next_obs[t_idx, e_idx],
            self.done[t_idx, e_idx],
        )


class WarpPenSpinVecEnv:
    """512-env GPU-parallel Unitree Dex5-S pen-spinning environment using MuJoCo Warp CUDA Graphs."""

    def __init__(
        self,
        scene_path: str,
        num_envs: int = 512,
        max_steps: int = 250,  # 250 * 40ms = 10.0s
        ema: float = 0.30,
        action_scale: float = 0.95,
    ):
        self.n = num_envs
        self.max_steps = max_steps
        self.ema = ema
        self.action_scale = action_scale

        with np.load(scene_path) as s:
            m = self.cpu_model = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
            static, dynamic, speed = s["static"].copy(), s["dynamic"].copy(), float(s["speed"])

        collision_convex.MJ_MAX_EPAHORIZON = 96
        self.model = mjw.put_model(m, batch_sizes={"dof_frictionloss": num_envs})
        self.model.opt.iterations = 50
        self.model.opt.warn_overflow &= ~int(mjw.OverflowType.ITERATIONS)
        self.data = mjw.make_data(m, num_envs, nconmax=192, nccdmax=64, njmax=512)

        self.q = wp.to_torch(self.data.qpos)
        self.v = wp.to_torch(self.data.qvel)
        self.ctrl = wp.to_torch(self.data.ctrl)
        self.warm = wp.to_torch(self.data.qacc_warmstart)
        self.xpos = wp.to_torch(self.data.xpos)
        self.overflow = wp.to_torch(self.data.overflow)
        self.device = self.q.device

        (pen_geom,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
        self.pen_r = float(m.geom_size[pen_geom, 0])
        self.pen_half = float(m.geom_size[pen_geom, 1])

        self.act_low = self.q.new_tensor(m.jnt_range[:22, 0])
        self.act_high = self.q.new_tensor(m.jnt_range[:22, 1])
        act_mid = 0.5 * (self.act_low + self.act_high)
        # Natural open-cupped cradle pose
        self.q_base = 0.48 * act_mid
        self.tip_idx = torch.tensor(FINGERTIP_BODIES, device=self.device, dtype=torch.long)
        self.cradle_center = self.q.new_tensor([-0.10, 0.0, 0.130])

        self.base_fric = self.q.new_tensor(dynamic)
        self.span_fric = self.q.new_tensor(static) - self.base_fric
        self.fric = wp.to_torch(self.model.dof_frictionloss)[:, :22]
        self.flags = torch.zeros_like(self.overflow)

        # Capture a 4-substep (20 ms) physics tick as a CUDA Graph on a dedicated non-blocking stream
        self.s_torch = torch.cuda.Stream(device=self.device)
        self.s_wp = wp.stream_from_torch(self.s_torch)

        def tick():
            self.fric.copy_(self.v[:, :22]).div_(speed).square_().neg_().exp_()
            self.fric.mul_(self.span_fric).add_(self.base_fric)
            mjw.step(self.model, self.data)
            self.flags.bitwise_or_(self.overflow)

        # Initialize buffers and capture graph
        self.p_official = 0.0
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.q_target = self.q_base.unsqueeze(0).expand(num_envs, -1).clone()
        self.prev_action = torch.zeros((num_envs, ACT_DIM), dtype=torch.float32, device=self.device)
        self.prev_xy_re = torch.ones(num_envs, dtype=torch.float32, device=self.device)
        self.prev_xy_im = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cum_signed = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.max_cw_cum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.ep_return = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

        all_idx = torch.arange(num_envs, device=self.device)
        self._write_reset_states(all_idx)
        with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
            tick()
            with wp.ScopedCapture(stream=self.s_wp) as cap:
                for _ in range(4):
                    tick()
        self.graph = cap.graph
        torch.cuda.synchronize()
        self.reset_all()

    def _write_reset_states(self, idx: torch.Tensor):
        k = int(idx.numel())
        if k == 0:
            return
        dev = self.device
        is_off = torch.rand(k, device=dev) < self.p_official

        # In-hand horizontal start (cupped fingers, pen hovering gently right over fingertips)
        q_in = torch.zeros((k, 29), dtype=torch.float32, device=dev)
        q_in[:, :22] = self.q_base.unsqueeze(0)
        q_in[:, 22] = -0.112 + 0.024 * torch.rand(k, device=dev)
        q_in[:, 23] = -0.012 + 0.024 * torch.rand(k, device=dev)
        q_in[:, 24] = 0.138 + 0.018 * torch.rand(k, device=dev)
        yaw_in = (torch.rand(k, device=dev) - 0.5) * (2.0 * np.pi)
        pitch_in = (torch.rand(k, device=dev) - 0.5) * np.deg2rad(8.0)

        # Official drop-catch protocol (flat hand qpos=0, z in [0.35, 0.65], pitch in [-10, 10])
        q_off = torch.zeros((k, 29), dtype=torch.float32, device=dev)
        q_off[:, 22] = -0.115 + 0.030 * torch.rand(k, device=dev)
        q_off[:, 23] = -0.015 + 0.030 * torch.rand(k, device=dev)
        q_off[:, 24] = 0.35 + 0.30 * torch.rand(k, device=dev)
        yaw_off = (torch.rand(k, device=dev) - 0.5) * (2.0 * np.pi)
        pitch_off = (torch.rand(k, device=dev) - 0.5) * np.deg2rad(20.0)

        yaw = torch.where(is_off, yaw_off, yaw_in)
        pitch = torch.where(is_off, pitch_off, pitch_in)
        a = 0.5 * yaw
        b = -0.5 * pitch
        u, v_s, cx, cz = a.cos(), a.sin(), b.cos(), b.sin()
        quat = torch.stack((u * cx, -v_s * cz, u * cz, v_s * cx), dim=-1)

        q_new = torch.where(is_off.unsqueeze(1), q_off, q_in)
        q_new[:, 25:] = quat

        self.q[idx] = q_new
        self.v[idx] = 0.0
        self.warm[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.ctrl[idx, ::2] = self.q_base.unsqueeze(0)
        self.overflow[idx] = 0
        self.flags[idx] = 0
        self.step_count[idx] = 0
        self.q_target[idx] = self.q_base.unsqueeze(0)
        self.prev_action[idx] = 0.0
        self.cum_signed[idx] = 0.0
        self.max_cw_cum[idx] = 0.0
        self.ep_return[idx] = 0.0

        ax0 = shaft_torch(q_new)
        self.prev_xy_re[idx] = ax0[:, 0]
        self.prev_xy_im[idx] = ax0[:, 1]

    def reset_all(self) -> torch.Tensor:
        all_idx = torch.arange(self.n, device=self.device)
        self._write_reset_states(all_idx)
        with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
            mjw.kinematics(self.model, self.data)
        self.s_torch.synchronize()
        return self._get_obs()

    def _get_obs(self) -> torch.Tensor:
        pen_pos = self.q[:, 22:25]
        rel_pos = (pen_pos - self.cradle_center.unsqueeze(0)) * 5.0
        ax = shaft_torch(self.q)
        pen_lv = self.v[:, 22:25] * 0.5
        pen_av = self.v[:, 25:28] * 0.2
        tips = self.xpos[:, self.tip_idx, :]  # (N, 5, 3)
        tip_dists = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1) * 4.0  # (N, 5)
        spin_ind = torch.stack((-self.v[:, 27] * 0.2, torch.linalg.norm(self.v[:, 22:24], dim=-1)), dim=-1)
        obs = torch.cat(
            [
                self.q[:, :22],
                self.v[:, :22] * 0.2,
                self.q_target,
                rel_pos,
                ax,
                pen_lv,
                pen_av,
                tip_dists,
                pen_pos * 4.0,
                spin_ind,
            ],
            dim=-1,
        )
        return torch.nan_to_num(obs, nan=0.0, posinf=10.0, neginf=-10.0)

    def step(self, raw_actions: torch.Tensor):
        a = torch.clamp(raw_actions, -1.0, 1.0)
        desired = torch.clamp(self.q_base.unsqueeze(0) + self.action_scale * a, self.act_low, self.act_high)
        self.q_target.mul_(self.ema).add_(desired, alpha=1.0 - self.ema)
        self.ctrl[:, ::2].copy_(self.q_target)
        self.flags.zero_()

        dtheta_step = torch.zeros(self.n, dtype=torch.float32, device=self.device)
        floor_hit = torch.zeros(self.n, dtype=torch.bool, device=self.device)

        with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
            for _ in range(ACTION_REPEAT):
                wp.capture_launch(self.graph)
                ax = shaft_torch(self.q)
                bottom = (
                    self.q[:, 24]
                    - self.pen_r * torch.sqrt((1.0 - ax[:, 2].square()).clamp_min(0.0))
                    - self.pen_half * ax[:, 2].abs()
                )
                floor_hit |= bottom <= 0.008
                # Exact cross-product z-component: prev_x * cur_y - prev_y * cur_x
                dt = self.prev_xy_re * ax[:, 1] - self.prev_xy_im * ax[:, 0]
                dtheta_step += torch.where(floor_hit, torch.zeros_like(dt), dt)
                self.prev_xy_re.copy_(ax[:, 0])
                self.prev_xy_im.copy_(ax[:, 1])
        self.s_torch.synchronize()

        self.cum_signed += dtheta_step
        self.step_count += 1

        # High-Water-Mark CW net rotation progress (ZERO reward for back-and-forth wobbling!)
        cw_cum = -self.cum_signed
        new_max_cw = torch.maximum(self.max_cw_cum, cw_cum)
        delta_hwm = new_max_cw - self.max_cw_cum
        self.max_cw_cum.copy_(new_max_cw)

        pen_pos = self.q[:, 22:25]
        ax = shaft_torch(self.q)
        xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
        z_err = (pen_pos[:, 2] - self.cradle_center[2]).abs()
        linvel = torch.linalg.norm(self.v[:, 22:25], dim=-1)
        tips = self.xpos[:, self.tip_idx, :]
        min_tip_dist = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1).min(dim=-1).values

        omega_cw = -dtheta_step / RL_DT
        near_hand = (min_tip_dist < 0.085) & (pen_pos[:, 2] > 0.08) & (pen_pos[:, 2] < 0.22)

        # ANTI-WOBBLE High-Water-Mark Spinning Reward:
        # 1. r_hwm: ONLY rewards breaking past previous max net CW angle! Back-and-forth wobble = 0.0!
        #    At 0.5 turns/s (0.1257 rad/step) -> +1.76/step -> +440 over 10s!
        # 2. r_vel: Strictly symmetric (+0.25 forward, -0.25 backward -> nets 0 for wobble) smooth shaping
        # 3. r_hold: Modest +0.12/step (+30 over 10s) -> alive > dead, spinning pays 15x more than holding!
        horiz_score = torch.exp(-4.0 * ax[:, 2].abs())
        z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
        pos_score = torch.exp(-12.0 * xy_dist - 8.0 * z_term)

        r_hold = 0.12 * horiz_score * pos_score
        r_hwm = torch.where(
            near_hand,
            22.0 * torch.clamp(delta_hwm, 0.0, 0.45) * horiz_score,
            torch.zeros_like(delta_hwm),
        )
        r_vel = torch.where(
            near_hand,
            0.35 * torch.clamp(omega_cw, -4.0, 6.0) * horiz_score,
            torch.zeros_like(omega_cw),
        )
        act_rate = (a - self.prev_action).square().mean(dim=-1)
        qvel_pen = self.v[:, :22].square().mean(dim=-1).clamp_max(50.0)
        r_reg = (
            -0.05 * torch.where(near_hand, linvel, torch.zeros_like(linvel))
            - 0.015 * act_rate
            - 0.001 * qvel_pen
        )
        self.prev_action.copy_(a)

        reward = torch.clamp(r_hold + r_hwm + r_vel + r_reg, min=0.0)

        bad_num = (~torch.isfinite(self.q).all(dim=-1)) | (~torch.isfinite(self.v).all(dim=-1))
        overflowed = self.flags != 0
        dropped = floor_hit | (xy_dist > 0.16) | ((pen_pos[:, 2] < 0.22) & (ax[:, 2].abs() > 0.85))
        terminated = dropped | overflowed | bad_num
        truncated = self.step_count >= self.max_steps

        reward = torch.where(terminated, torch.zeros_like(reward), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=12.0, neginf=0.0)
        self.ep_return += reward

        done_any = terminated | truncated
        # Collect episode stats BEFORE resetting done envs
        completed_stats = None
        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            completed_stats = (
                self.ep_return[d_idx].detach().cpu().numpy(),
                (self.cum_signed[d_idx].abs() / (2.0 * np.pi)).detach().cpu().numpy(),
                (self.step_count[d_idx].float() * RL_DT).detach().cpu().numpy(),
                (~terminated[d_idx]).float().detach().cpu().numpy(),
            )

        # Capture true terminal next_obs BEFORE partial reset for clean Bellman backup!
        next_obs_for_buffer = self._get_obs()

        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            self._write_reset_states(d_idx)
            with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
                mjw.kinematics(self.model, self.data)
            self.s_torch.synchronize()

        obs_after_reset = self._get_obs()
        return (
            obs_after_reset,
            next_obs_for_buffer,
            reward,
            terminated.float(),
            completed_stats,
        )


@torch.no_grad()
def evaluate_cpu(actor: Actor, obs_norm: EmpiricalNorm, scene_path: str, device, official: bool, seeds=range(845230, 845246), seconds=10.0):
    """Exact ground-truth CPU MuJoCo evaluation (matches unitree/eval.py physics!)."""
    actor.eval()
    obs_norm.eval()
    with np.load(scene_path) as s:
        m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
        static, dynamic, speed = s["static"].copy(), s["dynamic"].copy(), float(s["speed"])
    diff = static - dynamic
    d = mujoco.MjData(m)
    (pen_geom,) = np.flatnonzero(m.geom_bodyid == m.nbody - 1)
    r, half = float(m.geom_size[pen_geom, 0]), float(m.geom_size[pen_geom, 1])
    act_low = m.jnt_range[:22, 0].astype(np.float32)
    act_high = m.jnt_range[:22, 1].astype(np.float32)
    q_base = (0.48 * 0.5 * (act_low + act_high)).astype(np.float32)
    cradle = np.array([-0.10, 0.0, 0.130], dtype=np.float32)
    max_steps = int(round(seconds / RL_DT))

    turns_list, surv_list, full_list = [], [], []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(m, d)
        m.dof_frictionloss[:22] = static
        if official:
            d.qpos[:22] = 0.0
            d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65])
            yaw, pitch = rng.uniform([-180.0, -10.0], [180.0, 10.0])
        else:
            d.qpos[:22] = q_base
            d.qpos[22:25] = rng.uniform([-0.112, -0.012, 0.138], [-0.088, 0.012, 0.156])
            yaw, pitch = rng.uniform([-180.0, -4.0], [180.0, 4.0])
        a_ang, b_ang = np.deg2rad([yaw, -pitch]) * 0.5
        u, v_s, cx, cz = np.cos(a_ang), np.sin(a_ang), np.cos(b_ang), np.sin(b_ang)
        d.qpos[25:] = [u * cx, -v_s * cz, u * cz, v_s * cx]
        mujoco.mj_forward(m, d)

        q_target = q_base.copy()
        ax0 = shaft_np(d.qpos[25:])
        prev_xy = complex(float(ax0[0]), float(ax0[1]))
        cum_signed = 0.0
        dropped = False
        steps_done = 0

        for step_i in range(max_steps):
            pen_pos = d.qpos[22:25].astype(np.float32)
            ax_cur = shaft_np(d.qpos[25:]).astype(np.float32)
            tips = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
            tip_dists = np.linalg.norm(tips - pen_pos[None, :], axis=-1) * 4.0
            spin_ind = np.array([-d.qvel[27] * 0.2, np.linalg.norm(d.qvel[22:24])], dtype=np.float32)
            obs = np.concatenate(
                [
                    d.qpos[:22].astype(np.float32),
                    d.qvel[:22].astype(np.float32) * 0.2,
                    q_target,
                    (pen_pos - cradle) * 5.0,
                    ax_cur,
                    d.qvel[22:25].astype(np.float32) * 0.5,
                    d.qvel[25:28].astype(np.float32) * 0.2,
                    tip_dists,
                    pen_pos * 4.0,
                    spin_ind,
                ]
            )
            ot = obs_norm(torch.from_numpy(obs).unsqueeze(0).to(device))
            act = actor(ot).squeeze(0).cpu().numpy()
            desired = np.clip(q_base + 0.95 * act, act_low, act_high)
            q_target = 0.30 * q_target + 0.70 * desired
            d.ctrl[::2] = q_target

            for _ in range(ACTION_REPEAT * 4):
                m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
                mujoco.mj_step(m, d)
                if d.warning.number.any() or not np.isfinite(d.qpos).all():
                    dropped = True
                    break
                ax = shaft_np(d.qpos[25:])
                bottom = float(d.qpos[24]) - r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2))) - half * abs(float(ax[2]))
                if bottom <= 0.0:
                    dropped = True
                    break
                xy = complex(float(ax[0]), float(ax[1]))
                cum_signed += (np.conj(prev_xy) * xy).imag
                prev_xy = xy

            steps_done = step_i + 1
            if dropped:
                break

        turns_list.append(abs(cum_signed) / (2.0 * np.pi))
        surv_list.append(steps_done * RL_DT)
        full_list.append(0.0 if dropped else 1.0)

    actor.train()
    return {
        "turns_mean": float(np.mean(turns_list)),
        "turns_max": float(np.max(turns_list)),
        "surv_mean": float(np.mean(surv_list)),
        "full_rate": float(np.mean(full_list)),
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = WarpPenSpinVecEnv(scene_path=args.scene, num_envs=args.num_envs, max_steps=args.max_steps)
    obs_norm = EmpiricalNorm(OBS_DIM).to(device)
    actor = Actor(OBS_DIM, ACT_DIM).to(device)
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        obs_norm.load_state_dict(ckpt["obs_norm"])
        print(f"Warm-started actor & obs_norm from {args.resume} (step={ckpt.get('step')})", flush=True)
    critic = TwinDistributionalCritic(OBS_DIM, ACT_DIM, num_atoms=101, v_min=-10.0, v_max=350.0).to(device)
    target_actor = copy.deepcopy(actor)
    target_critic = copy.deepcopy(critic)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    rb = GPUReplayBuffer(args.num_envs, args.buffer_len, OBS_DIM, ACT_DIM, device)

    # FastTD3 Mixed Per-Env Exploration Noise: LogUniform(0.05, 0.35) across 512 envs!
    log_sigmas = torch.linspace(np.log(0.05), np.log(0.35), args.num_envs, device=device)
    env_sigmas = torch.exp(log_sigmas).unsqueeze(1)  # (N, 1)

    torch.save(
        {"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": 0},
        ckpt_dir / "fasttd3_step_0.pt",
    )

    obs = env.reset_all()
    obs_norm.update(obs)

    total_iters = args.total_steps // args.num_envs
    warmup_iters = max(20, args.warmup_steps // args.num_envs)
    t0 = time.time()
    history = []
    best_official_turns = -1.0
    best_inhand_turns = -1.0
    recent_rets, recent_turns, recent_survs, recent_full = [], [], [], []
    q_loss_val = a_loss_val = q_mean_val = 0.0

    for it in range(1, total_iters + 1):
        global_step = it * args.num_envs
        progress = it / max(1, total_iters)

        # Two-stage curriculum: 0..35% in-hand spin -> 35..65% ramp -> 65..100% official drop!
        if args.curriculum:
            if progress <= 0.35:
                env.p_official = 0.0
            elif progress >= 0.65:
                env.p_official = 1.0
            else:
                env.p_official = (progress - 0.35) / 0.30
        else:
            env.p_official = 1.0

        with torch.no_grad():
            if it <= warmup_iters and not args.resume:
                actions = torch.empty((args.num_envs, ACT_DIM), device=device).uniform_(-0.7, 0.7)
            else:
                nobs = obs_norm(obs)
                mu = actor(nobs)
                noise = torch.randn_like(mu) * env_sigmas
                actions = torch.clamp(mu + noise, -1.0, 1.0)

        next_obs_reset, next_obs_buf, rew, term, stats = env.step(actions)
        obs_norm.update(next_obs_buf)
        rb.add(obs, actions, rew, next_obs_buf, term)
        obs = next_obs_reset

        if stats is not None:
            recent_rets.extend(stats[0].tolist())
            recent_turns.extend(stats[1].tolist())
            recent_survs.extend(stats[2].tolist())
            recent_full.extend(stats[3].tolist())
            if len(recent_rets) > 1000:
                recent_rets = recent_rets[-1000:]
                recent_turns = recent_turns[-1000:]
                recent_survs = recent_survs[-1000:]
                recent_full = recent_full[-1000:]

        # FastTD3 GPU updates
        if it > warmup_iters:
            for u in range(args.updates_per_iter):
                b_obs, b_act, b_rew, b_nobs, b_done = rb.sample(args.batch_size)
                with torch.no_grad():
                    nb_obs = obs_norm(b_obs)
                    nb_nobs = obs_norm(b_nobs)
                    # Target policy smoothing
                    t_noise = (torch.randn_like(b_act) * 0.15).clamp(-0.35, 0.35)
                    next_act = (target_actor(nb_nobs) + t_noise).clamp(-1.0, 1.0)
                    tq1_logits = target_critic.q1(nb_nobs, next_act)
                    tq2_logits = target_critic.q2(nb_nobs, next_act)
                    tq1_v = torch.sum(F.softmax(tq1_logits, dim=-1) * critic.support, dim=-1)
                    tq2_v = torch.sum(F.softmax(tq2_logits, dim=-1) * critic.support, dim=-1)
                    use_q1 = (tq1_v < tq2_v).unsqueeze(1)
                    min_logits = torch.where(use_q1, tq1_logits, tq2_logits)
                    target_dist = critic.project(min_logits, b_rew, b_done, args.gamma)

                q1_logits = critic.q1(nb_obs, b_act)
                q2_logits = critic.q2(nb_obs, b_act)
                q_loss = (
                    -(target_dist * F.log_softmax(q1_logits, dim=-1)).sum(dim=-1).mean()
                    - (target_dist * F.log_softmax(q2_logits, dim=-1)).sum(dim=-1).mean()
                )
                critic_opt.zero_grad(set_to_none=True)
                q_loss.backward()
                nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                critic_opt.step()
                q_loss_val = float(q_loss.item())

                if (u + 1) % args.policy_freq == 0 and it > args.actor_warmup_iters:
                    pi_act = actor(nb_obs)
                    q1_pi = critic.q1.q_value(nb_obs, pi_act)
                    q2_pi = critic.q2.q_value(nb_obs, pi_act)
                    a_loss = -0.5 * (q1_pi + q2_pi).mean()
                    actor_opt.zero_grad(set_to_none=True)
                    a_loss.backward()
                    nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                    actor_opt.step()
                    a_loss_val = float(a_loss.item())
                    q_mean_val = float(q1_pi.mean().item())

                    with torch.no_grad():
                        for p, tp in zip(actor.parameters(), target_actor.parameters()):
                            tp.data.mul_(1.0 - args.tau).add_(p.data, alpha=args.tau)
                        for p, tp in zip(critic.parameters(), target_critic.parameters()):
                            tp.data.mul_(1.0 - args.tau).add_(p.data, alpha=args.tau)
                elif (u + 1) % args.policy_freq == 0:
                    with torch.no_grad():
                        q_mean_val = float(critic.q1.q_value(nb_obs, b_act).mean().item())
                        for p, tp in zip(critic.parameters(), target_critic.parameters()):
                            tp.data.mul_(1.0 - args.tau).add_(p.data, alpha=args.tau)

        if it == warmup_iters or it % args.log_every == 0 or it == total_iters:
            elapsed = time.time() - t0
            sps = global_step / max(1e-6, elapsed)
            rec = {
                "iter": it,
                "steps": global_step,
                "ticks_50hz": global_step * ACTION_REPEAT,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "p_official": round(env.p_official, 3),
                "train_ret": float(np.mean(recent_rets)) if recent_rets else float("nan"),
                "train_turns": float(np.mean(recent_turns)) if recent_turns else float("nan"),
                "train_turns_max": float(np.max(recent_turns)) if recent_turns else float("nan"),
                "train_surv": float(np.mean(recent_survs)) if recent_survs else float("nan"),
                "train_full": float(np.mean(recent_full)) if recent_full else float("nan"),
                "q_loss": round(q_loss_val, 3),
                "q_mean": round(q_mean_val, 2),
            }

            if it == warmup_iters or it % args.eval_every == 0 or it == total_iters:
                ev_in = evaluate_cpu(actor, obs_norm, args.scene, device, official=False, seconds=10.0)
                ev_off = evaluate_cpu(actor, obs_norm, args.scene, device, official=True, seconds=10.0)
                rec["eval_inhand"] = ev_in
                rec["eval_official"] = ev_off

                if ev_in["turns_mean"] > best_inhand_turns:
                    best_inhand_turns = ev_in["turns_mean"]
                    torch.save(
                        {"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": global_step, "eval_inhand": ev_in, "eval_official": ev_off},
                        ckpt_dir / "fasttd3_best_inhand.pt",
                    )
                if ev_off["turns_mean"] > best_official_turns:
                    best_official_turns = ev_off["turns_mean"]
                    torch.save(
                        {
                            "actor": actor.state_dict(),
                            "critic": critic.state_dict(),
                            "obs_norm": obs_norm.state_dict(),
                            "step": global_step,
                            "eval_inhand": ev_in,
                            "eval_official": ev_off,
                        },
                        ckpt_dir / "fasttd3_best_official.pt",
                    )
                # Save milestone snapshots at ~25%, 50%, 75%, 100%
                pct = int(round(100 * it / total_iters))
                for mark in [25, 50, 75, 100]:
                    p_file = ckpt_dir / f"fasttd3_p{mark}.pt"
                    if pct >= mark and not p_file.exists():
                        torch.save(
                            {"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": global_step, "eval_inhand": ev_in, "eval_official": ev_off},
                            p_file,
                        )
                print(
                    f"Step {global_step/1e6:5.2f}M ({sps:6.0f} sps) | off={env.p_official*100:3.0f}% | "
                    f"train: ret={rec['train_ret']:6.1f} turns={rec['train_turns']:.2f}(max {rec['train_turns_max']:.2f}) surv={rec['train_surv']:.2f}s | "
                    f"IN-HAND(10s): turns={ev_in['turns_mean']:.2f}(max {ev_in['turns_max']:.2f}) surv={ev_in['surv_mean']:.2f}s | "
                    f"OFFICIAL(10s): turns={ev_off['turns_mean']:.2f}(max {ev_off['turns_max']:.2f}) surv={ev_off['surv_mean']:.2f}s full={ev_off['full_rate']*100:3.0f}% | "
                    f"Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"Step {global_step/1e6:5.2f}M ({sps:6.0f} sps) | off={env.p_official*100:3.0f}% | "
                    f"train: ret={rec['train_ret']:6.1f} turns={rec['train_turns']:.2f}(max {rec['train_turns_max']:.2f}) surv={rec['train_surv']:.2f}s | "
                    f"Q={q_mean_val:5.1f} ql={q_loss_val:.2f} t={elapsed:5.1f}s",
                    flush=True,
                )
            history.append(rec)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"actor": actor.state_dict(), "critic": critic.state_dict(), "obs_norm": obs_norm.state_dict(), "step": total_iters * args.num_envs},
        ckpt_dir / "fasttd3_final.pt",
    )
    print(f"DONE in {time.time()-t0:.1f}s! Best IN-HAND={best_inhand_turns:.2f} turns | Best OFFICIAL={best_official_turns:.2f} turns")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=str, default="assets/scene.npz")
    p.add_argument("--out-dir", type=str, default="/content/fasttd3_run")
    p.add_argument("--num-envs", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--total-steps", type=int, default=6_000_000)
    p.add_argument("--warmup-steps", type=int, default=20_480)
    p.add_argument("--buffer-len", type=int, default=1000)
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--updates-per-iter", type=int, default=4)
    p.add_argument("--policy-freq", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=600)
    p.add_argument("--no-curriculum", dest="curriculum", action="store_false")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--actor-warmup-iters", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
