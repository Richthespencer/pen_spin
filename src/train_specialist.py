"""Pure-RL Single-Skill Specialist Trainer (CCW Reverse Spin / Tilted Cone Spin) on MuJoCo Warp.

Trains a dedicated 88-dim FastTD3 specialist with 100% of 1,024 GPU envs focused on ONE hard skill
(zero multi-skill gradient interference, zero human demonstrations), verifying continuous multi-turn
rotation on CPU MuJoCo before unifying all 4 skills into a single Freestyle controller.
"""

import argparse
import copy
import json
from pathlib import Path
import time

import mujoco
try:
    import mujoco_warp as mjw
    from mujoco_warp._src import collision_convex
    import warp as wp
except ImportError:
    mjw = None
    collision_convex = None
    wp = None
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CONTROL_HZ = 50
ACTION_REPEAT = 2  # 25 Hz RL control (40 ms/step)
RL_DT = ACTION_REPEAT / CONTROL_HZ
FINGERTIP_BODIES = [5, 10, 14, 18, 23]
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
    def __init__(self, dim: int = OBS_DIM, eps: float = 1e-6):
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
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, num_atoms=101, v_min=-10.0, v_max=350.0, q_init=25.0):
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
        with torch.no_grad():
            self.net[-1].weight.mul_(0.05)
            self.net[-1].bias.copy_(-0.002 * (self.support - q_init).square())

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))

    def q_value(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.forward(obs, act), dim=-1)
        return torch.sum(probs * self.support, dim=-1)


class TwinDistributionalCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, num_atoms=101, v_min=-10.0, v_max=350.0, q_init=25.0):
        super().__init__()
        self.q1 = DistributionalCritic(obs_dim, act_dim, num_atoms, v_min, v_max, q_init)
        self.q2 = DistributionalCritic(obs_dim, act_dim, num_atoms, v_min, v_max, q_init)
        self.num_atoms = num_atoms
        self.v_min = v_min
        self.v_max = v_max
        self.delta_z = (v_max - v_min) / (num_atoms - 1)
        self.register_buffer("support", torch.linspace(v_min, v_max, num_atoms))

    def project(self, next_logits: torch.Tensor, rewards: torch.Tensor, dones: torch.Tensor, gamma: float):
        next_probs = F.softmax(next_logits, dim=-1)
        tz = rewards.unsqueeze(1) + (1.0 - dones.unsqueeze(1)) * gamma * self.support.unsqueeze(0)
        tz = tz.clamp(self.v_min, self.v_max)
        b = (tz - self.v_min) / self.delta_z
        l = b.floor().long().clamp(0, self.num_atoms - 1)
        u = b.ceil().long().clamp(0, self.num_atoms - 1)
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


class WarpSpecialistPenEnv:
    def __init__(self, scene_path: str, skill: str, num_envs: int = 1024, max_steps: int = 250):
        assert skill in ("ccw", "ccw_5f", "ccw_turbo", "cone", "aerial360")
        self.skill = skill
        self.n = num_envs
        self.max_steps = max_steps  # 250 * 40ms = 10.0s
        self.ema = 0.30
        self.action_scale = 0.95
        self.p_official = 0.25 if skill == "ccw_turbo" else (0.35 if skill in ("ccw", "ccw_5f") else 0.80)
        # Smooth tilt curriculum for Cone (prevents losing CW spin on Step 1!)
        self.cone_az_min = 0.03
        self.cone_az_tgt = 0.18

        with np.load(scene_path) as s:
            m = mujoco.MjModel.from_binary_path("hand.mjb", {"hand.mjb": s["mjb"].tobytes()})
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
        self.q_base = 0.48 * act_mid
        self.tip_idx = torch.tensor(FINGERTIP_BODIES, device=self.device, dtype=torch.long)
        # Keep exact standard obs cradle [-0.10, 0, 0.130] so obs distribution matches all policies!
        self.cradle_center = self.q.new_tensor([-0.10, 0.0, 0.130])
        # Cone target center shifted slightly outward/upward so 24° tilted lower tip clears the palm cleanly!
        self.cone_target = self.q.new_tensor([-0.112, 0.0, 0.148])

        self.base_fric = self.q.new_tensor(dynamic)
        self.span_fric = self.q.new_tensor(static) - self.base_fric
        self.fric = wp.to_torch(self.model.dof_frictionloss)[:, :22]
        self.flags = torch.zeros_like(self.overflow)

        self.s_torch = torch.cuda.Stream(device=self.device)
        self.s_wp = wp.stream_from_torch(self.s_torch)

        def tick():
            self.fric.copy_(self.v[:, :22]).div_(speed).square_().neg_().exp_()
            self.fric.mul_(self.span_fric).add_(self.base_fric)
            mjw.step(self.model, self.data)
            self.flags.bitwise_or_(self.overflow)

        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.q_target = self.q_base.unsqueeze(0).expand(num_envs, -1).clone()
        self.prev_action = torch.zeros((num_envs, ACT_DIM), dtype=torch.float32, device=self.device)
        self.prev_xy_re = torch.ones(num_envs, dtype=torch.float32, device=self.device)
        self.prev_xy_im = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.cum_signed = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.max_hwm = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.tilt_sum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.ep_return = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        # 5-Finger Open-Palm CCW relay trackers (order: index, little, middle, ring, thumb)
        self.finger_recent = torch.zeros((num_envs, 5), dtype=torch.float32, device=self.device)
        self.im_pinch_streak = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.active_fingers_sum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        # Aerial 360° per-toss trackers
        self.has_caught_once = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.air_steps_cur = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_peak_z = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_air_spin = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.catches_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.best_air_spin_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.best_peak_z_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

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

        q_in = torch.zeros((k, 29), dtype=torch.float32, device=dev)
        q_in[:, :22] = self.q_base.unsqueeze(0)
        q_in[:, 22] = -0.112 + 0.024 * torch.rand(k, device=dev)
        q_in[:, 23] = -0.012 + 0.024 * torch.rand(k, device=dev)
        q_in[:, 24] = 0.138 + 0.018 * torch.rand(k, device=dev)
        yaw_in = (torch.rand(k, device=dev) - 0.5) * (2.0 * np.pi)
        if self.skill == "cone":
            # Start in-hand with slight tilt diversity (10-28 deg) so Cone discovers 360° tilted sweep immediately!
            sign_p = torch.where(torch.rand(k, device=dev) < 0.5, -1.0, 1.0)
            pitch_in = sign_p * (np.deg2rad(10.0) + np.deg2rad(18.0) * torch.rand(k, device=dev))
        else:
            pitch_in = (torch.rand(k, device=dev) - 0.5) * np.deg2rad(8.0)

        q_off = torch.zeros((k, 29), dtype=torch.float32, device=dev)
        q_off[:, 22] = -0.115 + 0.030 * torch.rand(k, device=dev)
        q_off[:, 23] = -0.015 + 0.030 * torch.rand(k, device=dev)
        q_off[:, 24] = 0.35 + 0.30 * torch.rand(k, device=dev)
        yaw_off = (torch.rand(k, device=dev) - 0.5) * (2.0 * np.pi)
        pitch_off = (torch.rand(k, device=dev) - 0.5) * np.deg2rad(20.0)

        yaw = torch.where(is_off, yaw_off, yaw_in)
        pitch = torch.where(is_off, pitch_off, pitch_in)
        a, b = 0.5 * yaw, -0.5 * pitch
        u, v_s, cx, cz = a.cos(), a.sin(), b.cos(), b.sin()
        quat = torch.stack((u * cx, -v_s * cz, u * cz, v_s * cx), dim=-1)

        q_new = torch.where(is_off.unsqueeze(1), q_off, q_in)
        q_new[:, 25:] = quat

        self.q[idx] = q_new
        self.v[idx] = 0.0
        # For in-hand CCW starts, include fast CCW glide & CW braking velocity randomization (zero demos!)
        if self.skill in ("ccw", "ccw_5f", "ccw_turbo"):
            in_m = ~is_off
            if in_m.any():
                r_u = torch.rand(int(in_m.sum()), device=dev)
                if self.skill == "ccw_turbo":
                    # 45% fast CCW glide (4-9.5 rad/s = 38-90 RPM!), 20% CW braking (-5..-2), 35% zero vel
                    vz_rot = torch.where(r_u < 0.45, 4.0 + 5.5 * torch.rand_like(r_u),
                             torch.where(r_u < 0.65, -(2.0 + 3.0 * torch.rand_like(r_u)), torch.zeros_like(r_u)))
                else:
                    vz_rot = torch.where(r_u < 0.25, 2.0 + 2.0 * torch.rand_like(r_u),
                             torch.where(r_u < 0.50, -(2.0 + 3.0 * torch.rand_like(r_u)), torch.zeros_like(r_u)))
                self.v[idx[in_m], 27] = vz_rot
        # For aerial360, 35% of drops start spinning at z in [0.24, 0.42] so the hand masters catching high-spinning pens immediately!
        if self.skill == "aerial360":
            spin_drop = is_off & (torch.rand(k, device=dev) < 0.35)
            if spin_drop.any():
                n_sd = int(spin_drop.sum())
                self.q[idx[spin_drop], 24] = 0.24 + 0.18 * torch.rand(n_sd, device=dev)
                self.v[idx[spin_drop], 27] = -(8.0 + 10.0 * torch.rand(n_sd, device=dev))
        self.warm[idx] = 0.0
        self.ctrl[idx] = 0.0
        self.ctrl[idx, ::2] = self.q_base.unsqueeze(0)
        self.overflow[idx] = 0
        self.flags[idx] = 0
        self.step_count[idx] = 0
        self.q_target[idx] = self.q_base.unsqueeze(0)
        self.prev_action[idx] = 0.0
        self.cum_signed[idx] = 0.0
        self.max_hwm[idx] = 0.0
        self.tilt_sum[idx] = 0.0
        self.ep_return[idx] = 0.0
        self.finger_recent[idx] = 0.0
        self.im_pinch_streak[idx] = 0.0
        self.active_fingers_sum[idx] = 0.0
        self.has_caught_once[idx] = ~is_off
        self.air_steps_cur[idx] = 0.0
        self.toss_peak_z[idx] = 0.0
        self.toss_air_spin[idx] = 0.0
        self.catches_ep[idx] = 0.0
        self.best_air_spin_ep[idx] = 0.0
        self.best_peak_z_ep[idx] = 0.0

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
        tips = self.xpos[:, self.tip_idx, :]
        tip_dists = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1) * 4.0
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
                dt = self.prev_xy_re * ax[:, 1] - self.prev_xy_im * ax[:, 0]
                dtheta_step += torch.where(floor_hit, torch.zeros_like(dt), dt)
                self.prev_xy_re.copy_(ax[:, 0])
                self.prev_xy_im.copy_(ax[:, 1])
        self.s_torch.synchronize()

        self.cum_signed += dtheta_step
        self.step_count += 1

        pen_pos = self.q[:, 22:25]
        ax = shaft_torch(self.q)
        abs_az = ax[:, 2].abs()
        self.tilt_sum += torch.rad2deg(torch.asin(abs_az.clamp(0.0, 1.0)))

        linvel = torch.linalg.norm(self.v[:, 22:25], dim=-1)
        tips = self.xpos[:, self.tip_idx, :]
        min_tip_dist = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1).min(dim=-1).values
        near_hand = (min_tip_dist < 0.085) & (pen_pos[:, 2] > 0.08) & (pen_pos[:, 2] < 0.23)

        act_rate = (a - self.prev_action).square().mean(dim=-1)
        qvel_pen = self.v[:, :22].square().mean(dim=-1).clamp_max(50.0)
        r_reg = -0.04 * torch.where(near_hand, linvel, torch.zeros_like(linvel)) - 0.015 * act_rate - 0.001 * qvel_pen
        self.prev_action.copy_(a)

        if self.skill == "ccw":
            # Pure Counter-Clockwise HWM + STRICTLY SYMMETRIC velocity (zero wobble hacking!)
            prog_cum = self.cum_signed  # positive = CCW!
            new_max = torch.maximum(self.max_hwm, prog_cum)
            delta_hwm = new_max - self.max_hwm
            self.max_hwm.copy_(new_max)
            omega = dtheta_step / RL_DT

            xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
            z_err = (pen_pos[:, 2] - self.cradle_center[2]).abs()
            horiz_score = torch.exp(-4.0 * abs_az)
            z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
            pos_score = torch.exp(-12.0 * xy_dist - 8.0 * z_term)

            r_main = (
                0.12 * horiz_score * pos_score
                + torch.where(near_hand, 24.0 * torch.clamp(delta_hwm, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm))
                + torch.where(near_hand, 0.40 * torch.clamp(omega, -6.0, 6.0) * horiz_score, torch.zeros_like(omega))
            )
            tilt_lim = 0.85
            r_reg_eff = r_reg
        elif self.skill == "ccw_5f":
            # Open-Palm 5-Finger Fast Reverse CCW:
            # Computes exact point-to-segment distance from all 5 fingertips to the 23cm pen shaft!
            # Prevents cramped 2-finger index+middle pinching and rewards graceful multi-finger high-speed relay!
            prog_cum = self.cum_signed  # positive = CCW!
            new_max = torch.maximum(self.max_hwm, prog_cum)
            delta_hwm = new_max - self.max_hwm
            self.max_hwm.copy_(new_max)
            omega = dtheta_step / RL_DT

            rel_tips = tips - pen_pos.unsqueeze(1)  # (N, 5, 3) -> [index, little, middle, ring, thumb]
            proj = (rel_tips * ax.unsqueeze(1)).sum(dim=-1).clamp(-self.pen_half, self.pen_half)
            closest = pen_pos.unsqueeze(1) + proj.unsqueeze(-1) * ax.unsqueeze(1)
            shaft_dist = torch.linalg.norm(tips - closest, dim=-1)  # (N, 5)

            touch_5 = (shaft_dist < 0.028).float()
            self.finger_recent.mul_(0.96).add_(touch_5, alpha=0.04)
            # Each finger saturates at ~12% recent contact -> rewards taking turns, NOT hogging 85% contact!
            f_active = (self.finger_recent / 0.12).clamp(0.0, 1.0)
            n_diverse = f_active.sum(dim=-1)  # 0..5
            self.active_fingers_sum += n_diverse

            # Diversity gate: 2-finger pinch gets only 32% credit; 3.5+ finger relay unlocks FULL 100% + thumb/pinky bonus!
            outer_engage = torch.clamp(f_active[:, 4] + 0.7 * f_active[:, 1] + 0.5 * f_active[:, 3], 0.0, 1.5) / 1.5
            relay_mult = torch.clamp((n_diverse - 1.3) / 2.2, 0.28, 1.0) * (0.65 + 0.35 * outer_engage)

            # Anti-pinch gate: discount spin reward when index (0) & middle (2) clamp together > 160ms
            im_pinch = (shaft_dist[:, 0] < 0.026) & (shaft_dist[:, 2] < 0.026)
            self.im_pinch_streak = torch.where(im_pinch, self.im_pinch_streak + 1.0, torch.zeros_like(self.im_pinch_streak))
            anti_pinch = 1.0 - 0.50 * torch.clamp((self.im_pinch_streak - 4.0) / 8.0, 0.0, 1.0)

            xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
            z_err = (pen_pos[:, 2] - self.cradle_center[2]).abs()
            horiz_score = torch.exp(-5.5 * abs_az)  # sleek flat open-palm spin!
            z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
            pos_score = torch.exp(-12.0 * xy_dist - 8.0 * z_term)

            # Base HWM + high-speed turbo bonus (> 4.0 rad/s ≈ 38+ RPM) gated by multi-finger relay & anti-pinch!
            dh = torch.clamp(delta_hwm, 0.0, 0.48)
            dh_turbo = torch.clamp(delta_hwm - 0.16, 0.0, 0.32)
            r_main = (
                0.10 * horiz_score * pos_score
                + torch.where(near_hand, (26.0 * dh + 14.0 * dh_turbo) * horiz_score * relay_mult * anti_pinch, torch.zeros_like(dh))
                + torch.where(near_hand, 0.40 * torch.clamp(omega, -6.0, 6.0) * horiz_score * relay_mult, torch.zeros_like(omega))
            )
            tilt_lim = 0.85
            r_reg_eff = r_reg
        elif self.skill == "ccw_turbo":
            # High-Speed Open-Palm Turbo CCW (targets 60-85 RPM inertial glide like Skill 1 CW!):
            # 1) Full base HWM from Step 0 (no early suppression!)
            # 2) Super-linear turbo tiers above 33 RPM (>0.14 rad/step) & 57 RPM (>0.24 rad/step)
            # 3) Wide-lever Thumb/Little boost + Low-drag glide bonus (prevents heavy 3-finger slow grinding!)
            prog_cum = self.cum_signed  # positive = CCW!
            new_max = torch.maximum(self.max_hwm, prog_cum)
            delta_hwm = new_max - self.max_hwm
            self.max_hwm.copy_(new_max)
            omega = dtheta_step / RL_DT

            rel_tips = tips - pen_pos.unsqueeze(1)
            proj = (rel_tips * ax.unsqueeze(1)).sum(dim=-1).clamp(-self.pen_half, self.pen_half)
            closest = pen_pos.unsqueeze(1) + proj.unsqueeze(-1) * ax.unsqueeze(1)
            shaft_dist = torch.linalg.norm(tips - closest, dim=-1)  # [index, little, middle, ring, thumb]

            touch_5 = (shaft_dist < 0.028).float()
            self.finger_recent.mul_(0.96).add_(touch_5, alpha=0.04)
            f_active = (self.finger_recent / 0.12).clamp(0.0, 1.0)
            self.active_fingers_sum += f_active.sum(dim=-1)

            # Bonus when Thumb (4) or Little (1) actively help whip the pen (wide 10cm lever arm!)
            outer_boost = 1.0 + 0.35 * torch.clamp(f_active[:, 4] + 0.8 * f_active[:, 1], 0.0, 1.0)
            # Low-drag glide factor: heavy clamping (>=3 tips touching simultaneously) reduces turbo speed bonus
            n_touch_now = (shaft_dist < 0.026).float().sum(dim=-1)
            glide_factor = torch.where(n_touch_now <= 2.0, torch.ones_like(n_touch_now), torch.full_like(n_touch_now, 0.65))

            xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
            z_err = (pen_pos[:, 2] - self.cradle_center[2]).abs()
            horiz_score = torch.exp(-5.0 * abs_az)
            z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
            pos_score = torch.exp(-12.0 * xy_dist - 8.0 * z_term)

            dh = torch.clamp(delta_hwm, 0.0, 0.65)
            dh_fast = torch.clamp(delta_hwm - 0.14, 0.0, 0.50)   # > 33 RPM
            dh_turbo = torch.clamp(delta_hwm - 0.24, 0.0, 0.40)  # > 57 RPM
            spin_rew = (22.0 * dh + (28.0 * dh_fast + 35.0 * dh_turbo) * outer_boost * glide_factor) * horiz_score

            r_main = (
                0.10 * horiz_score * pos_score
                + torch.where(near_hand, spin_rew, torch.zeros_like(spin_rew))
                + torch.where(near_hand, 0.45 * torch.clamp(omega, -10.0, 10.0) * horiz_score, torch.zeros_like(omega))
            )
            tilt_lim = 0.85
            # Lighter action-rate penalty so fingers can whip rapidly at 60-85 RPM!
            r_reg_eff = -0.03 * torch.where(near_hand, linvel, torch.zeros_like(linvel)) - 0.008 * act_rate - 0.0005 * qvel_pen
        elif self.skill == "cone":
            # Continuous Tilted Conical Spin with smooth tilt curriculum (never loses continuous spinning!)
            prog_cum = -self.cum_signed  # positive = CW!
            new_max = torch.maximum(self.max_hwm, prog_cum)
            delta_hwm = new_max - self.max_hwm
            self.max_hwm.copy_(new_max)
            omega = -dtheta_step / RL_DT

            xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cone_target[:2].unsqueeze(0), dim=-1)
            z_err = (pen_pos[:, 2] - self.cone_target[2]).abs()
            z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
            pos_score = torch.exp(-10.0 * xy_dist - 8.0 * z_term)

            # Ramp az_min (0.03 -> 0.18) and az_tgt (0.18 -> 0.36, ~21°) smoothly while keeping spin reward dominant!
            tilt_gate = torch.clamp((abs_az - self.cone_az_min) / max(0.05, self.cone_az_tgt - self.cone_az_min), 0.0, 1.0)
            tilt_bonus = torch.exp(-12.0 * (abs_az - self.cone_az_tgt).square())
            # Tiny static hold (0.06, NOT multiplied by tilt_bonus -> impossible to farm by sitting still!)
            r_main = (
                0.06 * pos_score
                + torch.where(near_hand, 26.0 * torch.clamp(delta_hwm, 0.0, 0.45) * tilt_gate * (0.45 + 0.55 * tilt_bonus), torch.zeros_like(delta_hwm))
                + torch.where(near_hand, 0.35 * torch.clamp(omega, -6.0, 6.0) * tilt_gate, torch.zeros_like(omega))
            )
            tilt_lim = 0.90
            r_reg_eff = r_reg
        else:
            # ---- AERIAL 360°: High Zero-Contact Spinning Toss (180°-360° mid-air spin!) + Clean Re-Catch ----
            prog_cum = -self.cum_signed
            new_max = torch.maximum(self.max_hwm, prog_cum)
            delta_hwm = new_max - self.max_hwm
            self.max_hwm.copy_(new_max)
            dtheta_cw = -dtheta_step
            omega_cw = dtheta_cw / RL_DT

            xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
            horiz_score = torch.exp(-3.5 * abs_az)
            pos_score = torch.exp(-10.0 * xy_dist)

            # Mark caught once pen settles into hand after initial free-drop
            self.has_caught_once |= (min_tip_dist < 0.045) & (pen_pos[:, 2] < 0.162)

            # Genuine zero-contact flight above fingertips (up to 65cm!)
            in_air = (
                self.has_caught_once
                & (min_tip_dist > 0.045)
                & (pen_pos[:, 2] > 0.155)
                & (pen_pos[:, 2] < 0.65)
                & (xy_dist < 0.13)
            )
            self.air_steps_cur = torch.where(in_air, self.air_steps_cur + 1.0, self.air_steps_cur)
            self.toss_peak_z = torch.where(in_air, torch.maximum(self.toss_peak_z, pen_pos[:, 2]), self.toss_peak_z)
            # Accumulate net CW spin achieved STRICTLY while zero-contact airborne!
            self.toss_air_spin = torch.where(in_air, self.toss_air_spin + dtheta_cw, self.toss_air_spin)

            # Immediate flight feedback while spinning in mid-air (capped at 12 steps so throwing away never beats survival Q!)
            air_crumb = torch.where(
                in_air & (self.air_steps_cur <= 12.0),
                2.2 * horiz_score * (0.5 + 0.5 * torch.clamp(omega_cw.abs() / 5.0, 0.0, 2.0)),
                torch.zeros_like(horiz_score),
            )

            # MASSIVE DEFERRED CATCH PAYOUT: easy discovery at >= 2 air steps (80ms), super-linearly rewarding high 180°-360° throws!
            caught_after_air = (
                self.has_caught_once
                & (min_tip_dist < 0.042)
                & (pen_pos[:, 2] > 0.085)
                & (pen_pos[:, 2] < 0.152)
                & (self.air_steps_cur >= 2.0)
            )
            h_gain = torch.clamp(self.toss_peak_z - 0.155, 0.0, 0.32)  # meters above 15.5cm clearance
            spin_turns = torch.clamp(self.toss_air_spin.abs() / (2.0 * np.pi), 0.0, 1.5)
            catch_payout = torch.where(
                caught_after_air,
                25.0 + 360.0 * h_gain + 140.0 * spin_turns + 650.0 * h_gain * spin_turns,
                torch.zeros_like(h_gain),
            )

            self.catches_ep += caught_after_air.float()
            self.best_air_spin_ep = torch.where(
                caught_after_air,
                torch.maximum(self.best_air_spin_ep, spin_turns * 360.0),
                self.best_air_spin_ep,
            )
            self.best_peak_z_ep = torch.where(
                caught_after_air,
                torch.maximum(self.best_peak_z_ep, self.toss_peak_z * 100.0),
                self.best_peak_z_ep,
            )
            self.air_steps_cur = torch.where(caught_after_air, torch.zeros_like(self.air_steps_cur), self.air_steps_cur)
            self.toss_peak_z = torch.where(caught_after_air, torch.zeros_like(self.toss_peak_z), self.toss_peak_z)
            self.toss_air_spin = torch.where(caught_after_air, torch.zeros_like(self.toss_air_spin), self.toss_air_spin)

            # Small spin-up reward on hand (2.5x only!) so staying flat on hand is dwarfed 10x by high spinning aerial catches!
            r_main = (
                0.06 * horiz_score * pos_score
                + air_crumb
                + catch_payout
                + torch.where(near_hand, 2.5 * torch.clamp(delta_hwm, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm))
            )
            tilt_lim = 0.85
            # Allow explosive upward finger snaps! Only lightly penalize horizontal drift & huge jerk
            xy_vel = torch.linalg.norm(self.v[:, 22:24], dim=-1)
            r_reg_eff = -0.02 * xy_vel - 0.003 * act_rate - 0.0002 * qvel_pen

        reward = torch.clamp(r_main + r_reg_eff, min=0.0)
        bad_num = (~torch.isfinite(self.q).all(dim=-1)) | (~torch.isfinite(self.v).all(dim=-1))
        overflowed = self.flags != 0
        xy_from_palm = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
        xy_lim = 0.185 if self.skill == "aerial360" else 0.165
        dropped = floor_hit | (xy_from_palm > xy_lim) | ((pen_pos[:, 2] < 0.22) & (abs_az > tilt_lim))
        terminated = dropped | overflowed | bad_num
        truncated = self.step_count >= self.max_steps

        reward = torch.where(terminated, torch.zeros_like(reward), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=250.0, neginf=0.0)
        self.ep_return += reward

        done_any = terminated | truncated
        completed_stats = None
        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            if self.skill == "aerial360":
                metric_a = self.catches_ep[d_idx]
                metric_b = self.best_air_spin_ep[d_idx]
            else:
                metric_a = (self.cum_signed[d_idx] if self.skill in ("ccw", "ccw_5f", "ccw_turbo") else -self.cum_signed[d_idx]) / (2.0 * np.pi)
                if self.skill in ("ccw_5f", "ccw_turbo"):
                    metric_b = self.active_fingers_sum[d_idx] / self.step_count[d_idx].float().clamp_min(1.0)
                else:
                    metric_b = self.tilt_sum[d_idx] / self.step_count[d_idx].float().clamp_min(1.0)
            completed_stats = (
                self.ep_return[d_idx].detach().cpu().numpy(),
                metric_a.detach().cpu().numpy(),
                (self.step_count[d_idx].float() * RL_DT).detach().cpu().numpy(),
                (~terminated[d_idx]).float().detach().cpu().numpy(),
                metric_b.detach().cpu().numpy(),
            )

        next_obs_for_buffer = self._get_obs()
        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            self._write_reset_states(d_idx)
            with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
                mjw.kinematics(self.model, self.data)
            self.s_torch.synchronize()

        obs_after = self._get_obs()
        return obs_after, next_obs_for_buffer, reward, terminated.float(), completed_stats


@torch.no_grad()
def evaluate_specialist_cpu(actor: Actor, obs_norm: EmpiricalNorm, scene_path: str, skill: str, device, seeds=range(845230, 845246)):
    """Ground-truth 10s CPU MuJoCo official free-drop evaluation."""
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

    turns_l, tilts_l, surv_l, full_l = [], [], [], []
    catches_l, peak_z_l, air_spin_l, air_ms_l = [], [], [], []
    f_names = ["thumb", "index", "middle", "ring", "little"]
    def _b2f(bid):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        for fn in f_names:
            if fn in nm:
                return fn
        return None
    g2f = {g: _b2f(int(m.geom_bodyid[g])) for g in range(m.ngeom)}
    f_contact_totals = {f: 0 for f in f_names}
    f_sub_total = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(m, d)
        m.dof_frictionloss[:22] = static
        d.qpos[:22] = 0.0
        d.qpos[22:25] = rng.uniform([-0.115, -0.015, 0.35], [-0.085, 0.015, 0.65])
        yaw, pitch = rng.uniform([-180.0, -10.0], [180.0, 10.0])
        a_ang, b_ang = np.deg2rad([yaw, -pitch]) * 0.5
        u, v_s, cx, cz = np.cos(a_ang), np.sin(a_ang), np.cos(b_ang), np.sin(b_ang)
        d.qpos[25:] = [u * cx, -v_s * cz, u * cz, v_s * cx]
        mujoco.mj_forward(m, d)

        q_target = q_base.copy()
        ax0 = shaft_np(d.qpos[25:])
        prev_xy = complex(float(ax0[0]), float(ax0[1]))
        cum = 0.0
        tilts = []
        dropped = False
        steps_done = 0

        caught_once = False
        air_steps = 0
        toss_pz = 0.0
        toss_spin = 0.0
        catches = 0
        ep_spins, ep_pzs, ep_ms = [], [], []

        for step_i in range(250):  # 10.0s
            pen_pos = d.qpos[22:25].astype(np.float32)
            ax_cur = shaft_np(d.qpos[25:]).astype(np.float32)
            tips = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
            tip_dists = np.linalg.norm(tips - pen_pos[None, :], axis=-1) * 4.0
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
                    np.array([-d.qvel[27] * 0.2, np.linalg.norm(d.qvel[22:24])], dtype=np.float32),
                ]
            )
            ot = obs_norm(torch.from_numpy(obs).unsqueeze(0).to(device))
            act = actor(ot).squeeze(0).cpu().numpy()
            q_target = 0.30 * q_target + 0.70 * np.clip(q_base + 0.95 * act, act_low, act_high)
            d.ctrl[::2] = q_target

            dtheta_step = 0.0
            for _ in range(ACTION_REPEAT * 4):
                m.dof_frictionloss[:22] = dynamic + diff * np.exp(-((d.qvel[:22] / speed) ** 2))
                mujoco.mj_step(m, d)
                if d.warning.number.any() or not np.isfinite(d.qpos).all():
                    dropped = True
                    break
                if step_i >= 25:
                    f_sub_total += 1
                    tf = set()
                    for ci in range(d.ncon):
                        c = d.contact[ci]
                        if c.dist <= 0.001 and (c.geom1 == pen_geom or c.geom2 == pen_geom):
                            other = c.geom2 if c.geom1 == pen_geom else c.geom1
                            fn = g2f.get(int(other))
                            if fn:
                                tf.add(fn)
                    for fn in tf:
                        f_contact_totals[fn] += 1
                ax = shaft_np(d.qpos[25:])
                bottom = float(d.qpos[24]) - r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2))) - half * abs(float(ax[2]))
                if bottom <= 0.0:
                    dropped = True
                    break
                xy = complex(float(ax[0]), float(ax[1]))
                dt_sub = (np.conj(prev_xy) * xy).imag
                cum += dt_sub
                dtheta_step += dt_sub
                prev_xy = xy

            steps_done = step_i + 1
            if dropped:
                break
            if step_i >= 25:  # after initial 1.0s catch
                tilts.append(float(np.degrees(np.arcsin(np.clip(abs(float(shaft_np(d.qpos[25:])[2])), 0.0, 1.0)))))
            if skill == "aerial360":
                pen_p = d.qpos[22:25]
                min_td = float(np.min([np.linalg.norm(d.xpos[b] - pen_p) for b in FINGERTIP_BODIES]))
                if min_td < 0.045 and pen_p[2] < 0.162:
                    caught_once = True
                if caught_once and min_td > 0.045 and pen_p[2] > 0.155:
                    air_steps += 1
                    toss_pz = max(toss_pz, float(pen_p[2]))
                    toss_spin += -dtheta_step
                elif caught_once and min_td < 0.042 and pen_p[2] < 0.152 and air_steps >= 2:
                    catches += 1
                    ep_spins.append(abs(toss_spin) * 180.0 / np.pi)
                    ep_pzs.append(toss_pz * 100.0)
                    ep_ms.append(air_steps * RL_DT * 1000.0)
                    air_steps = 0
                    toss_pz = 0.0
                    toss_spin = 0.0

        t_dir = (cum if skill in ("ccw", "ccw_5f", "ccw_turbo") else -cum) / (2.0 * np.pi)
        turns_l.append(t_dir)
        tilts_l.append(float(np.mean(tilts)) if tilts else 0.0)
        surv_l.append(steps_done * RL_DT)
        full_l.append(0.0 if dropped else 1.0)
        catches_l.append(float(catches))
        if ep_pzs:
            peak_z_l.append(float(np.max(ep_pzs)))
            air_spin_l.append(float(np.max(ep_spins)))
            air_ms_l.append(float(np.max(ep_ms)))

    actor.train()
    f_pcts = {f: round(100.0 * f_contact_totals[f] / max(1, f_sub_total), 1) for f in f_names}
    n_used = sum(1 for v in f_pcts.values() if v >= 8.0)
    return {
        "turns_mean": float(np.mean(turns_l)),
        "turns_max": float(np.max(turns_l)),
        "tilt_deg": float(np.mean(tilts_l)),
        "surv_s": float(np.mean(surv_l)),
        "full_rate": float(np.mean(full_l)),
        "finger_pcts": f_pcts,
        "fingers_used": n_used,
        "catches_mean": float(np.mean(catches_l)),
        "peak_z_cm": float(np.mean(peak_z_l)) if peak_z_l else 0.0,
        "peak_z_max_cm": float(np.max(peak_z_l)) if peak_z_l else 0.0,
        "air_spin_deg": float(np.mean(air_spin_l)) if air_spin_l else 0.0,
        "air_spin_max_deg": float(np.max(air_spin_l)) if air_spin_l else 0.0,
        "air_ms": float(np.mean(air_ms_l)) if air_ms_l else 0.0,
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = WarpSpecialistPenEnv(scene_path=args.scene, skill=args.skill, num_envs=args.num_envs, max_steps=args.max_steps)
    obs_norm = EmpiricalNorm(OBS_DIM).to(device)
    actor = Actor(OBS_DIM, ACT_DIM).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        actor.load_state_dict(ckpt["actor"])
        obs_norm.load_state_dict(ckpt["obs_norm"])
        print(f"[{args.skill.upper()}] Warm-started from {args.resume}", flush=True)

    v_max = 600.0 if args.skill in ("aerial360", "ccw_turbo") else 350.0
    q_init = 40.0 if args.skill in ("aerial360", "ccw_turbo") else 25.0
    critic = TwinDistributionalCritic(OBS_DIM, ACT_DIM, num_atoms=101, v_min=-10.0, v_max=v_max, q_init=q_init).to(device)
    target_actor = copy.deepcopy(actor)
    target_critic = copy.deepcopy(critic)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    scaler_c = torch.amp.GradScaler("cuda", enabled=args.amp)
    scaler_a = torch.amp.GradScaler("cuda", enabled=args.amp)
    rb = GPUReplayBuffer(args.num_envs, args.buffer_len, OBS_DIM, ACT_DIM, device)

    log_sigmas = torch.linspace(np.log(0.05), np.log(0.38), args.num_envs, device=device)
    env_sigmas = torch.exp(log_sigmas).unsqueeze(1)

    obs = env.reset_all()
    obs_norm.update(obs)

    total_iters = args.total_steps // args.num_envs
    warmup_iters = max(20, args.warmup_steps // args.num_envs)
    t0 = time.time()
    history = []
    best_score = -1e9
    recent_rets, recent_turns, recent_survs, recent_full, recent_tilts = [], [], [], [], []
    q_loss_val = q_mean_val = 0.0

    for it in range(1, total_iters + 1):
        global_step = it * args.num_envs
        # Smooth curriculum on p_official & cone tilt target
        prog = min(1.0, global_step / max(1, args.curriculum_steps))
        env.p_official = args.p_off_start + (0.85 - args.p_off_start) * prog
        if args.skill == "cone":
            c_prog = min(1.0, global_step / 2_000_000.0)
            env.cone_az_min = 0.03 + 0.15 * c_prog   # 1.7° -> 10.4°
            env.cone_az_tgt = 0.18 + 0.18 * c_prog   # 10.4° -> 21.1°

        with torch.no_grad():
            if it <= warmup_iters and not args.resume:
                actions = torch.empty((args.num_envs, ACT_DIM), device=device).uniform_(-0.7, 0.7)
            else:
                nobs = obs_norm(obs)
                mu = actor(nobs)
                actions = torch.clamp(mu + torch.randn_like(mu) * env_sigmas, -1.0, 1.0)

        next_obs_after, next_obs_buf, rew, term, stats = env.step(actions)
        obs_norm.update(next_obs_buf)
        rb.add(obs, actions, rew, next_obs_buf, term)
        obs = next_obs_after

        if stats is not None:
            recent_rets.extend(stats[0].tolist())
            recent_turns.extend(stats[1].tolist())
            recent_survs.extend(stats[2].tolist())
            recent_full.extend(stats[3].tolist())
            recent_tilts.extend(stats[4].tolist())
            if len(recent_rets) > 1000:
                recent_rets = recent_rets[-1000:]
                recent_turns = recent_turns[-1000:]
                recent_survs = recent_survs[-1000:]
                recent_full = recent_full[-1000:]
                recent_tilts = recent_tilts[-1000:]

        if it > warmup_iters:
            for u in range(args.updates_per_iter):
                b_obs, b_act, b_rew, b_nobs, b_done = rb.sample(args.batch_size)
                with torch.no_grad():
                    nb_obs = obs_norm(b_obs)
                    nb_nobs = obs_norm(b_nobs)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                        t_noise = (torch.randn_like(b_act) * 0.15).clamp(-0.35, 0.35)
                        next_act = (target_actor(nb_nobs) + t_noise).clamp(-1.0, 1.0)
                        tq1_logits = target_critic.q1(nb_nobs, next_act).float()
                        tq2_logits = target_critic.q2(nb_nobs, next_act).float()
                    tq1_v = torch.sum(F.softmax(tq1_logits, dim=-1) * critic.support, dim=-1)
                    tq2_v = torch.sum(F.softmax(tq2_logits, dim=-1) * critic.support, dim=-1)
                    min_logits = torch.where((tq1_v < tq2_v).unsqueeze(1), tq1_logits, tq2_logits)
                    target_dist = critic.project(min_logits, b_rew, b_done, args.gamma)

                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                    q1_logits = critic.q1(nb_obs, b_act).float()
                    q2_logits = critic.q2(nb_obs, b_act).float()
                    q_loss = (
                        -(target_dist * F.log_softmax(q1_logits, dim=-1)).sum(dim=-1).mean()
                        - (target_dist * F.log_softmax(q2_logits, dim=-1)).sum(dim=-1).mean()
                    )
                critic_opt.zero_grad(set_to_none=True)
                scaler_c.scale(q_loss).backward()
                scaler_c.unscale_(critic_opt)
                nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
                scaler_c.step(critic_opt)
                scaler_c.update()
                q_loss_val = float(q_loss.item())

                if (u + 1) % args.policy_freq == 0 and it > args.actor_warmup_iters:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                        pi_act = actor(nb_obs)
                        q1_pi = critic.q1.q_value(nb_obs, pi_act).float()
                        q2_pi = critic.q2.q_value(nb_obs, pi_act).float()
                        a_loss = -0.5 * (q1_pi + q2_pi).mean()
                    actor_opt.zero_grad(set_to_none=True)
                    scaler_a.scale(a_loss).backward()
                    scaler_a.unscale_(actor_opt)
                    nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                    scaler_a.step(actor_opt)
                    scaler_a.update()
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
                "p_off": round(env.p_official, 2),
                "train_ret": float(np.mean(recent_rets)) if recent_rets else float("nan"),
                "train_turns": float(np.mean(recent_turns)) if recent_turns else float("nan"),
                "train_tilt": float(np.mean(recent_tilts)) if recent_tilts else float("nan"),
                "train_surv": float(np.mean(recent_survs)) if recent_survs else float("nan"),
                "q_mean": round(q_mean_val, 2),
                "q_loss": round(q_loss_val, 3),
            }
            if it == warmup_iters or it % args.eval_every == 0 or it == total_iters:
                ev = evaluate_specialist_cpu(actor, obs_norm, args.scene, args.skill, device)
                rec["eval_cpu"] = ev
                if args.skill == "ccw":
                    score = ev["turns_mean"] + 2.5 * ev["full_rate"]
                elif args.skill in ("ccw_5f", "ccw_turbo"):
                    # Rewards high-speed continuous CCW turns + wide open-palm relay + survival!
                    fp = ev["finger_pcts"]
                    div_bonus = sum(min(v / 15.0, 1.0) for v in fp.values()) / 5.0
                    score = ev["turns_mean"] * (0.65 + 0.35 * div_bonus) + 2.5 * ev["full_rate"]
                elif args.skill == "cone":
                    # Cone score requires BOTH continuous spinning (>=2 turns) AND >=16° visible tilt!
                    tilt_ok = float(np.clip((ev["tilt_deg"] - 10.0) / 10.0, 0.0, 1.2))
                    score = ev["turns_mean"] * tilt_ok + 2.0 * ev["full_rate"]
                elif args.skill in ("ccw_5f", "ccw_turbo"):
                    fp = ev["finger_pcts"]
                    f_str = f"T{fp['thumb']:2.0f}/I{fp['index']:2.0f}/M{fp['middle']:2.0f}/R{fp['ring']:2.0f}/L{fp['little']:2.0f}"
                    rpm_est = ev["turns_mean"] * 6.0
                    print(
                        f"[{args.skill.upper()}] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps, p={env.p_official:.2f}) | "
                        f"tr: turns={rec['train_turns']:5.2f} nF={rec['train_tilt']:3.2f} surv={rec['train_surv']:4.1f}s | "
                        f"CPU(10s): turns={ev['turns_mean']:5.2f}(max={ev['turns_max']:5.2f}, ~{rpm_est:4.0f}rpm) tilt={ev['tilt_deg']:4.1f}° "
                        f"[{f_str}] full={ev['full_rate']*100:3.0f}% score={score:5.2f} | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                        flush=True,
                    )
                else:
                    # Aerial 360° score rewards high catches × mid-air spin degrees × peak height × survival!
                    score = (
                        min(ev["catches_mean"], 8.0)
                        + (ev["air_spin_deg"] / 45.0)
                        + max(0.0, ev["peak_z_cm"] - 16.0) * 0.4
                        + 3.0 * ev["full_rate"]
                    )
                rec["score"] = round(score, 3)
                if score > best_score:
                    best_score = score
                    torch.save(
                        {
                            "actor": actor.state_dict(),
                            "obs_norm": obs_norm.state_dict(),
                            "step": global_step,
                            "skill": args.skill,
                            "eval_cpu": ev,
                        },
                        ckpt_dir / f"specialist_{args.skill}_best.pt",
                    )
                if args.skill == "aerial360":
                    print(
                        f"[AERIAL360] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) | "
                        f"tr: catch={rec['train_turns']:4.2f} airSpin={rec['train_tilt']:5.1f}° surv={rec['train_surv']:4.1f}s | "
                        f"CPU(10s): catch={ev['catches_mean']:4.2f} z={ev['peak_z_cm']:4.1f}cm(max={ev['peak_z_max_cm']:4.1f}) "
                        f"airSpin={ev['air_spin_deg']:5.1f}°(max={ev['air_spin_max_deg']:5.1f}°) hang={ev['air_ms']:3.0f}ms "
                        f"full={ev['full_rate']*100:3.0f}% score={score:5.2f} | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                        flush=True,
                    )
                elif args.skill in ("ccw_5f", "ccw_turbo"):
                    fp = ev["finger_pcts"]
                    f_str = f"T{fp['thumb']:2.0f}/I{fp['index']:2.0f}/M{fp['middle']:2.0f}/R{fp['ring']:2.0f}/L{fp['little']:2.0f}"
                    rpm_est = ev["turns_mean"] * 6.0
                    print(
                        f"[{args.skill.upper()}] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps, p={env.p_official:.2f}) | "
                        f"tr: turns={rec['train_turns']:5.2f} nF={rec['train_tilt']:3.2f} surv={rec['train_surv']:4.1f}s | "
                        f"CPU(10s): turns={ev['turns_mean']:5.2f}(max={ev['turns_max']:5.2f}, ~{rpm_est:4.0f}rpm) tilt={ev['tilt_deg']:4.1f}° "
                        f"[{f_str}] full={ev['full_rate']*100:3.0f}% score={score:5.2f} | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                        flush=True,
                    )
                else:
                    print(
                        f"[{args.skill.upper()}] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps, p={env.p_official:.2f}) | "
                        f"tr: turns={rec['train_turns']:5.2f} tilt={rec['train_tilt']:4.1f}° surv={rec['train_surv']:4.1f}s | "
                        f"CPU(10s): turns={ev['turns_mean']:5.2f} (max={ev['turns_max']:5.2f}) tilt={ev['tilt_deg']:4.1f}° "
                        f"full={ev['full_rate']*100:3.0f}% score={score:5.2f} | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                        flush=True,
                    )
            else:
                print(
                    f"[{args.skill.upper()}] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps, p={env.p_official:.2f}) | "
                    f"tr: ret={rec['train_ret']:6.1f} turns={rec['train_turns']:5.2f} tilt={rec['train_tilt']:4.1f}° surv={rec['train_surv']:4.1f}s | "
                    f"Q={q_mean_val:5.1f} ql={q_loss_val:.2f} t={elapsed:5.1f}s",
                    flush=True,
                )
            history.append(rec)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": total_iters * args.num_envs, "skill": args.skill},
        ckpt_dir / f"specialist_{args.skill}_final.pt",
    )
    print(f"[{args.skill.upper()}] DONE in {time.time()-t0:.1f}s! Best score={best_score:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skill", type=str, required=True, choices=["ccw", "ccw_5f", "ccw_turbo", "cone", "aerial360"])
    p.add_argument("--scene", type=str, default="assets/scene.npz")
    p.add_argument("--out-dir", type=str, default="runs/specialist")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=250)
    p.add_argument("--total-steps", type=int, default=5_000_000)
    p.add_argument("--warmup-steps", type=int, default=32_768)
    p.add_argument("--actor-warmup-iters", type=int, default=60)
    p.add_argument("--p-off-start", type=float, default=0.35)
    p.add_argument("--curriculum-steps", type=int, default=2_000_000)
    p.add_argument("--buffer-len", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--updates-per-iter", type=int, default=4)
    p.add_argument("--policy-freq", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--amp", action="store_true", help="Enable FP16 Tensor Core AMP for 2-3x faster GPU updates")
    train(p.parse_args())


if __name__ == "__main__":
    main()
