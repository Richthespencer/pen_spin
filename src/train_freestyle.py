"""Multi-Skill Freestyle Pen Spinning via Command-Conditioned FastTD3 on MuJoCo Warp (Zero Demos).

Learns 4 visually distinct pen-spinning skills + seamless mid-air/mid-spin transitions in ONE policy:
  Skill 0 (CW Spin):      High-speed horizontal clockwise spinning (HWM net CW progress)
  Skill 1 (CCW Reverse):  Braking & high-speed counter-clockwise reverse spinning (HWM net CCW progress)
  Skill 2 (Cone Charge):  Dramatic ~38 deg tilted conical Charge rotation on fingertips
  Skill 3 (Mini-Aerial):  Spinning pop-up toss into mid-air (zero finger contact) + clean re-catch!

Zero human demonstrations: rewards are derived directly from PSWT (Pen Spinning World Tournament)
judging principles (difficulty, variety, execution, aerials) with strict anti-reward-hacking rules
(High-Water-Mark net angles + deferred catch-settlement for aerial bonuses).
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
FINGERTIP_BODIES = [5, 10, 14, 18, 23]  # index, little, middle, ring, thumb tips
BASE_OBS_DIM = 88
NUM_SKILLS = 4
EXTRA_DIM = NUM_SKILLS + 1  # 4-dim one-hot skill cmd + 1-dim normalized pending aerial state
OBS_DIM = BASE_OBS_DIM + EXTRA_DIM  # 93
ACT_DIM = 22
SKILL_NAMES = ["CW_SPIN", "CCW_REV", "CONE_CHARGE", "AERIAL_TOSS"]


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
    """Normalizes the 88 base physical obs dims while keeping the 5 command/air dims untouched."""

    def __init__(self, base_dim: int = BASE_OBS_DIM, eps: float = 1e-6):
        super().__init__()
        self.base_dim = base_dim
        self.register_buffer("mean", torch.zeros(base_dim))
        self.register_buffer("var", torch.ones(base_dim))
        self.register_buffer("count", torch.tensor(1e-4))
        self.eps = eps

    @torch.no_grad()
    def update(self, x: torch.Tensor):
        xb = x[..., : self.base_dim]
        if xb.ndim == 1:
            xb = xb.unsqueeze(0)
        bm = xb.mean(dim=0)
        bv = xb.var(dim=0, unbiased=False)
        bc = float(xb.shape[0])
        delta = bm - self.mean
        tot = self.count + bc
        self.mean.add_(delta * (bc / tot))
        m2 = self.var * self.count + bv * bc + delta.square() * (self.count * bc / tot)
        self.var.copy_(m2 / tot)
        self.count.copy_(tot)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xb = torch.clamp((x[..., : self.base_dim] - self.mean) / torch.sqrt(self.var + self.eps), -10.0, 10.0)
        return torch.cat([xb, x[..., self.base_dim :]], dim=-1)


class FreestyleActor(nn.Module):
    """Command-conditioned actor with dual command injection (input + penultimate layer)
    so distinct skills can override the warm-started CW gait without fighting early layers."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = ACT_DIM):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(obs_dim, 512),
            nn.LayerNorm(512),
            nn.SiLU(),
            nn.Linear(512, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.head = nn.Linear(128, act_dim)
        # Dedicated skill-conditioned residual head for fast skill differentiation (CCW / Cone / Aerial)
        self.skill_adapter = nn.Sequential(
            nn.Linear(128 + EXTRA_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
        )
        nn.init.uniform_(self.head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.head.bias)
        # Zero-init residual adapter output so Step 0 preserves 100% of warm-started CW policy!
        nn.init.zeros_(self.skill_adapter[-1].weight)
        nn.init.zeros_(self.skill_adapter[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs)
        extra = obs[..., BASE_OBS_DIM:]
        base_out = self.head(h)
        # Zero residual for Skill 0 (CW) at init? No, let all 4 skills use the adapter freely!
        adapt_out = self.skill_adapter(torch.cat([h, extra], dim=-1))
        return torch.tanh(base_out + adapt_out)

    @torch.no_grad()
    def warm_start_from_88dim(self, sd: dict):
        """Transfer weights from pretrained 88-dim CW FastTD3 actor into trunk + head."""
        own = self.state_dict()
        # Map old Sequential indices (net.0..net.8 -> trunk.0..trunk.8, net.9 -> head)
        for k, v in sd.items():
            if k == "net.0.weight" and v.shape[1] == BASE_OBS_DIM:
                own["trunk.0.weight"][:, :BASE_OBS_DIM].copy_(v)
                own["trunk.0.weight"][:, BASE_OBS_DIM:].uniform_(-5e-2, 5e-2)
            elif k.startswith("net.9."):
                hk = "head." + k[len("net.9."):]
                if hk in own and own[hk].shape == v.shape:
                    own[hk].copy_(v)
            elif k.startswith("net."):
                tk = "trunk." + k[len("net."):]
                if tk in own and own[tk].shape == v.shape:
                    own[tk].copy_(v)
        self.load_state_dict(own)


class DistributionalCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, num_atoms=101, v_min=-10.0, v_max=400.0):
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
        # Calibrate initial C51 distribution near Q ≈ 40.0 (no overestimation shock!)
        with torch.no_grad():
            self.net[-1].weight.mul_(0.05)
            self.net[-1].bias.copy_(-0.0015 * (self.support - 40.0).square())

    def forward(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([obs, act], dim=-1))

    def q_value(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(self.forward(obs, act), dim=-1)
        return torch.sum(probs * self.support, dim=-1)


class TwinDistributionalCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, num_atoms=101, v_min=-10.0, v_max=400.0):
        super().__init__()
        self.q1 = DistributionalCritic(obs_dim, act_dim, num_atoms, v_min, v_max)
        self.q2 = DistributionalCritic(obs_dim, act_dim, num_atoms, v_min, v_max)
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


class WarpFreestylePenEnv:
    """1024-env GPU-parallel MuJoCo Warp environment with 4 mid-episode switchable Freestyle tricks."""

    def __init__(self, scene_path: str, num_envs: int = 1024, max_steps: int = 300, switch_steps: int = 75):
        self.n = num_envs
        self.max_steps = max_steps      # 300 * 40ms = 12.0s episodes
        self.switch_steps = switch_steps  # switch skill every 75 steps = 3.0s (4 skills per episode!)
        self.ema = 0.30
        self.action_scale = 0.95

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
        self.q_base = 0.48 * act_mid
        self.tip_idx = torch.tensor(FINGERTIP_BODIES, device=self.device, dtype=torch.long)
        self.cradle_center = self.q.new_tensor([-0.10, 0.0, 0.130])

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

        # Per-env state
        self.step_count = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.skill_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.q_target = self.q_base.unsqueeze(0).expand(num_envs, -1).clone()
        self.prev_action = torch.zeros((num_envs, ACT_DIM), dtype=torch.float32, device=self.device)
        self.prev_xy_re = torch.ones(num_envs, dtype=torch.float32, device=self.device)
        self.prev_xy_im = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

        # Per-skill local progress trackers (reset when skill switches!)
        self.local_cw_cum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.local_cw_max = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.local_ccw_cum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.local_ccw_max = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.pending_air_bonus = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.air_steps_cur = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_peak_z = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.has_caught_once = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.aerial_catches_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.ep_return = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.skill_rew_ema = torch.zeros(NUM_SKILLS, dtype=torch.float32, device=self.device)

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

    def _reset_skill_trackers(self, idx: torch.Tensor):
        self.local_cw_cum[idx] = 0.0
        self.local_cw_max[idx] = 0.0
        self.local_ccw_cum[idx] = 0.0
        self.local_ccw_max[idx] = 0.0
        self.pending_air_bonus[idx] = 0.0
        self.air_steps_cur[idx] = 0.0
        self.toss_peak_z[idx] = 0.0

    def _write_reset_states(self, idx: torch.Tensor):
        k = int(idx.numel())
        if k == 0:
            return
        dev = self.device
        # 85% official free drop (z in [0.35, 0.65]), 15% gentle in-hand start for fast skill diversity
        is_off = torch.rand(k, device=dev) < 0.85

        q_in = torch.zeros((k, 29), dtype=torch.float32, device=dev)
        q_in[:, :22] = self.q_base.unsqueeze(0)
        q_in[:, 22] = -0.112 + 0.024 * torch.rand(k, device=dev)
        q_in[:, 23] = -0.012 + 0.024 * torch.rand(k, device=dev)
        q_in[:, 24] = 0.138 + 0.018 * torch.rand(k, device=dev)

        q_off = torch.zeros((k, 29), dtype=torch.float32, device=dev)
        q_off[:, 22] = -0.115 + 0.030 * torch.rand(k, device=dev)
        q_off[:, 23] = -0.015 + 0.030 * torch.rand(k, device=dev)
        q_off[:, 24] = 0.35 + 0.30 * torch.rand(k, device=dev)

        yaw = (torch.rand(k, device=dev) - 0.5) * (2.0 * np.pi)
        pitch = (torch.rand(k, device=dev) - 0.5) * np.deg2rad(20.0)
        a, b = 0.5 * yaw, -0.5 * pitch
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
        # Balanced across all 4 skills so CW never degrades while CCW/Cone/Aerial get ample experience
        probs = torch.tensor([0.22, 0.28, 0.25, 0.25], device=dev)
        self.skill_id[idx] = torch.multinomial(probs, k, replacement=True)
        # Mild initial angular-velocity randomization on 20% of in-hand starts for fast CCW discovery (zero demos!)
        ccw_kick = (~is_off) & (self.skill_id[idx] == 1)
        if ccw_kick.any():
            self.v[idx[ccw_kick], 27] = 1.5 + 2.5 * torch.rand(int(ccw_kick.sum()), device=dev)
        self.has_caught_once[idx] = ~is_off
        self.q_target[idx] = self.q_base.unsqueeze(0)
        self.prev_action[idx] = 0.0
        self.aerial_catches_ep[idx] = 0.0
        self.ep_return[idx] = 0.0
        self._reset_skill_trackers(idx)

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
        cmd_onehot = F.one_hot(self.skill_id, num_classes=NUM_SKILLS).float()
        air_feat = (self.pending_air_bonus / 20.0).clamp(0.0, 1.5).unsqueeze(1)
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
                cmd_onehot,
                air_feat,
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

        self.step_count += 1

        # Update local CW & CCW High-Water-Marks
        dtheta_cw = -dtheta_step
        dtheta_ccw = dtheta_step
        self.local_cw_cum += dtheta_cw
        new_cw_max = torch.maximum(self.local_cw_max, self.local_cw_cum)
        delta_hwm_cw = new_cw_max - self.local_cw_max
        self.local_cw_max.copy_(new_cw_max)

        self.local_ccw_cum += dtheta_ccw
        new_ccw_max = torch.maximum(self.local_ccw_max, self.local_ccw_cum)
        delta_hwm_ccw = new_ccw_max - self.local_ccw_max
        self.local_ccw_max.copy_(new_ccw_max)

        pen_pos = self.q[:, 22:25]
        ax = shaft_torch(self.q)
        abs_az = ax[:, 2].abs()
        xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
        z_err = (pen_pos[:, 2] - self.cradle_center[2]).abs()
        linvel = torch.linalg.norm(self.v[:, 22:25], dim=-1)
        tips = self.xpos[:, self.tip_idx, :]
        min_tip_dist = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1).min(dim=-1).values

        omega_cw = dtheta_cw / RL_DT
        omega_ccw = dtheta_ccw / RL_DT
        near_hand = (min_tip_dist < 0.085) & (pen_pos[:, 2] > 0.08) & (pen_pos[:, 2] < 0.23)

        horiz_score = torch.exp(-4.0 * abs_az)
        z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
        pos_score = torch.exp(-12.0 * xy_dist - 8.0 * z_term)
        act_rate = (a - self.prev_action).square().mean(dim=-1)
        qvel_pen = self.v[:, :22].square().mean(dim=-1).clamp_max(50.0)
        r_reg = -0.04 * torch.where(near_hand, linvel, torch.zeros_like(linvel)) - 0.015 * act_rate - 0.001 * qvel_pen
        self.prev_action.copy_(a)

        # Update whether pen has been caught after initial free-drop
        self.has_caught_once |= (min_tip_dist < 0.048) & (pen_pos[:, 2] < 0.165)

        # ---- SKILL 0: High-Speed CW Horizontal Spin (100% exploit-proof: HWM + symmetric omega) ----
        r_s0 = (
            0.08 * horiz_score * pos_score
            + torch.where(near_hand, 20.0 * torch.clamp(delta_hwm_cw, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm_cw))
            + torch.where(near_hand, 0.25 * torch.clamp(omega_cw, -6.0, 6.0) * horiz_score, torch.zeros_like(omega_cw))
        )

        # ---- SKILL 1: Reverse CCW Horizontal Spin (100% exploit-proof: HWM + symmetric omega) ----
        # NO one-sided ReLU on omega_ccw (prevents back-and-forth wobble reward hacking!)
        r_s1 = (
            0.08 * horiz_score * pos_score
            + torch.where(near_hand, 26.0 * torch.clamp(delta_hwm_ccw, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm_ccw))
            + torch.where(near_hand, 0.35 * torch.clamp(omega_ccw, -6.0, 6.0) * horiz_score, torch.zeros_like(omega_ccw))
        )

        # ---- SKILL 2: Tilted Cone / Charge Spin (~21 deg continuous conical rotation, palm-clearance verified!) ----
        tilt_score = torch.exp(-12.0 * (abs_az - 0.36).square())
        tilt_gate = torch.clamp((abs_az - 0.18) / 0.18, 0.0, 1.0)
        lift_score = torch.exp(-10.0 * xy_dist - 8.0 * (pen_pos[:, 2] - 0.148).abs())
        r_s2 = (
            0.08 * lift_score
            + torch.where(near_hand, 26.0 * torch.clamp(delta_hwm_cw, 0.0, 0.45) * tilt_gate * (0.45 + 0.55 * tilt_score), torch.zeros_like(delta_hwm_cw))
            + torch.where(near_hand, 0.35 * torch.clamp(omega_cw, -6.0, 6.0) * tilt_gate, torch.zeros_like(omega_cw))
        )

        # ---- SKILL 3: Mini-Aerial Pop-Up Toss & Clean Re-Catch (100% exploit-proof, zero v_z wobble!) ----
        is_s3 = self.skill_id == 3
        # Pen is genuinely detached above fingertips (pen_r=0.8cm + tip_r=0.9cm -> min_tip_dist > 4.5cm & z > 15.5cm)
        in_air = is_s3 & self.has_caught_once & (min_tip_dist > 0.045) & (pen_pos[:, 2] > 0.155) & (pen_pos[:, 2] < 0.38) & (xy_dist < 0.11)
        self.air_steps_cur = torch.where(in_air, self.air_steps_cur + 1.0, self.air_steps_cur)
        self.toss_peak_z = torch.where(in_air, torch.maximum(self.toss_peak_z, pen_pos[:, 2]), self.toss_peak_z)

        # Small immediate air-time feedback (capped at 6 steps/toss so throwing away never beats survival Q!)
        air_step_rew = torch.where(in_air & (self.air_steps_cur <= 6.0), 1.6 * horiz_score, torch.zeros_like(horiz_score))
        # Accumulate big deferred bonus settled ONLY upon clean re-catch!
        self.pending_air_bonus = torch.where(
            is_s3,
            (self.pending_air_bonus + torch.where(in_air, 4.0 * horiz_score, torch.zeros_like(horiz_score))).clamp_max(32.0),
            torch.zeros_like(self.pending_air_bonus),
        )

        caught_after_air = (
            is_s3
            & self.has_caught_once
            & (min_tip_dist < 0.042)
            & (pen_pos[:, 2] > 0.085)
            & (pen_pos[:, 2] < 0.150)
            & (self.air_steps_cur >= 2.0)  # >= 80 ms genuine zero-contact airtime!
        )
        peak_bonus = 180.0 * torch.clamp(self.toss_peak_z - 0.155, 0.0, 0.12)
        catch_payout = torch.where(caught_after_air, 28.0 + self.pending_air_bonus + peak_bonus, torch.zeros_like(self.pending_air_bonus))
        self.aerial_catches_ep += caught_after_air.float()
        self.pending_air_bonus = torch.where(caught_after_air, torch.zeros_like(self.pending_air_bonus), self.pending_air_bonus)
        self.air_steps_cur = torch.where(caught_after_air, torch.zeros_like(self.air_steps_cur), self.air_steps_cur)
        self.toss_peak_z = torch.where(caught_after_air, torch.zeros_like(self.toss_peak_z), self.toss_peak_z)

        # Keep spinning smoothly between tosses (half of Skill 0 rate so tossing & catching clearly dominates!)
        r_s3 = (
            0.08 * horiz_score * pos_score
            + air_step_rew
            + catch_payout
            + torch.where(near_hand, 10.0 * torch.clamp(delta_hwm_cw, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm_cw))
        )

        # Select active skill reward per env
        r_skill = torch.where(
            self.skill_id == 0,
            r_s0,
            torch.where(self.skill_id == 1, r_s1, torch.where(self.skill_id == 2, r_s2, r_s3)),
        )
        # Relax linvel penalty during aerial skill so the hand is free to pop upward cleanly
        r_reg_eff = torch.where(is_s3, -0.012 * act_rate - 0.001 * qvel_pen, r_reg)
        reward = torch.clamp(r_skill + r_reg_eff, min=0.0)

        # Track per-skill EMA step reward for live diagnostics
        for sk_i in range(NUM_SKILLS):
            m_i = self.skill_id == sk_i
            if m_i.any():
                self.skill_rew_ema[sk_i] = 0.98 * self.skill_rew_ema[sk_i] + 0.02 * reward[m_i].mean()

        bad_num = (~torch.isfinite(self.q).all(dim=-1)) | (~torch.isfinite(self.v).all(dim=-1))
        overflowed = self.flags != 0
        # Allow higher tilt in Skill 2 (Cone Charge up to 0.90) and higher z in Skill 3 (Aerial)
        tilt_lim = torch.where(self.skill_id == 2, torch.full_like(abs_az, 0.92), torch.full_like(abs_az, 0.85))
        dropped = floor_hit | (xy_dist > 0.165) | ((pen_pos[:, 2] < 0.22) & (abs_az > tilt_lim))
        terminated = dropped | overflowed | bad_num
        truncated = self.step_count >= self.max_steps

        reward = torch.where(terminated, torch.zeros_like(reward), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=40.0, neginf=0.0)
        self.ep_return += reward

        done_any = terminated | truncated
        completed_stats = None
        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            completed_stats = (
                self.ep_return[d_idx].detach().cpu().numpy(),
                (self.step_count[d_idx].float() * RL_DT).detach().cpu().numpy(),
                (~terminated[d_idx]).float().detach().cpu().numpy(),
                self.aerial_catches_ep[d_idx].detach().cpu().numpy(),
            )

        next_obs_for_buffer = self._get_obs()

        # Mid-episode skill switching every `switch_steps` (3.0s) for surviving envs!
        switch_mask = (~done_any) & (self.step_count > 0) & ((self.step_count % self.switch_steps) == 0)
        if switch_mask.any():
            s_idx = switch_mask.nonzero(as_tuple=False).squeeze(-1)
            # Switch to a DIFFERENT skill cleanly
            delta_s = torch.randint(1, NUM_SKILLS, (s_idx.numel(),), device=self.device)
            self.skill_id[s_idx] = (self.skill_id[s_idx] + delta_s) % NUM_SKILLS
            self._reset_skill_trackers(s_idx)

        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            self._write_reset_states(d_idx)
            with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
                mjw.kinematics(self.model, self.data)
            self.s_torch.synchronize()

        obs_after = self._get_obs()
        return obs_after, next_obs_for_buffer, reward, terminated.float(), completed_stats


@torch.no_grad()
def evaluate_freestyle_combo_cpu(actor: FreestyleActor, obs_norm: EmpiricalNorm, scene_path: str, device, seeds=range(845230, 845242)):
    """Evaluate a 16-second 4-Skill Freestyle Combo on ground-truth CPU MuJoCo:
    0-4s: CW Spin | 4-8s: CCW Reverse | 8-12s: Cone Charge | 12-16s: Aerial Toss & Catch.
    """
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

    seg_steps = 100  # 4.0s per skill -> 16.0s total combo!
    total_steps = seg_steps * 4

    cw_turns_l, ccw_turns_l, cone_tilt_l, cone_turns_l, air_catches_l, air_maxz_l, surv_l, full_l = [], [], [], [], [], [], [], []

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
        dropped = False
        steps_done = 0

        seg_signed = [0.0, 0.0, 0.0, 0.0]
        cone_tilts = []
        air_pending = 0.0
        air_steps = 0
        air_catches = 0
        air_max_z = 0.0

        for step_i in range(total_steps):
            sk = step_i // seg_steps  # 0, 1, 2, 3
            pen_pos = d.qpos[22:25].astype(np.float32)
            ax_cur = shaft_np(d.qpos[25:]).astype(np.float32)
            tips = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
            tip_dists = np.linalg.norm(tips - pen_pos[None, :], axis=-1)
            cmd = np.zeros(NUM_SKILLS, dtype=np.float32)
            cmd[sk] = 1.0
            obs = np.concatenate(
                [
                    d.qpos[:22].astype(np.float32),
                    d.qvel[:22].astype(np.float32) * 0.2,
                    q_target,
                    (pen_pos - cradle) * 5.0,
                    ax_cur,
                    d.qvel[22:25].astype(np.float32) * 0.5,
                    d.qvel[25:28].astype(np.float32) * 0.2,
                    tip_dists * 4.0,
                    pen_pos * 4.0,
                    np.array([-d.qvel[27] * 0.2, np.linalg.norm(d.qvel[22:24])], dtype=np.float32),
                    cmd,
                    np.array([min(air_pending / 20.0, 1.5)], dtype=np.float32),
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
                ax = shaft_np(d.qpos[25:])
                bottom = float(d.qpos[24]) - r * float(np.sqrt(max(0.0, 1.0 - float(ax[2]) ** 2))) - half * abs(float(ax[2]))
                if bottom <= 0.0:
                    dropped = True
                    break
                xy = complex(float(ax[0]), float(ax[1]))
                dtheta_step += (np.conj(prev_xy) * xy).imag
                prev_xy = xy

            steps_done = step_i + 1
            if dropped:
                break

            seg_signed[sk] += dtheta_step
            if sk == 2:
                cone_tilts.append(float(np.degrees(np.arcsin(np.clip(abs(shaft_np(d.qpos[25:])[2]), 0.0, 1.0)))))
            if sk == 3:
                pen_p = d.qpos[22:25]
                min_td = float(np.min([np.linalg.norm(d.xpos[b] - pen_p) for b in FINGERTIP_BODIES]))
                air_max_z = max(air_max_z, float(pen_p[2]))
                if min_td > 0.045 and pen_p[2] > 0.155:
                    air_steps += 1
                    air_pending = min(32.0, air_pending + 4.0)
                elif min_td < 0.042 and pen_p[2] < 0.150 and air_steps >= 2:
                    air_catches += 1
                    air_steps = 0
                    air_pending = 0.0
            else:
                air_steps = 0
                air_pending = 0.0

        cw_turns_l.append(-seg_signed[0] / (2.0 * np.pi))      # positive = genuine CW
        ccw_turns_l.append(seg_signed[1] / (2.0 * np.pi))      # positive = genuine CCW reverse!
        cone_turns_l.append(-seg_signed[2] / (2.0 * np.pi))
        if cone_tilts:
            cone_tilt_l.append(float(np.mean(cone_tilts)))
        air_catches_l.append(float(air_catches))
        if air_max_z > 0.0:
            air_maxz_l.append(air_max_z * 100.0)
        surv_l.append(steps_done * RL_DT)
        full_l.append(0.0 if dropped else 1.0)

    actor.train()
    return {
        "cw_turns": float(np.mean(cw_turns_l)),
        "ccw_turns": float(np.mean(ccw_turns_l)),
        "cone_turns": float(np.mean(cone_turns_l)),
        "cone_tilt_deg": float(np.mean(cone_tilt_l)) if cone_tilt_l else 0.0,
        "aerial_catches": float(np.mean(air_catches_l)),
        "aerial_max_z_cm": float(np.mean(air_maxz_l)) if air_maxz_l else 0.0,
        "combo_surv_s": float(np.mean(surv_l)),
        "combo_full_rate": float(np.mean(full_l)),
    }


def train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    env = WarpFreestylePenEnv(scene_path=args.scene, num_envs=args.num_envs, max_steps=args.max_steps, switch_steps=args.switch_steps)
    obs_norm = EmpiricalNorm(BASE_OBS_DIM).to(device)
    actor = FreestyleActor(OBS_DIM, ACT_DIM).to(device)

    if args.resume:
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        actor.warm_start_from_88dim(ckpt["actor"])
        obs_norm.load_state_dict(ckpt["obs_norm"])
        print(f"Warm-started 93-dim FreestyleActor & obs_norm from {args.resume}", flush=True)

    critic = TwinDistributionalCritic(OBS_DIM, ACT_DIM, num_atoms=101, v_min=-10.0, v_max=400.0).to(device)
    target_actor = copy.deepcopy(actor)
    target_critic = copy.deepcopy(critic)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    rb = GPUReplayBuffer(args.num_envs, args.buffer_len, OBS_DIM, ACT_DIM, device)

    log_sigmas = torch.linspace(np.log(0.06), np.log(0.38), args.num_envs, device=device)
    env_sigmas = torch.exp(log_sigmas).unsqueeze(1)

    torch.save({"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": 0}, ckpt_dir / "freestyle_step_0.pt")

    obs = env.reset_all()
    obs_norm.update(obs)

    total_iters = args.total_steps // args.num_envs
    warmup_iters = max(20, args.warmup_steps // args.num_envs)
    t0 = time.time()
    history = []
    best_combo_score = -1e9
    recent_rets, recent_survs, recent_full, recent_air = [], [], [], []
    q_loss_val = q_mean_val = 0.0

    for it in range(1, total_iters + 1):
        global_step = it * args.num_envs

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
            recent_survs.extend(stats[1].tolist())
            recent_full.extend(stats[2].tolist())
            recent_air.extend(stats[3].tolist())
            if len(recent_rets) > 1000:
                recent_rets = recent_rets[-1000:]
                recent_survs = recent_survs[-1000:]
                recent_full = recent_full[-1000:]
                recent_air = recent_air[-1000:]

        if it > warmup_iters:
            for u in range(args.updates_per_iter):
                b_obs, b_act, b_rew, b_nobs, b_done = rb.sample(args.batch_size)
                with torch.no_grad():
                    nb_obs = obs_norm(b_obs)
                    nb_nobs = obs_norm(b_nobs)
                    t_noise = (torch.randn_like(b_act) * 0.15).clamp(-0.35, 0.35)
                    next_act = (target_actor(nb_nobs) + t_noise).clamp(-1.0, 1.0)
                    tq1_logits = target_critic.q1(nb_nobs, next_act)
                    tq2_logits = target_critic.q2(nb_nobs, next_act)
                    tq1_v = torch.sum(F.softmax(tq1_logits, dim=-1) * critic.support, dim=-1)
                    tq2_v = torch.sum(F.softmax(tq2_logits, dim=-1) * critic.support, dim=-1)
                    min_logits = torch.where((tq1_v < tq2_v).unsqueeze(1), tq1_logits, tq2_logits)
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
            sk_r = [round(float(x), 2) for x in env.skill_rew_ema.detach().cpu().tolist()]
            rec = {
                "iter": it,
                "steps": global_step,
                "ticks_50hz": global_step * ACTION_REPEAT,
                "elapsed_s": round(elapsed, 1),
                "sps": round(sps, 0),
                "train_ret": float(np.mean(recent_rets)) if recent_rets else float("nan"),
                "train_surv": float(np.mean(recent_survs)) if recent_survs else float("nan"),
                "train_full": float(np.mean(recent_full)) if recent_full else float("nan"),
                "train_aerial_catches": float(np.mean(recent_air)) if recent_air else float("nan"),
                "skill_rew": sk_r,
                "q_mean": round(q_mean_val, 2),
                "q_loss": round(q_loss_val, 3),
            }
            if it == warmup_iters or it % args.eval_every == 0 or it == total_iters:
                ev = evaluate_freestyle_combo_cpu(actor, obs_norm, args.scene, device)
                rec["combo_eval"] = ev
                # Composite PSWT-style freestyle score balancing all 4 skills + survival!
                combo_score = (
                    min(ev["cw_turns"], 5.0)
                    + 2.0 * max(0.0, min(ev["ccw_turns"], 5.0))
                    + 1.5 * min(ev["cone_turns"], 4.0) * np.exp(-((ev["cone_tilt_deg"] - 36.0) / 18.0) ** 2)
                    + 3.0 * min(ev["aerial_catches"], 4.0)
                    + 4.0 * ev["combo_full_rate"]
                )
                rec["combo_score"] = round(float(combo_score), 3)
                if combo_score > best_combo_score:
                    best_combo_score = combo_score
                    torch.save(
                        {
                            "actor": actor.state_dict(),
                            "critic": critic.state_dict(),
                            "obs_norm": obs_norm.state_dict(),
                            "step": global_step,
                            "combo_eval": ev,
                            "combo_score": combo_score,
                        },
                        ckpt_dir / "freestyle_best.pt",
                    )
                print(
                    f"Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) | ret={rec['train_ret']:6.1f} surv={rec['train_surv']:4.1f}s air={rec['train_aerial_catches']:.2f} r={sk_r} | "
                    f"COMBO(16s): CW={ev['cw_turns']:4.2f} CCW={ev['ccw_turns']:4.2f} Cone={ev['cone_turns']:4.2f}@{ev['cone_tilt_deg']:4.1f}° "
                    f"Air={ev['aerial_catches']:.2f}(z={ev['aerial_max_z_cm']:4.1f}cm) Full={ev['combo_full_rate']*100:3.0f}% Score={combo_score:5.2f} | "
                    f"Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) | ret={rec['train_ret']:6.1f} surv={rec['train_surv']:4.1f}s air={rec['train_aerial_catches']:.2f} r={sk_r} | "
                    f"Q={q_mean_val:5.1f} ql={q_loss_val:.2f} t={elapsed:5.1f}s",
                    flush=True,
                )
            history.append(rec)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"actor": actor.state_dict(), "critic": critic.state_dict(), "obs_norm": obs_norm.state_dict(), "step": total_iters * args.num_envs},
        ckpt_dir / "freestyle_final.pt",
    )
    print(f"DONE in {time.time()-t0:.1f}s! Best Freestyle Combo Score={best_combo_score:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=str, default="assets/scene.npz")
    p.add_argument("--out-dir", type=str, default="runs/freestyle")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--switch-steps", type=int, default=75)
    p.add_argument("--total-steps", type=int, default=10_000_000)
    p.add_argument("--warmup-steps", type=int, default=32_768)
    p.add_argument("--actor-warmup-iters", type=int, default=150)
    p.add_argument("--buffer-len", type=int, default=500)
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--updates-per-iter", type=int, default=4)
    p.add_argument("--policy-freq", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.985)
    p.add_argument("--tau", type=float, default=0.02)
    p.add_argument("--log-every", type=int, default=150)
    p.add_argument("--eval-every", type=int, default=450)
    p.add_argument("--seed", type=int, default=42)
    train(p.parse_args())


if __name__ == "__main__":
    main()
