"""Unified 3-Skill Freestyle Pen-Spinning Policy (Command-Conditioned FastTD3 + Multi-Teacher DAgger).

Unifies 3 proven, high-speed, zero-demo pure-RL specialists into ONE single 92-dim neural network:
  Skill 0 (CW_SPIN):      fasttd3_hwm_v2_best.pt          (75 RPM horizontal CW spin, ~4.8 turns / 4s)
  Skill 1 (CONE_CHARGE):  specialist_cone_best.pt         (21° tilted conical spin, ~3.5-4.0 turns / 4s)
  Skill 2 (AERIAL_360):   specialist_aerial360_best.pt    (High-spinning aerial toss & catch, 5-8 catches / 4s)

Uses 1,024-env GPU MuJoCo Warp rollouts with mid-episode skill switching every 4.0s, FP16 Tensor Core AMP,
and Online DAgger + C51 FastTD3 Q-refinement so all 3 skills execute at full speed AND transition seamlessly!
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

from train_freestyle import (
    ACT_DIM,
    ACTION_REPEAT,
    BASE_OBS_DIM,
    CONTROL_HZ,
    FINGERTIP_BODIES,
    RL_DT,
    EmpiricalNorm,
    FreestyleActor as LegacyFreestyle4Actor,
    GPUReplayBuffer,
    TwinDistributionalCritic,
    shaft_np,
    shaft_torch,
)
from train_specialist import Actor as SpecialistActor, EmpiricalNorm as SpecialistObsNorm

NUM_SKILLS = 3
EXTRA_DIM = NUM_SKILLS + 1  # 3-dim one-hot skill cmd + 1-dim normalized pending air state
OBS_DIM = BASE_OBS_DIM + EXTRA_DIM  # 92
SKILL_NAMES = ["CW_SPIN", "CONE_CHARGE", "AERIAL_360"]


class Freestyle3Actor(nn.Module):
    """Unified 92-dim 3-skill Freestyle policy with dual command injection (trunk + skill_adapter)."""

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
        self.skill_adapter = nn.Sequential(
            nn.Linear(128 + EXTRA_DIM, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
        )
        nn.init.uniform_(self.head.weight, -3e-3, 3e-3)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.skill_adapter[-1].weight)
        nn.init.zeros_(self.skill_adapter[-1].bias)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        h = self.trunk(obs)
        extra = obs[..., BASE_OBS_DIM:]
        return torch.tanh(self.head(h) + self.skill_adapter(torch.cat([h, extra], dim=-1)))

    @torch.no_grad()
    def warm_start_from_88dim(self, sd: dict):
        own = self.state_dict()
        for k, v in sd.items():
            if k == "net.0.weight" and v.shape[1] == BASE_OBS_DIM:
                own["trunk.0.weight"][:, :BASE_OBS_DIM].copy_(v)
                own["trunk.0.weight"][:, BASE_OBS_DIM:].uniform_(-4e-2, 4e-2)
            elif k.startswith("net.9."):
                hk = "head." + k[len("net.9."):]
                if hk in own and own[hk].shape == v.shape:
                    own[hk].copy_(v)
            elif k.startswith("net."):
                tk = "trunk." + k[len("net."):]
                if tk in own and own[tk].shape == v.shape:
                    own[tk].copy_(v)
        self.load_state_dict(own)


class Teacher3Ensemble(nn.Module):
    """Wraps our 3 proven pure-RL teachers with each teacher's exact obs normalization."""

    def __init__(self, cw_path: str, cone_path: str, aerial_path: str, device: torch.device):
        super().__init__()
        self.device = device
        self.teachers_88 = nn.ModuleList()
        self.norms_88 = nn.ModuleList()
        for p in (cw_path, cone_path):
            ck = torch.load(p, map_location=device, weights_only=False)
            act = SpecialistActor(BASE_OBS_DIM, ACT_DIM).to(device)
            act.load_state_dict(ck["actor"])
            act.eval()
            nm = SpecialistObsNorm(BASE_OBS_DIM).to(device)
            nm.load_state_dict(ck["obs_norm"])
            nm.eval()
            self.teachers_88.append(act)
            self.norms_88.append(nm)

        # Aerial 360° teacher is a 93-dim LegacyFreestyle4Actor expecting cmd=[0,0,0,1] + air_feat
        ck_a = torch.load(aerial_path, map_location=device, weights_only=False)
        self.aerial_actor = LegacyFreestyle4Actor(BASE_OBS_DIM + 5, ACT_DIM).to(device)
        self.aerial_actor.load_state_dict(ck_a["actor"])
        self.aerial_actor.eval()
        self.aerial_norm = EmpiricalNorm(BASE_OBS_DIM).to(device)
        self.aerial_norm.load_state_dict(ck_a["obs_norm"])
        self.aerial_norm.eval()
        self.register_buffer("cmd_s3_legacy", torch.tensor([0.0, 0.0, 0.0, 1.0], device=device))

        for param in self.parameters():
            param.requires_grad_(False)

    @torch.no_grad()
    def act(self, raw_obs_92: torch.Tensor) -> torch.Tensor:
        skill_id = raw_obs_92[:, BASE_OBS_DIM : BASE_OBS_DIM + NUM_SKILLS].argmax(dim=-1)
        base_88 = raw_obs_92[:, :BASE_OBS_DIM]
        out = torch.zeros((raw_obs_92.shape[0], ACT_DIM), dtype=torch.float32, device=raw_obs_92.device)

        for k in (0, 1):
            m = skill_id == k
            if m.any():
                out[m] = self.teachers_88[k](self.norms_88[k](base_88[m]))

        m2 = skill_id == 2
        if m2.any():
            n2 = int(m2.sum())
            air_feat = raw_obs_92[m2, BASE_OBS_DIM + NUM_SKILLS : BASE_OBS_DIM + NUM_SKILLS + 1]
            cmd4 = self.cmd_s3_legacy.unsqueeze(0).expand(n2, -1)
            obs_93 = torch.cat([base_88[m2], cmd4, air_feat], dim=-1)
            out[m2] = self.aerial_actor(self.aerial_norm(obs_93))

        return out


class WarpFreestyle3Env:
    """1024-env GPU MuJoCo Warp environment with 3 mid-episode switchable high-speed Freestyle skills."""

    def __init__(self, scene_path: str, num_envs: int = 1024, max_steps: int = 300, switch_steps: int = 100):
        self.n = num_envs
        self.max_steps = max_steps        # 300 * 40ms = 12.0s (all 3 skills in one episode!)
        self.switch_steps = switch_steps  # switch every 4.0s
        self.ema = 0.30
        self.action_scale = 0.95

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
        self.q_base = 0.48 * 0.5 * (self.act_low + self.act_high)
        self.tip_idx = torch.tensor(FINGERTIP_BODIES, device=self.device, dtype=torch.long)
        self.cradle_center = self.q.new_tensor([-0.10, 0.0, 0.130])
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
        self.skill_id = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.q_target = self.q_base.unsqueeze(0).expand(num_envs, -1).clone()
        self.prev_action = torch.zeros((num_envs, ACT_DIM), dtype=torch.float32, device=self.device)
        self.prev_xy_re = torch.ones(num_envs, dtype=torch.float32, device=self.device)
        self.prev_xy_im = torch.zeros(num_envs, dtype=torch.float32, device=self.device)

        self.local_cw_cum = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.local_cw_max = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.has_caught_once = torch.zeros(num_envs, dtype=torch.bool, device=self.device)
        self.pending_air_bonus = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.air_steps_cur = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_peak_z = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.toss_air_spin = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
        self.aerial_catches_ep = torch.zeros(num_envs, dtype=torch.float32, device=self.device)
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

    def _reset_skill_trackers(self, idx: torch.Tensor):
        self.local_cw_cum[idx] = 0.0
        self.local_cw_max[idx] = 0.0
        self.pending_air_bonus[idx] = 0.0
        self.air_steps_cur[idx] = 0.0
        self.toss_peak_z[idx] = 0.0
        self.toss_air_spin[idx] = 0.0

    def _write_reset_states(self, idx: torch.Tensor):
        k = int(idx.numel())
        if k == 0:
            return
        dev = self.device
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
        self.skill_id[idx] = torch.randint(0, NUM_SKILLS, (k,), device=dev)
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
        dtheta_cw = -dtheta_step
        self.local_cw_cum += dtheta_cw
        new_cw_max = torch.maximum(self.local_cw_max, self.local_cw_cum)
        delta_hwm_cw = new_cw_max - self.local_cw_max
        self.local_cw_max.copy_(new_cw_max)

        pen_pos = self.q[:, 22:25]
        ax = shaft_torch(self.q)
        abs_az = ax[:, 2].abs()
        xy_dist = torch.linalg.norm(pen_pos[:, :2] - self.cradle_center[:2].unsqueeze(0), dim=-1)
        z_err = (pen_pos[:, 2] - self.cradle_center[2]).abs()
        linvel = torch.linalg.norm(self.v[:, 22:25], dim=-1)
        tips = self.xpos[:, self.tip_idx, :]
        min_tip_dist = torch.linalg.norm(tips - pen_pos.unsqueeze(1), dim=-1).min(dim=-1).values
        omega_cw = dtheta_cw / RL_DT
        near_hand = (min_tip_dist < 0.085) & (pen_pos[:, 2] > 0.08) & (pen_pos[:, 2] < 0.23)

        horiz_score = torch.exp(-4.0 * abs_az)
        z_term = torch.where(pen_pos[:, 2] < 0.24, z_err, torch.zeros_like(z_err))
        pos_score = torch.exp(-12.0 * xy_dist - 8.0 * z_term)
        act_rate = (a - self.prev_action).square().mean(dim=-1)
        qvel_pen = self.v[:, :22].square().mean(dim=-1).clamp_max(50.0)
        r_reg = -0.04 * torch.where(near_hand, linvel, torch.zeros_like(linvel)) - 0.015 * act_rate - 0.001 * qvel_pen
        self.prev_action.copy_(a)
        self.has_caught_once |= (min_tip_dist < 0.045) & (pen_pos[:, 2] < 0.162)

        # ---- Skill 0: High-Speed CW Horizontal Spin ----
        r_s0 = (
            0.10 * horiz_score * pos_score
            + torch.where(near_hand, 22.0 * torch.clamp(delta_hwm_cw, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm_cw))
            + torch.where(near_hand, 0.30 * torch.clamp(omega_cw, -6.0, 6.0) * horiz_score, torch.zeros_like(omega_cw))
        )

        # ---- Skill 1: 21° Tilted Conical Spin (Cone Charge) ----
        xy_cone = torch.linalg.norm(pen_pos[:, :2] - self.cone_target[:2].unsqueeze(0), dim=-1)
        z_cone = (pen_pos[:, 2] - self.cone_target[2]).abs()
        cone_pos = torch.exp(-10.0 * xy_cone - 8.0 * torch.where(pen_pos[:, 2] < 0.24, z_cone, torch.zeros_like(z_cone)))
        tilt_score = torch.exp(-12.0 * (abs_az - 0.36).square())
        tilt_gate = torch.clamp((abs_az - 0.18) / 0.18, 0.0, 1.0)
        r_s1 = (
            0.08 * cone_pos
            + torch.where(near_hand, 26.0 * torch.clamp(delta_hwm_cw, 0.0, 0.45) * tilt_gate * (0.45 + 0.55 * tilt_score), torch.zeros_like(delta_hwm_cw))
            + torch.where(near_hand, 0.35 * torch.clamp(omega_cw, -6.0, 6.0) * tilt_gate, torch.zeros_like(omega_cw))
        )

        # ---- Skill 2: Aerial 360° High-Spinning Toss & Clean Re-Catch ----
        is_s2 = self.skill_id == 2
        in_air = is_s2 & self.has_caught_once & (min_tip_dist > 0.045) & (pen_pos[:, 2] > 0.155) & (pen_pos[:, 2] < 0.60) & (xy_dist < 0.13)
        self.air_steps_cur = torch.where(in_air, self.air_steps_cur + 1.0, self.air_steps_cur)
        self.toss_peak_z = torch.where(in_air, torch.maximum(self.toss_peak_z, pen_pos[:, 2]), self.toss_peak_z)
        self.toss_air_spin = torch.where(in_air, self.toss_air_spin + dtheta_cw, self.toss_air_spin)
        self.pending_air_bonus = torch.where(
            is_s2,
            (self.pending_air_bonus + torch.where(in_air, 4.0 * horiz_score, torch.zeros_like(horiz_score))).clamp_max(32.0),
            torch.zeros_like(self.pending_air_bonus),
        )
        h_live = torch.clamp(pen_pos[:, 2] - 0.155, 0.0, 0.30)
        air_step_rew = torch.where(
            in_air & (self.air_steps_cur <= 14.0),
            horiz_score * (2.0 + 16.0 * h_live + 1.0 * torch.clamp(omega_cw.abs() / 5.0, 0.0, 2.5)),
            torch.zeros_like(horiz_score),
        )
        caught_after_air = (
            is_s2
            & self.has_caught_once
            & (min_tip_dist < 0.042)
            & (pen_pos[:, 2] > 0.085)
            & (pen_pos[:, 2] < 0.152)
            & (self.air_steps_cur >= 2.0)
        )
        h_gain = torch.clamp(self.toss_peak_z - 0.155, 0.0, 0.30)
        spin_turns = torch.clamp(self.toss_air_spin.abs() / (2.0 * np.pi), 0.0, 1.5)
        catch_payout = torch.where(
            caught_after_air,
            18.0 + 260.0 * h_gain + 110.0 * spin_turns + 480.0 * h_gain * spin_turns,
            torch.zeros_like(h_gain),
        )
        self.aerial_catches_ep += caught_after_air.float()
        self.air_steps_cur = torch.where(caught_after_air, torch.zeros_like(self.air_steps_cur), self.air_steps_cur)
        self.pending_air_bonus = torch.where(caught_after_air, torch.zeros_like(self.pending_air_bonus), self.pending_air_bonus)
        self.toss_peak_z = torch.where(caught_after_air, torch.zeros_like(self.toss_peak_z), self.toss_peak_z)
        self.toss_air_spin = torch.where(caught_after_air, torch.zeros_like(self.toss_air_spin), self.toss_air_spin)

        r_s2 = (
            0.08 * horiz_score * pos_score
            + air_step_rew
            + catch_payout
            + torch.where(near_hand, 9.0 * torch.clamp(delta_hwm_cw, 0.0, 0.45) * horiz_score, torch.zeros_like(delta_hwm_cw))
        )

        r_skill = torch.where(self.skill_id == 0, r_s0, torch.where(self.skill_id == 1, r_s1, r_s2))
        xy_vel = torch.linalg.norm(self.v[:, 22:24], dim=-1)
        r_reg_eff = torch.where(is_s2, -0.02 * xy_vel - 0.005 * act_rate - 0.0004 * qvel_pen, r_reg)
        reward = torch.clamp(r_skill + r_reg_eff, min=0.0)

        bad_num = (~torch.isfinite(self.q).all(dim=-1)) | (~torch.isfinite(self.v).all(dim=-1))
        overflowed = self.flags != 0
        tilt_lim = torch.where(self.skill_id == 1, torch.full_like(abs_az, 0.90), torch.full_like(abs_az, 0.85))
        dropped = floor_hit | (xy_dist > 0.175) | ((pen_pos[:, 2] < 0.22) & (abs_az > tilt_lim))
        terminated = dropped | overflowed | bad_num
        truncated = self.step_count >= self.max_steps

        reward = torch.where(terminated, torch.zeros_like(reward), reward)
        reward = torch.nan_to_num(reward, nan=0.0, posinf=250.0, neginf=0.0)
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

        next_obs_buf = self._get_obs()

        # Seamless mid-episode skill switch every 4.0s!
        switch_mask = (~done_any) & (self.step_count > 0) & ((self.step_count % self.switch_steps) == 0)
        if switch_mask.any():
            s_idx = switch_mask.nonzero(as_tuple=False).squeeze(-1)
            delta_s = torch.randint(1, NUM_SKILLS, (s_idx.numel(),), device=self.device)
            self.skill_id[s_idx] = (self.skill_id[s_idx] + delta_s) % NUM_SKILLS
            self._reset_skill_trackers(s_idx)

        if done_any.any():
            d_idx = done_any.nonzero(as_tuple=False).squeeze(-1)
            self._write_reset_states(d_idx)
            with torch.cuda.stream(self.s_torch), wp.ScopedStream(self.s_wp):
                mjw.kinematics(self.model, self.data)
            self.s_torch.synchronize()

        return self._get_obs(), next_obs_buf, reward, terminated.float(), completed_stats


@torch.no_grad()
def evaluate_3skill_combo_cpu(actor: Freestyle3Actor, obs_norm: EmpiricalNorm, scene_path: str, device, seeds=range(845230, 845246)):
    """Evaluate continuous 12-second 3-Skill Freestyle Combo on ground-truth CPU MuJoCo:
    0-4s: CW Spin | 4-8s: 21° Tilted Cone Charge | 8-12s: Aerial 360° Toss & Catch.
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
    act_low, act_high = m.jnt_range[:22, 0].astype(np.float32), m.jnt_range[:22, 1].astype(np.float32)
    q_base = (0.48 * 0.5 * (act_low + act_high)).astype(np.float32)
    cradle = np.array([-0.10, 0.0, 0.130], dtype=np.float32)

    seg_steps = 100  # 4.0s per skill -> 12.0s total combo
    total_steps = seg_steps * 3

    cw_l, cone_t_l, cone_deg_l, air_c_l, air_z_l, air_spin_l, surv_l, full_l = [], [], [], [], [], [], [], []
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

        seg_signed = [0.0, 0.0, 0.0]
        cone_tilts = []
        air_pending = 0.0
        air_steps = 0
        toss_pz = 0.0
        toss_spin = 0.0
        air_catches = 0
        ep_pzs, ep_spins = [], []

        for step_i in range(total_steps):
            sk = step_i // seg_steps  # 0, 1, 2
            pen_pos = d.qpos[22:25].astype(np.float32)
            ax_cur = shaft_np(d.qpos[25:]).astype(np.float32)
            tips = np.array([d.xpos[b] for b in FINGERTIP_BODIES], dtype=np.float32)
            tip_dists = np.linalg.norm(tips - pen_pos[None, :], axis=-1) * 4.0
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
                    tip_dists,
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
            if sk == 1:
                cone_tilts.append(float(np.degrees(np.arcsin(np.clip(abs(float(shaft_np(d.qpos[25:])[2])), 0.0, 1.0)))))
            if sk == 2:
                pen_p = d.qpos[22:25]
                min_td = float(np.min([np.linalg.norm(d.xpos[b] - pen_p) for b in FINGERTIP_BODIES]))
                if min_td > 0.045 and pen_p[2] > 0.155:
                    air_steps += 1
                    air_pending = min(32.0, air_pending + 4.0)
                    toss_pz = max(toss_pz, float(pen_p[2]))
                    toss_spin += -dtheta_step
                elif min_td < 0.042 and pen_p[2] < 0.152 and air_steps >= 2:
                    air_catches += 1
                    ep_pzs.append(toss_pz * 100.0)
                    ep_spins.append(abs(toss_spin) * 180.0 / np.pi)
                    air_steps = 0
                    air_pending = 0.0
                    toss_pz = 0.0
                    toss_spin = 0.0
            else:
                air_steps = 0
                air_pending = 0.0

        cw_l.append(-seg_signed[0] / (2.0 * np.pi))
        cone_t_l.append(-seg_signed[1] / (2.0 * np.pi))
        if cone_tilts:
            cone_deg_l.append(float(np.mean(cone_tilts)))
        air_c_l.append(float(air_catches))
        if ep_pzs:
            air_z_l.append(float(np.max(ep_pzs)))
            air_spin_l.append(float(np.max(ep_spins)))
        surv_l.append(steps_done * RL_DT)
        full_l.append(0.0 if dropped else 1.0)

    actor.train()
    return {
        "cw_turns": float(np.mean(cw_l)),
        "cone_turns": float(np.mean(cone_t_l)),
        "cone_tilt_deg": float(np.mean(cone_deg_l)) if cone_deg_l else 0.0,
        "aerial_catches": float(np.mean(air_c_l)),
        "aerial_peak_z_cm": float(np.mean(air_z_l)) if air_z_l else 0.0,
        "aerial_spin_deg": float(np.mean(air_spin_l)) if air_spin_l else 0.0,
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

    teachers = Teacher3Ensemble(args.cw_ckpt, args.cone_ckpt, args.aerial_ckpt, device)
    print("Loaded all 3 elite pure-RL specialist teachers (CW, 21° Cone, Aerial 360°)!", flush=True)

    env = WarpFreestyle3Env(scene_path=args.scene, num_envs=args.num_envs, max_steps=args.max_steps, switch_steps=args.switch_steps)
    obs_norm = EmpiricalNorm(BASE_OBS_DIM).to(device)
    actor = Freestyle3Actor(OBS_DIM, ACT_DIM).to(device)

    ck_cw = torch.load(args.cw_ckpt, map_location=device, weights_only=False)
    actor.warm_start_from_88dim(ck_cw["actor"])
    obs_norm.load_state_dict(ck_cw["obs_norm"])

    critic = TwinDistributionalCritic(OBS_DIM, ACT_DIM, num_atoms=101, v_min=-10.0, v_max=500.0).to(device)
    with torch.no_grad():
        for qn in (critic.q1, critic.q2):
            qn.net[-1].bias.copy_(-0.0008 * (qn.support - 80.0).square())
    target_actor = copy.deepcopy(actor)
    target_critic = copy.deepcopy(critic)

    actor_opt = torch.optim.Adam(actor.parameters(), lr=args.lr)
    critic_opt = torch.optim.Adam(critic.parameters(), lr=args.lr)
    scaler_c = torch.amp.GradScaler("cuda", enabled=args.amp)
    scaler_a = torch.amp.GradScaler("cuda", enabled=args.amp)
    rb = GPUReplayBuffer(args.num_envs, args.buffer_len, OBS_DIM, ACT_DIM, device)

    log_sigmas = torch.linspace(np.log(0.03), np.log(0.20), args.num_envs, device=device)
    env_sigmas = torch.exp(log_sigmas).unsqueeze(1)

    obs = env.reset_all()
    obs_norm.update(obs)

    total_iters = args.total_steps // args.num_envs
    warmup_iters = max(25, args.warmup_steps // args.num_envs)
    t0 = time.time()
    history = []
    best_score = -1e9
    recent_rets, recent_survs, recent_full, recent_air = [], [], [], []
    q_loss_val = q_mean_val = bc_loss_val = 0.0

    for it in range(1, total_iters + 1):
        global_step = it * args.num_envs
        beta_teacher = max(0.0, 0.35 * (1.0 - global_step / max(1, int(args.total_steps * 0.30))))
        frac = min(1.0, global_step / max(1, args.total_steps))
        bc_weight = args.bc_end + (args.bc_start - args.bc_end) * (1.0 - frac)

        with torch.no_grad():
            nobs = obs_norm(obs)
            pi_mu = actor(nobs)
            if beta_teacher > 0.0:
                use_t = torch.rand(args.num_envs, device=device) < beta_teacher
                t_mu = teachers.act(obs)
                mu = torch.where(use_t.unsqueeze(1), t_mu, pi_mu)
            else:
                mu = pi_mu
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
                recent_rets, recent_survs, recent_full, recent_air = recent_rets[-1000:], recent_survs[-1000:], recent_full[-1000:], recent_air[-1000:]

        if it > warmup_iters:
            for u in range(args.updates_per_iter):
                b_obs, b_act, b_rew, b_nobs, b_done = rb.sample(args.batch_size)
                with torch.no_grad():
                    nb_obs = obs_norm(b_obs)
                    nb_nobs = obs_norm(b_nobs)
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                        t_noise = (torch.randn_like(b_act) * 0.10).clamp(-0.25, 0.25)
                        next_act = (target_actor(nb_nobs) + t_noise).clamp(-1.0, 1.0)
                        tq1_logits = target_critic.q1(nb_nobs, next_act).float()
                        tq2_logits = target_critic.q2(nb_nobs, next_act).float()
                    tq1_v = torch.sum(F.softmax(tq1_logits, dim=-1) * critic.support, dim=-1)
                    tq2_v = torch.sum(F.softmax(tq2_logits, dim=-1) * critic.support, dim=-1)
                    min_logits = torch.where((tq1_v < tq2_v).unsqueeze(1), tq1_logits, tq2_logits)
                    target_dist = critic.project(min_logits, b_rew, b_done, args.gamma)
                    teacher_act = teachers.act(b_obs)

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

                if (u + 1) % args.policy_freq == 0:
                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=args.amp):
                        pi_act = actor(nb_obs)
                        bc_loss = F.mse_loss(pi_act.float(), teacher_act)
                        if it > args.rl_start_iters:
                            q1_pi = critic.q1.q_value(nb_obs, pi_act).float()
                            q2_pi = critic.q2.q_value(nb_obs, pi_act).float()
                            rl_term = -0.004 * 0.5 * (q1_pi + q2_pi).mean()
                            a_loss = rl_term + bc_weight * bc_loss
                        else:
                            q1_pi = None
                            a_loss = bc_loss
                    bc_loss_val = float(bc_loss.item())
                    if q1_pi is not None:
                        q_mean_val = float(q1_pi.mean().item())
                    else:
                        with torch.no_grad():
                            q_mean_val = float(critic.q1.q_value(nb_obs, b_act).mean().item())

                    actor_opt.zero_grad(set_to_none=True)
                    scaler_a.scale(a_loss).backward()
                    scaler_a.unscale_(actor_opt)
                    nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
                    scaler_a.step(actor_opt)
                    scaler_a.update()
                    with torch.no_grad():
                        for p, tp in zip(actor.parameters(), target_actor.parameters()):
                            tp.data.mul_(1.0 - args.tau).add_(p.data, alpha=args.tau)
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
                "bc_loss": round(bc_loss_val, 4),
                "bc_weight": round(bc_weight, 2),
                "train_ret": float(np.mean(recent_rets)) if recent_rets else float("nan"),
                "train_surv": float(np.mean(recent_survs)) if recent_survs else float("nan"),
                "train_aerial_catches": float(np.mean(recent_air)) if recent_air else float("nan"),
                "q_mean": round(q_mean_val, 2),
                "q_loss": round(q_loss_val, 3),
            }
            if it == warmup_iters or it % args.eval_every == 0 or it == total_iters:
                ev = evaluate_3skill_combo_cpu(actor, obs_norm, args.scene, device)
                rec["combo_eval"] = ev
                cone_tilt_ok = float(np.clip((ev["cone_tilt_deg"] - 10.0) / 11.0, 0.0, 1.15))
                score = (
                    min(max(0.0, ev["cw_turns"]), 5.0)
                    + 2.0 * min(max(0.0, ev["cone_turns"]), 4.5) * cone_tilt_ok
                    + 1.6 * min(ev["aerial_catches"], 7.0)
                    + (ev["aerial_spin_deg"] / 35.0)
                    + 8.0 * ev["combo_full_rate"]
                )
                rec["combo_score"] = round(float(score), 3)
                if score > best_score:
                    best_score = score
                    torch.save(
                        {
                            "actor": actor.state_dict(),
                            "obs_norm": obs_norm.state_dict(),
                            "step": global_step,
                            "num_skills": NUM_SKILLS,
                            "skill_names": SKILL_NAMES,
                            "combo_eval": ev,
                            "combo_score": score,
                        },
                        ckpt_dir / "freestyle_3skill_best.pt",
                    )
                print(
                    f"[3-SKILL] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) bc={bc_loss_val:.4f} | "
                    f"COMBO(12s): CW={ev['cw_turns']:4.2f} Cone={ev['cone_turns']:4.2f}@{ev['cone_tilt_deg']:4.1f}° "
                    f"Air={ev['aerial_catches']:4.2f}(z={ev['aerial_peak_z_cm']:4.1f}cm,spin={ev['aerial_spin_deg']:4.1f}°) "
                    f"Full={ev['combo_full_rate']*100:3.0f}% Score={score:5.2f} | Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                    flush=True,
                )
            else:
                print(
                    f"[3-SKILL] Step {global_step/1e6:5.2f}M ({sps:5.0f} sps) bc={bc_loss_val:.4f} w={bc_weight:.1f} | "
                    f"surv={rec['train_surv']:4.1f}s air={rec['train_aerial_catches']:.2f} Q={q_mean_val:5.1f} t={elapsed:5.1f}s",
                    flush=True,
                )
            history.append(rec)
            (out_dir / "training_log.json").write_text(json.dumps(history, indent=2))

    torch.save(
        {"actor": actor.state_dict(), "obs_norm": obs_norm.state_dict(), "step": total_iters * args.num_envs, "num_skills": NUM_SKILLS, "skill_names": SKILL_NAMES},
        ckpt_dir / "freestyle_3skill_final.pt",
    )
    print(f"[3-SKILL] DONE in {time.time()-t0:.1f}s! Best 3-Skill Combo Score={best_score:.2f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--scene", type=str, default="assets/scene.npz")
    p.add_argument("--out-dir", type=str, default="runs/freestyle_3skill")
    p.add_argument("--cw-ckpt", type=str, required=True)
    p.add_argument("--cone-ckpt", type=str, required=True)
    p.add_argument("--aerial-ckpt", type=str, required=True)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--switch-steps", type=int, default=100)
    p.add_argument("--total-steps", type=int, default=3_000_000)
    p.add_argument("--warmup-steps", type=int, default=32_768)
    p.add_argument("--rl-start-iters", type=int, default=300)
    p.add_argument("--bc-start", type=float, default=25.0)
    p.add_argument("--bc-end", type=float, default=8.0)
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
    p.add_argument("--amp", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
